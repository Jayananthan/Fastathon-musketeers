# GraamSeva 24 — Core Daemon
# Main orchestrator running on Nvidia Jetson Orin Nano
# Python 3.10 + FastAPI
# Ties together: sensors, SnapBite, HeartAlert, LoRa, voice, SQLite, sync

import time
import json
import uuid
import logging
import sqlite3
import threading
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("GraamSevaDaemon")

NODE_ID   = "BOOTH_TN001"
DB_PATH   = "/opt/graamseva/data/local.db"
API_PORT  = 8000


# ── Local SQLite DB ───────────────────────────────────────────
class LocalDB:
    """
    Offline-first SQLite database on Jetson.
    Stores all alerts, vitals, ECG data until sync to NeevCloud.
    """

    def __init__(self, db_path: str = DB_PATH):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()
        logger.info("LocalDB initialized at %s", db_path)

    def _create_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS alerts (
                id          TEXT PRIMARY KEY,
                alert_type  TEXT NOT NULL,
                payload     TEXT NOT NULL,
                synced      INTEGER DEFAULT 0,
                created_at  REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vitals (
                id          TEXT PRIMARY KEY,
                ecg_bpm     REAL,
                spo2        REAL,
                bp_sys      INTEGER,
                bp_dia      INTEGER,
                stemi       INTEGER DEFAULT 0,
                created_at  REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS species_ids (
                id          TEXT PRIMARY KEY,
                species     TEXT,
                confidence  REAL,
                antivenom   TEXT,
                synced      INTEGER DEFAULT 0,
                created_at  REAL NOT NULL
            );
        """)
        self.conn.commit()

    def save_alert(self, alert_type: str, payload: dict) -> str:
        aid = str(uuid.uuid4())[:12]
        self.conn.execute(
            "INSERT INTO alerts VALUES (?,?,?,0,?)",
            (aid, alert_type, json.dumps(payload), time.time())
        )
        self.conn.commit()
        logger.info("Alert saved locally — ID: %s type: %s", aid, alert_type)
        return aid

    def save_vitals(self, vitals: dict) -> str:
        vid = str(uuid.uuid4())[:12]
        self.conn.execute(
            "INSERT INTO vitals VALUES (?,?,?,?,?,?,?)",
            (vid, vitals.get("ecg_bpm"), vitals.get("spo2"),
             vitals.get("bp_sys"), vitals.get("bp_dia"),
             int(vitals.get("stemi", False)), time.time())
        )
        self.conn.commit()
        return vid

    def get_unsynced_alerts(self) -> list[dict]:
        cur = self.conn.execute(
            "SELECT id, alert_type, payload FROM alerts WHERE synced=0"
        )
        return [{"id": r[0], "type": r[1], "payload": json.loads(r[2])}
                for r in cur.fetchall()]

    def mark_synced(self, alert_id: str):
        self.conn.execute(
            "UPDATE alerts SET synced=1 WHERE id=?", (alert_id,)
        )
        self.conn.commit()


# ── Night Mode Controller ─────────────────────────────────────
class NightModeController:
    """
    Activates 8pm–6am.
    Switches UI to large buttons, enables auto-GPS sharing,
    activates torch, pre-fills cab with hospital address.
    """

    def is_night(self) -> bool:
        from datetime import datetime
        h = datetime.now().hour
        return h >= 20 or h < 6

    def get_ui_config(self) -> dict:
        night = self.is_night()
        return {
            "night_mode":    night,
            "button_size":   "xlarge"  if night else "normal",
            "contrast":      "high"    if night else "normal",
            "torch":         night,
            "auto_gps":      night,
            "cab_prefilled": night,
            "sos_one_tap":   night
        }


# ── Sync Manager ──────────────────────────────────────────────
class SyncManager:
    """
    Syncs local SQLite data to NeevCloud when connectivity available.
    Falls back to LoRa relay when no 4G.
    """

    def __init__(self, db: LocalDB, lora_node):
        self.db        = db
        self.lora_node = lora_node

    def check_connectivity(self) -> bool:
        try:
            import urllib.request
            urllib.request.urlopen("https://api.neevcloud.graamseva24.in/ping",
                                   timeout=3)
            return True
        except Exception:
            return False

    def sync_all(self):
        """Attempt to sync all unsynced alerts to NeevCloud."""
        unsynced = self.db.get_unsynced_alerts()
        if not unsynced:
            return

        if self.check_connectivity():
            logger.info("4G available — syncing %d alerts to NeevCloud", len(unsynced))
            for alert in unsynced:
                try:
                    self._push_to_cloud(alert)
                    self.db.mark_synced(alert["id"])
                except Exception as e:
                    logger.warning("Sync failed for %s: %s", alert["id"], e)
        else:
            logger.warning("No 4G — routing %d alerts via LoRa mesh", len(unsynced))
            for alert in unsynced:
                self.lora_node.broadcast_sos(alert["payload"])

    def _push_to_cloud(self, alert: dict):
        import urllib.request
        data = json.dumps(alert).encode()
        req  = urllib.request.Request(
            "https://api.neevcloud.graamseva24.in/v1/alerts",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        urllib.request.urlopen(req, timeout=8)
        logger.info("Alert synced to NeevCloud — ID: %s", alert["id"])


# ── Core Daemon ───────────────────────────────────────────────
class GraamSevaDaemon:
    """
    Main orchestrator running on Jetson.
    Initializes all modules and coordinates the emergency response chain.
    """

    def __init__(self):
        # Lazy import to avoid circular dependencies
        from booth.hardware.sensor_manager import SensorManager
        from booth.software.snapbite_ai    import SnapBiteAI
        from booth.software.heartalert_ai  import HeartAlertAI
        from booth.software.lora_mesh      import LoRaMeshNode

        self.db         = LocalDB()
        self.sensors    = SensorManager(sos_callback=self.on_sos_button)
        self.snapbite   = SnapBiteAI(language="tamil")
        self.heartalert = HeartAlertAI()
        self.lora       = LoRaMeshNode(node_id=NODE_ID)
        self.sync       = SyncManager(self.db, self.lora)
        self.night      = NightModeController()
        self.lora.start_relay_listener()
        self._start_sync_loop()
        logger.info("GraamSeva 24 daemon started — node: %s", NODE_ID)

    def on_sos_button(self):
        """Triggered when physical SOS button is pressed."""
        logger.warning("SOS BUTTON PRESSED")
        self._trigger_sos_chain(alert_type="general", context={})

    def handle_snakebite_sos(self, image_path: str) -> dict:
        """Full SnapBite pipeline on SOS."""
        result    = self.snapbite.identify_from_image(image_path)
        alert     = self.snapbite.to_hospital_alert(result)
        alert_id  = self.db.save_alert("snakebite", alert)
        self._trigger_sos_chain("snakebite", alert)
        return {"alert_id": alert_id, "result": alert}

    def handle_cardiac_sos(self) -> dict:
        """Full HeartAlert pipeline on SOS."""
        vitals    = self.sensors.read_all_vitals()
        result    = self.heartalert.analyze(
            # Generate dummy ECG for placeholder — replace with vitals.ecg_raw
            [0.0] * 15000
        )
        alert     = self.heartalert.to_hospital_alert(result)
        vitals_id = self.db.save_vitals({
            "ecg_bpm": vitals.ecg_bpm,
            "spo2":    vitals.spo2_percent,
            "bp_sys":  vitals.bp_systolic,
            "bp_dia":  vitals.bp_diastolic,
            "stemi":   result.requires_cath_lab
        })
        alert_id = self.db.save_alert("cardiac", alert)
        self._trigger_sos_chain("cardiac", alert)
        return {"alert_id": alert_id, "vitals_id": vitals_id}

    def _trigger_sos_chain(self, alert_type: str, context: dict):
        """
        Full emergency response chain:
        1. Save locally
        2. Try 4G to NeevCloud
        3. Fall back to LoRa mesh relay
        """
        logger.warning("EMERGENCY CHAIN TRIGGERED — type: %s", alert_type)
        self.sync.sync_all()

    def _start_sync_loop(self):
        """Background thread — retry sync every 30 seconds."""
        def loop():
            while True:
                time.sleep(30)
                try:
                    self.sync.sync_all()
                except Exception as e:
                    logger.error("Sync loop error: %s", e)
        t = threading.Thread(target=loop, daemon=True)
        t.start()

    def get_status(self) -> dict:
        return {
            "node_id":    NODE_ID,
            "night_mode": self.night.is_night(),
            "ui_config":  self.night.get_ui_config(),
            "unsynced":   len(self.db.get_unsynced_alerts()),
            "uptime":     time.time()
        }


# ── FastAPI REST Interface ─────────────────────────────────────
app    = FastAPI(title="GraamSeva 24 Booth API")
daemon: Optional[GraamSevaDaemon] = None


class SOSRequest(BaseModel):
    alert_type: str
    image_path: Optional[str] = None


@app.on_event("startup")
def startup():
    global daemon
    daemon = GraamSevaDaemon()


@app.get("/status")
def status():
    return daemon.get_status()


@app.post("/sos/snakebite")
def sos_snakebite(req: SOSRequest):
    return daemon.handle_snakebite_sos(req.image_path or "/tmp/snapbite_capture.jpg")


@app.post("/sos/cardiac")
def sos_cardiac():
    return daemon.handle_cardiac_sos()


@app.post("/sos/general")
def sos_general():
    daemon.on_sos_button()
    return {"status": "SOS triggered", "node": NODE_ID}


@app.get("/night-mode")
def night_mode():
    return daemon.night.get_ui_config()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("core_daemon:app", host="0.0.0.0", port=API_PORT, reload=False)
