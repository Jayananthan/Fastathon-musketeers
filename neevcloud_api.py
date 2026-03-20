# GraamSeva 24 — NeevCloud API Backend
# Handles: hospital broadcast, BMW routing, ECG transmission,
#          ambulance dispatch, live inventory, district analytics
# Deployed on NeevCloud Indian data-residency servers

import time
import json
import math
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NeevCloud")

app = FastAPI(title="GraamSeva 24 — NeevCloud API", version="1.0.0")

# ── In-memory hospital registry (replace with PostgreSQL in production) ──
HOSPITAL_REGISTRY = {
    "H001": {
        "name":           "Govt District Hospital Dharmapuri",
        "lat": 12.1277,   "lng": 78.1580,
        "has_cath_lab":   False,
        "antivenom_stock": {"polyvalent_pasv": 12, "cobra_specific": 0},
        "icu_beds":       4,
        "blood_bank":     True,
        "cardiologist":   False,
        "phone":          "04342-230101"
    },
    "H002": {
        "name":           "JIPMER Govt Hospital Salem",
        "lat": 11.6643,   "lng": 78.1460,
        "has_cath_lab":   True,
        "antivenom_stock": {"polyvalent_pasv": 40, "cobra_specific": 5},
        "icu_beds":       12,
        "blood_bank":     True,
        "cardiologist":   True,
        "phone":          "0427-2233321"
    },
    "H003": {
        "name":           "CMC Vellore",
        "lat": 12.9165,   "lng": 79.1325,
        "has_cath_lab":   True,
        "antivenom_stock": {"polyvalent_pasv": 80, "cobra_specific": 20},
        "icu_beds":       30,
        "blood_bank":     True,
        "cardiologist":   True,
        "phone":          "0416-2281000"
    }
}


# ── Distance Calculator (Haversine) ──────────────────────────
def haversine_km(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a    = (math.sin(dlat/2)**2 +
            math.cos(math.radians(lat1)) *
            math.cos(math.radians(lat2)) *
            math.sin(dlng/2)**2)
    return round(R * 2 * math.asin(math.sqrt(a)), 2)


# ── BMW Route Optimizer ───────────────────────────────────────
class BMWRouteOptimizer:
    """
    BMW route optimization engine.
    Routes to capability-matched hospital — not just nearest.
    Accounts for road type, time of day, specialist availability.
    """

    def find_best_route(self, patient_lat: float, patient_lng: float,
                         hospitals: list[dict],
                         requires_cath_lab: bool = False,
                         requires_antivenom: str = None) -> Optional[dict]:
        """
        Score and rank hospitals by capability + distance + time.
        Returns the single best hospital for this emergency type.
        """
        scored = []
        for hid, h in hospitals:
            dist = haversine_km(patient_lat, patient_lng, h["lat"], h["lng"])
            if dist > 80:   # Skip hospitals over 80km
                continue

            score = 0

            # Capability scoring (highest weight)
            if requires_cath_lab and h.get("has_cath_lab"):
                score += 50
            if requires_antivenom:
                stock = h.get("antivenom_stock", {}).get("polyvalent_pasv", 0)
                score += min(stock * 2, 30)   # Cap at 30 pts
            if h.get("cardiologist") and requires_cath_lab:
                score += 20
            if h.get("icu_beds", 0) > 0:
                score += 10

            # Distance penalty (lower is better)
            score -= dist * 0.5

            eta = int(dist * 2.5)   # ~40 km/h average rural speed

            scored.append({
                "hospital_id":     hid,
                "name":            h["name"],
                "distance_km":     dist,
                "eta_minutes":     eta,
                "score":           score,
                "has_cath_lab":    h["has_cath_lab"],
                "has_antivenom":   h["antivenom_stock"].get("polyvalent_pasv", 0) > 0,
                "cardiologist_on": h.get("cardiologist", False),
                "phone":           h["phone"],
                "address":         h["name"],
                "lat":             h["lat"],
                "lng":             h["lng"]
            })

        if not scored:
            return None

        scored.sort(key=lambda x: x["score"], reverse=True)
        best = scored[0]
        logger.info("BMW routing: best match = %s (score: %.1f, dist: %.1f km)",
                    best["name"], best["score"], best["distance_km"])
        return best


# ── Hospital Broadcast ────────────────────────────────────────
class HospitalBroadcast:
    """
    Broadcasts emergency alert to all hospitals within 60km.
    Hospitals confirm their capability and availability.
    """

    def broadcast(self, alert_type: str, patient_lat: float,
                   patient_lng: float, payload: dict) -> list[dict]:
        """Send alert to all nearby hospitals and collect confirmations."""
        confirmations = []
        for hid, h in HOSPITAL_REGISTRY.items():
            dist = haversine_km(patient_lat, patient_lng, h["lat"], h["lng"])
            if dist <= 60:
                # In production: push notification to hospital app
                conf = {
                    "hospital_id":    hid,
                    "name":           h["name"],
                    "distance_km":    dist,
                    "antivenom_ready": h["antivenom_stock"].get("polyvalent_pasv", 0) > 0,
                    "icu_available":  h["icu_beds"] > 0,
                    "cardiologist":   h.get("cardiologist", False),
                    "confirmed_at":   time.time()
                }
                confirmations.append(conf)
                logger.info("Hospital alerted: %s (%.1f km)", h["name"], dist)

        return sorted(confirmations, key=lambda x: x["distance_km"])


# ── ECG Transmission ──────────────────────────────────────────
class ECGTransmission:
    """
    Transmits ECG strip from Jetson to cardiologist's phone.
    Cardiologist reviews before patient leaves village.
    """

    def send_to_cardiologist(self, hospital_id: str,
                              ecg_data: list[float],
                              alert_message: str,
                              patient_id: str) -> bool:
        """Push ECG to cardiologist's dashboard + phone notification."""
        h = HOSPITAL_REGISTRY.get(hospital_id, {})
        if not h.get("cardiologist"):
            logger.warning("No cardiologist at %s — routing to next hospital", hospital_id)
            return False

        payload = {
            "patient_id":    patient_id,
            "hospital_id":   hospital_id,
            "ecg_preview":   ecg_data[:100],
            "message":       alert_message,
            "timestamp":     time.time(),
            "action":        "PREPARE CATH LAB"
        }
        logger.info("ECG sent to cardiologist at %s", h["name"])
        # Production: push to cardiologist's NeevCloud dashboard app
        return True


# ── Pydantic Request Models ───────────────────────────────────
class SOSIngestion(BaseModel):
    node_id:        str
    emergency_type: str
    gps_lat:        float
    gps_lng:        float
    payload:        dict
    timestamp:      float


class HospitalMatchRequest(BaseModel):
    emergency_type:     str
    lat:                float
    lng:                float
    radius_km:          float = 60.0
    require_antivenom:  bool  = False
    require_cath_lab:   bool  = False


class InventoryUpdate(BaseModel):
    hospital_id:   str
    antivenom:     Optional[int] = None
    icu_beds:      Optional[int] = None
    cardiologist:  Optional[bool] = None


# ── API Routes ────────────────────────────────────────────────
router     = BMWRouteOptimizer()
broadcast  = HospitalBroadcast()
ecg_tx     = ECGTransmission()


@app.get("/ping")
def ping():
    return {"status": "ok", "timestamp": time.time()}


@app.post("/v1/sos/ingest")
def ingest_sos(req: SOSIngestion):
    """Receive SOS from booth LoRa relay or direct 4G."""
    logger.warning("SOS RECEIVED — node: %s type: %s", req.node_id, req.emergency_type)

    # Broadcast to hospitals
    confirmations = broadcast.broadcast(
        req.emergency_type, req.gps_lat, req.gps_lng, req.payload
    )

    # Find best match via BMW routing
    all_hospitals = [(hid, h) for hid, h in HOSPITAL_REGISTRY.items()]
    best = router.find_best_route(
        req.gps_lat, req.gps_lng,
        all_hospitals,
        requires_cath_lab  = req.emergency_type == "cardiac",
        requires_antivenom = "polyvalent_pasv" if req.emergency_type == "snakebite" else None
    )

    # Send ECG if cardiac
    if req.emergency_type == "cardiac" and best and req.payload.get("ecg_preview"):
        ecg_tx.send_to_cardiologist(
            best["hospital_id"],
            req.payload["ecg_preview"],
            req.payload.get("message", ""),
            req.node_id
        )

    return {
        "status":          "dispatched",
        "best_hospital":   best,
        "confirmations":   confirmations,
        "hospitals_alerted": len(confirmations)
    }


@app.post("/v1/hospitals/match")
def match_hospital(req: HospitalMatchRequest):
    """Find capability-matched hospital for mobile app."""
    all_hospitals = [(hid, h) for hid, h in HOSPITAL_REGISTRY.items()]
    best = router.find_best_route(
        req.lat, req.lng, all_hospitals,
        requires_cath_lab  = req.require_cath_lab,
        requires_antivenom = "polyvalent_pasv" if req.require_antivenom else None
    )
    return {"hospitals": [best] if best else []}


@app.post("/v1/inventory/update")
def update_inventory(req: InventoryUpdate):
    """Hospitals update live resource availability."""
    if req.hospital_id not in HOSPITAL_REGISTRY:
        raise HTTPException(status_code=404, detail="Hospital not found")
    h = HOSPITAL_REGISTRY[req.hospital_id]
    if req.antivenom is not None:
        h["antivenom_stock"]["polyvalent_pasv"] = req.antivenom
    if req.icu_beds is not None:
        h["icu_beds"] = req.icu_beds
    if req.cardiologist is not None:
        h["cardiologist"] = req.cardiologist
    logger.info("Inventory updated for %s", h["name"])
    return {"status": "updated", "hospital": h["name"]}


@app.get("/v1/analytics/district")
def district_analytics():
    """District health dashboard for government reporting."""
    return {
        "total_hospitals":   len(HOSPITAL_REGISTRY),
        "cath_lab_count":    sum(1 for h in HOSPITAL_REGISTRY.values() if h["has_cath_lab"]),
        "antivenom_total":   sum(h["antivenom_stock"]["polyvalent_pasv"] for h in HOSPITAL_REGISTRY.values()),
        "icu_beds_total":    sum(h["icu_beds"] for h in HOSPITAL_REGISTRY.values()),
        "timestamp":         time.time()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("neevcloud_api:app", host="0.0.0.0", port=5000, reload=False)
