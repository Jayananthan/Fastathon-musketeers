# GraamSeva 24 — Mobile App API Client
# Android app ↔ NeevCloud API
# Features: SOS, HospitalConnect, family alert, cab booking, night mode
# Works on 2G signal — SMS fallback when data unavailable

import time
import json
import logging
from dataclasses import dataclass
from typing import Optional
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MobileApp")

NEEVCLOUD_BASE = "https://api.neevcloud.graamseva24.in/v1"
SMS_GATEWAY    = "https://sms.neevcloud.graamseva24.in/send"


class EmergencyType(Enum):
    SNAKEBITE = "snakebite"
    CARDIAC   = "cardiac"
    ACCIDENT  = "accident"
    OTHER     = "other"


@dataclass
class GPSLocation:
    latitude:  float
    longitude: float
    accuracy:  float = 0.0
    timestamp: float = 0.0


@dataclass
class HospitalMatch:
    hospital_id:     str
    name:            str
    distance_km:     float
    has_antivenom:   bool
    has_cath_lab:    bool
    specialist_on:   bool
    eta_minutes:     int
    address:         str
    phone:           str
    coordinates:     GPSLocation


# ── SOS Manager ───────────────────────────────────────────────
class SOSManager:
    """
    One-tap SOS from mobile.
    Sends GPS + emergency type to NeevCloud.
    Works on 2G — minimal data payload.
    SMS fallback if data fails.
    """

    def __init__(self, user_id: str, trusted_contact: str):
        self.user_id          = user_id
        self.trusted_contact  = trusted_contact

    def trigger(self, emergency_type: EmergencyType,
                location: GPSLocation) -> dict:
        """
        Full SOS trigger:
        1. Send to NeevCloud
        2. Alert family via SMS
        3. Return hospital matches
        """
        logger.warning("SOS TRIGGERED — type: %s", emergency_type.value)

        payload = {
            "user_id":        self.user_id,
            "emergency_type": emergency_type.value,
            "gps": {
                "lat": location.latitude,
                "lng": location.longitude,
                "accuracy": location.accuracy
            },
            "timestamp": time.time()
        }

        # Try data first
        response = self._send_via_data(payload)
        if not response:
            # SMS fallback
            logger.warning("Data failed — falling back to SMS SOS")
            response = self._send_via_sms(payload)

        # Alert family immediately
        self._alert_family(emergency_type, location)

        return response or {"status": "queued", "fallback": "sms"}

    def _send_via_data(self, payload: dict) -> Optional[dict]:
        try:
            import urllib.request
            data = json.dumps(payload).encode()
            req  = urllib.request.Request(
                f"{NEEVCLOUD_BASE}/sos",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            resp = urllib.request.urlopen(req, timeout=8)
            return json.loads(resp.read())
        except Exception as e:
            logger.warning("Data SOS failed: %s", e)
            return None

    def _send_via_sms(self, payload: dict) -> dict:
        """Send minimal SOS via SMS — works on 2G."""
        msg = (f"SOS {payload['emergency_type'].upper()} "
               f"LAT:{payload['gps']['lat']:.4f} "
               f"LNG:{payload['gps']['lng']:.4f}")
        logger.info("SMS SOS: %s", msg)
        # Production: use Android SMS API or Twilio
        return {"status": "sms_sent", "message": msg}

    def _alert_family(self, emergency_type: EmergencyType,
                       location: GPSLocation):
        """Auto-notify trusted contact via SMS — no smartphone needed on their end."""
        maps_link = (f"https://maps.google.com/?q="
                     f"{location.latitude},{location.longitude}")
        msg = (f"GRAAMSEVA 24 ALERT: {self.user_id} has a "
               f"{emergency_type.value} emergency. "
               f"Location: {maps_link}")
        logger.info("Family alert sent to %s", self.trusted_contact)
        # Production: urllib.request.urlopen(SMS_GATEWAY, ...)


# ── HospitalConnect ───────────────────────────────────────────
class HospitalConnect:
    """
    Smart hospital matching — capability first, not distance.
    Receives ranked hospital list from NeevCloud + BMW routing.
    """

    def find_best_hospital(self, emergency_type: EmergencyType,
                            location: GPSLocation) -> list[HospitalMatch]:
        """
        Query NeevCloud for capability-matched hospitals.
        Returns sorted list — best match first.
        """
        logger.info("Finding best hospital for %s...", emergency_type.value)

        params = {
            "emergency_type": emergency_type.value,
            "lat": location.latitude,
            "lng": location.longitude,
            "radius_km": 60,
            "require_antivenom":  emergency_type == EmergencyType.SNAKEBITE,
            "require_cath_lab":   emergency_type == EmergencyType.CARDIAC
        }

        try:
            import urllib.request, urllib.parse
            url  = f"{NEEVCLOUD_BASE}/hospitals/match?" + urllib.parse.urlencode(params)
            resp = urllib.request.urlopen(url, timeout=8)
            data = json.loads(resp.read())
            return [HospitalMatch(**h) for h in data.get("hospitals", [])]
        except Exception as e:
            logger.error("Hospital match failed: %s", e)
            return []

    def book_cab(self, hospital: HospitalMatch,
                 user_location: GPSLocation) -> dict:
        """
        One-tap cab booking — deep-links to Rapido/Ola
        with hospital address pre-filled.
        No copy-paste, no address search needed.
        """
        # Rapido deep link format
        rapido_url = (
            f"rapido://ride?"
            f"pickup_lat={user_location.latitude}"
            f"&pickup_lng={user_location.longitude}"
            f"&drop_lat={hospital.coordinates.latitude}"
            f"&drop_lng={hospital.coordinates.longitude}"
            f"&drop_name={hospital.name}"
            f"&drop_address={hospital.address}"
        )

        # Ola deep link fallback
        ola_url = (
            f"olacabs://app/launch?"
            f"lat={user_location.latitude}"
            f"&lng={user_location.longitude}"
            f"&drop_lat={hospital.coordinates.latitude}"
            f"&drop_lng={hospital.coordinates.longitude}"
        )

        logger.info("Cab booking prepared for %s", hospital.name)

        # Production: Android startActivity(Intent(ACTION_VIEW, Uri.parse(rapido_url)))
        return {
            "hospital":    hospital.name,
            "distance_km": hospital.distance_km,
            "eta_min":     hospital.eta_minutes,
            "rapido_url":  rapido_url,
            "ola_url":     ola_url,
            "address":     hospital.address
        }

    def share_live_tracking(self, cab_booking: dict,
                             trusted_contact: str):
        """
        Send live tracking link to family via SMS.
        Family knows exactly where patient is.
        """
        msg = (f"GraamSeva 24: Patient heading to {cab_booking['hospital']}. "
               f"ETA: {cab_booking['eta_min']} min. "
               f"Address: {cab_booking['address']}")
        logger.info("Live tracking shared to %s", trusted_contact)
        # Production: send SMS via Android SMS API


# ── Night Mode UI Controller ──────────────────────────────────
class NightModeUI:
    """
    Auto-activates 8pm–6am.
    Large buttons, high contrast, torch, voice-guided flow.
    One tap triggers full SOS + hospital + cab + family alert.
    """

    def is_active(self) -> bool:
        from datetime import datetime
        h = datetime.now().hour
        return h >= 20 or h < 6

    def get_config(self) -> dict:
        active = self.is_active()
        return {
            "night_mode":     active,
            "font_scale":     2.0 if active else 1.0,
            "button_height":  80  if active else 48,    # dp
            "contrast":       "high" if active else "normal",
            "torch_on":       active,
            "voice_guidance": active,
            "one_tap_sos":    active,       # Skip type selection at night
            "auto_cab":       active        # Auto-book cab after hospital match
        }

    def speak(self, text: str, language: str = "tamil"):
        """Text-to-speech for hands-free night operation."""
        logger.info("TTS [%s]: %s", language, text)
        # Production: Android TextToSpeech engine
        # tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)


# ── Mobile App Entry Point ────────────────────────────────────
class GraamSevaApp:
    """
    Top-level mobile app controller.
    Coordinates SOS, HospitalConnect, cab, family alert, night mode.
    """

    def __init__(self, user_id: str, trusted_contact: str):
        self.sos        = SOSManager(user_id, trusted_contact)
        self.hospital   = HospitalConnect()
        self.night_ui   = NightModeUI()
        self.user_id    = user_id
        self.contact    = trusted_contact

    def handle_sos(self, emergency_type: EmergencyType,
                   location: GPSLocation) -> dict:
        """
        Complete SOS flow:
        1. Trigger SOS to NeevCloud
        2. Find best hospital
        3. Book cab
        4. Alert family
        """
        logger.warning("=== FULL SOS FLOW STARTED ===")

        # Step 1 — SOS
        sos_resp = self.sos.trigger(emergency_type, location)

        # Step 2 — Find hospital
        hospitals = self.hospital.find_best_hospital(emergency_type, location)
        best      = hospitals[0] if hospitals else None

        # Step 3 — Cab
        cab = None
        if best:
            cab = self.hospital.book_cab(best, location)
            self.hospital.share_live_tracking(cab, self.contact)

        # Step 4 — Night mode voice
        if self.night_ui.is_active():
            name = best.name if best else "nearest hospital"
            self.night_ui.speak(f"உங்கள் அருகில் உள்ள மருத்துவமனை {name}")

        return {
            "sos":      sos_resp,
            "hospital": best.__dict__ if best else None,
            "cab":      cab
        }


# ── Demo ──────────────────────────────────────────────────────
if __name__ == "__main__":
    app = GraamSevaApp(
        user_id="patient_001",
        trusted_contact="+91-9876543210"
    )

    location = GPSLocation(latitude=12.1234, longitude=78.5678,
                           accuracy=10.0, timestamp=time.time())

    print("\n📱 GraamSeva 24 — Mobile App SOS Flow")
    print(f"   User: {app.user_id}")
    print(f"   Emergency: SNAKEBITE")
    print(f"   GPS: {location.latitude}, {location.longitude}")

    result = app.handle_sos(EmergencyType.SNAKEBITE, location)

    print(f"\n✅ SOS Response: {result['sos']}")
    print(f"🏥 Best Hospital: {result['hospital']}")
    print(f"🚗 Cab Booking: {result['cab']}")

    print(f"\n🌙 Night Mode Active: {app.night_ui.is_active()}")
    print(f"   Config: {app.night_ui.get_config()}")
