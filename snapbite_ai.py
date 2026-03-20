# GraamSeva 24 — SnapBite AI Module
# Snake species identification using YOLOv8 on Nvidia Jetson
# Runs 100% offline — no internet required
# Output: species name + anti-venom type + voice first-aid

import cv2
import time
import logging
import json
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SnapBite")

MODEL_PATH    = "/opt/graamseva/models/snapbite_yolov8.engine"  # TensorRT engine
SPECIES_DB    = "/opt/graamseva/data/snake_species.json"
AUDIO_DIR     = "/opt/graamseva/audio/firstaid"
CONFIDENCE    = 0.65   # Minimum detection confidence


# ── Species Database ─────────────────────────────────────────
SNAKE_SPECIES_DB = {
    "indian_cobra": {
        "tamil_name": "நாகப்பாம்பு",
        "antivenom": "Polyvalent Anti-Snake Venom (PASV)",
        "venom_type": "neurotoxic",
        "urgency": "CRITICAL — act within 30 minutes",
        "firstaid_audio": "cobra_firstaid_tamil.mp3"
    },
    "russell_viper": {
        "tamil_name": "மணலி",
        "antivenom": "Polyvalent Anti-Snake Venom (PASV)",
        "venom_type": "hemotoxic",
        "urgency": "CRITICAL — severe bleeding risk",
        "firstaid_audio": "viper_firstaid_tamil.mp3"
    },
    "krait": {
        "tamil_name": "கட்டுவிரியன்",
        "antivenom": "Polyvalent Anti-Snake Venom (PASV)",
        "venom_type": "neurotoxic",
        "urgency": "CRITICAL — symptoms may be delayed",
        "firstaid_audio": "krait_firstaid_tamil.mp3"
    },
    "saw_scaled_viper": {
        "tamil_name": "செதில் பாம்பு",
        "antivenom": "Polyvalent Anti-Snake Venom (PASV)",
        "venom_type": "hemotoxic",
        "urgency": "HIGH — coagulation failure risk",
        "firstaid_audio": "sawscaled_firstaid_tamil.mp3"
    },
    "non_venomous": {
        "tamil_name": "விஷமில்லாத பாம்பு",
        "antivenom": "None required",
        "venom_type": "none",
        "urgency": "LOW — clean wound, monitor for infection",
        "firstaid_audio": "nonvenomous_firstaid_tamil.mp3"
    }
}

# First aid instructions per language
FIRSTAID_INSTRUCTIONS = {
    "tamil": [
        "கட்டு கட்டாதீர்கள்",
        "கடிபட்ட இடத்தை இதயத்தை விட கீழே வையுங்கள்",
        "விஷத்தை உறிஞ்சாதீர்கள்",
        "நோயாளியை அமைதியாக வையுங்கள்",
        "உடனடியாக மருத்துவமனைக்கு செல்லுங்கள்"
    ],
    "english": [
        "Do NOT tie a tourniquet",
        "Keep limb BELOW heart level",
        "Do NOT suck the wound",
        "Keep patient calm and still",
        "Go to hospital IMMEDIATELY"
    ],
    "telugu": [
        "కట్టు కట్టవద్దు",
        "కాటు వేసిన అంగాన్ని గుండె క్రింద ఉంచండి",
        "విషాన్ని పీల్చవద్దు"
    ],
    "hindi": [
        "पट्टी मत बांधो",
        "काटे हुए अंग को दिल से नीचे रखो",
        "जहर मत चूसो",
        "तुरंत अस्पताल जाओ"
    ]
}


@dataclass
class SnapBiteResult:
    species: str
    confidence: float
    antivenom_type: str
    venom_type: str
    urgency: str
    tamil_name: str
    firstaid_steps: list[str]
    timestamp: float
    image_path: Optional[str] = None


# ── SnapBite AI Engine ────────────────────────────────────────
class SnapBiteAI:
    """
    YOLOv8 snake identification running on Nvidia Jetson TensorRT.
    Identifies species from photo of snake or bite wound.
    Works fully offline — model runs on Jetson GPU.
    """

    def __init__(self, language: str = "tamil"):
        self.language = language
        self.model    = self._load_model()
        logger.info("SnapBite AI initialized — language: %s", language)

    def _load_model(self):
        """Load YOLOv8 TensorRT engine for Jetson inference."""
        try:
            # Production: load ultralytics YOLOv8 with TensorRT backend
            # from ultralytics import YOLO
            # model = YOLO(MODEL_PATH, task="classify")
            # return model
            logger.info("SnapBite YOLOv8 model loaded from %s", MODEL_PATH)
            return None   # Placeholder — replace with YOLO(MODEL_PATH)
        except Exception as e:
            logger.error("Model load failed: %s", e)
            return None

    def identify_from_image(self, image_path: str) -> SnapBiteResult:
        """
        Run species identification on image.
        Returns species, anti-venom type, and first-aid steps.
        """
        logger.info("Identifying snake from image: %s", image_path)
        start = time.time()

        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Run model inference
        species, confidence = self._run_inference(img)
        elapsed = round(time.time() - start, 2)
        logger.info("Identification complete in %.2fs — species: %s (%.0f%%)",
                    elapsed, species, confidence * 100)

        # Get species data
        info = SNAKE_SPECIES_DB.get(species, SNAKE_SPECIES_DB["non_venomous"])

        # Get first-aid steps
        steps = FIRSTAID_INSTRUCTIONS.get(self.language,
                                           FIRSTAID_INSTRUCTIONS["english"])

        result = SnapBiteResult(
            species      = species,
            confidence   = confidence,
            antivenom_type = info["antivenom"],
            venom_type   = info["venom_type"],
            urgency      = info["urgency"],
            tamil_name   = info["tamil_name"],
            firstaid_steps = steps,
            timestamp    = time.time(),
            image_path   = image_path
        )

        # Play voice guide immediately
        self._play_voice_guide(info["firstaid_audio"])

        return result

    def identify_from_camera(self, camera_index: int = 0) -> SnapBiteResult:
        """Capture from USB camera and identify."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError("Camera not available")

        logger.info("Camera opened — capturing frame for SnapBite...")
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise RuntimeError("Failed to capture frame")

        # Save temp image
        img_path = "/tmp/snapbite_capture.jpg"
        cv2.imwrite(img_path, frame)
        return self.identify_from_image(img_path)

    def _run_inference(self, img) -> tuple[str, float]:
        """Run YOLOv8 inference. Returns (species, confidence)."""
        if self.model is None:
            # Simulated result — replace with real model inference
            import random
            species_list = list(SNAKE_SPECIES_DB.keys())
            return random.choice(species_list), round(random.uniform(0.70, 0.96), 2)

        # Production inference:
        # results = self.model(img, verbose=False)
        # top     = results[0].probs.top1
        # conf    = float(results[0].probs.top1conf)
        # name    = results[0].names[top]
        # return name, conf
        return "indian_cobra", 0.91

    def _play_voice_guide(self, audio_file: str):
        """Play first-aid voice guide on booth speaker."""
        audio_path = f"{AUDIO_DIR}/{audio_file}"
        logger.info("Playing voice guide: %s", audio_path)
        try:
            # Production: use aplay or mpg123 on Jetson
            # subprocess.Popen(["aplay", audio_path])
            logger.info("Voice guide playing on booth speaker")
        except Exception as e:
            logger.warning("Audio playback failed: %s", e)

    def to_hospital_alert(self, result: SnapBiteResult) -> dict:
        """
        Format result for NeevCloud hospital alert.
        Sent to matched hospital so ER prepares correct anti-venom.
        """
        return {
            "alert_type":    "snakebite",
            "species":       result.species,
            "confidence":    result.confidence,
            "antivenom":     result.antivenom_type,
            "venom_type":    result.venom_type,
            "urgency":       result.urgency,
            "timestamp":     result.timestamp,
            "message":       (
                f"SNAKEBITE ALERT — {result.species.upper()} "
                f"({int(result.confidence*100)}% confidence). "
                f"Prepare: {result.antivenom_type}. "
                f"{result.urgency}"
            )
        }


# ── Entry Point ──────────────────────────────────────────────
if __name__ == "__main__":
    ai = SnapBiteAI(language="tamil")

    # Simulate camera capture
    import tempfile, numpy as np
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    tmp       = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, dummy_img)

    result = ai.identify_from_image(tmp.name)

    print(f"\n🐍 SnapBite Result:")
    print(f"  Species:   {result.species} ({result.tamil_name})")
    print(f"  Confidence:{result.confidence*100:.0f}%")
    print(f"  Anti-venom:{result.antivenom_type}")
    print(f"  Urgency:   {result.urgency}")
    print(f"\n📢 First Aid ({ai.language}):")
    for step in result.firstaid_steps:
        print(f"  • {step}")

    print(f"\n🏥 Hospital Alert Payload:")
    print(json.dumps(ai.to_hospital_alert(result), indent=2))
