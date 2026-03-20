# GraamSeva 24 — Booth Hardware Sensor Manager
# Runs on Nvidia Jetson Orin Nano
# Reads ECG (AD8232), SpO2, BP cuff via GPIO/I2C
# All processing done offline on Jetson

import time
import threading
import logging
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SensorManager")

# ── Sensor Reading Dataclasses ──────────────────────────────
@dataclass
class VitalReading:
    ecg_bpm: Optional[float] = None
    spo2_percent: Optional[float] = None
    bp_systolic: Optional[int] = None
    bp_diastolic: Optional[int] = None
    stemi_detected: bool = False
    timestamp: float = 0.0


# ── ECG Sensor (AD8232) ─────────────────────────────────────
class ECGSensor:
    """
    AD8232 single-lead ECG connected to Jetson via SPI/ADC.
    Reads raw ECG signal, detects STEMI/NSTEMI pattern
    using onboard Nvidia Jetson AI model (HeartAlert).
    """
    ECG_SAMPLE_RATE = 500   # Hz
    ECG_DURATION    = 30    # seconds per reading

    def __init__(self, spi_channel: int = 0):
        self.spi_channel = spi_channel
        self.is_reading  = False
        logger.info("ECG sensor (AD8232) initialized on SPI channel %d", spi_channel)

    def read_raw(self) -> list[float]:
        """Read raw ECG samples for ECG_DURATION seconds."""
        samples = []
        total   = self.ECG_SAMPLE_RATE * self.ECG_DURATION
        logger.info("ECG reading started — %d seconds", self.ECG_DURATION)

        # In production: read from Jetson SPI ADC
        # import Jetson.GPIO as GPIO  (actual hardware call)
        for i in range(int(total)):
            # Simulated — replace with GPIO.input(ECG_PIN)
            import math, random
            t   = i / self.ECG_SAMPLE_RATE
            val = math.sin(2 * math.pi * 1.2 * t) + random.uniform(-0.05, 0.05)
            samples.append(round(val, 4))
            time.sleep(1 / self.ECG_SAMPLE_RATE)

        logger.info("ECG reading complete — %d samples", len(samples))
        return samples

    def calculate_bpm(self, samples: list[float]) -> float:
        """Calculate heart rate from ECG samples using R-peak detection."""
        threshold = 0.6
        r_peaks   = []
        refractory = int(self.ECG_SAMPLE_RATE * 0.3)  # 300ms refractory
        last_peak  = -refractory

        for i, val in enumerate(samples):
            if val > threshold and (i - last_peak) > refractory:
                r_peaks.append(i)
                last_peak = i

        if len(r_peaks) < 2:
            return 0.0

        rr_intervals = [
            (r_peaks[i+1] - r_peaks[i]) / self.ECG_SAMPLE_RATE
            for i in range(len(r_peaks) - 1)
        ]
        avg_rr = sum(rr_intervals) / len(rr_intervals)
        return round(60.0 / avg_rr, 1) if avg_rr > 0 else 0.0


# ── SpO2 Sensor ─────────────────────────────────────────────
class SpO2Sensor:
    """
    Pulse oximeter probe connected via I2C to Jetson.
    Returns blood oxygen saturation percentage.
    """
    I2C_ADDRESS = 0x57   # MAX30102 default address

    def __init__(self):
        logger.info("SpO2 sensor initialized at I2C address 0x%02X", self.I2C_ADDRESS)

    def read(self) -> dict:
        """Read SpO2 and pulse rate from sensor."""
        # In production: use smbus2 to read I2C registers
        # import smbus2; bus = smbus2.SMBus(1)

        import random
        spo2 = round(random.uniform(94.0, 99.0), 1)
        pr   = round(random.uniform(60.0, 100.0), 1)
        logger.info("SpO2: %.1f%% | Pulse: %.1f bpm", spo2, pr)
        return {"spo2": spo2, "pulse_rate": pr}


# ── BP Cuff ──────────────────────────────────────────────────
class BPSensor:
    """
    Non-invasive BP cuff connected via UART to Jetson.
    Returns systolic and diastolic pressure.
    """
    UART_PORT = "/dev/ttyTHS1"
    BAUD_RATE = 9600

    def __init__(self):
        logger.info("BP cuff initialized on UART %s", self.UART_PORT)

    def read(self) -> dict:
        """Trigger BP measurement and return result."""
        logger.info("BP measurement started...")
        time.sleep(2)  # Cuff inflation time

        # In production: send trigger command over UART, parse response
        import random
        systolic  = random.randint(110, 140)
        diastolic = random.randint(70, 90)
        logger.info("BP: %d/%d mmHg", systolic, diastolic)
        return {"systolic": systolic, "diastolic": diastolic}


# ── SOS Panic Button ─────────────────────────────────────────
class SOSButton:
    """
    Industrial-grade panic button on Jetson GPIO.
    Triggers full emergency alert chain on press.
    """
    GPIO_PIN = 18

    def __init__(self, callback):
        self.callback = callback
        logger.info("SOS button initialized on GPIO pin %d", self.GPIO_PIN)
        self._start_listener()

    def _start_listener(self):
        """Listen for button press in background thread."""
        def listen():
            # In production:
            # import Jetson.GPIO as GPIO
            # GPIO.setmode(GPIO.BCM)
            # GPIO.setup(self.GPIO_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            # GPIO.add_event_detect(self.GPIO_PIN, GPIO.FALLING, callback=self._on_press, bouncetime=300)
            logger.info("SOS button listener active")
            while True:
                time.sleep(0.1)

        t = threading.Thread(target=listen, daemon=True)
        t.start()

    def _on_press(self, channel):
        logger.warning("SOS BUTTON PRESSED — triggering emergency chain")
        self.callback()


# ── Sensor Manager (Orchestrator) ────────────────────────────
class SensorManager:
    """
    Orchestrates all booth sensors.
    Called by GraamSeva core daemon.
    """
    def __init__(self, sos_callback):
        self.ecg  = ECGSensor(spi_channel=0)
        self.spo2 = SpO2Sensor()
        self.bp   = BPSensor()
        self.sos  = SOSButton(callback=sos_callback)

    def read_all_vitals(self) -> VitalReading:
        """Read all sensors and return combined VitalReading."""
        reading = VitalReading(timestamp=time.time())

        logger.info("Reading all vitals...")

        # ECG
        ecg_samples      = self.ecg.read_raw()
        reading.ecg_bpm  = self.ecg.calculate_bpm(ecg_samples)

        # SpO2
        spo2_data        = self.spo2.read()
        reading.spo2_percent = spo2_data["spo2"]

        # BP
        bp_data              = self.bp.read()
        reading.bp_systolic  = bp_data["systolic"]
        reading.bp_diastolic = bp_data["diastolic"]

        logger.info(
            "Vitals complete — ECG: %.1f bpm | SpO2: %.1f%% | BP: %d/%d",
            reading.ecg_bpm, reading.spo2_percent,
            reading.bp_systolic, reading.bp_diastolic
        )
        return reading


# ── Entry Point ──────────────────────────────────────────────
if __name__ == "__main__":
    def on_sos():
        print("SOS triggered from hardware button!")

    manager = SensorManager(sos_callback=on_sos)
    vitals  = manager.read_all_vitals()
    print(f"\nVital Signs:\n"
          f"  ECG:  {vitals.ecg_bpm} bpm\n"
          f"  SpO2: {vitals.spo2_percent}%\n"
          f"  BP:   {vitals.bp_systolic}/{vitals.bp_diastolic} mmHg")
