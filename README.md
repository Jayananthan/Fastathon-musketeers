# GraamSeva 24 — Codebase

> One tap. Right hospital. Any village. Any time.

---

## Project Structure

```
graamseva24/
├── booth/
│   ├── hardware/
│   │   └── sensor_manager.py     # ECG, SpO2, BP, SOS button, camera
│   └── software/
│       ├── snapbite_ai.py        # YOLOv8 snake ID — offline on Jetson
│       ├── heartalert_ai.py      # ECG anomaly detection — STEMI/NSTEMI
│       ├── lora_mesh.py          # Ra-02 LoRa 868MHz mesh relay firmware
│       └── core_daemon.py        # Main orchestrator — FastAPI on Jetson
├── mobile/
│   └── mobile_app.py             # Android app — SOS, HospitalConnect, cab
├── cloud/
│   └── neevcloud_api.py          # NeevCloud backend — broadcast, routing, ECG
├── integration/
│   └── integration_test.py       # End-to-end test suite
└── requirements.txt
```

---

## Architecture

```
[Patient]
    │ presses SOS / scans snake / ECG pads
    ▼
[Booth Hardware]  ← Belden cables
  ECG + SpO2 + BP + Camera + SOS button
    │
    ▼
[Nvidia Jetson Orin Nano]  ← all AI runs offline here
  core_daemon.py
  ├── snapbite_ai.py     → YOLOv8 snake species ID (3 sec, offline)
  ├── heartalert_ai.py   → ECG STEMI detection (offline)
  ├── lora_mesh.py       → Ra-02 868MHz relay firmware
  └── local SQLite DB    → stores all data until sync
    │
    ├── If 4G available ──────────────────────────────────────┐
    │                                                          ▼
    └── If no signal → LoRa 868MHz                   [NeevCloud API]
          Village A → Village B → Village C (4G)       neevcloud_api.py
                                      │                ├── HospitalBroadcast
                                      └───────────────►├── BMWRouteOptimizer
                                                       ├── ECGTransmission
                                                       └── InventoryRegistry
                                                                │
                                                    ┌───────────┴───────────┐
                                                    ▼                       ▼
                                              [Hospital App]         [Patient Mobile]
                                              ECG strip received      mobile_app.py
                                              ER team preps           ├── SOS one-tap
                                                                      ├── HospitalConnect
                                                                      ├── Cab deep-link
                                                                      └── Family SMS alert
```

---

## How to run

### Booth (Nvidia Jetson)
```bash
pip install -r requirements.txt
python booth/software/core_daemon.py
# API runs on http://localhost:8000
```

### NeevCloud API
```bash
python cloud/neevcloud_api.py
# API runs on http://localhost:5000
```

### Integration Test
```bash
python integration/integration_test.py
```

---

## Key Technical Decisions

| Decision | Reason |
|---|---|
| Nvidia Jetson Orin Nano | Edge AI — all models run offline |
| YOLOv8 for SnapBite | Best accuracy/speed on embedded GPU |
| Ra-02 SX1278 LoRa 868MHz | Works with zero mobile signal |
| Mesh relay (no gateway) | No single point of failure, ₹2,000/node |
| SQLite on Jetson | Offline-first, zero cloud dependency |
| FastAPI | Lightweight REST on Jetson |
| SMS fallback | Works on 2G, no smartphone needed |
| BMW routing | Capability match, not distance |

---

## Sponsor Integration

| Sponsor | Used in |
|---|---|
| **Belden** | `sensor_manager.py` — all hardware wiring |
| **Nvidia** | `snapbite_ai.py`, `heartalert_ai.py`, `core_daemon.py` |
| **BMW** | `neevcloud_api.py` → `BMWRouteOptimizer` |
| **NeevCloud** | `neevcloud_api.py` — full cloud backend |

---

*GraamSeva 24 — Belden · Nvidia · BMW · NeevCloud*
