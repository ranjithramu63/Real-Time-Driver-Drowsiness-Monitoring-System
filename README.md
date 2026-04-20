# Real-Time Driver Drowsiness Monitoring System

A comprehensive, multi-factor real-time drowsiness detection system using **MediaPipe**, **OpenCV**, and Python.

---

## Features

| Module | What it Detects |
|--------|----------------|
| **Eye Detector** | EAR (Eye Aspect Ratio), blink count, long blinks, PERCLOS |
| **Head Pose** | Yaw, Pitch, Roll angles; nodding frequency |
| **Posture Detector** | Spine angle (slouch), shoulder symmetry (lean) |
| **Hand Detector** | Grip tremor, hand inactivity, hand absence |
| **Drowsiness Scorer** | Weighted composite score with EMA smoothing |
| **Alert Manager** | 3-level audio + visual alerts (yellow → orange → red) |
| **Dashboard** | Live HUD with score bars, mini graph, status badge |

---

## Alert Levels

| Level | Score Range | Colour | Action |
|-------|-------------|--------|--------|
| Safe | < 0.40 | 🟢 Green | No action |
| Caution | 0.40 – 0.60 | 🟡 Yellow | On-screen text |
| Warning | 0.60 – 0.80 | 🟠 Orange | Audio beep + text |
| Emergency | > 0.80 | 🔴 Red | Alarm + full-screen flash + "PULL OVER NOW!" |

---

## Project Structure

```
Real-Time Driver Drowsiness Monitoring System/
├── main.py                        ← Entry point (run this)
├── config.py                      ← All thresholds & weights
├── requirements.txt
├── detectors/
│   ├── eye_detector.py            ← EAR, blink, PERCLOS
│   ├── head_pose.py               ← solvePnP → yaw/pitch/roll
│   ├── pose_detector.py           ← Spine angle, shoulder diff
│   └── hand_detector.py           ← Tremor, inactivity
├── scoring/
│   └── drowsiness_scorer.py       ← Weighted multi-factor score
├── alerts/
│   └── alert_manager.py           ← Audio + visual escalation
├── ui/
│   └── dashboard.py               ← OpenCV HUD overlay
└── utils/
    └── filters.py                 ← EMA + Kalman filter
```

---

## Installation

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the system
```bash
python main.py
```

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset all statistics |
| `s` | Save screenshot |
| `p` | Pause / Resume |

---

## Drowsiness Scoring Formula

```
Drowsiness Score = 0.40 × EyeScore
                 + 0.30 × HeadScore
                 + 0.20 × PostureScore
                 + 0.10 × HandScore
```

Scores are smoothed with an Exponential Moving Average (alpha = 0.25).

---

## Configuration

All thresholds and weights are in `config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EAR_THRESHOLD` | 0.25 | Eye Aspect Ratio below this = closed |
| `HEAD_PITCH_THRESHOLD` | 20° | Max pitch before score rises |
| `HEAD_YAW_THRESHOLD` | 25° | Max yaw before score rises |
| `SPINE_ANGLE_THRESHOLD` | 15° | Max spine lean before score rises |
| `HAND_TREMOR_THRESHOLD` | 2.5px | Std-dev of wrist movement for tremor |
| `HAND_INACTIVE_SECS` | 5s | No hand movement = loose grip |
| `FRAME_SKIP` | 2 | Process every Nth frame (performance) |

---

## Hardware Requirements

| | Minimum | Recommended |
|--|---------|-------------|
| CPU | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| RAM | 4 GB | 8 GB |
| Camera | 720p @ 30fps | 1080p @ 30fps |
| GPU | Not required | NVIDIA (MediaPipe GPU backend) |

---

## Performance Notes

- Frame-skip is set to 2 by default (adjustable in `config.py`)
- Runs at ~15–25 FPS on CPU-only systems
- All MediaPipe models are lightweight (MobileNet-based)
- Audio alerts run on a separate daemon thread to avoid blocking

---

## References

- [MediaPipe](https://mediapipe.dev)
- [OpenCV](https://opencv.org)
- EAR Paper: *Real-Time Eye Blink Detection using Facial Landmarks* – Soukupová & Cech (2016)
- IEEE Transactions on Intelligent Transportation Systems – Drowsiness Detection Survey
# Real-Time-Driver-Drowsiness-Monitoring-System
