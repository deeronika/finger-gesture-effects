# Finger Gesture Effects

A real-time computer vision app that reads your webcam, counts raised fingers on one hand, and applies playful visual effects on top of the live feed.

Built for learning and demos — clean Python, beginner-friendly structure, and smooth enough for everyday webcam use.

---

## Features

- **Live webcam** with mirrored preview for a natural selfie-style view
- **Single-hand tracking** via MediaPipe (legacy `solutions` or modern `tasks` API)
- **Reliable finger counting** with frame stabilization to reduce flicker
- **Five gesture modes** — each finger count triggers a different overlay effect
- **On-screen HUD** showing finger count, active mode, and FPS
- **Hand skeleton overlay** for visual feedback while debugging gestures
- **Cross-version MediaPipe support** through a small compatibility layer (`hand_tracker.py`)

---

## Tech Stack

| Technology | Role |
|------------|------|
| [Python](https://www.python.org/) 3.10+ | Application runtime |
| [OpenCV](https://opencv.org/) | Webcam capture, drawing, and display |
| [MediaPipe](https://developers.google.com/mediapipe) | Hand landmark detection |
| [NumPy](https://numpy.org/) | Array operations for image processing |

---

## Gesture → Effect Map

Show one hand to the camera and hold up the number of fingers below. The mode switches after the same count is detected for **3 consecutive frames**.

| Fingers | Effect |
|:-------:|--------|
| **1** | Black & white filter |
| **2** | Floating smiley faces |
| **3** | Animated stars |
| **4** | Disco ball with light beams |
| **5** | Flying red and pink hearts |
| **0** | No effect (show your hand to start) |

Press **`q`** to quit the application.

---

## Project Structure

```
finger-gesture-effects/
├── main.py                 # Main app loop, effects, and UI
├── hand_tracker.py         # MediaPipe hand detection (solutions + tasks)
├── requirements.txt        # Python dependencies
├── models/
│   └── hand_landmarker.task   # Required for MediaPipe tasks API
└── README.md
```

---

## Installation

### Prerequisites

- Python **3.10** or newer (3.11–3.12 recommended; 3.14 supported via tasks API)
- A working webcam
- macOS, Windows, or Linux

### Steps

**1. Clone or download the project**

```bash
cd finger-gesture-effects
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the hand model** (only if `models/hand_landmarker.task` is missing)

Required on MediaPipe **0.10.30+** (when `mp.solutions` is not available):

```bash
mkdir -p models
curl -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## Run

```bash
python main.py
```

A window titled **"Parmak Efektleri"** opens. Point your hand at the camera and raise 1–5 fingers to switch effects.

### Troubleshooting

| Issue | Suggestion |
|-------|------------|
| Camera won't open | Close other apps using the webcam; try changing `CAMERA_INDEX` in `main.py` |
| `Model file not found` | Run the `curl` command in step 4 above |
| Low FPS | Ensure good lighting; close heavy background apps |
| Wrong finger count | Hold fingers clearly apart; face the palm toward the camera |

---

## Screenshots

> Add your own captures here after running the app.

| Mode | Preview |
|------|---------|
| Default | `docs/screenshots/default.png` |
| 1 finger — B&W | `docs/screenshots/grayscale.png` |
| 2 fingers — Smileys | `docs/screenshots/smileys.png` |
| 3 fingers — Stars | `docs/screenshots/stars.png` |
| 4 fingers — Disco | `docs/screenshots/disco.png` |
| 5 fingers — Hearts | `docs/screenshots/hearts.png` |

To add screenshots:

```bash
mkdir -p docs/screenshots
# Run the app, capture frames, and save them under docs/screenshots/
```

---

## How It Works

1. **Capture** — OpenCV reads frames from the default camera at 640×480.
2. **Detect** — MediaPipe finds 21 hand landmarks for a single hand.
3. **Count** — Thumb and finger tip positions are compared to detect raised fingers.
4. **Stabilize** — The finger count must stay consistent for 3 frames before switching modes.
5. **Render** — Effects are drawn on a copy of the frame, then shown with an HUD overlay.

---

## Roadmap

Planned improvements for future versions:

- [ ] Sound effects per gesture mode
- [ ] Screenshot / GIF recording from the app
- [ ] Settings panel (camera index, confidence thresholds)
- [ ] Two-hand support with separate effects per hand
- [ ] Custom gesture definitions (e.g. fist, peace sign)
- [ ] Packaged desktop build (PyInstaller or similar)
- [ ] Optional GPU acceleration for higher resolutions

---

## License

This project is intended for educational use. Check individual library licenses (OpenCV, MediaPipe, NumPy) for redistribution terms.

---

## Acknowledgments

- [Google MediaPipe](https://developers.google.com/mediapipe) for hand tracking
- [OpenCV](https://opencv.org/) for computer vision utilities
