# Air Control

> Hands-free **Face Gaze + Wink Click** and **Air Hand Gesture + Pinch Drag** mouse control for Windows 11, wrapped in a native **iOS 26 Liquid Glass** desktop UI with real DWM Acrylic transparency and **4K 30 FPS** webcam support.

[![Latest Release](https://img.shields.io/github/v/release/ahnafazfar/air-control?include_prereleases&label=Release&color=0A84FF)](https://github.com/ahnafazfar/air-control/releases)
[![Platform](https://img.shields.io/badge/Platform-Windows%2011-5AC8FA)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.9%20--%203.14-30D158)](#requirements)

**Releases & Changelog:** [github.com/ahnafazfar/air-control/releases](https://github.com/ahnafazfar/air-control/releases)

---

## Highlights

- **Dual Control Modes (`Face` & `Hand`)** — Switch seamlessly between 3D head-pose cursor control and mid-air hand gesture tracking from the **Live Telemetry** card.
- **Face Mode (Head Pose + Wink-to-Click)** — Tracks 478 MediaPipe facial landmarks + blendshapes (`face_landmarker.task`), projects a 3D head-aligned wireframe cube and smoothed gaze ray, and detects deliberate single-eye winks for left/right clicking while rejecting natural blinks.
- **Hand Mode (Palm Tracking + Pinch Click & Drag)** — Tracks your palm center (`hand_landmarker.task`) for steady cursor movement even while pinching, with **Thumb + Index** left-click / hold-to-drag and **Thumb + Middle** right-click.
- **Live Wink & Pinch Meter HUD** — Floating frosted-glass meter in the top-right corner of the viewport displays real-time eye blink or finger pinch bars with threshold ticks, drag `HOLD` state, and accidental blink/fist rejection feedback.
- **Real Windows 11 Liquid Glass UI** — Native DWM Acrylic live desktop blur-behind (`DWMWA_SYSTEMBACKDROP_TYPE`), Dark & Light Liquid Glass themes, specular top meniscus highlights, prismatic borders, and live blurred video refraction behind floating HUD pills and the bottom Control Dock.
- **4K 30 FPS Capture Pipeline** — Requests `MJPG` + `3840×2160 @ 30 FPS` by default (with live `4K / 1440p / 1080p / 720p / Auto` switching), runs MediaPipe inference on the full webcam frame, and renders a smooth downscaled preview.
- **Responsive Fullscreen Telemetry** — Maximizing or entering fullscreen (`F11`) scales up the **Live Telemetry** tiles (`Yaw / Pitch` or `Hand X / Y`, plus `Cursor`) and expands the **Spatial Gaze Map** with quadrant guides, calibration rings, and live coordinate readouts.
- **Click-Through Liquid Glass Cursor Halo** — Optional translucent gaze ring around the system cursor (`Qt.WindowTransparentForInput`) that never blocks mouse clicks.

---

## Control Modes & Gestures

### Face Mode (Head Gaze + Wink Click)
| Gesture / Action | Behavior |
|---|---|
| **Turn / Tilt Head** | Moves cursor smoothly across the screen using averaged 3D head-pose ray |
| **Left Eye Wink** | **Left Click** (requires left blink ≥ `0.55`, right eye ≤ `0.35`, held ≥ `0.12s`) |
| **Right Eye Wink** | **Right Click** (requires right blink ≥ `0.55`, left eye ≤ `0.35`, held ≥ `0.12s`) |
| **Both-Eye Blink** | Ignored automatically (both eyes must reopen `< 0.40` before re-arming; `0.65s` cooldown) |
| **Mirror Camera Preview** | Automatically flips horizontal yaw direction and left/right wink mapping so controls match your real left/right |

### Hand Mode (Air Pointer + Pinch Click & Drag)
| Gesture / Action | Behavior |
|---|---|
| **Move Open Palm** | Maps palm center (wrist + index/middle/pinky MCP) to screen coordinates with an 18% active edge margin for full-screen reach |
| **Thumb + Index Pinch (Tap)** | **Left Click** |
| **Thumb + Index Pinch (Hold & Move)** | **Left Click & Drag** (holds mouse button down until fingers open cleanly or hand leaves frame for > `0.30s`) |
| **Thumb + Middle Pinch** | **Right Click** (rejects simultaneous fist/multi-finger pinches) |

### Safety Mechanisms
- **PyAutoGUI Corner Failsafe**: Moving the cursor into a screen corner safely releases any held mouse button and pauses mouse control.
- **Clean Release**: Toggling mouse control off (`F7`), switching modes, pausing tracking, or closing the app automatically releases any active drag (`mouseUp`).

---

## Releases

Pre-release builds and changelogs are published on the [Releases page](https://github.com/ahnafazfar/air-control/releases):

| Tag | Name | Highlights |
|---|---|---|
| [`v0.1.1`](https://github.com/ahnafazfar/air-control/releases/tag/v0.1.1) | `v0.1.1-pre-pre-alpha` *(Latest)* | Added Face wink-to-click (blendshapes), Mirror horizontal direction fix, Hand gesture control with pinch click & hold-to-drag, live Wink/Pinch HUD meter, and `hand_landmarker.task` ([PR #1](https://github.com/ahnafazfar/air-control/pull/1) by [@AznilSam](https://github.com/AznilSam)). |
| [`v0.1.0`](https://github.com/ahnafazfar/air-control/releases/tag/v0.1.0) | `v0.1.0-pre-pre-alpha` | Initial Air Control release with iOS 26 Liquid Glass GUI, Windows 11 DWM Acrylic transparency, 4K 30 FPS `MJPG` capture, and MediaPipe `FaceLandmarker` Tasks API migration. |

> **Note:** Air Control is currently in pre-alpha (`v0.1.x`). Download the latest source archive from [Releases](https://github.com/ahnafazfar/air-control/releases) or clone `main` directly.

---

## Requirements

- **OS**: Windows 11 (recommended for native DWM Acrylic blur-behind and rounded corners)
- **Python**: `3.9` – `3.14`
- **Hardware**: Webcam (supports up to 4K 30 FPS `MJPG`; automatically negotiates lower resolutions if unsupported)
- **Models** *(included in repository)*:
  - `face_landmarker.task` — MediaPipe FaceLandmarker with blendshapes
  - `hand_landmarker.task` — MediaPipe HandLandmarker

---

## Installation

```powershell
git clone https://github.com/ahnafazfar/air-control.git
cd air-control

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependencies installed from `requirements.txt`: `opencv-python`, `mediapipe`, `numpy`, `pyautogui`, `keyboard`, and `PyQt5`.

---

## Usage

### Launch Air Control GUI (Recommended)
Double-click **`Air Control.bat`**, or run from PowerShell:

```powershell
.\.venv\Scripts\python.exe AirControl.py
```

Preview the Liquid Glass UI without using a webcam:

```powershell
.\.venv\Scripts\python.exe AirControl.py --demo
```

### Legacy CLI Scripts
The original standalone scripts are still available for reference:

```powershell
.\.venv\Scripts\python.exe MonitorTracking.py
.\.venv\Scripts\python.exe CursorCircle.py
```

---

## Keyboard Shortcuts & Controls

| Shortcut / Control | Action |
|---|---|
| `F7` | Toggle mouse control on / off (global hotkey) |
| `C` | Calibrate center pose in Face mode |
| `F11` | Toggle fullscreen mode |
| `Q` / `Esc` | Exit fullscreen (`Esc`) or quit |
| **View Pill** *(Top Center)* | Switch between `Camera + Cube`, `Split View`, and `Face Mesh` |
| **Mode Pill** *(Telemetry Card)* | Switch between `Face` and `Hand` control modes |
| **Sun / Moon Button** *(Top Right)* | Switch between Dark and Light Liquid Glass themes |
| **Bottom Floating Dock** | `Start / Pause`, `Mouse F7`, `Calibrate C`, and `Halo` toggle |
| **Inspector Sliders** | Tune `Yaw Span` (`5°–45°`), `Pitch Span` (`4°–30°`), `Smoothing` (`1–25 fr`), and `Cursor Halo` (`24–96 px`) live |

---

## Project Structure

```text
air-control/
├── AirControl.py         # Main iOS 26 Liquid Glass GUI application
├── Air Control.bat       # Windows double-click launcher
├── tracker_engine.py     # Threaded Face & Hand MediaPipe Tasks engine (4K MJPG, wink & pinch clicks)
├── liquid_glass.py       # Custom Liquid Glass UI kit, Win11 DWM Acrylic helpers, gaze map & cursor halo
├── face_landmarker.task  # MediaPipe FaceLandmarker model (with blendshapes)
├── hand_landmarker.task  # MediaPipe HandLandmarker model
├── HeadTrackerGUI.py     # Compatibility launcher -> AirControl.py
├── run_gui.bat           # Compatibility batch launcher
├── MonitorTracking.py    # Legacy OpenCV head-tracking CLI script
├── CursorCircle.py       # Legacy PyQt5 cursor overlay script
└── requirements.txt      # Python dependencies
```

---

## Contributors & Credits

- **Team**: [@ahnafazfar](https://github.com/ahnafazfar) & [@AznilSam](https://github.com/AznilSam)
- **Upstream Base**: Head-pose ray & cube estimation originally adapted from [JEOresearch/EyeTracker (`HeadTracker`)](https://github.com/JEOresearch/EyeTracker/tree/main/HeadTracker).
- **Vision Models**: Powered by Google MediaPipe [FaceLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [HandLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
