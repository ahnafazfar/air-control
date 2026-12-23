# Air Control

> Hands-free **Face Gaze + 4K Iris Fusion**, **Swappable ONNX Pose/Gaze AI Backends**, **Air Hand Gesture + Pinch Drag**, and **Offline Voice Control** for Windows 11 — redesigned with a **Material 3 Expressive (`Blue DT` / `Blue LT`)** desktop UI, native **Windows 11 DWM Acrylic** transparency, and **auto-detected up to 4K 30 FPS / 1080p 60 FPS** webcam capture.

[![Latest Release](https://img.shields.io/github/v/release/ahnafazfar/air-control?include_prereleases&label=Release&color=455E91)](https://github.com/ahnafazfar/air-control/releases)
[![Platform](https://img.shields.io/badge/Platform-Windows%2011-B0C6FF)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.9%20--%203.14-30D158)](#requirements)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%7C%20CUDA%20%7C%20TRT-00C7B7)](#rtx-gpu-acceleration-optional)

**Releases & Changelogs:** [github.com/ahnafazfar/air-control/releases](https://github.com/ahnafazfar/air-control/releases)

---

## Highlights

- **Material 3 Expressive Desktop UI + Real Windows 11 DWM Acrylic** — Rebuilt from our Figma Material 3 Design Kit (`Blue DT` Dark & `Blue LT` Light tokens) with real live desktop blur-behind (`DWMWA_SYSTEMBACKDROP_TYPE`), frameless custom window controls (zero ghost OS buttons), `M3SegmentedButton`, `M3Slider`, `M3Switch`, `M3OutlinedDropdown`, strict DPI-aware minimum resize clamping, and expanded Fullscreen (`F11`) Live Telemetry.
- **Swappable Face Tracking Backends (Live Runtime Switching)** — Switch on the fly from the **Tracking Engine** dropdown while keeping wink clicks, 3D mesh, and cursor stabilization active:
  - **Hybrid Head + 4K Iris *(Default)*** — Full-mesh rigid 4×4 3D head pose fused with MediaPipe's 10 refined iris landmarks (`468–477`) and ARKit `eyeLook*` blendshapes for eyeball fine-aiming.
  - **MediaPipe 3D Pose** — Pure 468-landmark rigid 4×4 pose matrix baseline for A/B benchmarking.
  - **6DRepNet (ONNX)** — Continuous 6D rotation-matrix CNN (`~3 ms` on CPU, auto-upgrades to `CUDA` / `TensorRT` + ResNet-50 on NVIDIA RTX GPUs).
  - **L2CS / MobileGaze (ONNX)** — Deep 90-bin 3D eye-gaze CNN (`~11 ms` on CPU, auto-upgrades to `CUDA` / `TensorRT` + ResNet-50 on NVIDIA RTX GPUs).
- **Full 3D Triangulated Face Mesh & Dual Pupil Gaze Rays** — Batched `2,556`-edge 3D triangulated wireframe tessellation, `124`-edge facial contours, glowing iris rings, 3D pose cube, and live pupil eye-gaze arrows.
- **Precision Cursor Stabilization (Zero Stillness Jitter)** — Combines a resolution-independent **One-Euro (`1€`) velocity-adaptive filter**, configurable **Hysteresis Stillness Deadzone Lock** (`0–30 px`), and **Click-Onset / Blink / Voice Freeze** so your cursor stays rock-steady when reading or clicking small UI buttons.
- **Offline Low-Latency Voice Control** — Powered by **Vosk** (`vosk-model-small-en-us-0.15`) constrained 36-phrase grammar + `sounddevice` (`~150–250 ms` latency, 100% offline, `[unk]` background-noise rejection), with a live **MIC** audio-level pill and a collapsible **Voice Commands** reference context menu directly inside the viewport.
- **Auto-Detected Webcam Resolutions & 60 FPS Support** — Probes each connected webcam on open (`4K 60/30`, `1440p 60/30`, `1080p 60/30`, `720p 60/30`, `480p 30`, `Auto`), automatically hides unsupported options, selects the optimal `MJPG` / `YUY2` codec, and falls back smoothly on lower-spec webcams.
- **Dual Control Modes (`Face Gaze` & `Hand Air`)** — Seamlessly switch between 3D Face Gaze + Wink Click and mid-air Palm Tracking + Pinch Click & Drag with the live top-right **Wink / Pinch Meter HUD**.
- **Click-Through Cursor Halo** — Optional translucent gaze halo (`Qt.WindowTransparentForInput`) around the system cursor that never blocks mouse input.

---

## Control Modes & Interactions

### 1. Face Gaze Mode (Head Pose + 4K Iris + Wink Click)
| Gesture / Control | Behavior |
|---|---|
| **Turn / Tilt Head (+ Eyeball Fine-Aim)** | Moves cursor across the screen via the selected tracking backend (`Hybrid Head + 4K Iris`, `MediaPipe 3D Pose`, `6DRepNet ONNX`, or `L2CS Gaze ONNX`) |
| **Left Eye Wink** | **Left Click** (left blink ≥ `0.55`, right eye ≤ `0.35`, held ≥ `0.12s`) |
| **Right Eye Wink** | **Right Click** (right blink ≥ `0.55`, left eye ≤ `0.35`, held ≥ `0.12s`) |
| **Both-Eye Blink** | Automatically ignored and briefly freezes cursor movement so blinks never nudge the pointer |
| **Mirror Camera Preview** | Automatically flips horizontal yaw direction and left/right wink mapping to match your real left/right |

### 2. Hand Air Mode (Palm Pointer + Pinch Click & Drag)
| Gesture / Control | Behavior |
|---|---|
| **Move Open Palm** | Maps palm center (wrist + index/middle/pinky MCP) to screen coordinates with an 18% active edge margin |
| **Thumb + Index Pinch (Tap)** | **Left Click** |
| **Thumb + Index Pinch (Hold & Move)** | **Left Click & Drag** (holds mouse button down until fingers open cleanly or hand leaves frame for > `0.30s`) |
| **Thumb + Middle Pinch** | **Right Click** (rejects simultaneous multi-finger fist pinches) |

### 3. Offline Voice Commands (`V` or **Voice** Button)
Click the **`VOICE COMMANDS ▾`** / **`MIC ▾`** pill in the top-left of the viewport (or **right-click the viewport**) anytime to open the live interactive command reference menu.

| Action | Supported Spoken Phrases |
|---|---|
| **Left Click** | `"click"`, `"left click"`, `"left"`, `"select"`, `"tap"` |
| **Right Click** | `"right click"`, `"right"`, `"menu"` |
| **Double Click** | `"double click"`, `"double"`, `"open"` |
| **Middle Click** | `"middle click"`, `"middle"` |
| **Hold / Drag** | `"drag"`, `"hold"`, `"grab"` |
| **Release Drop** | `"drop"`, `"release"`, `"let go"` |
| **Scroll** | `"scroll up"` / `"page up"`, `"scroll down"` / `"page down"` |
| **Calibrate Center** | `"calibrate"`, `"center"`, `"recenter"` |
| **Mouse Control On / Off** | `"resume"` / `"mouse on"` / `"enable mouse"`, `"pause"` / `"stop"` / `"mouse off"` |
| **Shortcuts** | `"copy"` (`Ctrl+C`), `"paste"` (`Ctrl+V`), `"go back"` (`Alt+Left`) |

### Safety Mechanisms
- **PyAutoGUI Corner Failsafe**: Moving the cursor into a screen corner safely releases any held mouse button and pauses mouse control.
- **Click-Onset & Blink Freeze**: Freezes cursor position during wink/blink onset, pinch click onset, and voice clicks so facial or hand tension never drags the cursor off target.
- **Clean Release**: Toggling mouse control off (`F7`), switching modes, pausing tracking, or closing the app automatically releases any active drag (`mouseUp`).

---

## Installation

### Standard Setup (CPU — Works on Any Windows 10/11 PC)
```powershell
git clone https://github.com/ahnafazfar/air-control.git
cd air-control

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Download lightweight ONNX tracking weights (~22 MB) + offline Vosk voice model (~40 MB)
.\.venv\Scripts\python.exe download_models.py
```

### RTX GPU Acceleration (Optional — NVIDIA CUDA / TensorRT)
On machines with an NVIDIA RTX GPU, install `onnxruntime-gpu` and download the high-accuracy **ResNet-50** `6DRepNet` and `L2CS Gaze` models:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe download_models.py --rtx
```

Air Control automatically detects `TensorrtExecutionProvider` / `CUDAExecutionProvider` / `DmlExecutionProvider` (falling back to `CPUExecutionProvider`) and displays the active hardware provider and inference latency (`ms`) live in the viewport HUD.

---

## Usage

### Launch Air Control (Recommended — With Auto-Sync)
Double-click **`Air Control.bat`** (automatically fast-forwards clean updates from GitHub before launching), or run from PowerShell:

```powershell
.\.venv\Scripts\python.exe AirControl.py
```

Preview the Material 3 GUI without a webcam:

```powershell
.\.venv\Scripts\python.exe AirControl.py --demo
```

---

## Keyboard Shortcuts & UI Controls

| Shortcut / Control | Action |
|---|---|
| `F7` | Toggle mouse control on / off (global hotkey) |
| `C` | Calibrate center pose in Face mode |
| `V` | Toggle offline Voice Control microphone on / off |
| `F11` | Toggle fullscreen mode (expands Live Telemetry & Gaze Map) |
| `Q` / `Esc` | Exit fullscreen (`Esc`) or quit |
| **Top Segmented Bar** | Switch between `Camera + Cube`, `Split View`, and `Mesh` |
| **Inspector Mode Bar** | Switch between `Face Gaze` and `Hand Air` |
| **Dark M3 / Light M3 Chip** | Toggle Material 3 `Blue DT` Dark & `Blue LT` Light themes |
| **Viewport `VOICE COMMANDS ▾` Pill** | Click (or right-click viewport) to open/hide the live Voice Commands menu |
| **Floating Control Toolbar** | `Pause / Start`, `Mouse F7`, `Calibrate C`, `Halo`, and `Voice` |
| **Sensitivity & Smoothing Sliders** | Tune `Yaw Span` (`5°–45°`), `Pitch Span` (`4°–30°`), `1€ Smoothing` (`1–25 lvl`), `Deadzone` (`0–30 px`), and `Cursor Halo` (`24–96 px`) live |
| **Camera & Overlays Card** | Select `Camera`, auto-detected `Resolution` (`4K 30fps`, `1080p 60fps`, etc.), `Tracking Engine`, and toggle 3D cube, gaze vector, 3D triangulated mesh, and mirror preview |

---

## Releases

| Tag | Name | Highlights |
|---|---|---|
| [`v0.2.0`](https://github.com/ahnafazfar/air-control/releases/tag/v0.2.0) | `v0.2.0-alpha` *(Next)* | Material 3 Expressive GUI revamp, 1€ + deadzone + click-freeze cursor stabilization, swappable `6DRepNet` / `L2CS` ONNX & 4K Iris Gaze Fusion backends, `2,556`-edge 3D triangulated face mesh, offline Vosk Voice Control + viewport context menu, and dynamic per-camera 60 FPS/4K auto-detection. |
| [`v0.1.1`](https://github.com/ahnafazfar/air-control/releases/tag/v0.1.1) | `v0.1.1-pre-pre-alpha` | Added Face wink-to-click (blendshapes), Mirror horizontal direction fix, Hand gesture control with pinch click & hold-to-drag, live Wink/Pinch HUD meter, and `hand_landmarker.task` ([PR #1](https://github.com/ahnafazfar/air-control/pull/1) by [@AznilSam](https://github.com/AznilSam)). |
| [`v0.1.0`](https://github.com/ahnafazfar/air-control/releases/tag/v0.1.0) | `v0.1.0-pre-pre-alpha` | Initial Air Control release with Liquid Glass GUI, Windows 11 DWM Acrylic transparency, 4K 30 FPS `MJPG` capture, and MediaPipe `FaceLandmarker` Tasks API migration. |

---

## Project Structure

```text
air-control/
├── AirControl.py          # Main Material 3 Expressive GUI & viewport HUD / Voice Commands menu
├── Air Control.bat        # Windows launcher with safe GitHub auto-sync on launch
├── tracker_engine.py      # Threaded Face & Hand engine (3D mesh, 1€ + deadzone stabilizer, camera auto-probe)
├── tracking_backends.py   # Swappable backends (4K Iris Fusion, MediaPipe 3D Pose, 6DRepNet ONNX, L2CS ONNX)
├── voice_control.py       # Offline Vosk constrained-grammar voice engine & sounddevice resampler
├── liquid_glass.py        # Material 3 widget kit (Blue DT/LT), Win11 DWM Acrylic, gaze map & cursor halo
├── download_models.py     # One-command downloader for ONNX (CPU/RTX) & offline Vosk voice weights
├── requirements.txt       # Standard CPU dependencies (incl. onnxruntime, vosk, sounddevice)
├── requirements-gpu.txt   # NVIDIA RTX CUDA / TensorRT dependencies (onnxruntime-gpu)
├── face_landmarker.task   # MediaPipe FaceLandmarker model (478 landmarks + blendshapes)
├── hand_landmarker.task   # MediaPipe HandLandmarker model (21 landmarks)
├── HeadTrackerGUI.py      # Compatibility launcher -> AirControl.py
├── run_gui.bat            # Compatibility batch launcher
├── MonitorTracking.py     # Legacy OpenCV head-tracking CLI script
└── CursorCircle.py        # Legacy PyQt5 cursor overlay script
```

---

## Contributors & Credits

- **Team**: [@ahnafazfar](https://github.com/ahnafazfar) & [@AznilSam](https://github.com/AznilSam)
- **Upstream Base**: Initial head-pose ray & cube concept adapted from [JEOresearch/EyeTracker (`HeadTracker`)](https://github.com/JEOresearch/EyeTracker/tree/main/HeadTracker).
- **Vision & Speech Models**:
  - Google MediaPipe [FaceLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) & [HandLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  - ONNX Head Pose & Gaze weights from [yakhyo/head-pose-estimation](https://github.com/yakhyo/head-pose-estimation) (6DRepNet) & [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) (L2CS / MobileGaze)
  - Offline speech recognition powered by [Vosk](https://alphacephei.com/vosk/) (`vosk-model-small-en-us-0.15`)
