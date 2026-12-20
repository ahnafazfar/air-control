# Air Control

Real-time webcam head-pose mouse control with an **iOS 26 Liquid Glass** desktop GUI for Windows 11, native DWM Acrylic transparency, and **4K 30 FPS** (`MJPG`) webcam support.

Built on top of [JEOresearch/EyeTracker (`HeadTracker`)](https://github.com/JEOresearch/EyeTracker/tree/main/HeadTracker) and migrated to the modern **MediaPipe Tasks `FaceLandmarker` API** (Python 3.14 compatible).

## Features

- **Real Windows 11 Liquid Glass UI**: Native DWM Acrylic live blur-behind (`DWMWA_SYSTEMBACKDROP_TYPE`), Dark & Light Liquid Glass themes, specular meniscus highlights, prismatic borders, and live frosted refraction behind floating video controls.
- **4K 30 FPS Capture**: Requests `MJPG` + `3840×2160 @ 30 FPS` by default with live resolution switching (`4K`, `1440p`, `1080p`, `720p`, `Auto`) and full-resolution MediaPipe landmark inference.
- **Live Telemetry & Fullscreen Mode**: Real-time Yaw, Pitch, and Cursor coordinate tiles + Spatial Gaze Monitor Map that expands prominently in maximized / fullscreen (`F11`) mode.
- **Live Tuning**: Adjust Yaw Span, Pitch Span, Smoothing (`filter_length`), Cursor Halo radius, camera selection, and visual overlays (`3D Head Wireframe Cube`, `Gaze Direction Vector`, `Facial Landmark Overlay`, `Mirror Camera Preview`) on the fly.
- **Click-Through Liquid Glass Cursor Halo**: Built-in translucent gaze ring that follows the cursor without intercepting mouse clicks.

## Requirements

- Windows 11 (recommended for native DWM Acrylic transparency)
- Python 3.9 – 3.14
- Webcam

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

### Liquid Glass GUI (Recommended)
Double-click `Air Control.bat` or run:

```powershell
.\.venv\Scripts\python.exe AirControl.py
```

*(Preview UI without a webcam: `.\.venv\Scripts\python.exe AirControl.py --demo`)*

### Original CLI Scripts
```powershell
.\.venv\Scripts\python.exe MonitorTracking.py
.\.venv\Scripts\python.exe CursorCircle.py
```

## Shortcuts

| Key | Action |
|-----|--------|
| `F7` | Toggle mouse control on / off (global hotkey) |
| `C` | Calibrate center pose |
| `F11` | Toggle fullscreen mode |
| `Q` / `Esc` | Exit fullscreen or quit |

## Credits

- Head-pose estimation algorithm and original scripts by [JEOresearch/EyeTracker](https://github.com/JEOresearch/EyeTracker).
- Facial landmark tracking powered by [Google MediaPipe FaceLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
