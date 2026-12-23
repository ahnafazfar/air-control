import math
import os
import threading
import time
from collections import deque

# Pre-import onnxruntime BEFORE PyQt5 on Windows to avoid MSVC C++ runtime DLL conflict
try:
    import onnxruntime as _ort  # noqa: F401
except Exception:
    pass

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from PyQt5 import QtCore

from tracking_backends import (
    DEFAULT_BACKEND_ID,
    LEFT_IRIS_CENTER,
    RIGHT_IRIS_CENTER,
    TRACKING_BACKENDS,
    L2CSGazeONNX,
    SixDRepNetONNX,
    compute_iris_eye_gaze_offset,
    extract_face_bbox,
)

pyautogui.PAUSE = 0

RESOLUTION_PRESETS = {
    "4K (3840×2160) 60fps": (3840, 2160, 60),
    "4K (3840×2160) 30fps": (3840, 2160, 30),
    "1440p (2560×1440) 60fps": (2560, 1440, 60),
    "1440p (2560×1440) 30fps": (2560, 1440, 30),
    "1080p (1920×1080) 60fps": (1920, 1080, 60),
    "1080p (1920×1080) 30fps": (1920, 1080, 30),
    "720p (1280×720) 60fps": (1280, 720, 60),
    "720p (1280×720) 30fps": (1280, 720, 30),
    "480p (640×480) 30fps": (640, 480, 30),
    "Auto (Camera Default)": (0, 0, 30),
}

DEFAULT_RESOLUTION_PRESET = "4K (3840×2160) 30fps"

FACE_OUTLINE_INDICES = {
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109,
}

LANDMARKS = {
    "left": 234,
    "right": 454,
    "top": 10,
    "bottom": 152,
    "front": 1,
}

CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # front face
    (4, 5), (5, 6), (6, 7), (7, 4),  # back face
    (0, 4), (1, 5), (2, 6), (3, 7),  # sides
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (5, 9), (9, 10), (10, 11), (11, 12),  # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                              # palm base
]

# Pre-cache MediaPipe 478-landmark triangulated face mesh, contours, and iris ring connections
_FLC = mp.tasks.vision.FaceLandmarksConnections
_TESS_EDGES = np.array([(c.start, c.end) for c in _FLC.FACE_LANDMARKS_TESSELATION], dtype=np.int32)
_CONTOUR_EDGES = np.array([(c.start, c.end) for c in _FLC.FACE_LANDMARKS_CONTOURS], dtype=np.int32)
_IRIS_EDGES = np.array(
    [(c.start, c.end) for c in _FLC.FACE_LANDMARKS_LEFT_IRIS]
    + [(c.start, c.end) for c in _FLC.FACE_LANDMARKS_RIGHT_IRIS],
    dtype=np.int32,
)


def _draw_triangulated_face_mesh(
    cam_display: np.ndarray,
    landmarks_frame: np.ndarray,
    face_landmarks,
    disp_w: int,
    disp_h: int,
    draw_on_cam: bool = True,
    eye_gaze_xy: tuple = None,
):
    """Render full 3D triangulated face tessellation, bright contours, and glowing iris rings."""
    n = len(face_landmarks)
    if n < 468:
        return

    pts = np.empty((n, 2), dtype=np.int32)
    for i, lm in enumerate(face_landmarks):
        pts[i, 0] = int(lm.x * disp_w)
        pts[i, 1] = int(lm.y * disp_h)

    # Full triangulated wireframe on Mesh canvas (batched C++ polylines: ~0.4 ms for all 2,556 edges!)
    tess_segs = pts[_TESS_EDGES]
    contour_segs = pts[_CONTOUR_EDGES]
    cv2.polylines(landmarks_frame, tess_segs, False, (52, 118, 196), 1, cv2.LINE_AA)
    cv2.polylines(landmarks_frame, contour_segs, False, (152, 224, 255), 1, cv2.LINE_AA)

    if draw_on_cam:
        # Blend subtle translucent triangulated wireframe only inside the face ROI for fast 4K performance
        x1 = max(0, int(pts[:, 0].min()) - 6)
        y1 = max(0, int(pts[:, 1].min()) - 6)
        x2 = min(disp_w, int(pts[:, 0].max()) + 6)
        y2 = min(disp_h, int(pts[:, 1].max()) + 6)
        if x2 - x1 > 10 and y2 - y1 > 10:
            roi = cam_display[y1:y2, x1:x2]
            overlay = roi.copy()
            off = np.array([x1, y1], dtype=np.int32)
            cv2.polylines(overlay, tess_segs - off, False, (96, 190, 255), 1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.34, roi, 0.66, 0.0, dst=roi)
            cv2.polylines(cam_display, contour_segs, False, (190, 240, 255), 1, cv2.LINE_AA)

    # Glowing Iris rings & pupil reticles (landmarks 468..477)
    if n >= 478:
        iris_segs = pts[_IRIS_EDGES]
        cv2.polylines(landmarks_frame, iris_segs, False, (72, 245, 196), 1, cv2.LINE_AA)
        l_iris = (int(pts[LEFT_IRIS_CENTER, 0]), int(pts[LEFT_IRIS_CENTER, 1]))
        r_iris = (int(pts[RIGHT_IRIS_CENTER, 0]), int(pts[RIGHT_IRIS_CENTER, 1]))
        cv2.circle(landmarks_frame, l_iris, 3, (120, 255, 215), -1, cv2.LINE_AA)
        cv2.circle(landmarks_frame, r_iris, 3, (120, 255, 215), -1, cv2.LINE_AA)

        if draw_on_cam:
            cv2.polylines(cam_display, iris_segs, False, (72, 245, 196), 1, cv2.LINE_AA)
            cv2.circle(cam_display, l_iris, 2, (230, 255, 245), -1, cv2.LINE_AA)
            cv2.circle(cam_display, r_iris, 2, (230, 255, 245), -1, cv2.LINE_AA)

        # Dual pupil gaze rays when Iris Fusion or L2CS Deep Gaze is active
        if eye_gaze_xy is not None:
            dx_px, dy_px = int(eye_gaze_xy[0]), int(eye_gaze_xy[1])
            for center_pt in (l_iris, r_iris):
                end_pt = (center_pt[0] + dx_px, center_pt[1] + dy_px)
                cv2.arrowedLine(
                    landmarks_frame, center_pt, end_pt, (72, 245, 196), 2, cv2.LINE_AA, tipLength=0.28
                )
                if draw_on_cam:
                    cv2.arrowedLine(
                        cam_display, center_pt, end_pt, (72, 245, 196), 2, cv2.LINE_AA, tipLength=0.28
                    )


class _OneEuroAxis:
    """Casiez et al. 1-Euro velocity-adaptive low-pass filter (heavy smoothing when still, low lag when moving)."""

    def __init__(self, min_cutoff: float = 0.75, beta: float = 2.8, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def configure(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float) -> float:
        x = float(x)
        t = float(t)
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x
        dt = max(1e-3, min(0.25, t - self._t_prev))
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class CursorStabilizer:
    """Combines 2D One-Euro velocity-adaptive filtering with hysteresis stillness deadzone lock."""

    def __init__(self, smoothing_level: int = 8, deadzone_px: float = 10.0):
        self._fx = _OneEuroAxis()
        self._fy = _OneEuroAxis()
        self._deadzone_px = float(deadzone_px)
        self._anchor_x = None
        self._anchor_y = None
        self._locked = True
        self._still_since = None
        self._last_t = None
        self._last_filt_x = None
        self._last_filt_y = None
        self.set_smoothing(smoothing_level)

    def set_smoothing(self, level: int):
        """Map UI smoothing slider (1..25) to One-Euro (min_cutoff, beta) for normalized 0..1 coordinates."""
        lv = max(1, min(30, int(level)))
        # level 1 -> snappy (3.2 Hz), level 8 -> balanced (0.75 Hz), level 25 -> ultra-calm (0.18 Hz)
        t = (lv - 1) / 24.0
        min_cutoff = 3.2 * ((0.18 / 3.2) ** t)
        beta = 4.2 - 2.6 * t
        self._fx.configure(min_cutoff=min_cutoff, beta=beta, d_cutoff=1.2)
        self._fy.configure(min_cutoff=min_cutoff, beta=beta, d_cutoff=1.2)

    def set_deadzone(self, px: float):
        self._deadzone_px = max(0.0, min(40.0, float(px)))

    def reset(self):
        self._fx.reset()
        self._fy.reset()
        self._anchor_x = None
        self._anchor_y = None
        self._locked = True
        self._still_since = None
        self._last_t = None
        self._last_filt_x = None
        self._last_filt_y = None

    def update(
        self,
        raw_x: float,
        raw_y: float,
        monitor_w: int,
        monitor_h: int,
        now: float,
        freeze: bool = False,
    ) -> tuple:
        """
        Return (out_x, out_y, is_locked).
        When `freeze=True` (e.g., during wink/blink or pinch onset), holds the current cursor position rock-steady.
        """
        mw = max(1, int(monitor_w))
        mh = max(1, int(monitor_h))

        if freeze and self._anchor_x is not None and self._anchor_y is not None:
            return int(round(self._anchor_x)), int(round(self._anchor_y)), True

        # Filter in resolution-independent normalized [0..1] space so One-Euro beta behaves identically on 1080p & 4K
        nx = self._fx.filter(raw_x / mw, now)
        ny = self._fy.filter(raw_y / mh, now)
        fx = nx * mw
        fy = ny * mh

        if self._anchor_x is None or self._anchor_y is None:
            self._anchor_x = fx
            self._anchor_y = fy
            self._last_filt_x = fx
            self._last_filt_y = fy
            self._last_t = now
            self._locked = True
            return int(round(fx)), int(round(fy)), True

        dt = max(1e-3, now - (self._last_t or now))
        speed_px_s = math.hypot(fx - self._last_filt_x, fy - self._last_filt_y) / dt
        self._last_filt_x = fx
        self._last_filt_y = fy
        self._last_t = now

        dz = self._deadzone_px
        if dz <= 0.5:
            self._anchor_x, self._anchor_y = fx, fy
            self._locked = False
            return int(round(fx)), int(round(fy)), False

        dx = fx - self._anchor_x
        dy = fy - self._anchor_y
        dist = math.hypot(dx, dy)

        if self._locked:
            if dist <= dz:
                # Completely motionless inside stillness deadzone
                return int(round(self._anchor_x)), int(round(self._anchor_y)), True
            # Deliberate motion past deadzone: smoothly pull edge without abrupt jump
            pull = dist - dz
            self._anchor_x += (dx / dist) * pull
            self._anchor_y += (dy / dist) * pull
            if dist > dz * 1.45 or speed_px_s > 75.0:
                self._locked = False
                self._still_since = None
            return int(round(self._anchor_x)), int(round(self._anchor_y)), self._locked

        # Unlocked active tracking: smoothly follow filtered target, re-lock once user stops moving
        self._anchor_x = fx
        self._anchor_y = fy
        still_speed_thresh = max(28.0, dz * 3.8)
        if speed_px_s < still_speed_thresh:
            if self._still_since is None:
                self._still_since = now
            elif (now - self._still_since) >= 0.12:
                self._locked = True
        else:
            self._still_since = None

        return int(round(self._anchor_x)), int(round(self._anchor_y)), self._locked


def probe_cameras(max_index: int = 4) -> list:
    """Return available camera indices up to max_index - 1."""
    available = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            available.append(idx)
        cap.release()
    return available


def _landmark_to_np(landmark, w: int, h: int) -> np.ndarray:
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w], dtype=np.float64)


class HeadTrackerEngine(QtCore.QThread):
    """Thread-safe head pose & hand gesture tracker with Full-Mesh 3D pose, One-Euro filter, deadzone lock & click freeze."""

    frame_ready = QtCore.pyqtSignal(object, object, dict)
    status_changed = QtCore.pyqtSignal(str, str)
    supported_presets_ready = QtCore.pyqtSignal(int, list, str)  # (cam_idx, supported_presets, active_preset)
    failsafe_triggered = QtCore.pyqtSignal()
    blink_clicked = QtCore.pyqtSignal(str)
    pinch_clicked = QtCore.pyqtSignal(str)

    def __init__(
        self,
        model_path: str = None,
        hand_model_path: str = None,
        camera_index: int = 0,
        resolution_preset: str = DEFAULT_RESOLUTION_PRESET,
        parent=None,
    ):
        super().__init__(parent)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = model_path or os.path.join(base_dir, "face_landmarker.task")
        self.hand_model_path = hand_model_path or os.path.join(base_dir, "hand_landmarker.task")

        self.monitor_width, self.monitor_height = pyautogui.size()
        self.center_x = self.monitor_width // 2
        self.center_y = self.monitor_height // 2

        self._lock = threading.Lock()
        self._running = False
        self._camera_index = camera_index
        self._resolution_preset = (
            resolution_preset if resolution_preset in RESOLUTION_PRESETS else DEFAULT_RESOLUTION_PRESET
        )
        self._camera_reopen_requested = False
        self._camera_presets_cache = {}  # cam_idx -> (supported_preset_list, {preset_name: fourcc_str})

        # Tunable parameters
        self._control_mode = "face"  # "face" | "hand"
        self._tracking_backend = DEFAULT_BACKEND_ID
        self._eye_gaze_weight = 0.45  # 0.0..1.0 fine-aim blend for 4K Iris Eye-Gaze Fusion
        self._mouse_control_enabled = False
        self._wink_click_enabled = True
        self._filter_length = 8
        self._deadzone_px = 10
        self._yaw_degrees = 20.0
        self._pitch_degrees = 10.0
        self._show_cube = True
        self._show_ray = True
        self._show_landmarks_on_camera = True
        self._mirror_camera = False

        # Adaptive cursor stabilizer (1-Euro + hysteresis deadzone)
        self._stabilizer = CursorStabilizer(smoothing_level=self._filter_length, deadzone_px=self._deadzone_px)

        # Wink-to-click parameters & state
        self._wink_close_threshold = 0.55
        self._wink_open_threshold = 0.35
        self._wink_rearm_threshold = 0.40
        self._wink_freeze_blink_threshold = 0.42
        self._wink_hold_seconds = 0.12
        self._wink_cooldown_seconds = 0.65
        self._wink_candidate = None  # "left" | "right" | None
        self._wink_start_time = 0.0
        self._wink_armed = True
        self._last_click_time = 0.0
        self._pending_mouse_actions = deque()

        # Hand pinch-to-click & click-and-hold (drag) parameters & state
        self._pinch_close_ratio = 0.34
        self._pinch_rearm_ratio = 0.46
        self._pinch_hold_seconds = 0.05
        self._pinch_cooldown_seconds = 0.25
        self._pinch_candidate = None  # "left" | "right" | None
        self._pinch_start_time = 0.0
        self._pinch_armed = True
        self._left_drag_active = False
        self._mouse_button_held = False
        self._last_hand_seen_time = 0.0
        self._hand_lost_release_seconds = 0.30
        self._hand_margin_x = 0.18
        self._hand_margin_y = 0.18

        # Calibration state
        self._calibration_offset_yaw = 0.0
        self._calibration_offset_pitch = 0.0
        self._raw_yaw_deg = 180.0
        self._raw_pitch_deg = 180.0

        # Short visual smoothing buffers for wireframe cube / gaze ray display
        self._ray_origins = deque(maxlen=6)
        self._ray_directions = deque(maxlen=6)

        # Shared mouse target
        self._mouse_target = [self.center_x, self.center_y]
        self._last_moved_pos = [None, None]
        self._mouse_thread = None

    # --- Thread-safe property setters ---
    def set_control_mode(self, mode: str):
        mode = "hand" if str(mode).lower() == "hand" else "face"
        with self._lock:
            if mode != self._control_mode:
                self._control_mode = mode
                self._wink_candidate = None
                self._pinch_candidate = None
                self._wink_armed = True
                self._pinch_armed = True
                self._stabilizer.reset()
                if self._left_drag_active:
                    self._left_drag_active = False
                    self._pending_mouse_actions.append(("mouse_up", "left"))

    def get_control_mode(self) -> str:
        with self._lock:
            return self._control_mode

    def set_tracking_backend(self, backend_id: str):
        valid_ids = {bid for bid, _ in TRACKING_BACKENDS}
        if backend_id not in valid_ids:
            return
        with self._lock:
            if backend_id != self._tracking_backend:
                self._tracking_backend = backend_id
                self._calibration_offset_yaw = 0.0
                self._calibration_offset_pitch = 0.0
                self._stabilizer.reset()

    def get_tracking_backend(self) -> str:
        with self._lock:
            return self._tracking_backend

    def set_eye_gaze_weight(self, weight: float):
        with self._lock:
            self._eye_gaze_weight = max(0.0, min(1.0, float(weight)))

    def set_mouse_control(self, enabled: bool):
        with self._lock:
            self._mouse_control_enabled = bool(enabled)
            if self._mouse_control_enabled:
                self._last_moved_pos = [None, None]
            elif self._left_drag_active:
                self._left_drag_active = False
                self._pending_mouse_actions.append(("mouse_up", "left"))

    def is_mouse_control_enabled(self) -> bool:
        with self._lock:
            return self._mouse_control_enabled

    def set_wink_click(self, enabled: bool):
        with self._lock:
            self._wink_click_enabled = bool(enabled)
            if not enabled:
                self._wink_candidate = None

    def is_wink_click_enabled(self) -> bool:
        with self._lock:
            return self._wink_click_enabled

    def set_filter_length(self, length: int):
        length = max(1, min(30, int(length)))
        with self._lock:
            self._filter_length = length
            self._stabilizer.set_smoothing(length)

    def set_deadzone_px(self, px: int):
        px = max(0, min(35, int(px)))
        with self._lock:
            self._deadzone_px = px
            self._stabilizer.set_deadzone(float(px))

    def set_yaw_degrees(self, deg: float):
        with self._lock:
            self._yaw_degrees = max(5.0, min(50.0, float(deg)))

    def set_pitch_degrees(self, deg: float):
        with self._lock:
            self._pitch_degrees = max(4.0, min(35.0, float(deg)))

    def set_overlay_options(
        self,
        show_cube: bool = None,
        show_ray: bool = None,
        show_landmarks: bool = None,
        mirror: bool = None,
    ):
        with self._lock:
            if show_cube is not None:
                self._show_cube = bool(show_cube)
            if show_ray is not None:
                self._show_ray = bool(show_ray)
            if show_landmarks is not None:
                self._show_landmarks_on_camera = bool(show_landmarks)
            if mirror is not None:
                if bool(mirror) != self._mirror_camera:
                    self._mirror_camera = bool(mirror)
                    self._stabilizer.reset()

    def set_camera_index(self, index: int):
        with self._lock:
            if int(index) != self._camera_index:
                self._camera_index = int(index)
                self._camera_reopen_requested = True

    def set_resolution_preset(self, preset_name: str):
        if preset_name not in RESOLUTION_PRESETS:
            return
        with self._lock:
            if preset_name != self._resolution_preset:
                self._resolution_preset = preset_name
                self._camera_reopen_requested = True

    def clear_presets_cache(self):
        with self._lock:
            self._camera_presets_cache.clear()

    def calibrate(self) -> tuple:
        with self._lock:
            self._calibration_offset_yaw = 180.0 - self._raw_yaw_deg
            self._calibration_offset_pitch = 180.0 - self._raw_pitch_deg
            self._stabilizer.reset()
            return self._calibration_offset_yaw, self._calibration_offset_pitch

    def reset_calibration(self):
        with self._lock:
            self._calibration_offset_yaw = 0.0
            self._calibration_offset_pitch = 0.0
            self._stabilizer.reset()

    def _execute_voice_action_direct(self, action_id: str):
        """Execute a voice mouse/keyboard action via pyautogui (safe whether tracking is active or paused)."""
        if action_id == "left_click":
            pyautogui.click(button="left")
        elif action_id == "right_click":
            pyautogui.click(button="right")
        elif action_id == "double_click":
            pyautogui.doubleClick(button="left")
        elif action_id == "middle_click":
            pyautogui.click(button="middle")
        elif action_id == "drag_start":
            if not self._mouse_button_held:
                pyautogui.mouseDown(button="left")
                self._mouse_button_held = True
        elif action_id == "drag_end":
            if self._mouse_button_held:
                pyautogui.mouseUp(button="left")
                self._mouse_button_held = False
            with self._lock:
                self._left_drag_active = False
        elif action_id == "scroll_up":
            pyautogui.scroll(480)
        elif action_id == "scroll_down":
            pyautogui.scroll(-480)
        elif action_id == "copy":
            pyautogui.hotkey("ctrl", "c")
        elif action_id == "paste":
            pyautogui.hotkey("ctrl", "v")
        elif action_id == "back":
            pyautogui.hotkey("alt", "left")

    def trigger_voice_action(self, action_id: str):
        """Queue a voice-triggered click/drag/scroll/shortcut (briefly freezes cursor on click so jaw motion won't drift)."""
        now = time.monotonic()
        with self._lock:
            if action_id in ("left_click", "right_click", "double_click", "middle_click"):
                self._last_click_time = now
            running = self._running
            if running:
                self._pending_mouse_actions.append(("voice_action", action_id))
        if not running:
            try:
                self._execute_voice_action_direct(action_id)
            except Exception:
                pass

    def stop_tracking(self):
        with self._lock:
            self._running = False
            self._mouse_control_enabled = False
        self.wait(3000)

    def _probe_presets_on_cap(self, cap: cv2.VideoCapture) -> tuple:
        """
        Probe which presets in `RESOLUTION_PRESETS` are genuinely supported by this open camera.
        Returns `(supported_preset_names, codec_map)`.
        """
        matched = {}  # preset_name -> fourcc_str
        non_auto = [(k, v) for k, v in RESOLUTION_PRESETS.items() if v[0] > 0 and v[1] > 0]

        for fourcc_str in ("MJPG", "YUY2"):
            remaining = [(k, v) for k, v in non_auto if k not in matched]
            if not remaining:
                break
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
            for name, (rw, rh, rfps) in remaining:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, rw)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
                cap.set(cv2.CAP_PROP_FPS, rfps)
                aw = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                ah = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                afps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if aw != rw or ah != rh:
                    continue
                # Strict check for high-framerate (60fps) modes so 30fps-only webcams never show 60fps
                if rfps >= 50:
                    if afps < (rfps - 5.0):
                        continue
                else:
                    if afps > 0.0 and afps < (rfps - 8.0):
                        continue
                matched[name] = fourcc_str

        supported = [name for name in RESOLUTION_PRESETS.keys() if name in matched]
        supported.append("Auto (Camera Default)")
        return supported, matched

    def _configure_capture(self, cap: cv2.VideoCapture, preset_name: str, codec_hint: str = None):
        req_w, req_h, req_fps = RESOLUTION_PRESETS.get(preset_name, (0, 0, 30))
        if req_w > 0 and req_h > 0:
            codecs = [codec_hint] if codec_hint else ["MJPG", "YUY2"]
            for fc in codecs:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                cap.set(cv2.CAP_PROP_FPS, req_fps)
                aw = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                ah = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                afps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                fps_ok = (afps >= req_fps - 5.0) if req_fps >= 50 else True
                if aw == req_w and ah == req_h and fps_ok:
                    break
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _open_camera(self, idx: int, preset_name: str) -> tuple:
        """Open camera `idx`, auto-probe supported presets (cached per camera), and configure best mode."""
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            return cap, preset_name

        with self._lock:
            cached = self._camera_presets_cache.get(idx)

        if cached is None:
            supported, codec_map = self._probe_presets_on_cap(cap)
            with self._lock:
                self._camera_presets_cache[idx] = (supported, codec_map)
        else:
            supported, codec_map = cached

        active_preset = preset_name
        if active_preset not in supported:
            # Prefer highest supported resolution/framerate when requested preset isn't supported
            active_preset = supported[0] if supported else "Auto (Camera Default)"
            with self._lock:
                self._resolution_preset = active_preset

        self._configure_capture(cap, active_preset, codec_hint=codec_map.get(active_preset))
        self.supported_presets_ready.emit(idx, list(supported), active_preset)
        return cap, active_preset

    def _reset_wink_state(self):
        self._wink_candidate = None
        self._wink_start_time = 0.0

    def _update_wink_click(self, left_blink: float, right_blink: float, now: float):
        with self._lock:
            active = self._mouse_control_enabled and self._wink_click_enabled

        if not active:
            self._reset_wink_state()
            self._wink_armed = True
            return

        if not self._wink_armed:
            if left_blink < self._wink_rearm_threshold and right_blink < self._wink_rearm_threshold:
                self._wink_armed = True
            return

        left_wink = left_blink >= self._wink_close_threshold and right_blink <= self._wink_open_threshold
        right_wink = right_blink >= self._wink_close_threshold and left_blink <= self._wink_open_threshold

        if left_wink:
            side = "left"
        elif right_wink:
            side = "right"
        else:
            self._reset_wink_state()
            return

        if self._wink_candidate != side:
            self._wink_candidate = side
            self._wink_start_time = now
            return

        if (now - self._wink_start_time) >= self._wink_hold_seconds and (
            now - self._last_click_time
        ) >= self._wink_cooldown_seconds:
            self._last_click_time = now
            self._wink_armed = False
            self._reset_wink_state()
            with self._lock:
                self._pending_mouse_actions.append(("wink_click", side))

    def _reset_pinch_state(self):
        self._pinch_candidate = None
        self._pinch_start_time = 0.0

    def _release_left_drag(self, now: float):
        self._reset_pinch_state()
        with self._lock:
            if self._left_drag_active:
                self._left_drag_active = False
                self._last_click_time = now
                self._pending_mouse_actions.append(("mouse_up", "left"))

    def _update_pinch_click(self, index_ratio: float, middle_ratio: float, now: float):
        with self._lock:
            active = self._mouse_control_enabled and self._control_mode == "hand"

        if not active:
            self._release_left_drag(now)
            self._reset_pinch_state()
            self._pinch_armed = True
            return

        if self._left_drag_active:
            if index_ratio > self._pinch_rearm_ratio:
                self._release_left_drag(now)
            return

        if not self._pinch_armed:
            if index_ratio > self._pinch_rearm_ratio and middle_ratio > self._pinch_rearm_ratio:
                self._pinch_armed = True
            return

        index_pinch = index_ratio <= self._pinch_close_ratio
        middle_pinch = middle_ratio <= self._pinch_close_ratio

        if index_pinch and not middle_pinch:
            side = "left"
        elif middle_pinch and not index_pinch:
            side = "right"
        else:
            self._reset_pinch_state()
            return

        if self._pinch_candidate != side:
            self._pinch_candidate = side
            self._pinch_start_time = now
            return

        if (now - self._pinch_start_time) >= self._pinch_hold_seconds and (
            now - self._last_click_time
        ) >= self._pinch_cooldown_seconds:
            self._reset_pinch_state()
            if side == "left":
                with self._lock:
                    self._left_drag_active = True
                    self._pending_mouse_actions.append(("mouse_down", "left"))
            else:
                self._last_click_time = now
                self._pinch_armed = False
                with self._lock:
                    self._pending_mouse_actions.append(("pinch_click", "right"))

    def _mouse_mover_loop(self):
        while True:
            actions = []
            with self._lock:
                running = self._running
                enabled = self._mouse_control_enabled
                x, y = self._mouse_target[0], self._mouse_target[1]
                while self._pending_mouse_actions:
                    actions.append(self._pending_mouse_actions.popleft())
            if not running:
                break
            try:
                # Only call moveTo when target coordinates actually changed (prevents redundant OS mouse events while still)
                if enabled and (x != self._last_moved_pos[0] or y != self._last_moved_pos[1]):
                    pyautogui.moveTo(x, y)
                    self._last_moved_pos[0] = x
                    self._last_moved_pos[1] = y
                for kind, btn in actions:
                    if kind == "voice_action":
                        self._execute_voice_action_direct(btn)
                    elif kind == "mouse_up":
                        if self._mouse_button_held:
                            pyautogui.mouseUp(button=btn)
                            self._mouse_button_held = False
                            self.pinch_clicked.emit("left_up")
                    elif not enabled:
                        continue
                    elif kind == "mouse_down":
                        if not self._mouse_button_held:
                            pyautogui.mouseDown(x, y, button=btn)
                            self._mouse_button_held = True
                            self.pinch_clicked.emit("left_down")
                    elif kind == "pinch_click":
                        pyautogui.click(x, y, button=btn)
                        self.pinch_clicked.emit(btn)
                    elif kind == "wink_click":
                        pyautogui.click(x, y, button=btn)
                        self.blink_clicked.emit(btn)
            except pyautogui.FailSafeException:
                if self._mouse_button_held:
                    try:
                        pyautogui.mouseUp(button="left")
                    except Exception:
                        pass
                    self._mouse_button_held = False
                with self._lock:
                    self._mouse_control_enabled = False
                    self._left_drag_active = False
                self.failsafe_triggered.emit()
            except Exception:
                pass
            time.sleep(0.01)

    def run(self):
        if not os.path.exists(self.model_path):
            self.status_changed.emit("error", f"Model file not found: {self.model_path}")
            return

        try:
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_path),
                running_mode=VisionRunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            landmarker = FaceLandmarker.create_from_options(options)
        except Exception as exc:
            self.status_changed.emit("error", f"Failed to initialize MediaPipe: {exc}")
            return

        with self._lock:
            cam_idx = self._camera_index
            preset_name = self._resolution_preset
            self._running = True
            self._camera_reopen_requested = False

        cap, preset_name = self._open_camera(cam_idx, preset_name)
        if not cap.isOpened():
            fallback = 0 if cam_idx != 0 else 1
            cap.release()
            cap, preset_name = self._open_camera(fallback, preset_name)
            if cap.isOpened():
                with self._lock:
                    self._camera_index = fallback
                    cam_idx = fallback
            else:
                landmarker.close()
                with self._lock:
                    self._running = False
                self.status_changed.emit(
                    "error", "No webcam detected. Connect a camera and click Retry."
                )
                return

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.status_changed.emit("running", f"Camera {cam_idx} ({actual_w}×{actual_h})")

        self._mouse_thread = threading.Thread(target=self._mouse_mover_loop, daemon=True)
        self._mouse_thread.start()

        last_timestamp_ms = 0
        fps_times = deque(maxlen=20)
        reference_forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        hand_landmarker = None
        hand_model_error_reported = False
        sixdrepnet = SixDRepNetONNX()
        l2cs_gaze = L2CSGazeONNX()
        backend_errors_reported = set()

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    reopen = self._camera_reopen_requested
                    if reopen:
                        new_idx = self._camera_index
                        new_preset = self._resolution_preset
                        self._camera_reopen_requested = False

                if reopen:
                    cap.release()
                    cap, preset_name = self._open_camera(new_idx, new_preset)
                    if not cap.isOpened():
                        self.status_changed.emit("error", f"Could not open Camera {new_idx}")
                        break
                    cam_idx = new_idx
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    self.status_changed.emit("running", f"Camera {cam_idx} ({actual_w}×{actual_h})")

                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.015)
                    continue

                now = time.monotonic()
                fps_times.append(now)
                fps = (
                    (len(fps_times) - 1) / (fps_times[-1] - fps_times[0])
                    if len(fps_times) >= 2 and fps_times[-1] > fps_times[0]
                    else 0.0
                )

                with self._lock:
                    control_mode = self._control_mode
                    tracking_backend = self._tracking_backend
                    eye_gaze_weight = self._eye_gaze_weight
                    mirror = self._mirror_camera
                    show_cube = self._show_cube
                    show_ray = self._show_ray
                    show_landmarks_cam = self._show_landmarks_on_camera
                    yaw_range = self._yaw_degrees
                    pitch_range = self._pitch_degrees
                    cal_yaw = self._calibration_offset_yaw
                    cal_pitch = self._calibration_offset_pitch

                if mirror:
                    frame = cv2.flip(frame, 1)

                src_h, src_w, _ = frame.shape
                rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full)

                ts_ms = int(now * 1000)
                if ts_ms <= last_timestamp_ms:
                    ts_ms = last_timestamp_ms + 1
                last_timestamp_ms = ts_ms

                max_preview_w = 1440
                if src_w > max_preview_w:
                    scale = max_preview_w / float(src_w)
                    disp_w = max_preview_w
                    disp_h = max(1, int(round(src_h * scale)))
                    cam_display = cv2.resize(rgb_full, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
                else:
                    disp_w, disp_h = src_w, src_h
                    cam_display = rgb_full

                landmarks_frame = np.full((disp_h, disp_w, 3), (14, 20, 34), dtype=np.uint8)

                telemetry = {
                    "mode": control_mode,
                    "face_detected": False,
                    "hand_detected": False,
                    "yaw": 0.0,
                    "pitch": 0.0,
                    "raw_yaw": 180.0,
                    "raw_pitch": 180.0,
                    "screen_x": self.center_x,
                    "screen_y": self.center_y,
                    "norm_x": 0.5,
                    "norm_y": 0.5,
                    "fps": fps,
                    "frame_w": src_w,
                    "frame_h": src_h,
                    "monitor_w": self.monitor_width,
                    "monitor_h": self.monitor_height,
                    "cal_yaw": cal_yaw,
                    "cal_pitch": cal_pitch,
                    "camera_index": cam_idx,
                    "left_blink": 0.0,
                    "right_blink": 0.0,
                    "blendshapes_ok": False,
                    "wink_close": self._wink_close_threshold,
                    "wink_open": self._wink_open_threshold,
                    "wink_candidate": None,
                    "hand_model_ok": True,
                    "index_pinch_score": 0.0,
                    "middle_pinch_score": 0.0,
                    "pinch_threshold_score": 1.0 - self._pinch_close_ratio,
                    "pinch_candidate": None,
                    "left_drag_active": self._left_drag_active,
                    "cursor_locked": False,
                    "click_frozen": False,
                    "pose_matrix_ok": False,
                    "backend_id": tracking_backend,
                    "backend_tag": "IRIS+POSE",
                    "backend_provider": "CPU",
                    "backend_ms": 0.0,
                    "eye_yaw": 0.0,
                    "eye_pitch": 0.0,
                }

                if control_mode == "hand":
                    self._reset_wink_state()
                    if hand_landmarker is None:
                        if not os.path.exists(self.hand_model_path):
                            telemetry["hand_model_ok"] = False
                            if not hand_model_error_reported:
                                hand_model_error_reported = True
                                self.status_changed.emit(
                                    "hand_error",
                                    f"Hand model not found: {self.hand_model_path}",
                                )
                            self.frame_ready.emit(cam_display, landmarks_frame, telemetry)
                            continue
                        try:
                            HandLandmarker = mp.tasks.vision.HandLandmarker
                            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                            h_opts = HandLandmarkerOptions(
                                base_options=BaseOptions(model_asset_path=self.hand_model_path),
                                running_mode=VisionRunningMode.VIDEO,
                                num_hands=1,
                                min_hand_detection_confidence=0.5,
                                min_hand_presence_confidence=0.5,
                                min_tracking_confidence=0.5,
                            )
                            hand_landmarker = HandLandmarker.create_from_options(h_opts)
                        except Exception as exc:
                            telemetry["hand_model_ok"] = False
                            if not hand_model_error_reported:
                                hand_model_error_reported = True
                                self.status_changed.emit(
                                    "hand_error", f"Failed to initialize HandLandmarker: {exc}"
                                )
                            self.frame_ready.emit(cam_display, landmarks_frame, telemetry)
                            continue

                    hand_results = hand_landmarker.detect_for_video(mp_image, ts_ms)
                    if hand_results.hand_landmarks:
                        hlm = hand_results.hand_landmarks[0]
                        telemetry["hand_detected"] = True
                        self._last_hand_seen_time = now

                        pts_px = [(int(lm.x * disp_w), int(lm.y * disp_h)) for lm in hlm]
                        for idx_a, idx_b in HAND_CONNECTIONS:
                            cv2.line(landmarks_frame, pts_px[idx_a], pts_px[idx_b], (110, 195, 255), 2, cv2.LINE_AA)
                            if show_landmarks_cam:
                                cv2.line(cam_display, pts_px[idx_a], pts_px[idx_b], (90, 200, 250), 2, cv2.LINE_AA)
                        for idx, (lx, ly) in enumerate(pts_px):
                            is_tip = idx in (4, 8, 12)
                            r = 6 if is_tip else 3
                            c = (255, 255, 255) if is_tip else (140, 220, 255)
                            cv2.circle(landmarks_frame, (lx, ly), r, c, -1, cv2.LINE_AA)
                            if show_landmarks_cam:
                                cv2.circle(cam_display, (lx, ly), r, c, -1, cv2.LINE_AA)

                        palm_ids = (0, 5, 9, 17)
                        palm_x_raw = sum(hlm[i].x for i in palm_ids) / len(palm_ids)
                        palm_y_raw = sum(hlm[i].y for i in palm_ids) / len(palm_ids)

                        ctrl_x = palm_x_raw if mirror else (1.0 - palm_x_raw)
                        ctrl_y = palm_y_raw

                        # Scale-invariant pinch detection first so pinch-onset click freeze can stabilize clicks
                        palm_size = max(
                            1e-4,
                            math.hypot(hlm[9].x - hlm[0].x, hlm[9].y - hlm[0].y),
                        )
                        index_ratio = math.hypot(hlm[4].x - hlm[8].x, hlm[4].y - hlm[8].y) / palm_size
                        middle_ratio = math.hypot(hlm[4].x - hlm[12].x, hlm[4].y - hlm[12].y) / palm_size

                        self._update_pinch_click(index_ratio, middle_ratio, now)

                        # Freeze briefly during pinch-click onset / right-click settle (never during active drag!)
                        pinch_freeze = (
                            not self._left_drag_active
                            and (
                                self._pinch_candidate is not None
                                or (now - self._last_click_time) < 0.14
                            )
                        )

                        mx = self._hand_margin_x
                        my = self._hand_margin_y
                        norm_x_raw = max(0.0, min(1.0, (ctrl_x - mx) / max(1e-6, 1.0 - 2.0 * mx)))
                        norm_y_raw = max(0.0, min(1.0, (ctrl_y - my) / max(1e-6, 1.0 - 2.0 * my)))

                        raw_sx = norm_x_raw * self.monitor_width
                        raw_sy = norm_y_raw * self.monitor_height

                        with self._lock:
                            sx, sy, is_locked = self._stabilizer.update(
                                raw_sx, raw_sy, self.monitor_width, self.monitor_height, now, freeze=pinch_freeze
                            )
                            screen_x = max(10, min(self.monitor_width - 10, sx))
                            screen_y = max(10, min(self.monitor_height - 10, sy))
                            if self._mouse_control_enabled:
                                self._mouse_target[0] = screen_x
                                self._mouse_target[1] = screen_y

                        idx_col = (48, 209, 88) if (self._left_drag_active or index_ratio <= self._pinch_close_ratio) else (90, 200, 250)
                        mid_col = (48, 209, 88) if (not self._left_drag_active and middle_ratio <= self._pinch_close_ratio) else (180, 145, 255)
                        cv2.line(cam_display, pts_px[4], pts_px[8], idx_col, 3 if self._left_drag_active else 2, cv2.LINE_AA)
                        cv2.line(cam_display, pts_px[4], pts_px[12], mid_col, 2, cv2.LINE_AA)
                        cv2.line(landmarks_frame, pts_px[4], pts_px[8], idx_col, 3 if self._left_drag_active else 2, cv2.LINE_AA)
                        cv2.line(landmarks_frame, pts_px[4], pts_px[12], mid_col, 2, cv2.LINE_AA)

                        palm_px = (int(palm_x_raw * disp_w), int(palm_y_raw * disp_h))
                        palm_ring_col = (48, 209, 88) if self._left_drag_active else (72, 245, 196)
                        palm_ring_r = 13 if self._left_drag_active else 9
                        cv2.circle(cam_display, palm_px, palm_ring_r, palm_ring_col, 3 if self._left_drag_active else 2, cv2.LINE_AA)
                        cv2.circle(cam_display, palm_px, 4, (235, 255, 250), -1, cv2.LINE_AA)
                        cv2.circle(landmarks_frame, palm_px, palm_ring_r, palm_ring_col, 3 if self._left_drag_active else 2, cv2.LINE_AA)
                        cv2.circle(landmarks_frame, palm_px, 4, (235, 255, 250), -1, cv2.LINE_AA)

                        norm_x = screen_x / max(1, self.monitor_width)
                        norm_y = screen_y / max(1, self.monitor_height)
                        telemetry["index_pinch_score"] = max(0.0, min(1.0, 1.0 - index_ratio))
                        telemetry["middle_pinch_score"] = max(0.0, min(1.0, 1.0 - middle_ratio))
                        telemetry["pinch_candidate"] = self._pinch_candidate
                        telemetry["left_drag_active"] = self._left_drag_active
                        telemetry["cursor_locked"] = is_locked
                        telemetry["click_frozen"] = pinch_freeze
                        telemetry["screen_x"] = screen_x
                        telemetry["screen_y"] = screen_y
                        telemetry["norm_x"] = norm_x
                        telemetry["norm_y"] = norm_y
                        telemetry["yaw"] = (norm_x - 0.5) * 100.0
                        telemetry["pitch"] = (0.5 - norm_y) * 100.0
                    else:
                        if self._left_drag_active and (now - self._last_hand_seen_time) > self._hand_lost_release_seconds:
                            self._release_left_drag(now)
                        else:
                            self._reset_pinch_state()
                        telemetry["left_drag_active"] = self._left_drag_active

                    self.frame_ready.emit(cam_display, landmarks_frame, telemetry)
                    continue

                # --- FACE MODE ---
                self._reset_pinch_state()
                t_mp0 = time.perf_counter()
                results = landmarker.detect_for_video(mp_image, ts_ms)
                mp_ms = (time.perf_counter() - t_mp0) * 1000.0

                left_blink = 0.0
                right_blink = 0.0
                scores = {}
                if results.face_blendshapes:
                    scores = {
                        cat.category_name: cat.score for cat in results.face_blendshapes[0]
                    }
                    raw_left_blink = float(scores.get("eyeBlinkLeft", 0.0))
                    raw_right_blink = float(scores.get("eyeBlinkRight", 0.0))
                    if mirror:
                        left_blink, right_blink = raw_right_blink, raw_left_blink
                    else:
                        left_blink, right_blink = raw_left_blink, raw_right_blink
                    telemetry["blendshapes_ok"] = True
                    telemetry["left_blink"] = left_blink
                    telemetry["right_blink"] = right_blink
                    self._update_wink_click(left_blink, right_blink, now)
                    telemetry["wink_candidate"] = self._wink_candidate
                else:
                    self._reset_wink_state()

                # Click-Onset & Blink Freeze: prevents winking/blinking facial muscle pull from nudging cursor off target!
                click_freeze = (
                    self._wink_candidate is not None
                    or max(left_blink, right_blink) >= self._wink_freeze_blink_threshold
                    or (now - self._last_click_time) < 0.18
                )
                telemetry["click_frozen"] = click_freeze

                if results.face_landmarks:
                    face_landmarks = results.face_landmarks[0]
                    telemetry["face_detected"] = True

                    # Compute 4K Iris eye-gaze offset (used by Hybrid Head+Iris & pupil ray visualization)
                    eye_yaw_deg, eye_pitch_deg, _, _ = compute_iris_eye_gaze_offset(
                        face_landmarks, scores, left_blink, right_blink, mirror=mirror
                    )
                    telemetry["eye_yaw"] = eye_yaw_deg
                    telemetry["eye_pitch"] = eye_pitch_deg

                    key_points = {}
                    for name, idx in LANDMARKS.items():
                        pt = _landmark_to_np(face_landmarks[idx], disp_w, disp_h)
                        key_points[name] = pt

                    left = key_points["left"]
                    right = key_points["right"]
                    top = key_points["top"]
                    bottom = key_points["bottom"]
                    front = key_points["front"]

                    right_vec = right - left
                    up_vec = top - bottom
                    r_norm = np.linalg.norm(right_vec)
                    u_norm = np.linalg.norm(up_vec)

                    if r_norm > 1e-6 and u_norm > 1e-6:
                        right_axis = right_vec / r_norm
                        up_axis = up_vec / u_norm
                        forward_vec = np.cross(right_axis, up_axis)
                        f_norm = np.linalg.norm(forward_vec)

                        if f_norm > 1e-6:
                            landmark_forward = -(forward_vec / f_norm)
                            center = (left + right + top + bottom + front) / 5.0
                            half_width = r_norm / 2.0
                            half_height = u_norm / 2.0
                            half_depth = max(60.0, half_width * 0.85)

                            # Baseline: full-468-landmark rigid 3D pose matrix from MediaPipe
                            # OpenGL camera-space nose axis (+X right, +Y up, +Z toward camera)
                            # -> landmark_forward's negated image-space convention: [-n_x, +n_y, +n_z].
                            pose_forward = landmark_forward
                            if results.facial_transformation_matrixes:
                                mat = np.asarray(results.facial_transformation_matrixes[0], dtype=np.float64)
                                if mat.shape == (4, 4):
                                    mat_fwd = np.array([-mat[0, 2], mat[1, 2], mat[2, 2]], dtype=np.float64)
                                    m_norm = np.linalg.norm(mat_fwd)
                                    if m_norm > 1e-6:
                                        pose_forward = mat_fwd / m_norm
                                        telemetry["pose_matrix_ok"] = True

                            # Compute baseline MediaPipe (yaw_deg, pitch_deg) centered at 180°
                            xz_proj = np.array([pose_forward[0], 0.0, pose_forward[2]])
                            xz_norm = np.linalg.norm(xz_proj)
                            if xz_norm > 1e-6:
                                xz_proj /= xz_norm
                            yaw_rad = math.acos(float(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0)))
                            if pose_forward[0] < 0:
                                yaw_rad = -yaw_rad

                            yz_proj = np.array([0.0, pose_forward[1], pose_forward[2]])
                            yz_norm = np.linalg.norm(yz_proj)
                            if yz_norm > 1e-6:
                                yz_proj /= yz_norm
                            pitch_rad = math.acos(float(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0)))
                            if pose_forward[1] > 0:
                                pitch_rad = -pitch_rad

                            mp_yaw_deg = float(np.degrees(yaw_rad))
                            mp_pitch_deg = float(np.degrees(pitch_rad))

                            if mp_yaw_deg < 0:
                                mp_yaw_deg = abs(mp_yaw_deg)
                            elif mp_yaw_deg < 180:
                                mp_yaw_deg = 360.0 - mp_yaw_deg

                            if mp_pitch_deg < 0:
                                mp_pitch_deg = 360.0 + mp_pitch_deg

                            if mirror:
                                mp_yaw_deg = 360.0 - mp_yaw_deg

                            mp_yaw_off = mp_yaw_deg - 180.0
                            mp_pitch_off = mp_pitch_deg - 180.0

                            # --- SWAPPABLE BACKEND DISPATCH ---
                            final_yaw_off = mp_yaw_off
                            final_pitch_off = mp_pitch_off
                            backend_tag = "MP-3D"
                            backend_provider = "CPU"
                            backend_ms = mp_ms
                            pupil_gaze_xy = None

                            if tracking_backend == "mediapipe_gaze_fusion":
                                final_yaw_off = mp_yaw_off + eye_gaze_weight * eye_yaw_deg
                                final_pitch_off = mp_pitch_off + eye_gaze_weight * eye_pitch_deg
                                backend_tag = "IRIS+3D"
                                backend_provider = "CPU"
                                backend_ms = mp_ms
                                # Visual pupil gaze arrows (in image space)
                                ray_scale = max(24.0, half_width * 0.42)
                                gx = (1.0 if mirror else -1.0) * (eye_yaw_deg / 10.5) * ray_scale
                                gy = -(eye_pitch_deg / 7.5) * ray_scale
                                pupil_gaze_xy = (gx, gy)
                            elif tracking_backend == "6drepnet_onnx":
                                bbox = extract_face_bbox(face_landmarks, src_w, src_h, expand=0.22)
                                res_6d = sixdrepnet.estimate(rgb_full, bbox) if bbox is not None else None
                                if res_6d is not None:
                                    y6, p6, _r6, infer_ms = res_6d
                                    if mirror:
                                        y6 = -y6
                                    final_yaw_off = y6
                                    final_pitch_off = p6
                                    backend_tag = "6DREPNET"
                                    backend_provider = sixdrepnet.provider_tag
                                    backend_ms = infer_ms
                                    # Build matching 3D pose_forward for wireframe cube & gaze ray
                                    yr = math.radians(-y6 if mirror else y6)
                                    pr = math.radians(p6)
                                    pose_forward = np.array(
                                        [math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)],
                                        dtype=np.float64,
                                    )
                                else:
                                    backend_tag = "6D-FALLBACK"
                                    if sixdrepnet.error_message and "6drepnet_onnx" not in backend_errors_reported:
                                        backend_errors_reported.add("6drepnet_onnx")
                                        self.status_changed.emit("backend_error", sixdrepnet.error_message)
                            elif tracking_backend == "l2cs_gaze_onnx":
                                bbox = extract_face_bbox(face_landmarks, src_w, src_h, expand=0.14)
                                res_g = l2cs_gaze.estimate(rgb_full, bbox) if bbox is not None else None
                                if res_g is not None:
                                    yg, pg, infer_ms = res_g
                                    if mirror:
                                        yg = -yg
                                    final_yaw_off = yg
                                    final_pitch_off = pg
                                    backend_tag = "L2CS-GAZE"
                                    backend_provider = l2cs_gaze.provider_tag
                                    backend_ms = infer_ms
                                    yr = math.radians(-yg if mirror else yg)
                                    pr = math.radians(pg)
                                    pose_forward = np.array(
                                        [math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)],
                                        dtype=np.float64,
                                    )
                                    ray_scale = max(32.0, half_width * 0.55)
                                    pupil_gaze_xy = (
                                        -math.sin(yr) * math.cos(pr) * ray_scale,
                                        -math.sin(pr) * ray_scale,
                                    )
                                else:
                                    backend_tag = "L2CS-FALLBACK"
                                    if l2cs_gaze.error_message and "l2cs_gaze_onnx" not in backend_errors_reported:
                                        backend_errors_reported.add("l2cs_gaze_onnx")
                                        self.status_changed.emit("backend_error", l2cs_gaze.error_message)

                            telemetry["backend_tag"] = backend_tag
                            telemetry["backend_provider"] = backend_provider
                            telemetry["backend_ms"] = backend_ms

                            # Render full 3D triangulated wireframe mesh + contours + glowing iris rings
                            _draw_triangulated_face_mesh(
                                cam_display,
                                landmarks_frame,
                                face_landmarks,
                                disp_w,
                                disp_h,
                                draw_on_cam=show_landmarks_cam,
                                eye_gaze_xy=pupil_gaze_xy if show_ray else None,
                            )

                            def project(pt3d):
                                return int(pt3d[0]), int(pt3d[1])

                            if show_cube:
                                def corner(xs, ys, zs):
                                    return (
                                        center
                                        + xs * half_width * right_axis
                                        + ys * half_height * up_axis
                                        + zs * half_depth * pose_forward
                                    )

                                cube_corners = [
                                    corner(-1, 1, -1),
                                    corner(1, 1, -1),
                                    corner(1, -1, -1),
                                    corner(-1, -1, -1),
                                    corner(-1, 1, 1),
                                    corner(1, 1, 1),
                                    corner(1, -1, 1),
                                    corner(-1, -1, 1),
                                ]
                                cube_2d = [project(p) for p in cube_corners]
                                for idx_a, idx_b in CUBE_EDGES:
                                    cv2.line(cam_display, cube_2d[idx_a], cube_2d[idx_b], (90, 200, 250), 2, cv2.LINE_AA)
                                    cv2.line(landmarks_frame, cube_2d[idx_a], cube_2d[idx_b], (120, 195, 255), 1, cv2.LINE_AA)

                            self._ray_origins.append(center)
                            self._ray_directions.append(pose_forward)
                            avg_origin = np.mean(self._ray_origins, axis=0)
                            avg_direction = np.mean(self._ray_directions, axis=0)
                            dir_norm = np.linalg.norm(avg_direction)
                            if dir_norm > 1e-6:
                                avg_direction /= dir_norm

                            yaw_deg = 180.0 + final_yaw_off
                            pitch_deg = 180.0 + final_pitch_off

                            with self._lock:
                                self._raw_yaw_deg = yaw_deg
                                self._raw_pitch_deg = pitch_deg

                            adj_yaw = yaw_deg + cal_yaw
                            adj_pitch = pitch_deg + cal_pitch

                            raw_sx = ((adj_yaw - (180.0 - yaw_range)) / (2.0 * yaw_range)) * self.monitor_width
                            raw_sy = ((180.0 + pitch_range - adj_pitch) / (2.0 * pitch_range)) * self.monitor_height
                            raw_sx = max(10.0, min(float(self.monitor_width - 10), raw_sx))
                            raw_sy = max(10.0, min(float(self.monitor_height - 10), raw_sy))

                            # Apply 1-Euro velocity-adaptive filter + stillness deadzone lock + wink/blink click-freeze
                            with self._lock:
                                sx, sy, is_locked = self._stabilizer.update(
                                    raw_sx, raw_sy, self.monitor_width, self.monitor_height, now, freeze=click_freeze
                                )
                                screen_x = max(10, min(self.monitor_width - 10, sx))
                                screen_y = max(10, min(self.monitor_height - 10, sy))
                                if self._mouse_control_enabled:
                                    self._mouse_target[0] = screen_x
                                    self._mouse_target[1] = screen_y

                            telemetry["yaw"] = adj_yaw - 180.0
                            telemetry["pitch"] = adj_pitch - 180.0
                            telemetry["raw_yaw"] = yaw_deg
                            telemetry["raw_pitch"] = pitch_deg
                            telemetry["screen_x"] = screen_x
                            telemetry["screen_y"] = screen_y
                            telemetry["norm_x"] = screen_x / max(1, self.monitor_width)
                            telemetry["norm_y"] = screen_y / max(1, self.monitor_height)
                            telemetry["cursor_locked"] = is_locked

                            if show_ray:
                                ray_length = 2.5 * half_depth
                                ray_end = avg_origin - avg_direction * ray_length
                                p0 = project(avg_origin)
                                p1 = project(ray_end)
                                cv2.line(cam_display, p0, p1, (72, 245, 196), 3, cv2.LINE_AA)
                                cv2.circle(cam_display, p1, 5, (235, 255, 250), -1, cv2.LINE_AA)
                                cv2.line(landmarks_frame, p0, p1, (72, 245, 196), 3, cv2.LINE_AA)
                                cv2.circle(landmarks_frame, p1, 5, (235, 255, 250), -1, cv2.LINE_AA)

                self.frame_ready.emit(cam_display, landmarks_frame, telemetry)
        finally:
            if self._mouse_button_held:
                try:
                    pyautogui.mouseUp(button="left")
                except Exception:
                    pass
                self._mouse_button_held = False
            with self._lock:
                self._running = False
                self._mouse_control_enabled = False
                self._left_drag_active = False
            cap.release()
            landmarker.close()
            if hand_landmarker is not None:
                hand_landmarker.close()
            self.status_changed.emit("stopped", "Tracking stopped")
