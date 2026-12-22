import math
import os
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from PyQt5 import QtCore

pyautogui.PAUSE = 0

RESOLUTION_PRESETS = {
    "4K (3840×2160) 30fps": (3840, 2160, 30),
    "1440p (2560×1440) 30fps": (2560, 1440, 30),
    "1080p (1920×1080) 30fps": (1920, 1080, 30),
    "720p (1280×720) 30fps": (1280, 720, 30),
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
    (13, 17), (17, 18), (18, 19), (19, 20), # pinky
    (0, 17),                              # palm base
]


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
    """Thread-safe head pose & hand gesture tracker using MediaPipe Tasks API with 4K 30fps MJPG support."""

    frame_ready = QtCore.pyqtSignal(object, object, dict)
    status_changed = QtCore.pyqtSignal(str, str)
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

        # Tunable parameters
        self._control_mode = "face"  # "face" | "hand"
        self._mouse_control_enabled = False
        self._wink_click_enabled = True
        self._filter_length = 8
        self._yaw_degrees = 20.0
        self._pitch_degrees = 10.0
        self._show_cube = True
        self._show_ray = True
        self._show_landmarks_on_camera = True
        self._mirror_camera = False

        # Wink-to-click parameters & state
        self._wink_close_threshold = 0.55
        self._wink_open_threshold = 0.35
        self._wink_rearm_threshold = 0.40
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

        # Smoothing buffers
        self._ray_origins = deque(maxlen=self._filter_length)
        self._ray_directions = deque(maxlen=self._filter_length)
        self._hand_points = deque(maxlen=self._filter_length)

        # Shared mouse target
        self._mouse_target = [self.center_x, self.center_y]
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
                self._hand_points.clear()
                if self._left_drag_active:
                    self._left_drag_active = False
                    self._pending_mouse_actions.append(("mouse_up", "left"))

    def get_control_mode(self) -> str:
        with self._lock:
            return self._control_mode

    def set_mouse_control(self, enabled: bool):
        with self._lock:
            self._mouse_control_enabled = bool(enabled)
            if not self._mouse_control_enabled and self._left_drag_active:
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
            self._ray_origins = deque(list(self._ray_origins)[-length:], maxlen=length)
            self._ray_directions = deque(list(self._ray_directions)[-length:], maxlen=length)
            self._hand_points = deque(list(self._hand_points)[-length:], maxlen=length)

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
                self._mirror_camera = bool(mirror)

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

    def calibrate(self) -> tuple:
        with self._lock:
            self._calibration_offset_yaw = 180.0 - self._raw_yaw_deg
            self._calibration_offset_pitch = 180.0 - self._raw_pitch_deg
            return self._calibration_offset_yaw, self._calibration_offset_pitch

    def reset_calibration(self):
        with self._lock:
            self._calibration_offset_yaw = 0.0
            self._calibration_offset_pitch = 0.0

    def stop_tracking(self):
        with self._lock:
            self._running = False
            self._mouse_control_enabled = False
        self.wait(3000)

    def _configure_capture(self, cap: cv2.VideoCapture, preset_name: str):
        req_w, req_h, req_fps = RESOLUTION_PRESETS.get(preset_name, (3840, 2160, 30))
        if req_w > 0 and req_h > 0:
            # Set MJPG before resolution so USB webcams unlock 4K @ 30fps instead of low-fps YUY2
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_FPS, req_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _open_camera(self, idx: int, preset_name: str):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            self._configure_capture(cap, preset_name)
        return cap

    def _reset_wink_state(self):
        self._wink_candidate = None
        self._wink_start_time = 0.0

    def _update_wink_click(self, left_blink: float, right_blink: float, now: float):
        """Detect deliberate single-eye winks (rejecting normal both-eye blinks) and queue click."""
        with self._lock:
            active = self._mouse_control_enabled and self._wink_click_enabled

        if not active:
            self._reset_wink_state()
            self._wink_armed = True
            return

        # Require both eyes to reopen before another wink can fire (prevents held-wink spam)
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
        """Thumb+index = left click / hold-to-drag; thumb+middle = right click."""
        with self._lock:
            active = self._mouse_control_enabled and self._control_mode == "hand"

        if not active:
            self._release_left_drag(now)
            self._reset_pinch_state()
            self._pinch_armed = True
            return

        # While holding left button (dragging/highlighting), keep holding until fingers clearly open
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

        # Reject fist/ambiguous simultaneous pinch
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
                if enabled:
                    pyautogui.moveTo(x, y)
                for kind, btn in actions:
                    if kind == "mouse_up":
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

        cap = self._open_camera(cam_idx, preset_name)
        if not cap.isOpened():
            fallback = 0 if cam_idx != 0 else 1
            cap.release()
            cap = self._open_camera(fallback, preset_name)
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
                    cap = self._open_camera(new_idx, new_preset)
                    if not cap.isOpened():
                        self.status_changed.emit("error", f"Could not open Camera {new_idx}")
                        break
                    cam_idx = new_idx
                    preset_name = new_preset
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

                # Run MediaPipe inference on the FULL webcam resolution (e.g., 3840x2160)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full)

                ts_ms = int(now * 1000)
                if ts_ms <= last_timestamp_ms:
                    ts_ms = last_timestamp_ms + 1
                last_timestamp_ms = ts_ms

                # Downscale display preview only if capture exceeds 1440px wide so Qt renders 4K input at smooth 30fps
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

                        # Palm center (wrist + index/middle/pinky MCP) stays steady during pinches
                        palm_ids = (0, 5, 9, 17)
                        palm_x_raw = sum(hlm[i].x for i in palm_ids) / len(palm_ids)
                        palm_y_raw = sum(hlm[i].y for i in palm_ids) / len(palm_ids)

                        # Keep real-world left/right consistent in both Mirror ON and Mirror OFF
                        ctrl_x = palm_x_raw if mirror else (1.0 - palm_x_raw)
                        ctrl_y = palm_y_raw

                        with self._lock:
                            self._hand_points.append((ctrl_x, ctrl_y))
                            avg_x = sum(p[0] for p in self._hand_points) / len(self._hand_points)
                            avg_y = sum(p[1] for p in self._hand_points) / len(self._hand_points)

                        mx = self._hand_margin_x
                        my = self._hand_margin_y
                        norm_x = max(0.0, min(1.0, (avg_x - mx) / max(1e-6, 1.0 - 2.0 * mx)))
                        norm_y = max(0.0, min(1.0, (avg_y - my) / max(1e-6, 1.0 - 2.0 * my)))

                        screen_x = int(norm_x * self.monitor_width)
                        screen_y = int(norm_y * self.monitor_height)
                        screen_x = max(10, min(self.monitor_width - 10, screen_x))
                        screen_y = max(10, min(self.monitor_height - 10, screen_y))

                        with self._lock:
                            if self._mouse_control_enabled:
                                self._mouse_target[0] = screen_x
                                self._mouse_target[1] = screen_y

                        # Scale-invariant pinch ratios (divided by palm size wrist->middle MCP)
                        palm_size = max(
                            1e-4,
                            math.hypot(hlm[9].x - hlm[0].x, hlm[9].y - hlm[0].y),
                        )
                        index_ratio = math.hypot(hlm[4].x - hlm[8].x, hlm[4].y - hlm[8].y) / palm_size
                        middle_ratio = math.hypot(hlm[4].x - hlm[12].x, hlm[4].y - hlm[12].y) / palm_size

                        self._update_pinch_click(index_ratio, middle_ratio, now)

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

                        telemetry["index_pinch_score"] = max(0.0, min(1.0, 1.0 - index_ratio))
                        telemetry["middle_pinch_score"] = max(0.0, min(1.0, 1.0 - middle_ratio))
                        telemetry["pinch_candidate"] = self._pinch_candidate
                        telemetry["left_drag_active"] = self._left_drag_active
                        telemetry["screen_x"] = screen_x
                        telemetry["screen_y"] = screen_y
                        telemetry["norm_x"] = screen_x / max(1, self.monitor_width)
                        telemetry["norm_y"] = screen_y / max(1, self.monitor_height)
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

                self._reset_pinch_state()
                results = landmarker.detect_for_video(mp_image, ts_ms)

                if results.face_blendshapes:
                    scores = {
                        cat.category_name: cat.score for cat in results.face_blendshapes[0]
                    }
                    raw_left_blink = float(scores.get("eyeBlinkLeft", 0.0))
                    raw_right_blink = float(scores.get("eyeBlinkRight", 0.0))
                    # Mirroring flips which side MediaPipe thinks is left vs right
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

                if results.face_landmarks:
                    face_landmarks = results.face_landmarks[0]
                    telemetry["face_detected"] = True

                    for i, lm in enumerate(face_landmarks):
                        pt = _landmark_to_np(lm, disp_w, disp_h)
                        lx, ly = int(pt[0]), int(pt[1])
                        if 0 <= lx < disp_w and 0 <= ly < disp_h:
                            if i in FACE_OUTLINE_INDICES:
                                color = (180, 232, 255)
                                radius = 2
                            else:
                                color = (92, 180, 255)
                                radius = 1
                            cv2.circle(landmarks_frame, (lx, ly), radius, color, -1, cv2.LINE_AA)
                            if show_landmarks_cam and (i in FACE_OUTLINE_INDICES or i % 3 == 0):
                                cv2.circle(cam_display, (lx, ly), 1, (224, 246, 255), -1, cv2.LINE_AA)

                    key_points = {}
                    for name, idx in LANDMARKS.items():
                        pt = _landmark_to_np(face_landmarks[idx], disp_w, disp_h)
                        key_points[name] = pt
                        if show_cube:
                            kx, ky = int(pt[0]), int(pt[1])
                            cv2.circle(cam_display, (kx, ky), 4, (255, 255, 255), -1, cv2.LINE_AA)
                            cv2.circle(cam_display, (kx, ky), 6, (90, 200, 250), 1, cv2.LINE_AA)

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
                            forward_axis = -(forward_vec / f_norm)
                            center = (left + right + top + bottom + front) / 5.0
                            half_width = r_norm / 2.0
                            half_height = u_norm / 2.0
                            half_depth = max(60.0, half_width * 0.85)

                            def project(pt3d):
                                return int(pt3d[0]), int(pt3d[1])

                            if show_cube:
                                def corner(xs, ys, zs):
                                    return (
                                        center
                                        + xs * half_width * right_axis
                                        + ys * half_height * up_axis
                                        + zs * half_depth * forward_axis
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
                                    cv2.line(
                                        cam_display,
                                        cube_2d[idx_a],
                                        cube_2d[idx_b],
                                        (90, 200, 250),
                                        2,
                                        cv2.LINE_AA,
                                    )
                                    cv2.line(
                                        landmarks_frame,
                                        cube_2d[idx_a],
                                        cube_2d[idx_b],
                                        (120, 195, 255),
                                        1,
                                        cv2.LINE_AA,
                                    )

                            with self._lock:
                                self._ray_origins.append(center)
                                self._ray_directions.append(forward_axis)
                                avg_origin = np.mean(self._ray_origins, axis=0)
                                avg_direction = np.mean(self._ray_directions, axis=0)

                            dir_norm = np.linalg.norm(avg_direction)
                            if dir_norm > 1e-6:
                                avg_direction = avg_direction / dir_norm

                                xz_proj = np.array([avg_direction[0], 0.0, avg_direction[2]])
                                xz_norm = np.linalg.norm(xz_proj)
                                if xz_norm > 1e-6:
                                    xz_proj /= xz_norm
                                yaw_rad = math.acos(
                                    float(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
                                )
                                if avg_direction[0] < 0:
                                    yaw_rad = -yaw_rad

                                yz_proj = np.array([0.0, avg_direction[1], avg_direction[2]])
                                yz_norm = np.linalg.norm(yz_proj)
                                if yz_norm > 1e-6:
                                    yz_proj /= yz_norm
                                pitch_rad = math.acos(
                                    float(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
                                )
                                if avg_direction[1] > 0:
                                    pitch_rad = -pitch_rad

                                yaw_deg = float(np.degrees(yaw_rad))
                                pitch_deg = float(np.degrees(pitch_rad))

                                if yaw_deg < 0:
                                    yaw_deg = abs(yaw_deg)
                                elif yaw_deg < 180:
                                    yaw_deg = 360.0 - yaw_deg

                                if pitch_deg < 0:
                                    pitch_deg = 360.0 + pitch_deg

                                # Keep horizontal mouse movement & yaw matching the user's real left/right when mirrored
                                if mirror:
                                    yaw_deg = 360.0 - yaw_deg

                                with self._lock:
                                    self._raw_yaw_deg = yaw_deg
                                    self._raw_pitch_deg = pitch_deg

                                adj_yaw = yaw_deg + cal_yaw
                                adj_pitch = pitch_deg + cal_pitch

                                screen_x = int(
                                    ((adj_yaw - (180.0 - yaw_range)) / (2.0 * yaw_range))
                                    * self.monitor_width
                                )
                                screen_y = int(
                                    ((180.0 + pitch_range - adj_pitch) / (2.0 * pitch_range))
                                    * self.monitor_height
                                )

                                screen_x = max(10, min(self.monitor_width - 10, screen_x))
                                screen_y = max(10, min(self.monitor_height - 10, screen_y))

                                with self._lock:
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
