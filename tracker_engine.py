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
    """Thread-safe head pose tracker using MediaPipe FaceLandmarker Tasks API with 4K 30fps MJPG support."""

    frame_ready = QtCore.pyqtSignal(object, object, dict)
    status_changed = QtCore.pyqtSignal(str, str)
    failsafe_triggered = QtCore.pyqtSignal()

    def __init__(
        self,
        model_path: str = None,
        camera_index: int = 0,
        resolution_preset: str = DEFAULT_RESOLUTION_PRESET,
        parent=None,
    ):
        super().__init__(parent)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = model_path or os.path.join(base_dir, "face_landmarker.task")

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
        self._mouse_control_enabled = False
        self._filter_length = 8
        self._yaw_degrees = 20.0
        self._pitch_degrees = 10.0
        self._show_cube = True
        self._show_ray = True
        self._show_landmarks_on_camera = True
        self._mirror_camera = False

        # Calibration state
        self._calibration_offset_yaw = 0.0
        self._calibration_offset_pitch = 0.0
        self._raw_yaw_deg = 180.0
        self._raw_pitch_deg = 180.0

        # Smoothing buffers
        self._ray_origins = deque(maxlen=self._filter_length)
        self._ray_directions = deque(maxlen=self._filter_length)

        # Shared mouse target
        self._mouse_target = [self.center_x, self.center_y]
        self._mouse_thread = None

    # --- Thread-safe property setters ---
    def set_mouse_control(self, enabled: bool):
        with self._lock:
            self._mouse_control_enabled = bool(enabled)

    def is_mouse_control_enabled(self) -> bool:
        with self._lock:
            return self._mouse_control_enabled

    def set_filter_length(self, length: int):
        length = max(1, min(30, int(length)))
        with self._lock:
            self._filter_length = length
            self._ray_origins = deque(list(self._ray_origins)[-length:], maxlen=length)
            self._ray_directions = deque(list(self._ray_directions)[-length:], maxlen=length)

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

    def _mouse_mover_loop(self):
        while True:
            with self._lock:
                running = self._running
                enabled = self._mouse_control_enabled
                x, y = self._mouse_target[0], self._mouse_target[1]
            if not running:
                break
            if enabled:
                try:
                    pyautogui.moveTo(x, y)
                except pyautogui.FailSafeException:
                    with self._lock:
                        self._mouse_control_enabled = False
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

                results = landmarker.detect_for_video(mp_image, ts_ms)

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
                    "face_detected": False,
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
                }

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
            with self._lock:
                self._running = False
                self._mouse_control_enabled = False
            cap.release()
            landmarker.close()
            self.status_changed.emit("stopped", "Tracking stopped")
