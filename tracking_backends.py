"""
Modular Face Pose & Eye-Gaze Tracking Backends for Air Control.

Supports seamless runtime swapping and A/B benchmarking across:
  1. `mediapipe_gaze_fusion` — Rigid 468-landmark 4x4 3D Pose + 4K Iris & Blendshape Eye-Gaze Fusion
  2. `mediapipe_pose`        — Rigid 468-landmark 4x4 3D Pose Matrix baseline
  3. `6drepnet_onnx`         — 6DRepNet Continuous 6D Rotation CNN (ONNX Runtime: TRT/CUDA/DirectML/CPU)
  4. `l2cs_gaze_onnx`        — L2CS / MobileGaze Deep 3D Eye-Gaze CNN (ONNX Runtime: TRT/CUDA/DirectML/CPU)

On NVIDIA RTX GPUs with `onnxruntime-gpu` installed, CUDA/TensorRT execution providers are
selected automatically (and higher-accuracy ResNet-50 weights are preferred if downloaded via
`python download_models.py --rtx`).
"""

import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Ordered registry of user-selectable Face tracking engines
TRACKING_BACKENDS = [
    ("mediapipe_gaze_fusion", "Hybrid Head + 4K Iris"),
    ("mediapipe_pose", "MediaPipe 3D Pose"),
    ("6drepnet_onnx", "6DRepNet (ONNX)"),
    ("l2cs_gaze_onnx", "L2CS / MobileGaze (ONNX)"),
]

DEFAULT_BACKEND_ID = "mediapipe_gaze_fusion"

# Eye socket & iris landmark indices in MediaPipe 478-point FaceLandmarker (refine_landmarks=True)
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473


def get_preferred_ort_providers() -> Tuple[List[str], str]:
    """Return prioritized ONNX Runtime providers and a short human-readable device tag."""
    if ort is None:
        return [], "NO-ORT"
    avail = set(ort.get_available_providers())
    ordered = []
    for p in (
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ):
        if p in avail:
            ordered.append(p)
    if not ordered:
        ordered = ["CPUExecutionProvider"]
    top = ordered[0]
    tag = (
        "TRT"
        if top == "TensorrtExecutionProvider"
        else ("CUDA" if top == "CUDAExecutionProvider" else ("DML" if top == "DmlExecutionProvider" else "CPU"))
    )
    return ordered, tag


def _session_provider_tag(session) -> str:
    try:
        active = session.get_providers()
        if not active:
            return "CPU"
        p = active[0]
        if p == "TensorrtExecutionProvider":
            return "TRT"
        if p == "CUDAExecutionProvider":
            return "CUDA"
        if p == "DmlExecutionProvider":
            return "DML"
        return "CPU"
    except Exception:
        return "CPU"


def extract_face_bbox(face_landmarks, img_w: int, img_h: int, expand: float = 0.22) -> Optional[Tuple[int, int, int, int]]:
    """Compute an expanded square-ish face ROI `(x1, y1, x2, y2)` from MediaPipe landmarks."""
    if not face_landmarks or img_w <= 0 or img_h <= 0:
        return None
    xs = [lm.x * img_w for lm in face_landmarks]
    ys = [lm.y * img_h for lm in face_landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = x_max - x_min
    h = y_max - y_min
    if w < 12 or h < 12:
        return None
    pad_x = expand * h
    pad_y = expand * w
    x1 = max(0, int(round(x_min - pad_x)))
    y1 = max(0, int(round(y_min - pad_y * 1.15)))
    x2 = min(img_w, int(round(x_max + pad_x)))
    y2 = min(img_h, int(round(y_max + pad_y * 0.85)))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return x1, y1, x2, y2


def compute_iris_eye_gaze_offset(
    face_landmarks,
    blendshape_scores: Dict[str, float],
    left_blink: float,
    right_blink: float,
    mirror: bool = False,
) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """
    Estimate eyeball gaze offset `(eye_yaw_deg, eye_pitch_deg)` using MediaPipe's 4K iris landmarks
    fused with ARKit `eyeLook*` blendshapes.

    Returns:
        (eye_yaw_deg, eye_pitch_deg, left_gaze_norm_xy, right_gaze_norm_xy)
        Sign convention matches Air Control:
          - `eye_yaw_deg > 0`   -> looking RIGHT on screen (image-left when unmirrored)
          - `eye_pitch_deg > 0` -> looking UP on screen (image-up)
    """
    # Suppress iris displacement while blinking/winking to avoid eye-lid drag artifacts
    if max(left_blink, right_blink) >= 0.32 or len(face_landmarks) < 478:
        return 0.0, 0.0, (0.0, 0.0), (0.0, 0.0)

    def _eye_ratio(outer_idx, inner_idx, top_idx, bot_idx, iris_idx):
        outer = face_landmarks[outer_idx]
        inner = face_landmarks[inner_idx]
        top = face_landmarks[top_idx]
        bot = face_landmarks[bot_idx]
        iris = face_landmarks[iris_idx]

        # Horizontal position inside socket in [-1..+1] (image +X is right)
        ex = inner.x - outer.x
        ey = inner.y - outer.y
        ew2 = ex * ex + ey * ey
        if ew2 < 1e-8:
            return 0.0, 0.0
        mx = 0.5 * (outer.x + inner.x)
        my = 0.5 * (outer.y + inner.y)
        # Signed horizontal offset in image +X direction
        ew = math.sqrt(ew2)
        dx_img = (iris.x - mx) / (0.5 * ew)

        # Vertical position inside socket in [-1..+1] (image -Y is UP -> positive = looking up)
        eh = max(1e-4, abs(bot.y - top.y))
        my_v = 0.5 * (top.y + bot.y)
        dy_up = (my_v - iris.y) / (0.5 * eh)

        return float(np.clip(dx_img, -1.0, 1.0)), float(np.clip(dy_up, -1.0, 1.0))

    lx, ly = _eye_ratio(LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
    rx, ry = _eye_ratio(RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)

    # Geometric average in image space: looking screen-right in unmirrored camera = image-left (-dx_img)
    geo_x = 0.5 * (lx + rx)
    geo_y = 0.5 * (ly + ry)
    geo_yaw_norm = geo_x if mirror else -geo_x
    geo_pitch_norm = geo_y

    # Blendshape eye-look confirmation (MediaPipe ARKit eyeLook* are anatomical left/right!)
    # Looking to user's physical RIGHT = Left eye looks IN + Right eye looks OUT
    bs_right = 0.5 * (
        blendshape_scores.get("eyeLookInLeft", 0.0) + blendshape_scores.get("eyeLookOutRight", 0.0)
    )
    bs_left = 0.5 * (
        blendshape_scores.get("eyeLookOutLeft", 0.0) + blendshape_scores.get("eyeLookInRight", 0.0)
    )
    bs_up = 0.5 * (
        blendshape_scores.get("eyeLookUpLeft", 0.0) + blendshape_scores.get("eyeLookUpRight", 0.0)
    )
    bs_down = 0.5 * (
        blendshape_scores.get("eyeLookDownLeft", 0.0) + blendshape_scores.get("eyeLookDownRight", 0.0)
    )
    bs_yaw_norm = float(np.clip(bs_right - bs_left, -1.0, 1.0))
    bs_pitch_norm = float(np.clip(bs_up - bs_down, -1.0, 1.0))

    # Fuse 55% 4K geometric iris + 45% ARKit blendshapes (blendshapes strongly resist vertical eyelid jitter)
    if blendshape_scores:
        fused_yaw_norm = 0.55 * geo_yaw_norm + 0.45 * bs_yaw_norm
        fused_pitch_norm = 0.40 * geo_pitch_norm + 0.60 * bs_pitch_norm
    else:
        fused_yaw_norm = geo_yaw_norm
        fused_pitch_norm = geo_pitch_norm

    # Map normalized eye deflection [-1..+1] to subtle fine-aiming degrees (max ~10° yaw, ~7° pitch)
    eye_yaw_deg = float(np.clip(fused_yaw_norm * 10.5, -12.0, 12.0))
    eye_pitch_deg = float(np.clip(fused_pitch_norm * 7.5, -9.0, 9.0))
    return eye_yaw_deg, eye_pitch_deg, (lx, ly), (rx, ry)


class SixDRepNetONNX:
    """
    6DRepNet Continuous 6D Rotation Head-Pose Estimator via ONNX Runtime.
    Automatically prefers ResNet-50 weights when CUDA/TRT is available and `6drepnet_resnet50.onnx` exists.
    """

    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.session = None
        self.provider_tag = "OFF"
        self.model_label = ""
        self.input_name = ""
        self.output_names: List[str] = []
        self.input_size = (224, 224)
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.error_message = ""

    def _resolve_model_path(self, has_gpu: bool) -> Optional[str]:
        candidates = (
            ["6drepnet_resnet50.onnx", "6drepnet_resnet18.onnx", "6drepnet_mobilenetv3.onnx"]
            if has_gpu
            else ["6drepnet_mobilenetv3.onnx", "6drepnet_resnet18.onnx", "6drepnet_resnet50.onnx"]
        )
        for name in candidates:
            p = os.path.join(self.models_dir, name)
            if os.path.exists(p) and os.path.getsize(p) > 100_000:
                return p
        return None

    def ensure_loaded(self) -> bool:
        if self.session is not None:
            return True
        if ort is None:
            self.error_message = "onnxruntime not installed (pip install onnxruntime)"
            return False
        providers, top_tag = get_preferred_ort_providers()
        has_gpu = top_tag in ("TRT", "CUDA", "DML")
        path = self._resolve_model_path(has_gpu)
        if not path:
            self.error_message = "Missing 6DRepNet ONNX model — run python download_models.py"
            return False
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(path, sess_options=sess_opts, providers=providers)
            self.provider_tag = _session_provider_tag(self.session)
            self.model_label = os.path.basename(path)
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            h = inp.shape[2] if isinstance(inp.shape[2], int) else 224
            w = inp.shape[3] if isinstance(inp.shape[3], int) else 224
            self.input_size = (w, h)
            self.output_names = [o.name for o in self.session.get_outputs()]
            self.error_message = ""
            return True
        except Exception as exc:
            self.error_message = f"6DRepNet init failed: {exc}"
            self.session = None
            return False

    @staticmethod
    def _rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
        sy = math.sqrt(float(R[0, 0] ** 2 + R[1, 0] ** 2))
        if sy < 1e-6:
            pitch = math.atan2(float(-R[1, 2]), float(R[1, 1]))
            yaw = math.atan2(float(-R[2, 0]), sy)
            roll = 0.0
        else:
            pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
            yaw = math.atan2(float(-R[2, 0]), sy)
            roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
        return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)

    def estimate(self, rgb_frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Tuple[float, float, float, float]]:
        """
        Estimate `(yaw_deg, pitch_deg, roll_deg, infer_ms)` from an RGB frame & face bbox.
        Sign convention matches Air Control (`yaw > 0` = screen-right in unmirrored frame, `pitch > 0` = up).
        """
        if not self.ensure_loaded():
            return None
        x1, y1, x2, y2 = bbox
        crop = rgb_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        t0 = time.perf_counter()
        img = cv2.resize(crop, self.input_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        tensor = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0).astype(np.float32)
        rot = self.session.run(self.output_names, {self.input_name: tensor})[0][0]
        pitch_deg, yaw_deg, roll_deg = self._rotation_matrix_to_euler(rot)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return float(yaw_deg), float(pitch_deg), float(roll_deg), infer_ms


class L2CSGazeONNX:
    """
    L2CS / MobileGaze Deep 3D Eye-Gaze Estimator via ONNX Runtime.
    Automatically prefers ResNet-50 (`resnet50_gaze.onnx`) on CUDA/TRT GPUs if downloaded,
    or fast MobileOne-S0 (`mobileone_s0_gaze.onnx`, ~5 MB) on CPU laptops.
    """

    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.session = None
        self.provider_tag = "OFF"
        self.model_label = ""
        self.input_name = ""
        self.output_names: List[str] = []
        self.input_size = (448, 448)
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self._idx_tensor = np.arange(90, dtype=np.float32)
        self._binwidth = 4.0
        self._angle_offset = 180.0
        self.error_message = ""

    def _resolve_model_path(self, has_gpu: bool) -> Optional[str]:
        candidates = (
            ["resnet50_gaze.onnx", "resnet34_gaze.onnx", "mobilenetv2_gaze.onnx", "mobileone_s0_gaze.onnx"]
            if has_gpu
            else ["mobileone_s0_gaze.onnx", "mobilenetv2_gaze.onnx", "resnet34_gaze.onnx", "resnet50_gaze.onnx"]
        )
        for name in candidates:
            p = os.path.join(self.models_dir, name)
            if os.path.exists(p) and os.path.getsize(p) > 100_000:
                return p
        return None

    def ensure_loaded(self) -> bool:
        if self.session is not None:
            return True
        if ort is None:
            self.error_message = "onnxruntime not installed (pip install onnxruntime)"
            return False
        providers, top_tag = get_preferred_ort_providers()
        has_gpu = top_tag in ("TRT", "CUDA", "DML")
        path = self._resolve_model_path(has_gpu)
        if not path:
            self.error_message = "Missing MobileGaze/L2CS ONNX model — run python download_models.py"
            return False
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(path, sess_options=sess_opts, providers=providers)
            self.provider_tag = _session_provider_tag(self.session)
            self.model_label = os.path.basename(path)
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            h = inp.shape[2] if isinstance(inp.shape[2], int) else 448
            w = inp.shape[3] if isinstance(inp.shape[3], int) else 448
            self.input_size = (w, h)
            self.output_names = [o.name for o in self.session.get_outputs()]
            self.error_message = ""
            return True
        except Exception as exc:
            self.error_message = f"L2CS/MobileGaze init failed: {exc}"
            self.session = None
            return False

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    def estimate(self, rgb_frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Tuple[float, float, float]]:
        """
        Estimate `(gaze_yaw_deg, gaze_pitch_deg, infer_ms)` from an RGB frame & face bbox.
        Sign convention matches Air Control (`yaw > 0` = screen-right in unmirrored frame, `pitch > 0` = up).
        """
        if not self.ensure_loaded():
            return None
        x1, y1, x2, y2 = bbox
        crop = rgb_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        t0 = time.perf_counter()
        img = cv2.resize(crop, self.input_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        tensor = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0).astype(np.float32)
        yaw_logits, pitch_logits = self.session.run(self.output_names, {self.input_name: tensor})
        yaw_probs = self._softmax(yaw_logits)
        pitch_probs = self._softmax(pitch_logits)
        yaw_deg = float(np.sum(yaw_probs * self._idx_tensor, axis=1)[0] * self._binwidth - self._angle_offset)
        pitch_deg = float(np.sum(pitch_probs * self._idx_tensor, axis=1)[0] * self._binwidth - self._angle_offset)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return yaw_deg, pitch_deg, infer_ms
