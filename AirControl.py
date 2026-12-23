import ctypes
import ctypes.wintypes
import math
import sys

# Pre-import onnxruntime BEFORE PyQt5 on Windows to avoid MSVC C++ runtime DLL conflict
try:
    import onnxruntime as _ort  # noqa: F401
except Exception:
    pass

import cv2
import keyboard
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from liquid_glass import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    GazeMiniMapWidget,
    LiquidGlassCursorOverlay,
    M3Button,
    M3SegmentedButton,
    M3Slider,
    M3SurfaceCard,
    M3Switch,
    enable_win11_liquid_glass,
)
from tracker_engine import (
    DEFAULT_RESOLUTION_PRESET,
    RESOLUTION_PRESETS,
    HeadTrackerEngine,
    probe_cameras,
)
from tracking_backends import DEFAULT_BACKEND_ID, TRACKING_BACKENDS, get_preferred_ort_providers
from voice_control import VOICE_COMMAND_GROUPS, VOICE_COMMANDS_HINT, VoiceCommandEngine

# Win32 native borderless constants (keeps WS_EX_LAYERED=False for real Windows 11 DWM Acrylic)
WM_GETMINMAXINFO = 0x0024
WM_NCCALCSIZE = 0x0083
WM_NCHITTEST = 0x0084
HTCAPTION = 2
HTLEFT = 10
HTRIGHT = 11
HTTOP = 12
HTTOPLEFT = 13
HTTOPRIGHT = 14
HTBOTTOM = 15
HTBOTTOMLEFT = 16
HTBOTTOMRIGHT = 17
SM_CXSIZEFRAME = 32
SM_CYSIZEFRAME = 33
SM_CXPADDEDBORDER = 92


class _NCCALCSIZE_PARAMS(ctypes.Structure):
    _fields_ = [("rgrc", ctypes.wintypes.RECT * 3), ("lppos", ctypes.c_void_p)]


class _MINMAXINFO(ctypes.Structure):
    _fields_ = [
        ("ptReserved", ctypes.wintypes.POINT),
        ("ptMaxSize", ctypes.wintypes.POINT),
        ("ptMaxPosition", ctypes.wintypes.POINT),
        ("ptMinTrackSize", ctypes.wintypes.POINT),
        ("ptMaxTrackSize", ctypes.wintypes.POINT),
    ]


def _numpy_rgb_to_pixmap(rgb: np.ndarray) -> QtGui.QPixmap:
    h, w, ch = rgb.shape
    rgb_c = np.ascontiguousarray(rgb)
    qimg = QtGui.QImage(rgb_c.data, w, h, w * ch, QtGui.QImage.Format_RGB888).copy()
    return QtGui.QPixmap.fromImage(qimg)


class M3StatusChip(QtWidgets.QWidget):
    """Material 3 Elevated Filter Chip showing live lock state & FPS with leading checkmark/dot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = "Ready"
        self._state = "cyan"
        self.setFixedHeight(32)
        self.setMinimumWidth(156)

    def set_status(self, text: str, state: str = "cyan"):
        self._text = text
        self._state = state
        fm = QtGui.QFontMetrics(self.font())
        self.setMinimumWidth(max(146, fm.horizontalAdvance(text) + 46))
        self.update()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        r = rect.height() / 2.0

        # Subtle M3 elevation shadow
        sh = QtGui.QColor(0, 0, 0, 52 if p.is_dark else 20)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(sh)
        painter.drawRoundedRect(rect.translated(0, 1.0), r, r)

        painter.setBrush(p.secondary_container)
        painter.drawRoundedRect(rect, r, r)

        fg = p.on_secondary_container
        cx = rect.left() + 16.0
        cy = rect.center().y()

        if self._state in ("mint", "blue"):
            # Crisp M3 checkmark matching Figma Filter Chip
            painter.setPen(QtGui.QPen(fg, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            painter.drawLine(QtCore.QPointF(cx - 4.5, cy + 0.4), QtCore.QPointF(cx - 1.2, cy + 3.6))
            painter.drawLine(QtCore.QPointF(cx - 1.2, cy + 3.6), QtCore.QPointF(cx + 5.0, cy - 3.6))
        else:
            dot_col = p.accent_amber if self._state == "amber" else (p.accent_coral if self._state == "coral" else p.accent_cyan)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(dot_col)
            painter.drawEllipse(QtCore.QPointF(cx, cy), 4.0, 4.0)

        font = self.font()
        font.setPointSize(9)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        painter.setPen(fg)
        painter.drawText(
            QtCore.QRectF(cx + 12.0, rect.top(), rect.width() - 34.0, rect.height()),
            QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
            self._text,
        )


class BrandMarkWidget(QtWidgets.QWidget):
    """Air Control gradient squircle emblem matching the Figma M3 Top App Bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 36)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QtGui.QColor("#38BDF8"))
        grad.setColorAt(0.55, QtGui.QColor("#0A84FF"))
        grad.setColorAt(1.0, QtGui.QColor("#6366F1"))

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(grad)
        painter.drawRoundedRect(rect, 11.0, 11.0)

        c = rect.center()
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 245), 2.1))
        painter.drawEllipse(c, 8.0, 8.0)
        painter.setBrush(QtGui.QColor(255, 255, 255, 255))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(c, 2.8, 2.8)


class M3SpatialViewport(QtWidgets.QWidget):
    """4K Spatial Camera Viewport with floating HUD pills, live Wink/Pinch Meter, and M3 Floating Control Toolbar."""

    retry_clicked = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cam_frame = None
        self._mesh_frame = None
        self._view_mode = 0
        self._hud_label = "CAM 0  •  4K STANDBY"
        self._wink_state = {
            "mode": "face",
            "ok": False,
            "left": 0.0,
            "right": 0.0,
            "close": 0.55,
            "open": 0.35,
            "candidate": None,
            "face_detected": False,
            "hand_detected": False,
            "hand_model_ok": True,
            "index_pinch": 0.0,
            "middle_pinch": 0.0,
            "pinch_threshold": 0.66,
            "pinch_candidate": None,
            "left_drag_active": False,
        }
        self._toast_text = ""
        self._toast_opacity = 0.0
        self._voice_active = False
        self._voice_level = 0.0
        self._voice_last_cmd = ""
        self._voice_last_action = ""
        self._voice_menu_open = False
        self._voice_pill_hover = False
        self._voice_pill_rect = QtCore.QRectF()
        self._voice_menu_rect = QtCore.QRectF()
        self.setMouseTracking(True)
        self._empty_title = "Camera Standby"
        self._empty_subtitle = "Start Air Control to activate 4K spatial Face & Hand tracking."
        self._show_empty = True

        self._toast_timer = QtCore.QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._fade_out_toast)

        self._toast_anim = QtCore.QVariantAnimation(self)
        self._toast_anim.setDuration(240)
        self._toast_anim.valueChanged.connect(self._on_toast_anim)

        # Floating bottom M3 Expressive Control Toolbar
        self.dock = M3SurfaceCard(radius=28.0, tone="high", elevated=True, parent=self)
        self.dock_layout = QtWidgets.QHBoxLayout(self.dock)
        self.dock_layout.setContentsMargins(12, 8, 12, 8)
        self.dock_layout.setSpacing(10)

        self.retry_btn = M3Button("Start Camera", variant="filled", icon_name="play", parent=self)
        self.retry_btn.setFixedSize(164, 40)
        self.retry_btn.clicked.connect(self.retry_clicked.emit)

        self.setMinimumSize(600, 460)

    def _on_toast_anim(self, val):
        self._toast_opacity = float(val)
        self.update()

    def show_toast(self, message: str, duration_ms: int = 2000):
        self._toast_text = message
        self._toast_anim.stop()
        self._toast_anim.setStartValue(self._toast_opacity)
        self._toast_anim.setEndValue(1.0)
        self._toast_anim.start()
        self._toast_timer.start(duration_ms)

    def _fade_out_toast(self):
        self._toast_anim.stop()
        self._toast_anim.setStartValue(self._toast_opacity)
        self._toast_anim.setEndValue(0.0)
        self._toast_anim.start()

    def set_view_mode(self, mode: int):
        self._view_mode = mode
        self.update()

    def set_voice_state(self, active: bool, level: float = None, last_cmd: str = None, last_action: str = None):
        self._voice_active = bool(active)
        if level is not None:
            self._voice_level = max(0.0, min(1.0, float(level)))
        if last_cmd is not None:
            self._voice_last_cmd = str(last_cmd)
        if last_action is not None:
            self._voice_last_action = str(last_action)
        if not active:
            self._voice_level = 0.0
            self._voice_last_cmd = ""
            self._voice_last_action = ""
        self.update()

    def set_voice_menu_open(self, opened: bool):
        self._voice_menu_open = bool(opened)
        self.update()

    def mouseMoveEvent(self, event):
        in_pill = self._voice_pill_rect.contains(event.pos())
        if in_pill != self._voice_pill_hover:
            self._voice_pill_hover = in_pill
            self.setCursor(QtCore.Qt.PointingHandCursor if in_pill else QtCore.Qt.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self._voice_pill_hover:
            self._voice_pill_hover = False
            self.setCursor(QtCore.Qt.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        pos = event.pos()
        if event.button() == QtCore.Qt.RightButton:
            self._voice_menu_open = not self._voice_menu_open
            self.update()
            event.accept()
            return
        if event.button() == QtCore.Qt.LeftButton:
            if self._voice_pill_rect.contains(pos):
                self._voice_menu_open = not self._voice_menu_open
                self.update()
                event.accept()
                return
            if self._voice_menu_open and not self._voice_menu_rect.contains(pos):
                self._voice_menu_open = False
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def set_frames(self, cam_rgb: np.ndarray, mesh_rgb: np.ndarray, hud_text: str):
        self._cam_frame = cam_rgb
        self._mesh_frame = mesh_rgb
        self._hud_label = hud_text
        self._show_empty = False
        self.retry_btn.hide()
        self.update()

    def set_wink_status(
        self,
        left_blink: float,
        right_blink: float,
        blendshapes_ok: bool,
        close_threshold: float = 0.55,
        open_threshold: float = 0.35,
        candidate: str = None,
        face_detected: bool = False,
        mode: str = "face",
        hand_detected: bool = False,
        hand_model_ok: bool = True,
        index_pinch: float = 0.0,
        middle_pinch: float = 0.0,
        pinch_threshold: float = 0.66,
        pinch_candidate: str = None,
        left_drag_active: bool = False,
    ):
        self._wink_state = {
            "mode": mode,
            "ok": bool(blendshapes_ok),
            "left": max(0.0, min(1.0, float(left_blink))),
            "right": max(0.0, min(1.0, float(right_blink))),
            "close": max(0.05, min(1.0, float(close_threshold))),
            "open": max(0.0, min(1.0, float(open_threshold))),
            "candidate": candidate,
            "face_detected": bool(face_detected),
            "hand_detected": bool(hand_detected),
            "hand_model_ok": bool(hand_model_ok),
            "index_pinch": max(0.0, min(1.0, float(index_pinch))),
            "middle_pinch": max(0.0, min(1.0, float(middle_pinch))),
            "pinch_threshold": max(0.05, min(1.0, float(pinch_threshold))),
            "pinch_candidate": pinch_candidate,
            "left_drag_active": bool(left_drag_active),
        }

    def set_empty_state(self, title: str, subtitle: str, button_label: str = "Start Camera"):
        self._empty_title = title
        self._empty_subtitle = subtitle
        self._show_empty = True
        self._cam_frame = None
        self._mesh_frame = None
        self.retry_btn.setText(button_label)
        self.retry_btn.show()
        self._position_overlays()
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_overlays()

    def _position_overlays(self):
        self.dock.adjustSize()
        dock_w = min(self.width() - 36, max(542, self.dock.sizeHint().width() + 8))
        dock_h = 56
        self.dock.setGeometry(
            (self.width() - dock_w) // 2,
            self.height() - dock_h - 20,
            dock_w,
            dock_h,
        )
        self.retry_btn.move(
            (self.width() - self.retry_btn.width()) // 2,
            (self.height() // 2) + 24,
        )

    def _compose_display_frame(self) -> np.ndarray:
        if self._cam_frame is None:
            return None
        if self._view_mode == 0:
            return self._cam_frame
        if self._view_mode == 2:
            return self._mesh_frame if self._mesh_frame is not None else self._cam_frame
        if self._mesh_frame is None:
            return self._cam_frame
        h, w, _ = self._cam_frame.shape
        mesh_resized = cv2.resize(self._mesh_frame, (w, h))
        divider = np.full((h, 3, 3), (176, 198, 255), dtype=np.uint8)
        return np.hstack([self._cam_frame, divider, mesh_resized])

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        radius = 24.0
        clip_path = QtGui.QPainterPath()
        clip_path.addRoundedRect(rect, radius, radius)

        painter.save()
        painter.setClipPath(clip_path)

        # Deep spatial navy backing matching Figma 4K Spatial Viewport
        bg_grad = QtGui.QRadialGradient(
            QtCore.QPointF(rect.center().x(), rect.center().y() - rect.height() * 0.04),
            max(rect.width(), rect.height()) * 0.62,
        )
        bg_grad.setColorAt(0.0, QtGui.QColor(34, 58, 102))
        bg_grad.setColorAt(0.58, QtGui.QColor(18, 30, 56))
        bg_grad.setColorAt(1.0, QtGui.QColor(11, 17, 32))
        painter.fillRect(rect, bg_grad)

        frame_rgb = self._compose_display_frame()
        if frame_rgb is not None and not self._show_empty:
            pm = _numpy_rgb_to_pixmap(frame_rgb)
            scaled = pm.scaled(
                int(rect.width()),
                int(rect.height()),
                QtCore.Qt.KeepAspectRatioByExpanding if self._view_mode != 1 else QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            px = rect.center().x() - scaled.width() / 2.0
            py = rect.center().y() - scaled.height() / 2.0
            painter.drawPixmap(int(px), int(py), scaled)
        else:
            c = QtCore.QPointF(rect.center().x(), rect.center().y() - 34)
            for rr, alpha in ((110, 22), (74, 34), (40, 54)):
                painter.setPen(QtGui.QPen(QtGui.QColor(176, 198, 255, alpha), 1.2))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawEllipse(c, rr, rr)

            tf = self.font()
            tf.setPointSize(14)
            tf.setWeight(QtGui.QFont.DemiBold)
            painter.setFont(tf)
            painter.setPen(QtGui.QColor(238, 242, 252, 245))
            painter.drawText(
                QtCore.QRectF(rect.left() + 24, rect.center().y() - 48, rect.width() - 48, 30),
                QtCore.Qt.AlignCenter,
                self._empty_title,
            )
            sf = self.font()
            sf.setPointSize(9)
            painter.setFont(sf)
            painter.setPen(QtGui.QColor(197, 206, 226, 195))
            painter.drawText(
                QtCore.QRectF(rect.left() + 40, rect.center().y() - 16, rect.width() - 80, 28),
                QtCore.Qt.AlignCenter,
                self._empty_subtitle,
            )

        # Floating Top-Left Camera HUD Pill (clamped so it never overlaps the Top-Right Wink/Pinch Meter)
        wm_w, wm_h = 212.0, 46.0
        wm_rect = QtCore.QRectF(rect.right() - wm_w - 16.0, rect.top() + 16.0, wm_w, wm_h)

        hud_font = self.font()
        hud_font.setPointSize(8)
        hud_font.setWeight(QtGui.QFont.DemiBold)
        fm = QtGui.QFontMetrics(hud_font)
        max_hud_w = max(140.0, wm_rect.left() - (rect.left() + 16.0) - 12.0)
        hud_w = min(max_hud_w, max(150.0, float(fm.horizontalAdvance(self._hud_label) + 28)))
        hud_rect = QtCore.QRectF(rect.left() + 16, rect.top() + 16, hud_w, 30)
        painter.setBrush(QtGui.QColor(12, 19, 36, 195))
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 56), 1.0))
        painter.drawRoundedRect(hud_rect, 15.0, 15.0)
        painter.setFont(hud_font)
        painter.setPen(QtGui.QColor(242, 246, 255, 242))
        hud_text = fm.elidedText(self._hud_label, QtCore.Qt.ElideRight, int(hud_w - 20))
        painter.drawText(hud_rect, QtCore.Qt.AlignCenter, hud_text)

        # Floating Top-Right Wink / Pinch Meter Pill
        ws = self._wink_state
        painter.setBrush(QtGui.QColor(12, 19, 36, 204))
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 56), 1.0))
        painter.drawRoundedRect(wm_rect, 14.0, 14.0)

        wm_font = self.font()
        wm_font.setPointSize(7)
        wm_font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(wm_font)

        if ws.get("mode") == "hand":
            if not ws.get("hand_model_ok", True):
                painter.setPen(QtGui.QColor(255, 179, 64, 242))
                painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "HAND  •  MODEL MISSING")
            elif not ws.get("hand_detected"):
                painter.setPen(QtGui.QColor(205, 214, 232, 200))
                painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "PINCH  •  NO HAND")
            else:
                thresh = ws["pinch_threshold"]
                i_val, m_val = ws["index_pinch"], ws["middle_pinch"]
                dragging = ws.get("left_drag_active", False)
                rows = (("I", i_val, m_val, wm_rect.top() + 14.0), ("M", m_val, i_val, wm_rect.top() + 31.0))
                bar_x, bar_w, bar_h = wm_rect.left() + 26.0, 128.0, 7.0
                for label, val, other, cy in rows:
                    is_hold = dragging and label == "I"
                    pinched = val >= thresh
                    both_pinched = pinched and (other >= thresh) and not dragging
                    if is_hold or (pinched and not both_pinched and not dragging):
                        bar_col = QtGui.QColor(48, 209, 88, 248)
                    elif both_pinched:
                        bar_col = QtGui.QColor(255, 179, 64, 242)
                    else:
                        bar_col = QtGui.QColor(90, 200, 250, 230) if label == "I" else QtGui.QColor(192, 132, 252, 230)

                    painter.setPen(QtGui.QColor(244, 248, 255, 240))
                    painter.drawText(QtCore.QRectF(wm_rect.left() + 8.0, cy - 7.0, 16.0, 14.0), QtCore.Qt.AlignCenter, label)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QColor(255, 255, 255, 42))
                    painter.drawRoundedRect(QtCore.QRectF(bar_x, cy - bar_h / 2.0, bar_w, bar_h), 3.5, 3.5)
                    fw = max(0.0, min(bar_w, bar_w * val))
                    if fw > 0.5:
                        painter.setBrush(bar_col)
                        painter.drawRoundedRect(QtCore.QRectF(bar_x, cy - bar_h / 2.0, fw, bar_h), 3.5, 3.5)
                    tx = bar_x + bar_w * thresh
                    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 225), 1.4))
                    painter.drawLine(QtCore.QPointF(tx, cy - 5.5), QtCore.QPointF(tx, cy + 5.5))
                    val_text = "HOLD" if is_hold else f"{val:.2f}"
                    painter.setPen(bar_col if (is_hold or pinched) else QtGui.QColor(228, 236, 250, 228))
                    painter.drawText(QtCore.QRectF(bar_x + bar_w + 6.0, cy - 7.0, 44.0, 14.0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, val_text)
        elif not ws["face_detected"]:
            painter.setPen(QtGui.QColor(205, 214, 232, 200))
            painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "WINK  •  NO FACE")
        elif not ws["ok"]:
            painter.setPen(QtGui.QColor(255, 179, 64, 242))
            painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "WINK  •  NO BLENDSHAPES")
        else:
            close_t, open_t = ws["close"], ws["open"]
            l_val, r_val = ws["left"], ws["right"]
            rows = (("L", l_val, r_val, wm_rect.top() + 14.0), ("R", r_val, l_val, wm_rect.top() + 31.0))
            bar_x, bar_w, bar_h = wm_rect.left() + 26.0, 128.0, 7.0
            for label, val, other, cy in rows:
                valid_wink = (val >= close_t) and (other <= open_t)
                blocked = (val >= close_t) and (other > open_t)
                bar_col = (
                    QtGui.QColor(48, 209, 88, 248) if valid_wink
                    else (QtGui.QColor(255, 179, 64, 242) if blocked else QtGui.QColor(90, 200, 250, 230))
                )
                painter.setPen(QtGui.QColor(244, 248, 255, 240))
                painter.drawText(QtCore.QRectF(wm_rect.left() + 8.0, cy - 7.0, 16.0, 14.0), QtCore.Qt.AlignCenter, label)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(255, 255, 255, 42))
                painter.drawRoundedRect(QtCore.QRectF(bar_x, cy - bar_h / 2.0, bar_w, bar_h), 3.5, 3.5)
                fw = max(0.0, min(bar_w, bar_w * val))
                if fw > 0.5:
                    painter.setBrush(bar_col)
                    painter.drawRoundedRect(QtCore.QRectF(bar_x, cy - bar_h / 2.0, fw, bar_h), 3.5, 3.5)
                ox, cx_t = bar_x + bar_w * open_t, bar_x + bar_w * close_t
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 110), 1.0))
                painter.drawLine(QtCore.QPointF(ox, cy - 5.0), QtCore.QPointF(ox, cy + 5.0))
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 225), 1.4))
                painter.drawLine(QtCore.QPointF(cx_t, cy - 5.5), QtCore.QPointF(cx_t, cy + 5.5))
                painter.setPen(bar_col if (valid_wink or blocked) else QtGui.QColor(228, 236, 250, 228))
                painter.drawText(QtCore.QRectF(bar_x + bar_w + 6.0, cy - 7.0, 44.0, 14.0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, f"{val:.2f}")

        # Floating Top-Left Interactive Voice Commands Pill & Collapsible Context Menu
        vf = self.font()
        vf.setPointSize(7)
        vf.setWeight(QtGui.QFont.DemiBold)
        vfm = QtGui.QFontMetrics(vf)

        if self._voice_active:
            v_label = f'MIC  •  "{self._voice_last_cmd.upper()}"' if self._voice_last_cmd else "MIC  •  LISTENING"
            vw = min(max_hud_w, max(186.0, float(vfm.horizontalAdvance(v_label) + 86)))
        else:
            v_label = "VOICE COMMANDS"
            vw = min(max_hud_w, max(164.0, float(vfm.horizontalAdvance(v_label) + 58)))

        v_rect = QtCore.QRectF(rect.left() + 16.0, hud_rect.bottom() + 8.0, vw, 28.0)
        self._voice_pill_rect = v_rect

        pill_bg = QtGui.QColor(22, 33, 58, 224) if (self._voice_pill_hover or self._voice_menu_open) else QtGui.QColor(12, 19, 36, 198)
        pill_bd = QtGui.QColor(72, 245, 196, 165) if self._voice_active else (
            QtGui.QColor(176, 198, 255, 145) if (self._voice_pill_hover or self._voice_menu_open) else QtGui.QColor(255, 255, 255, 62)
        )
        painter.setBrush(pill_bg)
        painter.setPen(QtGui.QPen(pill_bd, 1.0))
        painter.drawRoundedRect(v_rect, 14.0, 14.0)

        if self._voice_active:
            # Pulsing green dot + 4 live audio level bars
            dot_c = QtCore.QPointF(v_rect.left() + 14.0, v_rect.center().y())
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(48, 209, 88, 245))
            painter.drawEllipse(dot_c, 3.8, 3.8)

            lvl = self._voice_level
            for bi, mult in enumerate((0.55, 1.0, 0.85, 0.60)):
                bh = max(3.5, min(14.0, 3.5 + 11.5 * lvl * mult))
                bx = v_rect.left() + 24.0 + bi * 5.0
                painter.setBrush(QtGui.QColor(72, 245, 196, 235) if lvl > 0.08 else QtGui.QColor(170, 190, 220, 110))
                painter.drawRoundedRect(QtCore.QRectF(bx, v_rect.center().y() - bh / 2.0, 3.0, bh), 1.5, 1.5)
            text_left = v_rect.left() + 47.0
        else:
            # Crisp subtle mic icon indicator
            mcx, mcy = v_rect.left() + 16.0, v_rect.center().y()
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(176, 198, 255, 225), 1.3, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            painter.drawRoundedRect(QtCore.QRectF(mcx - 2.2, mcy - 5.2, 4.4, 6.4), 2.2, 2.2)
            painter.drawArc(QtCore.QRectF(mcx - 4.4, mcy - 2.2, 8.8, 6.2), 180 * 16, 180 * 16)
            painter.drawLine(QtCore.QPointF(mcx, mcy + 4.0), QtCore.QPointF(mcx, mcy + 5.8))
            text_left = v_rect.left() + 28.0

        painter.setFont(vf)
        painter.setPen(QtGui.QColor(236, 246, 255, 244))
        text_w = max(40.0, v_rect.right() - text_left - 24.0)
        vt = vfm.elidedText(v_label, QtCore.Qt.ElideRight, int(text_w))
        painter.drawText(
            QtCore.QRectF(text_left, v_rect.top(), text_w, v_rect.height()),
            QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
            vt,
        )

        # Expand / collapse chevron on right side of pill
        chx, chy = v_rect.right() - 13.0, v_rect.center().y()
        painter.setPen(QtGui.QPen(QtGui.QColor(200, 216, 244, 220), 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        if self._voice_menu_open:
            painter.drawLine(QtCore.QPointF(chx - 3.5, chy + 1.5), QtCore.QPointF(chx, chy - 2.0))
            painter.drawLine(QtCore.QPointF(chx, chy - 2.0), QtCore.QPointF(chx + 3.5, chy + 1.5))
        else:
            painter.drawLine(QtCore.QPointF(chx - 3.5, chy - 1.5), QtCore.QPointF(chx, chy + 2.0))
            painter.drawLine(QtCore.QPointF(chx, chy + 2.0), QtCore.QPointF(chx + 3.5, chy - 1.5))

        # Collapsible Voice Commands Reference Context Menu Card
        if self._voice_menu_open:
            menu_w = min(296.0, rect.width() - 32.0)
            # Compute dynamic height from VOICE_COMMAND_GROUPS
            menu_h = 34.0  # top padding + footer
            for _gname, items in VOICE_COMMAND_GROUPS:
                menu_h += 22.0 + len(items) * 22.0 + 6.0
            menu_h = min(menu_h, max(160.0, rect.height() - (v_rect.bottom() + 92.0)))
            m_rect = QtCore.QRectF(rect.left() + 16.0, v_rect.bottom() + 6.0, menu_w, menu_h)
            self._voice_menu_rect = m_rect

            # Soft elevation shadow
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(0, 0, 0, 95))
            painter.drawRoundedRect(m_rect.translated(0, 4.0), 16.0, 16.0)

            # Translucent M3 Surface Container High card over viewport
            painter.setBrush(QtGui.QColor(15, 22, 40, 232))
            painter.setPen(QtGui.QPen(QtGui.QColor(176, 198, 255, 88), 1.0))
            painter.drawRoundedRect(m_rect, 16.0, 16.0)

            y_cur = m_rect.top() + 10.0
            sec_font = self.font()
            sec_font.setPointSize(7)
            sec_font.setWeight(QtGui.QFont.Bold)
            sec_font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.7)

            act_font = self.font()
            act_font.setPointSize(8)
            act_font.setWeight(QtGui.QFont.DemiBold)

            phr_font = self.font()
            phr_font.setPointSize(8)
            phr_font.setWeight(QtGui.QFont.Medium)

            for g_idx, (gname, items) in enumerate(VOICE_COMMAND_GROUPS):
                if g_idx > 0:
                    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 24), 1.0))
                    painter.drawLine(
                        QtCore.QPointF(m_rect.left() + 12.0, y_cur - 2.0),
                        QtCore.QPointF(m_rect.right() - 12.0, y_cur - 2.0),
                    )
                    y_cur += 4.0

                painter.setFont(sec_font)
                painter.setPen(QtGui.QColor(152, 174, 212, 220))
                painter.drawText(
                    QtCore.QRectF(m_rect.left() + 12.0, y_cur, menu_w - 24.0, 16.0),
                    QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                    gname,
                )
                y_cur += 19.0

                for action_label, phrases_txt, action_ids in items:
                    if y_cur + 22.0 > m_rect.bottom() - 24.0:
                        break
                    row_r = QtCore.QRectF(m_rect.left() + 8.0, y_cur, menu_w - 16.0, 20.0)
                    is_active_row = self._voice_active and (self._voice_last_action in action_ids)
                    if is_active_row:
                        painter.setPen(QtCore.Qt.NoPen)
                        painter.setBrush(QtGui.QColor(72, 245, 196, 42))
                        painter.drawRoundedRect(row_r, 6.0, 6.0)

                    painter.setFont(act_font)
                    painter.setPen(QtGui.QColor(125, 255, 215, 255) if is_active_row else QtGui.QColor(238, 244, 255, 240))
                    painter.drawText(
                        QtCore.QRectF(row_r.left() + 6.0, row_r.top(), 108.0, row_r.height()),
                        QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                        action_label,
                    )

                    painter.setFont(phr_font)
                    painter.setPen(QtGui.QColor(176, 198, 255, 238) if not is_active_row else QtGui.QColor(210, 255, 240, 255))
                    painter.drawText(
                        QtCore.QRectF(row_r.left() + 114.0, row_r.top(), row_r.width() - 120.0, row_r.height()),
                        QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                        phrases_txt,
                    )
                    y_cur += 22.0
                y_cur += 3.0

            # Footer hint inside menu
            foot_font = self.font()
            foot_font.setPointSize(7)
            painter.setFont(foot_font)
            painter.setPen(QtGui.QColor(148, 166, 200, 195))
            foot_txt = (
                "Mic Active  •  Right-click viewport or pill to hide"
                if self._voice_active
                else "Press V or click Voice below to enable mic"
            )
            painter.drawText(
                QtCore.QRectF(m_rect.left() + 12.0, m_rect.bottom() - 22.0, menu_w - 24.0, 18.0),
                QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                foot_txt,
            )
        else:
            self._voice_menu_rect = QtCore.QRectF()

        # Floating Top-Center Toast Pill (M3 Primary Container)
        if self._toast_opacity > 0.02 and self._toast_text:
            painter.save()
            painter.setOpacity(self._toast_opacity)
            t_font = self.font()
            t_font.setPointSize(9)
            t_font.setWeight(QtGui.QFont.DemiBold)
            tfm = QtGui.QFontMetrics(t_font)
            tw = min(rect.width() - 60, max(160, tfm.horizontalAdvance(self._toast_text) + 34))
            t_rect = QtCore.QRectF(rect.center().x() - tw / 2.0, rect.top() + 16, tw, 32)
            painter.setBrush(p.primary_container)
            painter.setPen(QtGui.QPen(p.primary, 1.0))
            painter.drawRoundedRect(t_rect, 16.0, 16.0)
            painter.setFont(t_font)
            painter.setPen(p.on_primary_container)
            painter.drawText(t_rect, QtCore.Qt.AlignCenter, self._toast_text)
            painter.restore()

        painter.restore()

        border = QtGui.QColor(p.outline_variant)
        border.setAlpha(170)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRoundedRect(rect, radius, radius)


class M3MetricTile(QtWidgets.QWidget):
    """Material 3 MetricTile (`Surface Container Highest`) matching our Figma `AirControl/MetricTile` component."""

    def __init__(self, title: str, initial_value: str = "--", parent=None):
        super().__init__(parent)
        self._title = title
        self._value = initial_value
        self._expanded = False
        self.setFixedHeight(58)
        self.setMinimumWidth(78)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def set_expanded(self, expanded: bool):
        expanded = bool(expanded)
        if expanded != self._expanded:
            self._expanded = expanded
            self.setFixedHeight(84 if expanded else 58)
            self.update()

    def sizeHint(self):
        return QtCore.QSize(112 if self._expanded else 96, 84 if self._expanded else 58)

    def set_value(self, value: str):
        self._value = value
        self.update()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        painter.setBrush(p.surface_highest)
        border = QtGui.QColor(p.outline_variant)
        border.setAlpha(155)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawRoundedRect(rect, 15.0 if self._expanded else 14.0, 15.0 if self._expanded else 14.0)

        pad_x = 12.0 if self._expanded else 10.0
        t_font = self.font()
        t_font.setPointSize(9 if self._expanded else 7)
        t_font.setWeight(QtGui.QFont.Medium)
        painter.setFont(t_font)
        painter.setPen(p.on_surface_variant)
        painter.drawText(
            QtCore.QRectF(rect.x() + pad_x, rect.y() + (10 if self._expanded else 7), rect.width() - pad_x * 2, 16),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            self._title.upper(),
        )

        v_font = self.font()
        v_font.setPointSize(16 if self._expanded else 11)
        v_font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(v_font)
        painter.setPen(p.on_surface)
        painter.drawText(
            QtCore.QRectF(
                rect.x() + pad_x,
                rect.y() + (34 if self._expanded else 25),
                rect.width() - pad_x * 2,
                38 if self._expanded else 26,
            ),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            self._value,
        )


class M3OutlinedDropdown(QtWidgets.QWidget):
    """Material 3 Outlined Text Field style dropdown with crisp floating top caption and zero clipping."""

    currentIndexChanged = QtCore.pyqtSignal(int)

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self._caption = caption
        self.setFixedHeight(45)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 4, 8, 3)
        lay.setSpacing(0)

        self.cap_lbl = QtWidgets.QLabel(caption)
        cf = self.cap_lbl.font()
        cf.setPointSize(7)
        cf.setWeight(QtGui.QFont.Medium)
        self.cap_lbl.setFont(cf)
        lay.addWidget(self.cap_lbl)

        self.combo = QtWidgets.QComboBox()
        self.combo.setFixedHeight(22)
        self.combo.currentIndexChanged.connect(self.currentIndexChanged.emit)
        lay.addWidget(self.combo)

    def apply_palette(self, p):
        fg = f"rgb({p.on_surface.red()},{p.on_surface.green()},{p.on_surface.blue()})"
        fgv = f"rgb({p.on_surface_variant.red()},{p.on_surface_variant.green()},{p.on_surface_variant.blue()})"
        pop_bg = f"rgb({p.surface_high.red()},{p.surface_high.green()},{p.surface_high.blue()})"
        sel_bg = f"rgb({p.primary.red()},{p.primary.green()},{p.primary.blue()})"
        sel_fg = f"rgb({p.on_primary.red()},{p.on_primary.green()},{p.on_primary.blue()})"
        bd = f"rgb({p.outline_variant.red()},{p.outline_variant.green()},{p.outline_variant.blue()})"
        self.cap_lbl.setStyleSheet(f"color: {fgv}; background: transparent;")
        self.combo.setStyleSheet(
            f"""
            QComboBox {{
                background: transparent;
                color: {fg};
                border: none;
                padding: 0px 18px 0px 0px;
                font-size: 9pt;
                font-weight: 500;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 18px;
                border: none;
            }}
            QComboBox::down-arrow {{
                image: none;
                border: none;
                width: 0px;
                height: 0px;
            }}
            QComboBox QAbstractItemView {{
                background: {pop_bg};
                color: {fg};
                border: 1px solid {bd};
                border-radius: 10px;
                selection-background-color: {sel_bg};
                selection-color: {sel_fg};
                padding: 4px;
            }}
            """
        )
        self.update()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(p.outline, 1.0))
        painter.drawRoundedRect(rect, 11.0, 11.0)

        # Clean M3 dropdown chevron on right side
        cx = rect.right() - 13.0
        cy = rect.center().y() + 5.0
        painter.setPen(QtGui.QPen(p.on_surface_variant, 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        painter.drawLine(QtCore.QPointF(cx - 3.6, cy - 1.8), QtCore.QPointF(cx, cy + 2.0))
        painter.drawLine(QtCore.QPointF(cx, cy + 2.0), QtCore.QPointF(cx + 3.6, cy - 1.8))


class AirControlWindow(QtWidgets.QWidget):
    """Air Control — Material 3 Expressive (`Blue DT` & `Blue LT`) desktop GUI synced with Figma."""

    hotkey_f7_signal = QtCore.pyqtSignal()

    def __init__(self, demo_mode: bool = False):
        super().__init__()
        self._demo_mode = demo_mode
        self._is_dark = True
        self._palette = DARK_PALETTE
        self._dwm_applied = False

        self.setWindowTitle("Air Control")
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.CustomizeWindowHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self._min_win_w = 1140
        self._min_win_h = 872
        self.setMinimumSize(self._min_win_w, self._min_win_h)
        self.resize(1360, 908)

        self._cameras = [0] if demo_mode else (probe_cameras(4) or [0])
        default_cam = 1 if 1 in self._cameras else self._cameras[0]
        self.engine = HeadTrackerEngine(
            camera_index=default_cam, resolution_preset=DEFAULT_RESOLUTION_PRESET
        )
        self.engine.frame_ready.connect(self._on_frame_ready)
        self.engine.status_changed.connect(self._on_status_changed)
        self.engine.supported_presets_ready.connect(self._on_supported_presets_ready)
        self.engine.failsafe_triggered.connect(self._on_failsafe_triggered)
        self.engine.blink_clicked.connect(self._on_blink_clicked)
        self.engine.pinch_clicked.connect(self._on_pinch_clicked)

        self.voice_engine = VoiceCommandEngine()
        self.voice_engine.command_detected.connect(self._on_voice_command)
        self.voice_engine.status_changed.connect(self._on_voice_status)
        self.voice_engine.level_changed.connect(self._on_voice_level)

        self.cursor_overlay = LiquidGlassCursorOverlay(radius=44)

        self._build_ui()
        self._apply_text_theme()

        self.hotkey_f7_signal.connect(self._toggle_mouse_control_hotkey)
        self._hotkey_registered = False
        if not demo_mode:
            try:
                keyboard.add_hotkey("f7", lambda: self.hotkey_f7_signal.emit())
                self._hotkey_registered = True
            except Exception:
                self._hotkey_registered = False

        if demo_mode:
            self._load_demo_scene("face")
        else:
            QtCore.QTimer.singleShot(250, self._start_tracking)

    def get_m3_palette(self):
        return self._palette

    def _apply_dwm_backdrop(self):
        hwnd = int(self.winId())
        enable_win11_liquid_glass(hwnd, is_dark=self._is_dark, enabled=True)
        self._dwm_applied = True

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_dwm_backdrop()
        self._update_responsive_layout()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.WindowStateChange:
            QtCore.QTimer.singleShot(0, self._apply_dwm_backdrop)
            QtCore.QTimer.singleShot(0, self._update_responsive_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_layout()

    def _update_responsive_layout(self):
        is_large = (
            self.isMaximized()
            or self.isFullScreen()
            or self.height() >= 960
            or self.width() >= 1600
        )
        target_w = min(540, max(424, int(self.width() * 0.26))) if is_large else 388

        if hasattr(self, "inspector_panel") and self.inspector_panel.width() != target_w:
            self.inspector_panel.setFixedWidth(target_w)

        if hasattr(self, "tile_yaw"):
            for tile in (self.tile_yaw, self.tile_pitch, self.tile_pos):
                tile.set_expanded(is_large)
            f = self.lbl_tel_header.font()
            f.setPointSize(9 if is_large else 8)
            self.lbl_tel_header.setFont(f)

    def nativeEvent(self, eventType, message):
        if sys.platform == "win32" and eventType == b"windows_generic_MSG":
            msg = ctypes.wintypes.MSG.from_address(int(message))

            if msg.message == WM_GETMINMAXINFO:
                mmi = _MINMAXINFO.from_address(msg.lParam)
                dpr = self.devicePixelRatioF()
                mmi.ptMinTrackSize.x = int(math.ceil(self._min_win_w * dpr))
                mmi.ptMinTrackSize.y = int(math.ceil(self._min_win_h * dpr))
                return True, 0

            if msg.message == WM_NCCALCSIZE and msg.wParam:
                if ctypes.windll.user32.IsZoomed(msg.hWnd):
                    params = _NCCALCSIZE_PARAMS.from_address(msg.lParam)
                    pad = ctypes.windll.user32.GetSystemMetrics(SM_CXPADDEDBORDER)
                    bx = ctypes.windll.user32.GetSystemMetrics(SM_CXSIZEFRAME) + pad
                    by = ctypes.windll.user32.GetSystemMetrics(SM_CYSIZEFRAME) + pad
                    params.rgrc[0].left += bx
                    params.rgrc[0].top += by
                    params.rgrc[0].right -= bx
                    params.rgrc[0].bottom -= by
                return True, 0

            if msg.message == WM_NCHITTEST:
                x_global = ctypes.c_short(msg.lParam & 0xFFFF).value
                y_global = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
                local_pos = self.mapFromGlobal(QtCore.QPoint(x_global, y_global))
                lx, ly = local_pos.x(), local_pos.y()
                w, h = self.width(), self.height()
                border = 8

                if not self.isMaximized() and not self.isFullScreen():
                    left = lx < border
                    right = lx >= w - border
                    top = ly < border
                    bottom = ly >= h - border
                    if top and left:
                        return True, HTTOPLEFT
                    if top and right:
                        return True, HTTOPRIGHT
                    if bottom and left:
                        return True, HTBOTTOMLEFT
                    if bottom and right:
                        return True, HTBOTTOMRIGHT
                    if left:
                        return True, HTLEFT
                    if right:
                        return True, HTRIGHT
                    if top:
                        return True, HTTOP
                    if bottom:
                        return True, HTBOTTOM

                if ly <= self.header.geometry().bottom():
                    child = self.childAt(local_pos)
                    drag_ok = {
                        None,
                        self.header,
                        self.brand_mark,
                        self.title_lbl,
                        self.subtitle_lbl,
                        self.status_chip,
                    }
                    if child in drag_ok:
                        return True, HTCAPTION

        return super().nativeEvent(eventType, message)

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # --- TOP MATERIAL 3 APP BAR ---
        self.header = M3SurfaceCard(radius=20.0, tone="container")
        self.header.setFixedHeight(58)
        h_layout = QtWidgets.QHBoxLayout(self.header)
        h_layout.setContentsMargins(16, 8, 12, 8)
        h_layout.setSpacing(12)

        self.brand_mark = BrandMarkWidget()
        h_layout.addWidget(self.brand_mark)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(0)
        self.title_lbl = QtWidgets.QLabel("Air Control")
        tf = self.title_lbl.font()
        tf.setPointSize(12)
        tf.setWeight(QtGui.QFont.DemiBold)
        self.title_lbl.setFont(tf)

        self.subtitle_lbl = QtWidgets.QLabel("Face Gaze • Wink Click")
        sf = self.subtitle_lbl.font()
        sf.setPointSize(8)
        self.subtitle_lbl.setFont(sf)

        title_col.addWidget(self.title_lbl)
        title_col.addWidget(self.subtitle_lbl)
        h_layout.addLayout(title_col)

        h_layout.addStretch(1)

        # Center M3 3-segment View Mode Segmented Button
        self.view_segment = M3SegmentedButton(["Camera + Cube", "Split View", "Mesh"])
        self.view_segment.setFixedWidth(416)
        self.view_segment.currentIndexChanged.connect(self._on_view_mode_changed)
        h_layout.addWidget(self.view_segment)

        h_layout.addStretch(1)

        # Right Status Chip + Dark/Light M3 Chip + Window Controls
        self.status_chip = M3StatusChip()
        h_layout.addWidget(self.status_chip)

        self.theme_btn = M3Button("Dark M3", variant="outlined")
        self.theme_btn.setFixedHeight(32)
        self.theme_btn.setMinimumWidth(82)
        self.theme_btn.setToolTip("Switch Dark M3 / Light M3")
        self.theme_btn.clicked.connect(self._toggle_theme)
        h_layout.addWidget(self.theme_btn)

        self.min_btn = M3Button("", variant="icon", icon_name="minimize")
        self.min_btn.setFixedSize(32, 32)
        self.min_btn.clicked.connect(self.showMinimized)

        self.fs_btn = M3Button("", variant="icon", icon_name="fullscreen")
        self.fs_btn.setFixedSize(32, 32)
        self.fs_btn.setToolTip("Toggle Fullscreen (F11)")
        self.fs_btn.clicked.connect(self._toggle_fullscreen)

        self.close_btn = M3Button("", variant="icon", icon_name="close")
        self.close_btn.setFixedSize(32, 32)
        self.close_btn.clicked.connect(self.close)

        h_layout.addWidget(self.min_btn)
        h_layout.addWidget(self.fs_btn)
        h_layout.addWidget(self.close_btn)

        root.addWidget(self.header)

        # --- MAIN TWO-COLUMN M3 WORKSPACE ---
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(14)

        self.viewport = M3SpatialViewport()
        self.viewport.retry_clicked.connect(self._start_tracking)

        self.track_btn = M3Button("Pause", variant="tonal")
        self.track_btn.setFixedHeight(38)
        self.track_btn.setMinimumWidth(86)
        self.track_btn.clicked.connect(self._toggle_tracking)

        self.mouse_btn = M3Button("Mouse F7", variant="tonal", active_variant="filled", checkable=True)
        self.mouse_btn.setFixedHeight(38)
        self.mouse_btn.setMinimumWidth(110)
        self.mouse_btn.toggled.connect(self._on_mouse_toggled)

        self.cal_btn = M3Button("Calibrate C", variant="outlined")
        self.cal_btn.setFixedHeight(38)
        self.cal_btn.setMinimumWidth(116)
        self.cal_btn.clicked.connect(self._calibrate_center)

        self.halo_btn = M3Button("Halo", variant="tonal", active_variant="filled", checkable=True)
        self.halo_btn.setFixedHeight(38)
        self.halo_btn.setMinimumWidth(74)
        self.halo_btn.toggled.connect(self._on_halo_toggled)

        self.voice_btn = M3Button("Voice", variant="tonal", active_variant="filled", icon_name="mic", checkable=True)
        self.voice_btn.setFixedHeight(38)
        self.voice_btn.setMinimumWidth(92)
        self.voice_btn.setToolTip(f"Offline Voice Commands (V)\n{VOICE_COMMANDS_HINT}")
        self.voice_btn.toggled.connect(self._on_voice_toggled)

        self.viewport.dock_layout.addWidget(self.track_btn)
        self.viewport.dock_layout.addWidget(self.mouse_btn)
        self.viewport.dock_layout.addWidget(self.cal_btn)
        self.viewport.dock_layout.addWidget(self.halo_btn)
        self.viewport.dock_layout.addWidget(self.voice_btn)

        body.addWidget(self.viewport, stretch=1)

        # RIGHT: M3 Inspector Panel (`Surface Container Low`)
        self.inspector_panel = M3SurfaceCard(radius=24.0, tone="low")
        self.inspector_panel.setFixedWidth(388)
        insp_lay = QtWidgets.QVBoxLayout(self.inspector_panel)
        insp_lay.setContentsMargins(12, 11, 12, 9)
        insp_lay.setSpacing(8)

        # Top Face Gaze | Hand Air M3 Segmented Button
        self.mode_segment = M3SegmentedButton(["Face Gaze", "Hand Air"])
        self.mode_segment.setFixedHeight(34)
        self.mode_segment.currentIndexChanged.connect(self._on_control_mode_changed)
        insp_lay.addWidget(self.mode_segment)

        # CARD 1: LIVE TELEMETRY (expands prominently in fullscreen!)
        self.telemetry_card = M3SurfaceCard(radius=18.0, tone="container")
        self.telemetry_card.setMinimumHeight(168)
        self.telemetry_card.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        tc_lay = QtWidgets.QVBoxLayout(self.telemetry_card)
        tc_lay.setContentsMargins(12, 10, 12, 11)
        tc_lay.setSpacing(9)

        self.lbl_tel_header = self._make_section_label("LIVE TELEMETRY")
        tc_lay.addWidget(self.lbl_tel_header)

        tiles_row = QtWidgets.QHBoxLayout()
        tiles_row.setSpacing(8)
        self.tile_yaw = M3MetricTile("Yaw", "0.0°")
        self.tile_pitch = M3MetricTile("Pitch", "0.0°")
        self.tile_pos = M3MetricTile("Cursor", f"{self.engine.center_x}, {self.engine.center_y}")
        tiles_row.addWidget(self.tile_yaw, stretch=2)
        tiles_row.addWidget(self.tile_pitch, stretch=2)
        tiles_row.addWidget(self.tile_pos, stretch=3)
        tc_lay.addLayout(tiles_row)

        self.minimap = GazeMiniMapWidget()
        tc_lay.addWidget(self.minimap, stretch=1)

        insp_lay.addWidget(self.telemetry_card, stretch=1)

        # CARD 2: SENSITIVITY & SMOOTHING (fixed height — zero squish)
        self.tuning_card = M3SurfaceCard(radius=18.0, tone="container")
        self.tuning_card.setFixedHeight(232)
        self.tuning_card.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        tu_lay = QtWidgets.QVBoxLayout(self.tuning_card)
        tu_lay.setContentsMargins(12, 9, 12, 8)
        tu_lay.setSpacing(2)

        self.lbl_tune_header = self._make_section_label("SENSITIVITY & SMOOTHING")
        tu_lay.addWidget(self.lbl_tune_header)

        self._slider_labels = []
        self._slider_values = []

        self.yaw_slider = self._add_slider_row(tu_lay, "Yaw Span", 5, 45, 20, "°", self._on_yaw_changed)
        self.pitch_slider = self._add_slider_row(tu_lay, "Pitch Span", 4, 30, 10, "°", self._on_pitch_changed)
        self.smooth_slider = self._add_slider_row(tu_lay, "1€ Smoothing", 1, 25, 8, " lvl", self._on_smooth_changed)
        self.deadzone_slider = self._add_slider_row(tu_lay, "Deadzone", 0, 30, 10, " px", self._on_deadzone_changed)
        self.deadzone_slider.setToolTip("Freezes tiny cursor jitter when holding still (0 px = off)")
        self.halo_slider = self._add_slider_row(tu_lay, "Cursor Halo", 24, 96, 44, " px", self._on_halo_radius_changed)

        insp_lay.addWidget(self.tuning_card)

        # CARD 3: CAMERA & OVERLAYS (fixed height — zero overlap/clipping)
        self.cam_card = M3SurfaceCard(radius=18.0, tone="container")
        self.cam_card.setFixedHeight(262)
        self.cam_card.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        cc_lay = QtWidgets.QVBoxLayout(self.cam_card)
        cc_lay.setContentsMargins(12, 8, 12, 8)
        cc_lay.setSpacing(5)

        cam_hdr_row = QtWidgets.QHBoxLayout()
        cam_hdr_row.setSpacing(6)
        self.lbl_cam_header = self._make_section_label("CAMERA & OVERLAYS")
        cam_hdr_row.addWidget(self.lbl_cam_header)
        cam_hdr_row.addStretch(1)

        self.cam_refresh_btn = M3Button("", variant="icon", icon_name="refresh")
        self.cam_refresh_btn.setFixedSize(24, 24)
        self.cam_refresh_btn.setToolTip("Rescan webcams")
        self.cam_refresh_btn.clicked.connect(self._refresh_cameras)
        cam_hdr_row.addWidget(self.cam_refresh_btn)

        self.reset_cal_btn = M3Button("", variant="icon", icon_name="reset")
        self.reset_cal_btn.setFixedSize(24, 24)
        self.reset_cal_btn.setToolTip("Reset calibration offset")
        self.reset_cal_btn.clicked.connect(self._reset_calibration)
        cam_hdr_row.addWidget(self.reset_cal_btn)
        cc_lay.addLayout(cam_hdr_row)

        # Side-by-side M3 Outlined Dropdowns matching Figma (Camera | Resolution)
        selectors_row = QtWidgets.QHBoxLayout()
        selectors_row.setSpacing(8)

        self.cam_dropdown = M3OutlinedDropdown("Camera")
        self._populate_cameras()
        self.cam_dropdown.currentIndexChanged.connect(self._on_camera_selected)
        selectors_row.addWidget(self.cam_dropdown, stretch=4)

        self.res_dropdown = M3OutlinedDropdown("Resolution")
        if self._demo_mode:
            demo_presets = [
                "4K (3840×2160) 30fps",
                "1440p (2560×1440) 30fps",
                "1080p (1920×1080) 60fps",
                "1080p (1920×1080) 30fps",
                "720p (1280×720) 60fps",
                "720p (1280×720) 30fps",
                "Auto (Camera Default)",
            ]
            self._populate_resolution_presets(demo_presets, DEFAULT_RESOLUTION_PRESET)
        else:
            self.res_dropdown.combo.addItem("Detecting…", DEFAULT_RESOLUTION_PRESET)
        self.res_dropdown.currentIndexChanged.connect(self._on_resolution_selected)
        selectors_row.addWidget(self.res_dropdown, stretch=5)
        cc_lay.addLayout(selectors_row)

        # Swappable Face Tracking Engine Dropdown (auto-shows active ONNX hardware tag)
        _, ort_tag = get_preferred_ort_providers()
        self.backend_dropdown = M3OutlinedDropdown(f"Tracking Engine ({ort_tag})")
        for bid, blabel in TRACKING_BACKENDS:
            self.backend_dropdown.combo.addItem(blabel, bid)
        default_be_idx = self.backend_dropdown.combo.findData(DEFAULT_BACKEND_ID)
        if default_be_idx >= 0:
            self.backend_dropdown.combo.setCurrentIndex(default_be_idx)
        self.backend_dropdown.currentIndexChanged.connect(self._on_backend_selected)
        cc_lay.addWidget(self.backend_dropdown)

        self._toggle_labels = []
        self.tog_cube = self._add_toggle_row(cc_lay, "3D Head Wireframe Cube", True, self._sync_overlays)
        self.tog_ray = self._add_toggle_row(cc_lay, "Gaze Direction Vector", True, self._sync_overlays)
        self.tog_mesh = self._add_toggle_row(cc_lay, "3D Triangulated Face Mesh", True, self._sync_overlays)
        self.tog_mirror = self._add_toggle_row(cc_lay, "Mirror Camera Preview", False, self._sync_overlays)

        insp_lay.addWidget(self.cam_card)

        self.hint_lbl = QtWidgets.QLabel("F7 Mouse  ·  C Calibrate  ·  V Voice  ·  F11 Full  ·  Q Quit")
        hf = self.hint_lbl.font()
        hf.setPointSize(8)
        self.hint_lbl.setFont(hf)
        self.hint_lbl.setAlignment(QtCore.Qt.AlignCenter)
        insp_lay.addWidget(self.hint_lbl)

        body.addWidget(self.inspector_panel)
        root.addLayout(body, stretch=1)

    def _make_section_label(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        f = lbl.font()
        f.setPointSize(8)
        f.setWeight(QtGui.QFont.Bold)
        f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.8)
        lbl.setFont(f)
        return lbl

    def _add_slider_row(self, parent_layout, title: str, min_v: int, max_v: int, init_v: int, suffix: str, callback):
        wrapper = QtWidgets.QVBoxLayout()
        wrapper.setSpacing(0)

        top = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel(title)
        lf = lbl.font()
        lf.setPointSize(8)
        lf.setWeight(QtGui.QFont.Medium)
        lbl.setFont(lf)

        val_lbl = QtWidgets.QLabel(f"{init_v}{suffix}")
        vf = val_lbl.font()
        vf.setPointSize(8)
        vf.setWeight(QtGui.QFont.DemiBold)
        val_lbl.setFont(vf)
        val_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        top.addWidget(lbl)
        top.addStretch(1)
        top.addWidget(val_lbl)
        wrapper.addLayout(top)

        slider = M3Slider(min_v, max_v, init_v, suffix)
        slider.valueChanged.connect(lambda v, vl=val_lbl, s=suffix: vl.setText(f"{v}{s}"))
        slider.valueChanged.connect(callback)
        wrapper.addWidget(slider)

        self._slider_labels.append(lbl)
        self._slider_values.append(val_lbl)
        parent_layout.addLayout(wrapper)
        return slider

    def _add_toggle_row(self, parent_layout, title: str, checked: bool, callback):
        row = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel(title)
        f = lbl.font()
        f.setPointSize(9)
        f.setWeight(QtGui.QFont.Medium)
        lbl.setFont(f)

        toggle = M3Switch(checked=checked)
        toggle.toggled.connect(callback)
        row.addWidget(lbl)
        row.addStretch(1)
        row.addWidget(toggle)
        self._toggle_labels.append(lbl)
        parent_layout.addLayout(row)
        return toggle

    def _populate_cameras(self):
        self.cam_dropdown.combo.blockSignals(True)
        self.cam_dropdown.combo.clear()
        for idx in self._cameras:
            self.cam_dropdown.combo.addItem(f"Camera {idx}", idx)
        default_cam = 1 if 1 in self._cameras else self._cameras[0]
        pos = self.cam_dropdown.combo.findData(default_cam)
        if pos >= 0:
            self.cam_dropdown.combo.setCurrentIndex(pos)
        self.cam_dropdown.combo.blockSignals(False)

    def _apply_text_theme(self):
        p = self._palette
        fg = f"rgb({p.on_surface.red()},{p.on_surface.green()},{p.on_surface.blue()})"
        fgv = f"rgb({p.on_surface_variant.red()},{p.on_surface_variant.green()},{p.on_surface_variant.blue()})"

        self.title_lbl.setStyleSheet(f"color: {fg}; background: transparent;")
        self.subtitle_lbl.setStyleSheet(f"color: {fgv}; background: transparent;")
        for sec in (self.lbl_tel_header, self.lbl_tune_header, self.lbl_cam_header):
            sec.setStyleSheet(f"color: {fgv}; background: transparent;")
        for lbl in self._slider_labels + self._toggle_labels:
            lbl.setStyleSheet(f"color: {fg}; background: transparent;")
        for val in self._slider_values:
            val.setStyleSheet(f"color: {fgv}; background: transparent;")
        self.hint_lbl.setStyleSheet(f"color: {fgv}; background: transparent;")

        self.cam_dropdown.apply_palette(p)
        self.res_dropdown.apply_palette(p)
        self.backend_dropdown.apply_palette(p)
        self.theme_btn.setText("Dark M3" if self._is_dark else "Light M3")

    # --- Actions & Callbacks ---
    def _toggle_theme(self):
        self._is_dark = not self._is_dark
        self._palette = DARK_PALETTE if self._is_dark else LIGHT_PALETTE
        self._apply_dwm_backdrop()
        self._apply_text_theme()
        self.viewport.show_toast("Dark M3 (Blue DT)" if self._is_dark else "Light M3 (Blue LT)", 1400)
        self.update()

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _start_tracking(self):
        if self.engine.isRunning():
            return
        cam_idx = self.cam_dropdown.combo.currentData()
        if cam_idx is not None:
            self.engine.set_camera_index(int(cam_idx))
        preset = self.res_dropdown.combo.currentData()
        if preset:
            self.engine.set_resolution_preset(preset)
        self.status_chip.set_status("Starting…", "amber")
        self.track_btn.setText("Pause")
        self.engine.start()

    def _toggle_tracking(self):
        if self.engine.isRunning():
            self.mouse_btn.setChecked(False)
            self.engine.stop_tracking()
            self.track_btn.setText("Start")
            self.viewport.set_empty_state(
                "Tracking Paused",
                "Press Start to resume 4K webcam Face & Hand tracking.",
                "Resume Camera",
            )
            self.status_chip.set_status("Paused", "amber")
        else:
            self._start_tracking()

    def _toggle_mouse_control_hotkey(self):
        self.mouse_btn.setChecked(not self.mouse_btn.isChecked())

    def _on_mouse_toggled(self, checked: bool):
        self.engine.set_mouse_control(checked)
        self.cursor_overlay.set_mouse_active(checked)
        self.viewport.show_toast(
            "Mouse Control Enabled (F7)" if checked else "Mouse Control Paused (F7)", 1600
        )

    def _on_failsafe_triggered(self):
        self.mouse_btn.setChecked(False)
        self.viewport.show_toast("Corner Failsafe — Mouse Control Paused", 2400)

    def _on_blink_clicked(self, button: str):
        label = "Left Click" if button == "left" else "Right Click"
        self.viewport.show_toast(f"{label} (Wink)", 900)

    def _on_pinch_clicked(self, event: str):
        if event == "left_down":
            self.viewport.show_toast("Left Hold (Pinch to Drag)", 900)
        elif event == "left_up":
            self.viewport.show_toast("Released", 600)
        elif event == "right":
            self.viewport.show_toast("Right Click (Pinch)", 900)

    def _on_control_mode_changed(self, idx: int):
        mode = "hand" if idx == 1 else "face"
        self.engine.set_control_mode(mode)
        if mode == "hand":
            self.subtitle_lbl.setText("Hand Air • Pinch Click & Drag")
            self.tile_yaw._title = "Hand X"
            self.tile_pitch._title = "Hand Y"
            self.viewport.show_toast("Hand Mode • Thumb+Index Drag, Thumb+Middle Right", 2200)
        else:
            self.subtitle_lbl.setText("Face Gaze • Wink Click")
            self.tile_yaw._title = "Yaw"
            self.tile_pitch._title = "Pitch"
            self.viewport.show_toast("Face Mode • Left/Right Wink to Click", 1800)
        self.tile_yaw.update()
        self.tile_pitch.update()
        if self._demo_mode:
            self._load_demo_scene(mode)

    def _calibrate_center(self):
        off_y, off_p = self.engine.calibrate()
        self.viewport.show_toast(f"Calibrated Center ({off_y:+.1f}°, {off_p:+.1f}°)", 1900)

    def _reset_calibration(self):
        self.engine.reset_calibration()
        self.viewport.show_toast("Calibration Reset", 1500)

    def _on_halo_toggled(self, checked: bool):
        if checked:
            self.cursor_overlay.set_radius(self.halo_slider.value())
            self.cursor_overlay.set_mouse_active(self.mouse_btn.isChecked())
            self.cursor_overlay.start()
            self.viewport.show_toast("Cursor Halo On", 1500)
        else:
            self.cursor_overlay.stop()
            self.viewport.show_toast("Cursor Halo Off", 1300)

    def _on_voice_toggled(self, checked: bool):
        if checked:
            if self._demo_mode:
                self.viewport.set_voice_state(True, level=0.45, last_cmd="left click")
                self.viewport.show_toast("Voice Control Active (Demo)", 1500)
                return
            ok, msg = self.voice_engine.is_available()
            if not ok:
                self.voice_btn.blockSignals(True)
                self.voice_btn.setChecked(False)
                self.voice_btn.blockSignals(False)
                self.viewport.set_voice_state(False)
                self.viewport.show_toast(msg, 3000)
                return
            self.viewport.set_voice_state(True, level=0.0, last_cmd="")
            self.viewport.show_toast('Voice On • Say "click", "right click", "scroll down"...', 2400)
            if not self.voice_engine.isRunning():
                self.voice_engine.start()
        else:
            if self.voice_engine.isRunning():
                self.voice_engine.stop_listening()
            self.viewport.set_voice_state(False)
            self.viewport.show_toast("Voice Control Off", 1300)

    def _on_voice_status(self, state: str, message: str):
        if state == "listening":
            self.viewport.set_voice_state(True)
        elif state == "error":
            self.voice_btn.blockSignals(True)
            self.voice_btn.setChecked(False)
            self.voice_btn.blockSignals(False)
            self.viewport.set_voice_state(False)
            self.viewport.show_toast(message, 3200)
        elif state == "stopped":
            self.viewport.set_voice_state(False)

    def _on_voice_level(self, level: float):
        if self.voice_btn.isChecked():
            self.viewport.set_voice_state(True, level=level)

    def _on_voice_command(self, action_id: str, label: str, phrase: str):
        self.viewport.set_voice_state(True, last_cmd=phrase, last_action=action_id)
        self.viewport.show_toast(f'Voice: {label} ("{phrase}")', 1200)
        if action_id == "calibrate":
            self._calibrate_center()
        elif action_id == "mouse_on":
            self.mouse_btn.setChecked(True)
        elif action_id == "mouse_off":
            self.mouse_btn.setChecked(False)
        else:
            self.engine.trigger_voice_action(action_id)

    def _on_view_mode_changed(self, idx: int):
        self.viewport.set_view_mode(idx)

    def _on_yaw_changed(self, val: int):
        self.engine.set_yaw_degrees(float(val))

    def _on_pitch_changed(self, val: int):
        self.engine.set_pitch_degrees(float(val))

    def _on_smooth_changed(self, val: int):
        self.engine.set_filter_length(val)

    def _on_deadzone_changed(self, val: int):
        self.engine.set_deadzone_px(val)

    def _on_halo_radius_changed(self, val: int):
        self.cursor_overlay.set_radius(val)

    def _sync_overlays(self):
        self.engine.set_overlay_options(
            show_cube=self.tog_cube.isChecked(),
            show_ray=self.tog_ray.isChecked(),
            show_landmarks=self.tog_mesh.isChecked(),
            mirror=self.tog_mirror.isChecked(),
        )

    @staticmethod
    def _short_resolution_label(label: str) -> str:
        return (
            label.replace(" (3840×2160)", "")
            .replace(" (2560×1440)", "")
            .replace(" (1920×1080)", "")
            .replace(" (1280×720)", "")
            .replace(" (640×480)", "")
            .replace(" (Camera Default)", "")
        )

    def _populate_resolution_presets(self, presets: list, active_preset: str):
        self.res_dropdown.combo.blockSignals(True)
        self.res_dropdown.combo.clear()
        for label in presets:
            self.res_dropdown.combo.addItem(self._short_resolution_label(label), label)
        idx = self.res_dropdown.combo.findData(active_preset)
        if idx >= 0:
            self.res_dropdown.combo.setCurrentIndex(idx)
        elif self.res_dropdown.combo.count() > 0:
            self.res_dropdown.combo.setCurrentIndex(0)
        self.res_dropdown.combo.blockSignals(False)

    def _on_supported_presets_ready(self, cam_idx: int, presets: list, active_preset: str):
        self._populate_resolution_presets(presets, active_preset)
        non_auto = [p for p in presets if "Auto" not in p]
        short_active = self._short_resolution_label(active_preset)
        self.viewport.show_toast(
            f"Camera {cam_idx}: {len(non_auto)} mode(s) detected • Active: {short_active}", 2000
        )

    def _on_camera_selected(self, idx: int):
        cam_idx = self.cam_dropdown.combo.currentData()
        if cam_idx is not None:
            self.engine.set_camera_index(int(cam_idx))
            self.viewport.show_toast(f"Switched to Camera {cam_idx} — probing modes…", 1600)

    def _on_resolution_selected(self, idx: int):
        preset = self.res_dropdown.combo.currentData()
        if preset:
            self.engine.set_resolution_preset(preset)
            self.viewport.show_toast(f"Capture Mode: {self._short_resolution_label(preset)}", 1700)

    def _on_backend_selected(self, idx: int):
        bid = self.backend_dropdown.combo.currentData()
        label = self.backend_dropdown.combo.currentText()
        if bid:
            self.engine.set_tracking_backend(bid)
            self.viewport.show_toast(f"Engine: {label} (Press C to center)", 1900)

    def _refresh_cameras(self):
        self.engine.clear_presets_cache()
        found = probe_cameras(4) or [0]
        self._cameras = found
        self._populate_cameras()
        self.viewport.show_toast(f"Detected {len(found)} camera(s)", 1500)

    def _on_status_changed(self, state: str, message: str):
        if state == "running":
            self.status_chip.set_status("Live • Searching", "cyan")
            self.track_btn.setText("Pause")
        elif state == "hand_error":
            self.status_chip.set_status("Hand Model Error", "coral")
            self.viewport.show_toast(message, 2800)
        elif state == "backend_error":
            self.viewport.show_toast(message, 3200)
        elif state == "error":
            self.status_chip.set_status("Camera Error", "coral")
            self.track_btn.setText("Start")
            self.viewport.set_empty_state("Webcam Unavailable", message, "Retry Camera")
        else:
            self.status_chip.set_status("Paused", "amber")

    def _on_frame_ready(self, cam_rgb: np.ndarray, mesh_rgb: np.ndarray, tel: dict):
        fps = tel.get("fps", 0.0)
        cam_idx = tel.get("camera_index", 0)
        fw, fh = tel.get("frame_w", 0), tel.get("frame_h", 0)
        mode = tel.get("mode", "face")
        face_ok = tel.get("face_detected", False)
        hand_ok = tel.get("hand_detected", False)
        mouse_on = self.mouse_btn.isChecked()

        if mouse_on:
            if tel.get("click_frozen"):
                mode_tag = "CLICK HOLD"
            elif tel.get("cursor_locked"):
                mode_tag = "STILL LOCK"
            else:
                mode_tag = "MOUSE ON"
        else:
            mode_tag = "HAND" if mode == "hand" else "TRACKING"
        res_tag = "4K" if fw >= 3800 else ("1440p" if fw >= 2500 else (f"{fw}×{fh}" if fw > 0 else "LIVE"))
        be_tag = ""
        if mode == "face":
            bt = tel.get("backend_tag", "")
            bp = tel.get("backend_provider", "CPU")
            bms = tel.get("backend_ms", 0.0)
            if bt:
                be_tag = f" • {bt} {bp} {bms:.0f}ms"
        hud = f"CAM {cam_idx} • {res_tag} • {fps:.0f} FPS{be_tag} • {mode_tag}"
        self.viewport.set_wink_status(
            left_blink=tel.get("left_blink", 0.0),
            right_blink=tel.get("right_blink", 0.0),
            blendshapes_ok=tel.get("blendshapes_ok", False),
            close_threshold=tel.get("wink_close", 0.55),
            open_threshold=tel.get("wink_open", 0.35),
            candidate=tel.get("wink_candidate"),
            face_detected=face_ok,
            mode=mode,
            hand_detected=hand_ok,
            hand_model_ok=tel.get("hand_model_ok", True),
            index_pinch=tel.get("index_pinch_score", 0.0),
            middle_pinch=tel.get("middle_pinch_score", 0.0),
            pinch_threshold=tel.get("pinch_threshold_score", 0.66),
            pinch_candidate=tel.get("pinch_candidate"),
            left_drag_active=tel.get("left_drag_active", False),
        )
        self.viewport.set_frames(cam_rgb, mesh_rgb, hud)

        if mode == "hand":
            if hand_ok:
                self.status_chip.set_status(f"Hand Locked • {fps:.0f} FPS", "mint" if mouse_on else "blue")
                self.tile_yaw.set_value(f"{tel['norm_x'] * 100:.0f}%")
                self.tile_pitch.set_value(f"{tel['norm_y'] * 100:.0f}%")
                self.tile_pos.set_value(f"{tel['screen_x']}, {tel['screen_y']}")
                self.minimap.update_gaze(
                    tel["norm_x"], tel["norm_y"], True,
                    screen_x=tel["screen_x"], screen_y=tel["screen_y"],
                    monitor_w=tel["monitor_w"], monitor_h=tel["monitor_h"],
                    yaw=tel["yaw"], pitch=tel["pitch"],
                )
            else:
                self.status_chip.set_status(f"Searching Hand • {fps:.0f} FPS", "amber")
                self.minimap.update_gaze(0.5, 0.5, False, monitor_w=tel["monitor_w"], monitor_h=tel["monitor_h"])
        elif face_ok:
            self.status_chip.set_status(f"Face Locked • {fps:.0f} FPS", "mint" if mouse_on else "blue")
            self.tile_yaw.set_value(f"{tel['yaw']:+.1f}°")
            self.tile_pitch.set_value(f"{tel['pitch']:+.1f}°")
            self.tile_pos.set_value(f"{tel['screen_x']}, {tel['screen_y']}")
            self.minimap.update_gaze(
                tel["norm_x"], tel["norm_y"], True,
                screen_x=tel["screen_x"], screen_y=tel["screen_y"],
                monitor_w=tel["monitor_w"], monitor_h=tel["monitor_h"],
                yaw=tel["yaw"], pitch=tel["pitch"],
            )
        else:
            self.status_chip.set_status(f"Searching • {fps:.0f} FPS", "amber")
            self.minimap.update_gaze(0.5, 0.5, False, monitor_w=tel["monitor_w"], monitor_h=tel["monitor_h"])

    def _load_demo_scene(self, mode: str = "face"):
        h, w = 540, 960
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[:, :, 0] = 14 + 18 * (1 - yy / h) + 32 * np.exp(-(((xx - w * 0.5) / 270) ** 2 + ((yy - h * 0.45) / 215) ** 2))
        bg[:, :, 1] = 20 + 26 * (1 - yy / h) + 50 * np.exp(-(((xx - w * 0.5) / 270) ** 2 + ((yy - h * 0.45) / 215) ** 2))
        bg[:, :, 2] = 38 + 42 * (1 - yy / h) + 92 * np.exp(-(((xx - w * 0.5) / 270) ** 2 + ((yy - h * 0.45) / 215) ** 2))
        cam = np.clip(bg, 0, 255).astype(np.uint8)
        mesh = np.full((h, w, 3), (14, 19, 32), dtype=np.uint8)

        cx, cy = w // 2, int(h * 0.48)
        self.mouse_btn.blockSignals(True)
        self.mouse_btn.setChecked(True)
        self.mouse_btn.blockSignals(False)

        if mode == "hand":
            pts = [
                (cx, cy + 122),
                (cx - 46, cy + 88), (cx - 72, cy + 44), (cx - 56, cy - 2), (cx - 24, cy - 22),
                (cx - 34, cy + 28), (cx - 32, cy - 24), (cx - 26, cy - 46), (cx - 22, cy - 24),
                (cx - 4, cy + 22), (cx - 2, cy - 50), (cx + 2, cy - 92), (cx + 6, cy - 126),
                (cx + 26, cy + 32), (cx + 38, cy - 34), (cx + 46, cy - 72), (cx + 52, cy - 102),
                (cx + 52, cy + 50), (cx + 72, cy + 2), (cx + 84, cy - 28), (cx + 94, cy - 52),
            ]
            conns = [
                (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
            ]
            for a, b in conns:
                cv2.line(cam, pts[a], pts[b], (90, 200, 250), 2, cv2.LINE_AA)
                cv2.line(mesh, pts[a], pts[b], (110, 195, 255), 2, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                r = 6 if idx in (4, 8, 12) else 3
                c = (255, 255, 255) if idx in (4, 8, 12) else (140, 220, 255)
                cv2.circle(cam, pt, r, c, -1, cv2.LINE_AA)
                cv2.circle(mesh, pt, r, c, -1, cv2.LINE_AA)
            cv2.line(cam, pts[4], pts[8], (48, 209, 88), 4, cv2.LINE_AA)
            cv2.line(cam, pts[4], pts[12], (192, 132, 252), 2, cv2.LINE_AA)
            palm = (cx + 4, cy + 55)
            cv2.circle(cam, palm, 14, (48, 209, 88), 3, cv2.LINE_AA)
            cv2.circle(cam, palm, 4, (235, 255, 250), -1, cv2.LINE_AA)

            self.viewport.set_wink_status(
                0.0, 0.0, True, mode="hand", hand_detected=True,
                index_pinch=0.82, middle_pinch=0.26, pinch_threshold=0.66, left_drag_active=True,
            )
            self.viewport.set_frames(cam, mesh, "CAM 0  •  3840×2160  •  30 FPS  •  MOUSE ACTIVE")
            self.status_chip.set_status("Hand Locked • 30 FPS", "mint")
            self.tile_yaw._title = "Hand X"
            self.tile_pitch._title = "Hand Y"
            self.tile_yaw.set_value("66%")
            self.tile_pitch.set_value("36%")
            self.tile_pos.set_value("2284, 518")
        else:
            # Triangulated wireframe demo mesh + dual iris gaze arrows
            rings = [
                [(int(cx + math.cos(2 * math.pi * k / 24) * rx), int(cy + math.sin(2 * math.pi * k / 24) * ry)) for k in range(24)]
                for rx, ry in ((96, 124), (66, 86), (34, 46))
            ]
            for r_idx, ring in enumerate(rings):
                for k in range(24):
                    p_a = ring[k]
                    p_b = ring[(k + 1) % 24]
                    col = (145, 222, 255) if r_idx == 0 else (76, 152, 232)
                    cv2.line(cam, p_a, p_b, col, 1, cv2.LINE_AA)
                    cv2.line(mesh, p_a, p_b, col, 1, cv2.LINE_AA)
                    if r_idx + 1 < len(rings):
                        cv2.line(cam, p_a, rings[r_idx + 1][k], (62, 134, 212), 1, cv2.LINE_AA)
                        cv2.line(cam, p_a, rings[r_idx + 1][(k + 1) % 24], (52, 118, 196), 1, cv2.LINE_AA)
                        cv2.line(mesh, p_a, rings[r_idx + 1][k], (62, 134, 212), 1, cv2.LINE_AA)
                        cv2.line(mesh, p_a, rings[r_idx + 1][(k + 1) % 24], (52, 118, 196), 1, cv2.LINE_AA)
            for ex in (cx - 34, cx + 34):
                ey = cy - 22
                cv2.circle(cam, (ex, ey), 9, (72, 245, 196), 1, cv2.LINE_AA)
                cv2.circle(cam, (ex, ey), 3, (230, 255, 245), -1, cv2.LINE_AA)
                cv2.arrowedLine(cam, (ex, ey), (ex + 32, ey - 10), (72, 245, 196), 2, cv2.LINE_AA, tipLength=0.28)
            front = [(cx - 108, cy - 128), (cx + 108, cy - 128), (cx + 108, cy + 128), (cx - 108, cy + 128)]
            back = [(cx - 82, cy - 106), (cx + 134, cy - 106), (cx + 134, cy + 150), (cx - 82, cy + 150)]
            for i in range(4):
                cv2.line(cam, front[i], front[(i + 1) % 4], (90, 200, 250), 2, cv2.LINE_AA)
                cv2.line(cam, back[i], back[(i + 1) % 4], (70, 155, 235), 2, cv2.LINE_AA)
                cv2.line(cam, front[i], back[i], (90, 200, 250), 2, cv2.LINE_AA)
                cv2.line(mesh, front[i], front[(i + 1) % 4], (120, 195, 255), 1, cv2.LINE_AA)
            ray_end = (cx + 118, cy - 42)
            cv2.line(cam, (cx, cy), ray_end, (72, 245, 196), 3, cv2.LINE_AA)
            cv2.circle(cam, ray_end, 6, (235, 255, 250), -1, cv2.LINE_AA)

            self.viewport.set_wink_status(0.14, 0.68, True, face_detected=True, mode="face")
            self.viewport.set_voice_state(True, level=0.58, last_cmd="right click", last_action="right_click")
            self.viewport.set_voice_menu_open(True)
            self.voice_btn.blockSignals(True)
            self.voice_btn.setChecked(True)
            self.voice_btn.blockSignals(False)
            self.viewport.set_frames(cam, mesh, "CAM 0 • 4K • 30 FPS • IRIS+3D CPU 9ms • MOUSE ON")
            self.status_chip.set_status("Face Locked • 30 FPS", "mint")
            self.tile_yaw._title = "Yaw"
            self.tile_pitch._title = "Pitch"
            self.tile_yaw.set_value("+6.4°")
            self.tile_pitch.set_value("+2.8°")
            self.tile_pos.set_value("2284, 518")

        for gx, gy in ((0.48, 0.50), (0.52, 0.47), (0.57, 0.43), (0.62, 0.39), (0.66, 0.36)):
            self.minimap.update_gaze(
                gx, gy, True,
                screen_x=2284, screen_y=518,
                monitor_w=self.engine.monitor_width, monitor_h=self.engine.monitor_height,
                yaw=6.4, pitch=2.8,
            )

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_C:
            self._calibrate_center()
        elif event.key() == QtCore.Qt.Key_V:
            self.voice_btn.setChecked(not self.voice_btn.isChecked())
        elif event.key() == QtCore.Qt.Key_F11:
            self._toggle_fullscreen()
        elif event.key() in (QtCore.Qt.Key_Q, QtCore.Qt.Key_Escape):
            if self.isFullScreen() and event.key() == QtCore.Qt.Key_Escape:
                self.showNormal()
            else:
                self.close()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        painter.setCompositionMode(QtGui.QPainter.CompositionMode_Clear)
        painter.fillRect(self.rect(), QtCore.Qt.transparent)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)

        # Material 3 Blue DT / Blue LT surface glaze over live Windows 11 DWM Acrylic
        painter.fillRect(self.rect(), self._palette.surface)

        rim_rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        border = QtGui.QColor(self._palette.outline_variant)
        border.setAlpha(175)
        painter.setPen(QtGui.QPen(border, 1.1))
        painter.setBrush(QtCore.Qt.NoBrush)
        radius = 0.0 if (self.isMaximized() or self.isFullScreen()) else 8.0
        painter.drawRoundedRect(rim_rect, radius, radius)

    def closeEvent(self, event):
        if self._hotkey_registered:
            try:
                keyboard.remove_hotkey("f7")
            except Exception:
                pass
        self.cursor_overlay.stop()
        if self.voice_engine.isRunning():
            self.voice_engine.stop_listening()
        if self.engine.isRunning():
            self.engine.stop_tracking()
        event.accept()


def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Air Control")

    # Prefer Roboto (matching Material 3 Figma kit), fallback cleanly to Segoe UI Variable
    font = QtGui.QFont("Roboto", 10)
    if not QtGui.QFontInfo(font).exactMatch():
        font = QtGui.QFont("Segoe UI Variable Text", 10)
    if not QtGui.QFontInfo(font).exactMatch():
        font = QtGui.QFont("Segoe UI", 10)
    app.setFont(font)

    demo_mode = "--demo" in sys.argv
    win = AirControlWindow(demo_mode=demo_mode)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
