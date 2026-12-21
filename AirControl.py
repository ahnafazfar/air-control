import ctypes
import ctypes.wintypes
import math
import sys

import cv2
import keyboard
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from liquid_glass import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    GazeMiniMapWidget,
    LiquidGlassButton,
    LiquidGlassCursorOverlay,
    LiquidGlassPanel,
    LiquidGlassSegmentedControl,
    LiquidGlassSlider,
    LiquidGlassToggle,
    draw_liquid_glass_surface,
    enable_win11_liquid_glass,
)
from tracker_engine import (
    DEFAULT_RESOLUTION_PRESET,
    RESOLUTION_PRESETS,
    HeadTrackerEngine,
    probe_cameras,
)

# Win32 native frameless constants (keeps WS_EX_LAYERED=False for real Windows 11 DWM Acrylic)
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


class StatusBadgePill(QtWidgets.QWidget):
    """Floating Liquid Glass status badge with glowing indicator dot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = "Ready"
        self._color_key = "cyan"
        self.setFixedHeight(32)
        self.setMinimumWidth(148)

    def set_status(self, text: str, color_key: str = "cyan"):
        self._text = text
        self._color_key = color_key
        fm = QtGui.QFontMetrics(self.font())
        self.setMinimumWidth(max(132, fm.horizontalAdvance(text) + 46))
        self.update()

    def paintEvent(self, event):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        draw_liquid_glass_surface(
            painter,
            rect,
            radius=rect.height() / 2.0,
            palette=palette,
            border_width=1.1,
            draw_shadow=False,
        )

        dot_map = {
            "mint": palette.accent_mint,
            "blue": palette.accent_blue,
            "cyan": palette.accent_cyan,
            "amber": palette.accent_amber,
            "coral": palette.accent_coral,
        }
        dot_col = dot_map.get(self._color_key, palette.accent_cyan)

        cx = rect.left() + 16.0
        cy = rect.center().y()
        glow = QtGui.QColor(dot_col)
        glow.setAlpha(95)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QtCore.QPointF(cx, cy), 6.5, 6.5)
        painter.setBrush(dot_col)
        painter.drawEllipse(QtCore.QPointF(cx, cy), 3.8, 3.8)

        font = self.font()
        font.setPointSize(9)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        painter.setPen(palette.text_primary)
        text_rect = QtCore.QRectF(cx + 12.0, rect.y(), rect.width() - 34.0, rect.height())
        painter.drawText(text_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self._text)


class BrandMarkWidget(QtWidgets.QWidget):
    """Luminous iOS 26 glass emblem for Air Control."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(34, 34)

    def paintEvent(self, event):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, palette.accent_cyan)
        grad.setColorAt(0.55, palette.accent_blue)
        grad.setColorAt(1.0, palette.accent_violet)

        painter.setBrush(grad)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 215), 1.2))
        painter.drawRoundedRect(rect, 10.0, 10.0)

        gloss = QtGui.QLinearGradient(rect.topLeft(), QtCore.QPointF(rect.left(), rect.center().y()))
        gloss.setColorAt(0.0, QtGui.QColor(255, 255, 255, 120))
        gloss.setColorAt(1.0, QtGui.QColor(255, 255, 255, 0))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(gloss)
        painter.drawRoundedRect(rect.adjusted(1.5, 1.5, -1.5, -rect.height() * 0.48), 8.5, 8.5)

        c = rect.center()
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 240), 1.8))
        painter.drawEllipse(c, 7.5, 7.5)
        painter.setBrush(QtGui.QColor(255, 255, 255, 250))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(c, 2.6, 2.6)


class LiquidVideoViewport(QtWidgets.QWidget):
    """
    Translucent glass-framed viewport with real-time OpenCV frosted refraction behind
    the floating control dock and live HUD pills.
    """

    retry_clicked = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cam_frame = None
        self._mesh_frame = None
        self._live_blur_pm = None
        self._view_mode = 0  # 0: Camera+Cube, 1: Split, 2: Face Mesh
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
        self._empty_title = "Camera Standby"
        self._empty_subtitle = "Start Air Control to activate 4K spatial head tracking."
        self._show_empty = True

        self._toast_timer = QtCore.QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._fade_out_toast)

        self._toast_anim = QtCore.QVariantAnimation(self)
        self._toast_anim.setDuration(260)
        self._toast_anim.valueChanged.connect(self._on_toast_anim)

        # Floating bottom dock refracts the live blurred video underneath
        self.dock = LiquidGlassPanel(radius=24.0, draw_shadow=True, parent=self)
        self.dock_layout = QtWidgets.QHBoxLayout(self.dock)
        self.dock_layout.setContentsMargins(10, 8, 10, 8)
        self.dock_layout.setSpacing(8)

        self.retry_btn = LiquidGlassButton("Start Camera", icon_name="play", accent="blue", radius=20.0, parent=self)
        self.retry_btn.setFixedSize(164, 42)
        self.retry_btn.clicked.connect(self.retry_clicked.emit)

        self.setMinimumSize(580, 440)

    def get_live_video_blur(self):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE
        return palette, self._live_blur_pm

    def _on_toast_anim(self, val):
        self._toast_opacity = float(val)
        self.update()

    def show_toast(self, message: str, duration_ms: int = 2100):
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
        self._update_live_blur()
        self.update()
        self.dock.update()

    def set_frames(self, cam_rgb: np.ndarray, mesh_rgb: np.ndarray, hud_text: str):
        self._cam_frame = cam_rgb
        self._mesh_frame = mesh_rgb
        self._hud_label = hud_text
        self._show_empty = False
        self.retry_btn.hide()
        self._update_live_blur()
        self.update()
        self.dock.update()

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
        self._live_blur_pm = None
        self.retry_btn.setText(button_label)
        self.retry_btn.show()
        self._position_overlays()
        self.update()
        self.dock.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_overlays()
        self._update_live_blur()

    def _position_overlays(self):
        self.dock.adjustSize()
        dock_w = min(self.width() - 36, max(510, self.dock.sizeHint().width() + 10))
        dock_h = 58
        self.dock.setGeometry(
            (self.width() - dock_w) // 2,
            self.height() - dock_h - 18,
            dock_w,
            dock_h,
        )
        self.retry_btn.move(
            (self.width() - self.retry_btn.width()) // 2,
            (self.height() // 2) + 26,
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
        divider = np.full((h, 4, 3), (90, 195, 250), dtype=np.uint8)
        return np.hstack([self._cam_frame, divider, mesh_resized])

    def _update_live_blur(self):
        """Create a fast blurred video layer matching viewport size so the floating dock truly refracts live video."""
        frame = self._compose_display_frame()
        if frame is None or self.width() < 20 or self.height() < 20:
            self._live_blur_pm = None
            return
        # Fast tiny blur then smooth upscale to widget bounds (<1ms even for 4K)
        tiny = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(tiny, (0, 0), sigmaX=7.5, sigmaY=7.5)
        pm = _numpy_rgb_to_pixmap(blurred)
        self._live_blur_pm = pm.scaled(
            self.width(), self.height(), QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation
        )

    def paintEvent(self, event):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

        outer = QtCore.QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        radius = 24.0

        draw_liquid_glass_surface(
            painter,
            outer,
            radius=radius,
            palette=palette,
            draw_shadow=True,
        )

        inner = outer.adjusted(6.0, 6.0, -6.0, -6.0)
        inner_r = 19.0
        clip_path = QtGui.QPainterPath()
        clip_path.addRoundedRect(inner, inner_r, inner_r)

        painter.save()
        painter.setClipPath(clip_path)

        # Translucent dark glass well so live desktop blur still softly breathes through when standby/letterboxed
        bg_grad = QtGui.QLinearGradient(inner.topLeft(), inner.bottomRight())
        bg_grad.setColorAt(0.0, QtGui.QColor(8, 13, 25, 165))
        bg_grad.setColorAt(1.0, QtGui.QColor(14, 21, 38, 180))
        painter.fillRect(inner, bg_grad)

        frame_rgb = self._compose_display_frame()
        if frame_rgb is not None and not self._show_empty:
            pm = _numpy_rgb_to_pixmap(frame_rgb)
            scaled = pm.scaled(
                int(inner.width()),
                int(inner.height()),
                QtCore.Qt.KeepAspectRatioByExpanding if self._view_mode != 1 else QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            px = inner.center().x() - scaled.width() / 2.0
            py = inner.center().y() - scaled.height() / 2.0
            painter.drawPixmap(int(px), int(py), scaled)

            vig = QtGui.QLinearGradient(
                QtCore.QPointF(inner.left(), inner.bottom() - 120),
                QtCore.QPointF(inner.left(), inner.bottom()),
            )
            vig.setColorAt(0.0, QtGui.QColor(6, 10, 20, 0))
            vig.setColorAt(1.0, QtGui.QColor(6, 10, 20, 140))
            painter.fillRect(
                QtCore.QRectF(inner.left(), inner.bottom() - 120, inner.width(), 120), vig
            )
        else:
            c = QtCore.QPointF(inner.center().x(), inner.center().y() - 34)
            for rr, alpha in ((110, 24), (74, 36), (42, 54)):
                painter.setPen(QtGui.QPen(QtGui.QColor(135, 215, 255, alpha), 1.2))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawEllipse(c, rr, rr)

            title_font = self.font()
            title_font.setPointSize(14)
            title_font.setWeight(QtGui.QFont.DemiBold)
            painter.setFont(title_font)
            painter.setPen(QtGui.QColor(246, 250, 255, 245))
            painter.drawText(
                QtCore.QRectF(inner.left() + 24, inner.center().y() - 48, inner.width() - 48, 30),
                QtCore.Qt.AlignCenter,
                self._empty_title,
            )

            sub_font = self.font()
            sub_font.setPointSize(9)
            painter.setFont(sub_font)
            painter.setPen(QtGui.QColor(210, 228, 252, 190))
            painter.drawText(
                QtCore.QRectF(inner.left() + 40, inner.center().y() - 16, inner.width() - 80, 28),
                QtCore.Qt.AlignCenter,
                self._empty_subtitle,
            )

        # Floating top-left HUD glass pill (refracts live blurred video!)
        hud_font = self.font()
        hud_font.setPointSize(8)
        hud_font.setWeight(QtGui.QFont.DemiBold)
        fm = QtGui.QFontMetrics(hud_font)
        hud_w = max(145, fm.horizontalAdvance(self._hud_label) + 32)
        hud_rect = QtCore.QRectF(inner.left() + 14, inner.top() + 14, hud_w, 28)
        draw_liquid_glass_surface(
            painter,
            hud_rect,
            radius=14.0,
            palette=DARK_PALETTE,
            backdrop_pixmap=self._live_blur_pm,
            backdrop_offset=QtCore.QPoint(0, 0),
            tint_color=QtGui.QColor(10, 16, 30, 105),
            border_width=1.0,
            draw_shadow=False,
        )
        painter.setFont(hud_font)
        painter.setPen(QtGui.QColor(244, 249, 255, 242))
        painter.drawText(hud_rect, QtCore.Qt.AlignCenter, self._hud_label)

        # Floating top-right live Wink / Pinch Meter pill
        ws = self._wink_state
        wm_w, wm_h = 204.0, 44.0
        wm_rect = QtCore.QRectF(inner.right() - wm_w - 14.0, inner.top() + 14.0, wm_w, wm_h)
        draw_liquid_glass_surface(
            painter,
            wm_rect,
            radius=14.0,
            palette=DARK_PALETTE,
            backdrop_pixmap=self._live_blur_pm,
            backdrop_offset=QtCore.QPoint(0, 0),
            tint_color=QtGui.QColor(10, 16, 30, 118),
            border_width=1.0,
            draw_shadow=False,
        )
        wm_font = self.font()
        wm_font.setPointSize(7)
        wm_font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(wm_font)

        if ws.get("mode") == "hand":
            if not ws.get("hand_model_ok", True):
                painter.setPen(QtGui.QColor(255, 179, 64, 240))
                painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "HAND  •  MODEL MISSING")
            elif not ws.get("hand_detected"):
                painter.setPen(QtGui.QColor(210, 224, 245, 190))
                painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "PINCH  •  NO HAND")
            else:
                thresh = ws["pinch_threshold"]
                i_val = ws["index_pinch"]
                m_val = ws["middle_pinch"]
                dragging = ws.get("left_drag_active", False)
                rows = (
                    ("I", i_val, m_val, wm_rect.top() + 13.0),
                    ("M", m_val, i_val, wm_rect.top() + 30.0),
                )
                bar_x = wm_rect.left() + 26.0
                bar_w = 122.0
                bar_h = 7.0
                for label, val, other, cy in rows:
                    is_hold = dragging and label == "I"
                    pinched = val >= thresh
                    both_pinched = pinched and (other >= thresh) and not dragging
                    if is_hold or (pinched and not both_pinched and not dragging):
                        bar_col = QtGui.QColor(48, 209, 88, 245)  # green = click / holding!
                    elif both_pinched:
                        bar_col = QtGui.QColor(255, 179, 64, 240)  # amber = fist ignored
                    else:
                        bar_col = QtGui.QColor(90, 200, 250, 225) if label == "I" else QtGui.QColor(180, 145, 255, 225)

                    painter.setPen(QtGui.QColor(244, 249, 255, 235))
                    painter.drawText(
                        QtCore.QRectF(wm_rect.left() + 8.0, cy - 7.0, 16.0, 14.0),
                        QtCore.Qt.AlignCenter,
                        label,
                    )
                    track = QtCore.QRectF(bar_x, cy - bar_h / 2.0, bar_w, bar_h)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QColor(255, 255, 255, 38))
                    painter.drawRoundedRect(track, 3.5, 3.5)

                    fill_w = max(0.0, min(bar_w, bar_w * val))
                    if fill_w > 0.5:
                        painter.setBrush(bar_col)
                        painter.drawRoundedRect(
                            QtCore.QRectF(bar_x, cy - bar_h / 2.0, fill_w, bar_h), 3.5, 3.5
                        )
                    tx = bar_x + bar_w * thresh
                    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 225), 1.5))
                    painter.drawLine(
                        QtCore.QPointF(tx, cy - bar_h / 2.0 - 2.0),
                        QtCore.QPointF(tx, cy + bar_h / 2.0 + 2.0),
                    )
                    val_text = "HOLD" if is_hold else f"{val:.2f}"
                    painter.setPen(bar_col if (is_hold or pinched) else QtGui.QColor(228, 238, 252, 225))
                    painter.drawText(
                        QtCore.QRectF(bar_x + bar_w + 6.0, cy - 7.0, 42.0, 14.0),
                        QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                        val_text,
                    )
        elif not ws["face_detected"]:
            painter.setPen(QtGui.QColor(210, 224, 245, 190))
            painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "WINK  •  NO FACE")
        elif not ws["ok"]:
            painter.setPen(QtGui.QColor(255, 179, 64, 240))
            painter.drawText(wm_rect, QtCore.Qt.AlignCenter, "WINK  •  NO BLENDSHAPES")
        else:
            close_t = ws["close"]
            open_t = ws["open"]
            l_val = ws["left"]
            r_val = ws["right"]
            rows = (
                ("L", l_val, r_val, wm_rect.top() + 13.0),
                ("R", r_val, l_val, wm_rect.top() + 30.0),
            )
            bar_x = wm_rect.left() + 26.0
            bar_w = 122.0
            bar_h = 7.0
            for label, val, other, cy in rows:
                valid_wink = (val >= close_t) and (other <= open_t)
                blocked_by_other = (val >= close_t) and (other > open_t)

                if valid_wink:
                    bar_col = QtGui.QColor(48, 209, 88, 240)  # mint/green = valid wink!
                elif blocked_by_other:
                    bar_col = QtGui.QColor(255, 179, 64, 240)  # amber = other eye squinting too much
                else:
                    bar_col = QtGui.QColor(90, 200, 250, 225)  # cyan = open / below threshold

                painter.setPen(QtGui.QColor(244, 249, 255, 235))
                painter.drawText(
                    QtCore.QRectF(wm_rect.left() + 8.0, cy - 7.0, 16.0, 14.0),
                    QtCore.Qt.AlignCenter,
                    label,
                )

                track = QtCore.QRectF(bar_x, cy - bar_h / 2.0, bar_w, bar_h)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(255, 255, 255, 38))
                painter.drawRoundedRect(track, 3.5, 3.5)

                fill_w = max(0.0, min(bar_w, bar_w * val))
                if fill_w > 0.5:
                    painter.setBrush(bar_col)
                    painter.drawRoundedRect(
                        QtCore.QRectF(bar_x, cy - bar_h / 2.0, fill_w, bar_h), 3.5, 3.5
                    )

                # Tick marks: thin line = other-eye open limit, bright line = close threshold
                open_x = bar_x + bar_w * open_t
                close_x = bar_x + bar_w * close_t
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 110), 1.0))
                painter.drawLine(
                    QtCore.QPointF(open_x, cy - bar_h / 2.0 - 1.5),
                    QtCore.QPointF(open_x, cy + bar_h / 2.0 + 1.5),
                )
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 225), 1.5))
                painter.drawLine(
                    QtCore.QPointF(close_x, cy - bar_h / 2.0 - 2.0),
                    QtCore.QPointF(close_x, cy + bar_h / 2.0 + 2.0),
                )

                painter.setPen(bar_col if (valid_wink or blocked_by_other) else QtGui.QColor(228, 238, 252, 225))
                painter.drawText(
                    QtCore.QRectF(bar_x + bar_w + 6.0, cy - 7.0, 42.0, 14.0),
                    QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                    f"{val:.2f}",
                )

        # Floating top-center Dynamic Toast Pill
        if self._toast_opacity > 0.02 and self._toast_text:
            painter.save()
            painter.setOpacity(self._toast_opacity)
            t_font = self.font()
            t_font.setPointSize(9)
            t_font.setWeight(QtGui.QFont.DemiBold)
            tfm = QtGui.QFontMetrics(t_font)
            tw = min(inner.width() - 60, max(160, tfm.horizontalAdvance(self._toast_text) + 36))
            t_rect = QtCore.QRectF(inner.center().x() - tw / 2.0, inner.top() + 14, tw, 32)
            draw_liquid_glass_surface(
                painter,
                t_rect,
                radius=16.0,
                palette=DARK_PALETTE,
                backdrop_pixmap=self._live_blur_pm,
                backdrop_offset=QtCore.QPoint(0, 0),
                tint_color=QtGui.QColor(10, 132, 255, 168),
                border_width=1.15,
                draw_shadow=False,
            )
            painter.setFont(t_font)
            painter.setPen(QtGui.QColor(255, 255, 255, 250))
            painter.drawText(t_rect, QtCore.Qt.AlignCenter, self._toast_text)
            painter.restore()

        painter.restore()

        painter.setPen(QtGui.QPen(palette.border_mid, 1.0))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRoundedRect(inner, inner_r, inner_r)


class MetricTile(QtWidgets.QWidget):
    """Responsive translucent telemetry tile that scales typography up in fullscreen/maximized mode."""

    def __init__(self, title: str, initial_value: str = "--", accent_key: str = "cyan", parent=None):
        super().__init__(parent)
        self._title = title
        self._value = initial_value
        self._accent_key = accent_key
        self._expanded = False
        self.setFixedHeight(56)
        self.setMinimumWidth(78)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def set_expanded(self, expanded: bool):
        expanded = bool(expanded)
        if expanded != self._expanded:
            self._expanded = expanded
            self.setFixedHeight(84 if expanded else 56)
            self.update()

    def sizeHint(self):
        return QtCore.QSize(112 if self._expanded else 96, 84 if self._expanded else 56)

    def set_value(self, value: str):
        self._value = value
        self.update()

    def paintEvent(self, event):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        bg = QtGui.QColor(255, 255, 255, 18) if palette.is_dark else QtGui.QColor(255, 255, 255, 118)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(palette.border_mid, 1.0))
        painter.drawRoundedRect(rect, 15.0 if self._expanded else 13.0, 15.0 if self._expanded else 13.0)

        pad_x = 13.0 if self._expanded else 10.0
        t_font = self.font()
        t_font.setPointSize(9 if self._expanded else 8)
        t_font.setWeight(QtGui.QFont.DemiBold if self._expanded else QtGui.QFont.Medium)
        painter.setFont(t_font)
        painter.setPen(palette.text_muted)
        painter.drawText(
            QtCore.QRectF(rect.x() + pad_x, rect.y() + (10 if self._expanded else 6), rect.width() - pad_x * 2, 18),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            self._title.upper(),
        )

        v_font = self.font()
        v_font.setPointSize(16 if self._expanded else 11)
        v_font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(v_font)
        painter.setPen(palette.text_primary)
        painter.drawText(
            QtCore.QRectF(
                rect.x() + pad_x,
                rect.y() + (34 if self._expanded else 24),
                rect.width() - pad_x * 2,
                38 if self._expanded else 26,
            ),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            self._value,
        )


class LiquidGlassComboBox(QtWidgets.QComboBox):
    """QComboBox with a crisp anti-aliased vector chevron matching iOS 26 Liquid Glass."""

    def paintEvent(self, event):
        super().paintEvent(event)
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        cx = self.width() - 15.0
        cy = self.height() / 2.0
        pen = QtGui.QPen(palette.text_secondary, 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(cx - 4.0, cy - 2.0), QtCore.QPointF(cx, cy + 2.2))
        painter.drawLine(QtCore.QPointF(cx, cy + 2.2), QtCore.QPointF(cx + 4.0, cy - 2.0))


class AirControlWindow(QtWidgets.QWidget):
    """Air Control — iOS 26 Liquid Glass desktop GUI with real Windows 11 DWM Acrylic transparency & 4K 30fps input."""

    hotkey_f7_signal = QtCore.pyqtSignal()

    def __init__(self, demo_mode: bool = False):
        super().__init__()
        self._demo_mode = demo_mode
        self._is_dark = True
        self._palette = DARK_PALETTE
        self._dwm_applied = False

        self.setWindowTitle("Air Control")
        # Keep standard Qt.Window + CustomizeWindowHint (no FramelessWindowHint, no SystemMenuHint)
        # so WS_EX_LAYERED stays False for native Windows 11 DWM Acrylic AND OS caption buttons stay hidden!
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.CustomizeWindowHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self._min_win_w = 1100
        self._min_win_h = 784
        self.setMinimumSize(self._min_win_w, self._min_win_h)
        self.resize(1280, 824)

        self._cameras = [0] if demo_mode else (probe_cameras(4) or [0])
        default_cam = 1 if 1 in self._cameras else self._cameras[0]
        self.engine = HeadTrackerEngine(
            camera_index=default_cam, resolution_preset=DEFAULT_RESOLUTION_PRESET
        )
        self.engine.frame_ready.connect(self._on_frame_ready)
        self.engine.status_changed.connect(self._on_status_changed)
        self.engine.failsafe_triggered.connect(self._on_failsafe_triggered)
        self.engine.blink_clicked.connect(self._on_blink_clicked)
        self.engine.pinch_clicked.connect(self._on_pinch_clicked)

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
            self._load_demo_scene()
        else:
            QtCore.QTimer.singleShot(250, self._start_tracking)

    def get_liquid_palette(self):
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
            # Re-ensure WS_SYSMENU stays stripped across maximize/restore transitions
            QtCore.QTimer.singleShot(0, self._apply_dwm_backdrop)
            QtCore.QTimer.singleShot(0, self._update_responsive_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_layout()

    def _update_responsive_layout(self):
        """Scale inspector width and Live Telemetry prominence cleanly in maximized/fullscreen views."""
        is_large = (
            self.isMaximized()
            or self.isFullScreen()
            or self.height() >= 960
            or self.width() >= 1580
        )
        if is_large:
            target_w = min(540, max(410, int(self.width() * 0.25)))
        else:
            target_w = 362

        if hasattr(self, "inspector_container") and self.inspector_container.width() != target_w:
            self.inspector_container.setFixedWidth(target_w)

        if hasattr(self, "tile_yaw"):
            for tile in (self.tile_yaw, self.tile_pitch, self.tile_pos):
                tile.set_expanded(is_large)
            f = self.lbl_tel_header.font()
            f.setPointSize(9 if is_large else 8)
            self.lbl_tel_header.setFont(f)

    def nativeEvent(self, eventType, message):
        """Native Windows 11 borderless Acrylic chrome with strict minimum resize limits and hidden OS buttons."""
        if sys.platform == "win32" and eventType == b"windows_generic_MSG":
            msg = ctypes.wintypes.MSG.from_address(int(message))

            if msg.message == WM_GETMINMAXINFO:
                mmi = _MINMAXINFO.from_address(msg.lParam)
                dpr = self.devicePixelRatioF()
                mmi.ptMinTrackSize.x = int(math.ceil(self._min_win_w * dpr))
                mmi.ptMinTrackSize.y = int(math.ceil(self._min_win_h * dpr))
                return True, 0

            if msg.message == WM_NCCALCSIZE and msg.wParam:
                # When maximized, keep client area inside visible monitor bounds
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

                if not self.isMaximized():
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

                # Allow dragging from non-interactive regions of the header bar
                if ly <= self.header.geometry().bottom():
                    child = self.childAt(local_pos)
                    drag_ok = {
                        None,
                        self.header,
                        self.brand_mark,
                        self.title_lbl,
                        self.subtitle_lbl,
                        self.status_badge,
                    }
                    if child in drag_ok:
                        return True, HTCAPTION

        return super().nativeEvent(eventType, message)

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # --- Top Floating Liquid Glass Header Bar ---
        self.header = LiquidGlassPanel(radius=20.0, draw_shadow=True)
        self.header.setFixedHeight(54)
        h_layout = QtWidgets.QHBoxLayout(self.header)
        h_layout.setContentsMargins(14, 7, 12, 7)
        h_layout.setSpacing(12)

        self.brand_mark = BrandMarkWidget()
        h_layout.addWidget(self.brand_mark)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(0)
        self.title_lbl = QtWidgets.QLabel("Air Control")
        t_font = self.title_lbl.font()
        t_font.setPointSize(12)
        t_font.setWeight(QtGui.QFont.DemiBold)
        self.title_lbl.setFont(t_font)

        self.subtitle_lbl = QtWidgets.QLabel("Spatial Gaze Control")
        s_font = self.subtitle_lbl.font()
        s_font.setPointSize(8)
        self.subtitle_lbl.setFont(s_font)

        title_col.addWidget(self.title_lbl)
        title_col.addWidget(self.subtitle_lbl)
        h_layout.addLayout(title_col)

        h_layout.addStretch(1)

        self.view_segment = LiquidGlassSegmentedControl(["Camera + Cube", "Split View", "Face Mesh"])
        self.view_segment.setFixedWidth(366)
        self.view_segment.currentIndexChanged.connect(self._on_view_mode_changed)
        h_layout.addWidget(self.view_segment)

        h_layout.addStretch(1)

        self.status_badge = StatusBadgePill()
        h_layout.addWidget(self.status_badge)

        self.theme_btn = LiquidGlassButton("", icon_name="sun", radius=16.0)
        self.theme_btn.setFixedSize(34, 34)
        self.theme_btn.setToolTip("Switch Light / Dark Liquid Glass")
        self.theme_btn.clicked.connect(self._toggle_theme)
        h_layout.addWidget(self.theme_btn)

        self.min_btn = LiquidGlassButton("", icon_name="minimize", radius=16.0)
        self.min_btn.setFixedSize(32, 32)
        self.min_btn.clicked.connect(self.showMinimized)

        self.max_btn = LiquidGlassButton("", icon_name="maximize", radius=16.0)
        self.max_btn.setFixedSize(32, 32)
        self.max_btn.clicked.connect(self._toggle_maximize)

        self.close_btn = LiquidGlassButton("", icon_name="close", accent=None, radius=16.0)
        self.close_btn.setFixedSize(32, 32)
        self.close_btn.clicked.connect(self.close)

        h_layout.addWidget(self.min_btn)
        h_layout.addWidget(self.max_btn)
        h_layout.addWidget(self.close_btn)

        root.addWidget(self.header)

        # --- Main Two-Column Body ---
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)

        self.viewport = LiquidVideoViewport()
        self.viewport.retry_clicked.connect(self._start_tracking)

        self.track_btn = LiquidGlassButton("Pause", icon_name="pause", accent=None, radius=18.0)
        self.track_btn.setFixedHeight(40)
        self.track_btn.setMinimumWidth(106)
        self.track_btn.clicked.connect(self._toggle_tracking)

        self.mouse_btn = LiquidGlassButton("Mouse F7", icon_name="cursor", accent="blue", radius=18.0, checkable=True)
        self.mouse_btn.setFixedHeight(40)
        self.mouse_btn.setMinimumWidth(128)
        self.mouse_btn.toggled.connect(self._on_mouse_toggled)

        self.cal_btn = LiquidGlassButton("Calibrate C", icon_name="crosshair", accent=None, radius=18.0)
        self.cal_btn.setFixedHeight(40)
        self.cal_btn.setMinimumWidth(134)
        self.cal_btn.clicked.connect(self._calibrate_center)

        self.halo_btn = LiquidGlassButton("Halo", icon_name="halo", accent="cyan", radius=18.0, checkable=True)
        self.halo_btn.setFixedHeight(40)
        self.halo_btn.setMinimumWidth(94)
        self.halo_btn.toggled.connect(self._on_halo_toggled)

        self.viewport.dock_layout.addWidget(self.track_btn)
        self.viewport.dock_layout.addWidget(self.mouse_btn)
        self.viewport.dock_layout.addWidget(self.cal_btn)
        self.viewport.dock_layout.addWidget(self.halo_btn)

        body.addWidget(self.viewport, stretch=1)

        # Right: Responsive Liquid Glass Inspector Stack
        self.inspector_container = QtWidgets.QWidget()
        self.inspector_container.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.inspector_container.setFixedWidth(362)
        inspector_col = QtWidgets.QVBoxLayout(self.inspector_container)
        inspector_col.setContentsMargins(0, 0, 0, 0)
        inspector_col.setSpacing(10)

        # Card 1: Telemetry & Gaze Mini-Map (expands prominently in fullscreen/maximized!)
        self.telemetry_card = LiquidGlassPanel(radius=22.0)
        self.telemetry_card.setMinimumHeight(196)
        self.telemetry_card.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        tc_lay = QtWidgets.QVBoxLayout(self.telemetry_card)
        tc_lay.setContentsMargins(14, 11, 14, 12)
        tc_lay.setSpacing(9)

        tel_header_row = QtWidgets.QHBoxLayout()
        tel_header_row.setSpacing(8)
        self.lbl_tel_header = self._make_section_label("LIVE TELEMETRY")
        tel_header_row.addWidget(self.lbl_tel_header)
        tel_header_row.addStretch(1)
        self.mode_segment = LiquidGlassSegmentedControl(["Face", "Hand"])
        self.mode_segment.setFixedSize(136, 30)
        self.mode_segment.currentIndexChanged.connect(self._on_control_mode_changed)
        tel_header_row.addWidget(self.mode_segment)
        tc_lay.addLayout(tel_header_row)

        tiles_row = QtWidgets.QHBoxLayout()
        tiles_row.setSpacing(8)
        self.tile_yaw = MetricTile("Yaw", "0.0°")
        self.tile_pitch = MetricTile("Pitch", "0.0°")
        self.tile_pos = MetricTile("Cursor", f"{self.engine.center_x}, {self.engine.center_y}")
        tiles_row.addWidget(self.tile_yaw, stretch=2)
        tiles_row.addWidget(self.tile_pitch, stretch=2)
        tiles_row.addWidget(self.tile_pos, stretch=3)
        tc_lay.addLayout(tiles_row)

        self.minimap = GazeMiniMapWidget()
        tc_lay.addWidget(self.minimap, stretch=1)

        inspector_col.addWidget(self.telemetry_card, stretch=1)

        # Card 2: Tuning Sliders (locked height so sliders never squish or overlap)
        self.tuning_card = LiquidGlassPanel(radius=22.0)
        self.tuning_card.setFixedHeight(216)
        self.tuning_card.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        tu_lay = QtWidgets.QVBoxLayout(self.tuning_card)
        tu_lay.setContentsMargins(14, 11, 14, 11)
        tu_lay.setSpacing(5)

        self.lbl_tune_header = self._make_section_label("SENSITIVITY & SMOOTHING")
        tu_lay.addWidget(self.lbl_tune_header)

        self._slider_labels = []
        self._slider_values = []

        self.yaw_slider = self._add_slider_row(tu_lay, "Yaw Span", 5, 45, 20, "°", self._on_yaw_changed)
        self.pitch_slider = self._add_slider_row(tu_lay, "Pitch Span", 4, 30, 10, "°", self._on_pitch_changed)
        self.smooth_slider = self._add_slider_row(tu_lay, "Smoothing", 1, 25, 8, " fr", self._on_smooth_changed)
        self.halo_slider = self._add_slider_row(tu_lay, "Cursor Halo", 24, 96, 44, " px", self._on_halo_radius_changed)

        inspector_col.addWidget(self.tuning_card)

        # Card 3: Camera, 4K Resolution & Overlays (locked height so dropdowns & toggles never overlap)
        self.cam_card = LiquidGlassPanel(radius=22.0)
        self.cam_card.setFixedHeight(268)
        self.cam_card.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        cc_lay = QtWidgets.QVBoxLayout(self.cam_card)
        cc_lay.setContentsMargins(14, 11, 14, 10)
        cc_lay.setSpacing(6)

        self.lbl_cam_header = self._make_section_label("CAMERA & OVERLAYS")
        cc_lay.addWidget(self.lbl_cam_header)

        cam_row = QtWidgets.QHBoxLayout()
        cam_row.setSpacing(8)
        self.cam_combo = LiquidGlassComboBox()
        self.cam_combo.setFixedHeight(31)
        self._populate_cameras()
        self.cam_combo.currentIndexChanged.connect(self._on_camera_selected)
        cam_row.addWidget(self.cam_combo, stretch=1)

        self.cam_refresh_btn = LiquidGlassButton("", icon_name="refresh", radius=14.0)
        self.cam_refresh_btn.setFixedSize(31, 31)
        self.cam_refresh_btn.setToolTip("Rescan webcams")
        self.cam_refresh_btn.clicked.connect(self._refresh_cameras)
        cam_row.addWidget(self.cam_refresh_btn)

        self.reset_cal_btn = LiquidGlassButton("", icon_name="reset", radius=14.0)
        self.reset_cal_btn.setFixedSize(31, 31)
        self.reset_cal_btn.setToolTip("Reset calibration offset")
        self.reset_cal_btn.clicked.connect(self._reset_calibration)
        cam_row.addWidget(self.reset_cal_btn)
        cc_lay.addLayout(cam_row)

        # 4K / Resolution Preset Dropdown
        self.res_combo = LiquidGlassComboBox()
        self.res_combo.setFixedHeight(31)
        for label in RESOLUTION_PRESETS.keys():
            self.res_combo.addItem(label, label)
        default_res_idx = self.res_combo.findData(DEFAULT_RESOLUTION_PRESET)
        if default_res_idx >= 0:
            self.res_combo.setCurrentIndex(default_res_idx)
        self.res_combo.currentIndexChanged.connect(self._on_resolution_selected)
        cc_lay.addWidget(self.res_combo)

        self._toggle_labels = []
        self.tog_cube = self._add_toggle_row(cc_lay, "3D Head Wireframe Cube", True, self._sync_overlays)
        self.tog_ray = self._add_toggle_row(cc_lay, "Gaze Direction Vector", True, self._sync_overlays)
        self.tog_mesh = self._add_toggle_row(cc_lay, "Facial Landmark Overlay", True, self._sync_overlays)
        self.tog_mirror = self._add_toggle_row(cc_lay, "Mirror Camera Preview", False, self._sync_overlays)

        self.hint_lbl = QtWidgets.QLabel("F7 Mouse  •  C Calibrate  •  F11 Fullscreen  •  Q Quit")
        h_font = self.hint_lbl.font()
        h_font.setPointSize(8)
        self.hint_lbl.setFont(h_font)
        self.hint_lbl.setAlignment(QtCore.Qt.AlignCenter)
        cc_lay.addWidget(self.hint_lbl)

        inspector_col.addWidget(self.cam_card)

        body.addWidget(self.inspector_container)
        root.addLayout(body, stretch=1)

    def _make_section_label(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        f = lbl.font()
        f.setPointSize(8)
        f.setWeight(QtGui.QFont.Bold)
        f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.9)
        lbl.setFont(f)
        return lbl

    def _add_slider_row(self, parent_layout, title: str, min_v: int, max_v: int, init_v: int, suffix: str, callback):
        wrapper = QtWidgets.QVBoxLayout()
        wrapper.setSpacing(2)

        top = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel(title)
        lf = lbl.font()
        lf.setPointSize(9)
        lf.setWeight(QtGui.QFont.Medium)
        lbl.setFont(lf)

        val_lbl = QtWidgets.QLabel(f"{init_v}{suffix}")
        vf = val_lbl.font()
        vf.setPointSize(9)
        vf.setWeight(QtGui.QFont.DemiBold)
        val_lbl.setFont(vf)
        val_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        top.addWidget(lbl)
        top.addStretch(1)
        top.addWidget(val_lbl)
        wrapper.addLayout(top)

        slider = LiquidGlassSlider(min_v, max_v, init_v, suffix)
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

        toggle = LiquidGlassToggle(checked=checked, accent="mint")
        toggle.toggled.connect(callback)
        row.addWidget(lbl)
        row.addStretch(1)
        row.addWidget(toggle)
        self._toggle_labels.append(lbl)
        parent_layout.addLayout(row)
        return toggle

    def _populate_cameras(self):
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        for idx in self._cameras:
            self.cam_combo.addItem(f"Camera {idx}", idx)
        default_cam = 1 if 1 in self._cameras else self._cameras[0]
        pos = self.cam_combo.findData(default_cam)
        if pos >= 0:
            self.cam_combo.setCurrentIndex(pos)
        self.cam_combo.blockSignals(False)

    def _apply_text_theme(self):
        p = self._palette
        tp = f"rgba({p.text_primary.red()},{p.text_primary.green()},{p.text_primary.blue()},{p.text_primary.alpha()})"
        ts = f"rgba({p.text_secondary.red()},{p.text_secondary.green()},{p.text_secondary.blue()},{p.text_secondary.alpha()})"
        tm = f"rgba({p.text_muted.red()},{p.text_muted.green()},{p.text_muted.blue()},{p.text_muted.alpha()})"

        self.title_lbl.setStyleSheet(f"color: {tp}; background: transparent;")
        self.subtitle_lbl.setStyleSheet(f"color: {ts}; background: transparent;")
        for sec in (self.lbl_tel_header, self.lbl_tune_header, self.lbl_cam_header):
            sec.setStyleSheet(f"color: {tm}; background: transparent;")
        for lbl in self._slider_labels + self._toggle_labels:
            lbl.setStyleSheet(f"color: {tp}; background: transparent;")
        for val in self._slider_values:
            val.setStyleSheet(f"color: {ts}; background: transparent;")
        self.hint_lbl.setStyleSheet(f"color: {tm}; background: transparent; padding-top: 2px;")

        combo_bg = "rgba(255,255,255,24)" if self._is_dark else "rgba(255,255,255,142)"
        combo_border = "rgba(255,255,255,78)" if self._is_dark else "rgba(255,255,255,220)"
        popup_bg = "#121B2E" if self._is_dark else "#EDF4FF"
        combo_style = f"""
            QComboBox {{
                background: {combo_bg};
                color: {tp};
                border: 1px solid {combo_border};
                border-radius: 13px;
                padding: 4px 28px 4px 12px;
                font-size: 9pt;
                font-weight: 600;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 26px;
                border: none;
            }}
            QComboBox::down-arrow {{
                image: none;
                border: none;
                width: 0px;
                height: 0px;
            }}
            QComboBox QAbstractItemView {{
                background: {popup_bg};
                color: {tp};
                border: 1px solid {combo_border};
                border-radius: 10px;
                selection-background-color: #0A84FF;
                selection-color: white;
                padding: 4px;
            }}
        """
        self.cam_combo.setStyleSheet(combo_style)
        self.res_combo.setStyleSheet(combo_style)
        self.theme_btn.set_icon_name("sun" if self._is_dark else "moon")

    # --- Actions & Callbacks ---
    def _toggle_theme(self):
        self._is_dark = not self._is_dark
        self._palette = DARK_PALETTE if self._is_dark else LIGHT_PALETTE
        self._apply_dwm_backdrop()
        self._apply_text_theme()
        self.viewport.show_toast(
            "Dark Liquid Glass" if self._is_dark else "Light Liquid Glass", 1400
        )
        self.update()

    def _toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def _start_tracking(self):
        if self.engine.isRunning():
            return
        cam_idx = self.cam_combo.currentData()
        if cam_idx is not None:
            self.engine.set_camera_index(int(cam_idx))
        preset = self.res_combo.currentData()
        if preset:
            self.engine.set_resolution_preset(preset)
        self.status_badge.set_status("Starting…", "amber")
        self.track_btn.setText("Pause")
        self.track_btn.set_icon_name("pause")
        self.engine.start()

    def _toggle_tracking(self):
        if self.engine.isRunning():
            self.mouse_btn.setChecked(False)
            self.engine.stop_tracking()
            self.track_btn.setText("Start")
            self.track_btn.set_icon_name("play")
            self.viewport.set_empty_state(
                "Tracking Paused",
                "Press Start to resume 4K webcam head tracking.",
                "Resume Camera",
            )
            self.status_badge.set_status("Paused", "amber")
        else:
            self._start_tracking()

    def _toggle_mouse_control_hotkey(self):
        self.mouse_btn.setChecked(not self.mouse_btn.isChecked())

    def _on_mouse_toggled(self, checked: bool):
        self.engine.set_mouse_control(checked)
        self.cursor_overlay.set_mouse_active(checked)
        self.viewport.show_toast(
            "Mouse Control Enabled (F7)" if checked else "Mouse Control Paused (F7)",
            1600,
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
            self.tile_yaw._title = "Hand X"
            self.tile_pitch._title = "Hand Y"
            self.viewport.show_toast("Hand Mode • Thumb+Index Left, Thumb+Middle Right", 2200)
        else:
            self.tile_yaw._title = "Yaw"
            self.tile_pitch._title = "Pitch"
            self.viewport.show_toast("Face Mode • Left/Right Wink to Click", 1800)
        self.tile_yaw.update()
        self.tile_pitch.update()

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
            self.viewport.show_toast("Liquid Glass Cursor Halo On", 1500)
        else:
            self.cursor_overlay.stop()
            self.viewport.show_toast("Cursor Halo Off", 1300)

    def _on_view_mode_changed(self, idx: int):
        self.viewport.set_view_mode(idx)

    def _on_yaw_changed(self, val: int):
        self.engine.set_yaw_degrees(float(val))

    def _on_pitch_changed(self, val: int):
        self.engine.set_pitch_degrees(float(val))

    def _on_smooth_changed(self, val: int):
        self.engine.set_filter_length(val)

    def _on_halo_radius_changed(self, val: int):
        self.cursor_overlay.set_radius(val)

    def _sync_overlays(self):
        self.engine.set_overlay_options(
            show_cube=self.tog_cube.isChecked(),
            show_ray=self.tog_ray.isChecked(),
            show_landmarks=self.tog_mesh.isChecked(),
            mirror=self.tog_mirror.isChecked(),
        )

    def _on_camera_selected(self, idx: int):
        cam_idx = self.cam_combo.currentData()
        if cam_idx is not None:
            self.engine.set_camera_index(int(cam_idx))
            self.viewport.show_toast(f"Switched to Camera {cam_idx}", 1500)

    def _on_resolution_selected(self, idx: int):
        preset = self.res_combo.currentData()
        if preset:
            self.engine.set_resolution_preset(preset)
            self.viewport.show_toast(f"Capture Mode: {preset}", 1700)

    def _refresh_cameras(self):
        found = probe_cameras(4) or [0]
        self._cameras = found
        self._populate_cameras()
        self.viewport.show_toast(f"Detected {len(found)} camera(s)", 1500)

    def _on_status_changed(self, state: str, message: str):
        if state == "running":
            self.status_badge.set_status("Live • Searching", "cyan")
            self.track_btn.setText("Pause")
            self.track_btn.set_icon_name("pause")
        elif state == "hand_error":
            self.status_badge.set_status("Hand Model Error", "coral")
            self.viewport.show_toast(message, 2800)
        elif state == "error":
            self.status_badge.set_status("Camera Error", "coral")
            self.track_btn.setText("Start")
            self.track_btn.set_icon_name("play")
            self.viewport.set_empty_state("Webcam Unavailable", message, "Retry Camera")
        else:
            self.status_badge.set_status("Paused", "amber")

    def _on_frame_ready(self, cam_rgb: np.ndarray, mesh_rgb: np.ndarray, tel: dict):
        fps = tel.get("fps", 0.0)
        cam_idx = tel.get("camera_index", 0)
        fw = tel.get("frame_w", 0)
        fh = tel.get("frame_h", 0)
        mode = tel.get("mode", "face")
        face_ok = tel.get("face_detected", False)
        hand_ok = tel.get("hand_detected", False)
        mouse_on = self.mouse_btn.isChecked()

        mode_tag = "MOUSE ACTIVE" if mouse_on else ("HAND" if mode == "hand" else "TRACKING")
        res_tag = f"{fw}×{fh}" if fw > 0 else "LIVE"
        hud = f"CAM {cam_idx}  •  {res_tag}  •  {fps:.0f} FPS  •  {mode_tag}"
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
                badge_col = "mint" if mouse_on else "blue"
                self.status_badge.set_status(f"Hand Locked • {fps:.0f} FPS", badge_col)
                self.tile_yaw.set_value(f"{tel['norm_x'] * 100:.0f}%")
                self.tile_pitch.set_value(f"{tel['norm_y'] * 100:.0f}%")
                self.tile_pos.set_value(f"{tel['screen_x']}, {tel['screen_y']}")
                self.minimap.update_gaze(
                    tel["norm_x"],
                    tel["norm_y"],
                    True,
                    screen_x=tel["screen_x"],
                    screen_y=tel["screen_y"],
                    monitor_w=tel["monitor_w"],
                    monitor_h=tel["monitor_h"],
                    yaw=tel["yaw"],
                    pitch=tel["pitch"],
                )
            else:
                self.status_badge.set_status(f"Searching Hand • {fps:.0f} FPS", "amber")
                self.minimap.update_gaze(
                    0.5,
                    0.5,
                    False,
                    screen_x=tel["screen_x"],
                    screen_y=tel["screen_y"],
                    monitor_w=tel["monitor_w"],
                    monitor_h=tel["monitor_h"],
                    yaw=0.0,
                    pitch=0.0,
                )
        elif face_ok:
            badge_col = "mint" if mouse_on else "blue"
            self.status_badge.set_status(f"Face Locked • {fps:.0f} FPS", badge_col)
            self.tile_yaw.set_value(f"{tel['yaw']:+.1f}°")
            self.tile_pitch.set_value(f"{tel['pitch']:+.1f}°")
            self.tile_pos.set_value(f"{tel['screen_x']}, {tel['screen_y']}")
            self.minimap.update_gaze(
                tel["norm_x"],
                tel["norm_y"],
                True,
                screen_x=tel["screen_x"],
                screen_y=tel["screen_y"],
                monitor_w=tel["monitor_w"],
                monitor_h=tel["monitor_h"],
                yaw=tel["yaw"],
                pitch=tel["pitch"],
            )
        else:
            self.status_badge.set_status(f"Searching • {fps:.0f} FPS", "amber")
            self.minimap.update_gaze(
                0.5,
                0.5,
                False,
                screen_x=tel["screen_x"],
                screen_y=tel["screen_y"],
                monitor_w=tel["monitor_w"],
                monitor_h=tel["monitor_h"],
                yaw=0.0,
                pitch=0.0,
            )

    def _load_demo_scene(self):
        h, w = 540, 960
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[:, :, 0] = 16 + 22 * (1 - yy / h) + 32 * np.exp(-(((xx - w * 0.5) / 260) ** 2 + ((yy - h * 0.45) / 210) ** 2))
        bg[:, :, 1] = 24 + 30 * (1 - yy / h) + 52 * np.exp(-(((xx - w * 0.5) / 260) ** 2 + ((yy - h * 0.45) / 210) ** 2))
        bg[:, :, 2] = 44 + 46 * (1 - yy / h) + 92 * np.exp(-(((xx - w * 0.5) / 260) ** 2 + ((yy - h * 0.45) / 210) ** 2))
        cam = np.clip(bg, 0, 255).astype(np.uint8)
        mesh = np.full((h, w, 3), (14, 20, 34), dtype=np.uint8)

        cx, cy = w // 2, int(h * 0.47)
        for k in range(42):
            ang = 2 * math.pi * k / 42.0
            px = int(cx + math.cos(ang) * 96)
            py = int(cy + math.sin(ang) * 124)
            cv2.circle(cam, (px, py), 2, (215, 244, 255), -1, cv2.LINE_AA)
            cv2.circle(mesh, (px, py), 2, (175, 225, 255), -1, cv2.LINE_AA)

        for gx in range(-70, 75, 18):
            for gy in range(-88, 92, 18):
                if (gx / 88.0) ** 2 + (gy / 114.0) ** 2 < 0.88:
                    cv2.circle(mesh, (cx + gx, cy + gy), 1, (90, 175, 255), -1, cv2.LINE_AA)

        front = [(cx - 108, cy - 128), (cx + 108, cy - 128), (cx + 108, cy + 128), (cx - 108, cy + 128)]
        back = [(cx - 82, cy - 106), (cx + 134, cy - 106), (cx + 134, cy + 150), (cx - 82, cy + 150)]
        for i in range(4):
            cv2.line(cam, front[i], front[(i + 1) % 4], (90, 200, 250), 2, cv2.LINE_AA)
            cv2.line(cam, back[i], back[(i + 1) % 4], (70, 155, 235), 2, cv2.LINE_AA)
            cv2.line(cam, front[i], back[i], (90, 200, 250), 2, cv2.LINE_AA)
            cv2.line(mesh, front[i], front[(i + 1) % 4], (120, 195, 255), 1, cv2.LINE_AA)
            cv2.line(mesh, back[i], back[(i + 1) % 4], (90, 155, 235), 1, cv2.LINE_AA)
            cv2.line(mesh, front[i], back[i], (120, 195, 255), 1, cv2.LINE_AA)

        ray_end = (cx + 118, cy - 42)
        cv2.line(cam, (cx, cy), ray_end, (72, 245, 196), 3, cv2.LINE_AA)
        cv2.circle(cam, ray_end, 6, (235, 255, 250), -1, cv2.LINE_AA)
        cv2.line(mesh, (cx, cy), ray_end, (72, 245, 196), 3, cv2.LINE_AA)

        self.mouse_btn.blockSignals(True)
        self.mouse_btn.setChecked(True)
        self.mouse_btn.blockSignals(False)

        self.viewport.set_frames(cam, mesh, "CAM 0  •  3840×2160  •  30 FPS  •  MOUSE ACTIVE")
        self.status_badge.set_status("Face Locked • 30 FPS", "mint")
        self.tile_yaw.set_value("+6.4°")
        self.tile_pitch.set_value("+2.8°")
        self.tile_pos.set_value("2284, 518")
        for gx, gy in ((0.48, 0.50), (0.52, 0.47), (0.57, 0.43), (0.62, 0.39), (0.66, 0.36)):
            self.minimap.update_gaze(
                gx,
                gy,
                True,
                screen_x=2284,
                screen_y=518,
                monitor_w=self.engine.monitor_width,
                monitor_h=self.engine.monitor_height,
                yaw=6.4,
                pitch=2.8,
            )

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_C:
            self._calibrate_center()
        elif event.key() == QtCore.Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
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

        # Clear to pure alpha=0 so Windows 11 native DWM Acrylic live blur-behind shines through
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_Clear)
        painter.fillRect(self.rect(), QtCore.Qt.transparent)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)

        # Whisper-light crystal liquid glaze over the live OS Acrylic glass
        glaze = QtGui.QLinearGradient(0, 0, 0, self.height())
        glaze.setColorAt(0.0, self._palette.window_glaze_top)
        glaze.setColorAt(1.0, self._palette.window_glaze_bottom)
        painter.fillRect(self.rect(), glaze)

        # Delicate prismatic inner rim along the OS-rounded window perimeter
        rim_rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        rim_grad = QtGui.QLinearGradient(rim_rect.topLeft(), rim_rect.bottomRight())
        rim_grad.setColorAt(0.0, self._palette.border_highlight)
        rim_grad.setColorAt(0.5, self._palette.border_mid)
        rim_grad.setColorAt(1.0, self._palette.border_caustic)
        painter.setPen(QtGui.QPen(QtGui.QBrush(rim_grad), 1.25))
        painter.setBrush(QtCore.Qt.NoBrush)
        radius = 0.0 if self.isMaximized() else 8.0
        painter.drawRoundedRect(rim_rect, radius, radius)

    def closeEvent(self, event):
        if self._hotkey_registered:
            try:
                keyboard.remove_hotkey("f7")
            except Exception:
                pass
        self.cursor_overlay.stop()
        if self.engine.isRunning():
            self.engine.stop_tracking()
        event.accept()


def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Air Control")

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
