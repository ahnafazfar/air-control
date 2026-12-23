import ctypes
import math
import sys
from dataclasses import dataclass

import pyautogui
from PyQt5 import QtCore, QtGui, QtWidgets


# --- Windows 11 Native DWM Acrylic & Borderless Helpers ---
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_SYSTEMBACKDROP_TYPE = 38

DWMWCP_ROUND = 2
DWMSBT_NONE = 1
DWMSBT_MAINWINDOW = 2
DWMSBT_TRANSIENTWINDOW = 3  # Acrylic

GWL_STYLE = -16
WS_CAPTION = 0x00C00000
WS_SYSMENU = 0x00080000
WS_THICKFRAME = 0x00040000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_FRAMECHANGED = 0x0020


def enable_win11_liquid_glass(hwnd: int, is_dark: bool = True, enabled: bool = True) -> bool:
    """Apply Windows 11 DWM Acrylic backdrop, native rounded corners, and hide default OS caption buttons."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_STYLE)
        new_style = (style | WS_THICKFRAME | WS_CAPTION | WS_MINIMIZEBOX | WS_MAXIMIZEBOX) & ~WS_SYSMENU
        if new_style != style:
            user32.SetWindowLongW(hwnd, GWL_STYLE, new_style)
            user32.SetWindowPos(
                hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED
            )

        dwm = ctypes.windll.dwmapi
        margins = (ctypes.c_int * 4)(-1, -1, -1, -1)
        dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(margins))

        dark_val = ctypes.c_int(1 if is_dark else 0)
        dwm.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
        )

        corner_val = ctypes.c_int(DWMWCP_ROUND)
        dwm.DwmSetWindowAttribute(
            hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(corner_val), ctypes.sizeof(corner_val)
        )

        backdrop_val = ctypes.c_int(DWMSBT_TRANSIENTWINDOW if enabled else DWMSBT_NONE)
        res = dwm.DwmSetWindowAttribute(
            hwnd, DWMWA_SYSTEMBACKDROP_TYPE, ctypes.byref(backdrop_val), ctypes.sizeof(backdrop_val)
        )
        return res == 0
    except Exception:
        return False


@dataclass(frozen=True)
class M3Palette:
    """Exact Material 3 Expressive Blue DT (Dark) & Blue LT (Light) tokens extracted from Figma."""
    name: str
    is_dark: bool
    surface: QtGui.QColor
    surface_low: QtGui.QColor
    surface_container: QtGui.QColor
    surface_high: QtGui.QColor
    surface_highest: QtGui.QColor
    primary: QtGui.QColor
    on_primary: QtGui.QColor
    primary_container: QtGui.QColor
    on_primary_container: QtGui.QColor
    secondary_container: QtGui.QColor
    on_secondary_container: QtGui.QColor
    tertiary: QtGui.QColor
    on_surface: QtGui.QColor
    on_surface_variant: QtGui.QColor
    outline: QtGui.QColor
    outline_variant: QtGui.QColor
    # Status accents
    accent_green: QtGui.QColor
    accent_cyan: QtGui.QColor
    accent_amber: QtGui.QColor
    accent_coral: QtGui.QColor
    accent_blue: QtGui.QColor
    accent_violet: QtGui.QColor


# Exact Figma Material 3 "Blue DT" (mode 57298:15) with subtle translucency over live DWM Acrylic
DARK_PALETTE = M3Palette(
    name="dark",
    is_dark=True,
    surface=QtGui.QColor(18, 19, 24, 218),
    surface_low=QtGui.QColor(26, 27, 33, 212),
    surface_container=QtGui.QColor(30, 31, 37, 222),
    surface_high=QtGui.QColor(40, 42, 47, 232),
    surface_highest=QtGui.QColor(51, 52, 58, 235),
    primary=QtGui.QColor(176, 198, 255),
    on_primary=QtGui.QColor(21, 46, 96),
    primary_container=QtGui.QColor(46, 69, 120),
    on_primary_container=QtGui.QColor(217, 226, 255),
    secondary_container=QtGui.QColor(64, 70, 89),
    on_secondary_container=QtGui.QColor(220, 226, 249),
    tertiary=QtGui.QColor(224, 187, 221),
    on_surface=QtGui.QColor(226, 226, 233),
    on_surface_variant=QtGui.QColor(197, 198, 208),
    outline=QtGui.QColor(143, 144, 154),
    outline_variant=QtGui.QColor(68, 70, 79),
    accent_green=QtGui.QColor(48, 209, 88),
    accent_cyan=QtGui.QColor(90, 200, 250),
    accent_amber=QtGui.QColor(255, 179, 64),
    accent_coral=QtGui.QColor(255, 84, 73),
    accent_blue=QtGui.QColor(10, 132, 255),
    accent_violet=QtGui.QColor(192, 132, 252),
)

# Exact Figma Material 3 "Blue LT" (mode 57298:14) with subtle translucency over live DWM Acrylic
LIGHT_PALETTE = M3Palette(
    name="light",
    is_dark=False,
    surface=QtGui.QColor(250, 248, 255, 222),
    surface_low=QtGui.QColor(244, 243, 250, 226),
    surface_container=QtGui.QColor(238, 237, 244, 234),
    surface_high=QtGui.QColor(232, 231, 239, 242),
    surface_highest=QtGui.QColor(226, 226, 233, 245),
    primary=QtGui.QColor(72, 94, 146),
    on_primary=QtGui.QColor(255, 255, 255),
    primary_container=QtGui.QColor(173, 195, 254),
    on_primary_container=QtGui.QColor(50, 69, 116),
    secondary_container=QtGui.QColor(217, 223, 246),
    on_secondary_container=QtGui.QColor(64, 70, 89),
    tertiary=QtGui.QColor(115, 85, 115),
    on_surface=QtGui.QColor(26, 27, 33),
    on_surface_variant=QtGui.QColor(68, 70, 79),
    outline=QtGui.QColor(117, 119, 128),
    outline_variant=QtGui.QColor(197, 198, 208),
    accent_green=QtGui.QColor(34, 180, 74),
    accent_cyan=QtGui.QColor(38, 166, 235),
    accent_amber=QtGui.QColor(235, 138, 0),
    accent_coral=QtGui.QColor(224, 52, 42),
    accent_blue=QtGui.QColor(0, 122, 255),
    accent_violet=QtGui.QColor(147, 83, 211),
)


class M3SurfaceCard(QtWidgets.QWidget):
    """Material 3 tonal surface container (`low`, `container`, `high`, `highest`) with subtle outline & elevation."""

    def __init__(
        self,
        radius: float = 20.0,
        tone: str = "container",
        elevated: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._radius = radius
        self._tone = tone
        self._elevated = elevated
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)

    def _tone_color(self, p: M3Palette) -> QtGui.QColor:
        return {
            "surface": p.surface,
            "low": p.surface_low,
            "container": p.surface_container,
            "high": p.surface_high,
            "highest": p.surface_highest,
        }.get(self._tone, p.surface_container)

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        inset = 2.5 if self._elevated else 0.75
        rect = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)

        if self._elevated:
            sh_base = QtGui.QColor(0, 0, 0, 80 if p.is_dark else 26)
            for i, mult in ((2, 0.45), (1, 0.75)):
                sc = QtGui.QColor(sh_base)
                sc.setAlpha(int(sc.alpha() * mult))
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(sc)
                painter.drawRoundedRect(rect.translated(0, i * 1.4), self._radius + i * 0.4, self._radius + i * 0.4)

        painter.setBrush(self._tone_color(p))
        border = QtGui.QColor(p.outline_variant)
        border.setAlpha(155 if p.is_dark else 185)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawRoundedRect(rect, self._radius, self._radius)


class M3Button(QtWidgets.QAbstractButton):
    """Material 3 Expressive Round Button: `filled`, `tonal`, `outlined`, or `icon`."""

    def __init__(
        self,
        text: str = "",
        variant: str = "tonal",
        active_variant: str = "filled",
        icon_name: str = None,
        checkable: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setText(text)
        self._variant = variant
        self._active_variant = active_variant
        self._icon_name = icon_name
        self._hover = 0.0
        self._pressed = False
        self.setCheckable(checkable)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumHeight(36)

        self._anim = QtCore.QVariantAnimation(self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def _on_anim(self, val):
        self._hover = float(val)
        self.update()

    def set_icon_name(self, name: str):
        self._icon_name = name
        self.update()

    def set_variant(self, variant: str):
        self._variant = variant
        self.update()

    def enterEvent(self, event):
        self._anim.stop()
        self._anim.setStartValue(self._hover)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._anim.stop()
        self._anim.setStartValue(self._hover)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def sizeHint(self):
        font = self.font()
        font.setPointSize(9)
        font.setWeight(QtGui.QFont.DemiBold)
        fm = QtGui.QFontMetrics(font)
        lbl = self.text()
        icon_w = 14 if self._icon_name else 0
        gap = 7 if (self._icon_name and lbl) else 0
        tw = fm.horizontalAdvance(lbl) if lbl else 0
        pad = 30 if lbl else 18
        return QtCore.QSize(max(36, icon_w + gap + tw + pad), max(36, self.minimumHeight()))

    def _draw_icon(self, painter: QtGui.QPainter, cx: float, cy: float, size: float, col: QtGui.QColor):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pen = QtGui.QPen(col, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        r = size * 0.5
        n = self._icon_name
        if n == "play":
            pts = QtGui.QPolygonF([
                QtCore.QPointF(cx - r * 0.5, cy - r * 0.72),
                QtCore.QPointF(cx + r * 0.76, cy),
                QtCore.QPointF(cx - r * 0.5, cy + r * 0.72),
            ])
            painter.setBrush(col)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawPolygon(pts)
        elif n == "pause":
            bw, bh = r * 0.34, r * 1.24
            painter.setBrush(col)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawRoundedRect(QtCore.QRectF(cx - r * 0.55, cy - bh / 2, bw, bh), 1.4, 1.4)
            painter.drawRoundedRect(QtCore.QRectF(cx + r * 0.21, cy - bh / 2, bw, bh), 1.4, 1.4)
        elif n == "refresh":
            arc_r = QtCore.QRectF(cx - r * 0.72, cy - r * 0.72, r * 1.44, r * 1.44)
            painter.drawArc(arc_r, 35 * 16, 285 * 16)
            painter.drawLine(QtCore.QPointF(cx + r * 0.56, cy - r * 0.42), QtCore.QPointF(cx + r * 0.80, cy - r * 0.14))
            painter.drawLine(QtCore.QPointF(cx + r * 0.56, cy - r * 0.42), QtCore.QPointF(cx + r * 0.28, cy - r * 0.30))
        elif n == "reset":
            arc_r = QtCore.QRectF(cx - r * 0.68, cy - r * 0.68, r * 1.36, r * 1.36)
            painter.drawArc(arc_r, 130 * 16, 270 * 16)
            painter.drawLine(QtCore.QPointF(cx - r * 0.44, cy - r * 0.52), QtCore.QPointF(cx - r * 0.76, cy - r * 0.52))
            painter.drawLine(QtCore.QPointF(cx - r * 0.44, cy - r * 0.52), QtCore.QPointF(cx - r * 0.44, cy - r * 0.20))
        elif n == "minimize":
            painter.drawLine(QtCore.QPointF(cx - r * 0.6, cy), QtCore.QPointF(cx + r * 0.6, cy))
        elif n == "fullscreen":
            d = r * 0.66
            painter.drawLine(QtCore.QPointF(cx + d * 0.15, cy - d), QtCore.QPointF(cx + d, cy - d))
            painter.drawLine(QtCore.QPointF(cx + d, cy - d), QtCore.QPointF(cx + d, cy - d * 0.15))
            painter.drawLine(QtCore.QPointF(cx - d * 0.15, cy + d), QtCore.QPointF(cx - d, cy + d))
            painter.drawLine(QtCore.QPointF(cx - d, cy + d), QtCore.QPointF(cx - d, cy + d * 0.15))
        elif n == "close":
            painter.drawLine(QtCore.QPointF(cx - r * 0.52, cy - r * 0.52), QtCore.QPointF(cx + r * 0.52, cy + r * 0.52))
            painter.drawLine(QtCore.QPointF(cx + r * 0.52, cy - r * 0.52), QtCore.QPointF(cx - r * 0.52, cy + r * 0.52))
        elif n == "mic":
            # Crisp Material 3 microphone capsule + cradle + stem
            cap_w, cap_h = r * 0.68, r * 1.08
            painter.drawRoundedRect(QtCore.QRectF(cx - cap_w / 2.0, cy - r * 0.85, cap_w, cap_h), cap_w / 2.0, cap_w / 2.0)
            arc_r = QtCore.QRectF(cx - r * 0.68, cy - r * 0.34, r * 1.36, r * 0.96)
            painter.drawArc(arc_r, 180 * 16, 180 * 16)
            painter.drawLine(QtCore.QPointF(cx, cy + r * 0.62), QtCore.QPointF(cx, cy + r * 0.94))
            painter.drawLine(QtCore.QPointF(cx - r * 0.36, cy + r * 0.94), QtCore.QPointF(cx + r * 0.36, cy + r * 0.94))
        painter.restore()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        inset = 1.0 if not self._pressed else 1.8
        rect = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        r = rect.height() / 2.0

        eff_variant = self._active_variant if (self.isCheckable() and self.isChecked()) else self._variant

        if eff_variant == "filled":
            bg = QtGui.QColor(p.primary)
            fg = QtGui.QColor(p.on_primary)
            border_pen = QtCore.Qt.NoPen
        elif eff_variant == "tonal":
            bg = QtGui.QColor(p.secondary_container)
            fg = QtGui.QColor(p.on_secondary_container)
            border_pen = QtCore.Qt.NoPen
        elif eff_variant == "outlined":
            bg = QtGui.QColor(p.surface_container)
            bg.setAlpha(0)
            fg = QtGui.QColor(p.on_surface)
            border_pen = QtGui.QPen(p.outline_variant if p.is_dark else p.outline, 1.1)
        else:  # icon / chip
            bg = QtGui.QColor(p.surface_high)
            fg = QtGui.QColor(p.on_surface_variant)
            border_pen = QtGui.QPen(p.outline_variant, 1.0)

        painter.setBrush(bg)
        painter.setPen(border_pen)
        painter.drawRoundedRect(rect, r, r)

        # M3 State layer on hover / press
        if self._hover > 0.01 or self._pressed:
            state_col = QtGui.QColor(fg)
            state_col.setAlpha(int(26 if self._pressed else 18 * self._hover))
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(state_col)
            painter.drawRoundedRect(rect, r, r)

        font = self.font()
        font.setPointSize(9)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        label = self.text()
        icon_size = 13.0
        gap = 6.0 if (self._icon_name and label) else 0.0
        tw = fm.horizontalAdvance(label) if label else 0
        total_w = (icon_size if self._icon_name else 0.0) + gap + tw
        sx = max(rect.left() + 10.0, rect.center().x() - total_w / 2.0)

        if self._icon_name:
            self._draw_icon(painter, sx + icon_size / 2.0, rect.center().y(), icon_size, fg)
            sx += icon_size + gap

        if label:
            painter.setPen(fg)
            painter.drawText(
                QtCore.QRectF(sx, rect.y(), max(10.0, rect.right() - sx - 8.0), rect.height()),
                QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                label,
            )


class M3SegmentedButton(QtWidgets.QWidget):
    """Official Material 3 Segmented Button with pill outline, Secondary Container active fill, and leading checkmark."""

    currentIndexChanged = QtCore.pyqtSignal(int)

    def __init__(self, items: list, parent=None):
        super().__init__(parent)
        self._items = list(items)
        self._index = 0
        self._hover_idx = -1
        self.setFixedHeight(36)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def currentIndex(self) -> int:
        return self._index

    def setCurrentIndex(self, idx: int):
        idx = max(0, min(len(self._items) - 1, int(idx)))
        if idx == self._index:
            return
        self._index = idx
        self.update()
        self.currentIndexChanged.emit(idx)

    def mouseMoveEvent(self, event):
        if self._items:
            seg_w = self.width() / len(self._items)
            self._hover_idx = max(0, min(len(self._items) - 1, int(event.x() / seg_w)))
            self.update()

    def leaveEvent(self, event):
        self._hover_idx = -1
        self.update()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._items:
            seg_w = self.width() / len(self._items)
            idx = max(0, min(len(self._items) - 1, int(event.x() / seg_w)))
            self.setCurrentIndex(idx)

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        outer = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        r = outer.height() / 2.0
        clip = QtGui.QPainterPath()
        clip.addRoundedRect(outer, r, r)

        if not self._items:
            return

        seg_w = outer.width() / len(self._items)

        painter.save()
        painter.setClipPath(clip)

        # Fill selected & hovered segments
        for i in range(len(self._items)):
            sr = QtCore.QRectF(outer.left() + i * seg_w, outer.top(), seg_w, outer.height())
            if i == self._index:
                painter.fillRect(sr, p.secondary_container)
            elif i == self._hover_idx:
                hc = QtGui.QColor(p.on_surface)
                hc.setAlpha(16)
                painter.fillRect(sr, hc)

        # Crisp M3 vertical dividers between segments
        painter.setPen(QtGui.QPen(p.outline, 1.0))
        for i in range(1, len(self._items)):
            dx = outer.left() + i * seg_w
            painter.drawLine(QtCore.QPointF(dx, outer.top()), QtCore.QPointF(dx, outer.bottom()))

        painter.restore()

        # Outer pill stroke
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(p.outline, 1.05))
        painter.drawPath(clip)

        # Segment labels + leading M3 checkmark on selected segment
        font = self.font()
        font.setPointSize(9)
        for i, label in enumerate(self._items):
            sr = QtCore.QRectF(outer.left() + i * seg_w, outer.top(), seg_w, outer.height())
            is_sel = i == self._index
            font.setWeight(QtGui.QFont.DemiBold if is_sel else QtGui.QFont.Medium)
            painter.setFont(font)
            fg = p.on_secondary_container if is_sel else p.on_surface
            fm = QtGui.QFontMetrics(font)
            tw = fm.horizontalAdvance(label)

            if is_sel:
                chk_w = 13.0
                gap = 5.0
                total_w = chk_w + gap + tw
                sx = sr.center().x() - total_w / 2.0
                cy = sr.center().y()
                painter.setPen(QtGui.QPen(fg, 1.75, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
                painter.drawLine(QtCore.QPointF(sx + 1.5, cy + 0.5), QtCore.QPointF(sx + 4.8, cy + 3.8))
                painter.drawLine(QtCore.QPointF(sx + 4.8, cy + 3.8), QtCore.QPointF(sx + 11.2, cy - 3.6))
                painter.setPen(fg)
                painter.drawText(
                    QtCore.QRectF(sx + chk_w + gap, sr.top(), tw + 4, sr.height()),
                    QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                    label,
                )
            else:
                painter.setPen(fg)
                painter.drawText(sr, QtCore.Qt.AlignCenter, label)


class M3Slider(QtWidgets.QWidget):
    """Official Material 3 Expressive Standard Slider: thick rounded pill tracks, end stop dot, and vertical pill handle."""

    valueChanged = QtCore.pyqtSignal(int)

    def __init__(self, minimum: int, maximum: int, value: int, suffix: str = "", parent=None):
        super().__init__(parent)
        self._min = minimum
        self._max = maximum
        self._val = value
        self._suffix = suffix
        self._dragging = False
        self._hovered = False
        self.setFixedHeight(22)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def value(self) -> int:
        return self._val

    def setValue(self, val: int, emit: bool = True):
        val = max(self._min, min(self._max, int(val)))
        if val != self._val:
            self._val = val
            self.update()
            if emit:
                self.valueChanged.emit(val)

    def _x_to_val(self, x: float) -> int:
        margin = 6.0
        usable = max(1.0, self.width() - 2 * margin)
        ratio = max(0.0, min(1.0, (x - margin) / usable))
        return int(round(self._min + ratio * (self._max - self._min)))

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            self.setValue(self._x_to_val(event.x()))

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.setValue(self._x_to_val(event.x()))

    def mouseReleaseEvent(self, event):
        self._dragging = False
        self.update()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        margin = 6.0
        track_h = 9.0
        cy = self.height() / 2.0
        left_x = margin
        right_x = self.width() - margin
        usable = max(1.0, right_x - left_x)
        ratio = (self._val - self._min) / max(1, self._max - self._min)
        hx = left_x + usable * ratio

        handle_w = 3.5 if self._dragging else 4.0
        handle_h = 20.0
        gap = 5.0

        painter.setPen(QtCore.Qt.NoPen)

        # Left Active Track (Primary)
        active_end = hx - handle_w / 2.0 - gap
        if active_end > left_x + 2.0:
            ar = QtCore.QRectF(left_x, cy - track_h / 2.0, active_end - left_x, track_h)
            painter.setBrush(p.primary)
            painter.drawRoundedRect(ar, 5.0, 5.0)

        # Right Inactive Track (Secondary Container)
        inactive_start = hx + handle_w / 2.0 + gap
        if right_x > inactive_start + 2.0:
            ir = QtCore.QRectF(inactive_start, cy - track_h / 2.0, right_x - inactive_start, track_h)
            painter.setBrush(p.secondary_container)
            painter.drawRoundedRect(ir, 5.0, 5.0)
            # Signature M3 end-stop dot
            painter.setBrush(p.primary)
            painter.drawEllipse(QtCore.QPointF(right_x - 5.0, cy), 1.8, 1.8)

        # Signature Material 3 Expressive Vertical Pill Handle
        hrect = QtCore.QRectF(hx - handle_w / 2.0, cy - handle_h / 2.0, handle_w, handle_h)
        painter.setBrush(p.primary)
        painter.drawRoundedRect(hrect, handle_w / 2.0, handle_w / 2.0)


class M3Switch(QtWidgets.QAbstractButton):
    """Official Material 3 Switch with Primary active track, large On Primary thumb + checkmark when ON, Outlined track when OFF."""

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self.setFixedSize(44, 24)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        self._anim = QtCore.QVariantAnimation(self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.toggled.connect(self._start_anim)

    def _on_anim(self, val):
        self._pos = max(0.0, min(1.0, float(val)))
        self.update()

    def _start_anim(self, checked: bool):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(1.25, 1.25, self.width() - 2.5, self.height() - 2.5)
        r = rect.height() / 2.0

        # Track color interpolates Surface Container Highest -> Primary
        off_bg = p.surface_highest
        on_bg = p.primary
        track_col = QtGui.QColor(
            int(off_bg.red() + (on_bg.red() - off_bg.red()) * self._pos),
            int(off_bg.green() + (on_bg.green() - off_bg.green()) * self._pos),
            int(off_bg.blue() + (on_bg.blue() - off_bg.blue()) * self._pos),
        )
        painter.setBrush(track_col)
        if self._pos < 0.5:
            painter.setPen(QtGui.QPen(p.outline, 1.6))
        else:
            painter.setPen(QtCore.Qt.NoPen)
        painter.drawRoundedRect(rect, r, r)

        # Thumb grows smoothly from 12px (OFF, Outline color) to 18px (ON, On Primary color with checkmark)
        thumb_d = 12.0 + 6.0 * self._pos
        cx_min = rect.left() + r
        cx_max = rect.right() - r
        cx = cx_min + (cx_max - cx_min) * self._pos
        cy = rect.center().y()

        off_th = p.outline
        on_th = p.on_primary
        thumb_col = QtGui.QColor(
            int(off_th.red() + (on_th.red() - off_th.red()) * self._pos),
            int(off_th.green() + (on_th.green() - off_th.green()) * self._pos),
            int(off_th.blue() + (on_th.blue() - off_th.blue()) * self._pos),
        )
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(thumb_col)
        painter.drawEllipse(QtCore.QPointF(cx, cy), thumb_d / 2.0, thumb_d / 2.0)

        # Crisp M3 checkmark icon inside ON thumb
        if self._pos > 0.65:
            chk_col = QtGui.QColor(p.primary)
            chk_col.setAlpha(int(255 * ((self._pos - 0.65) / 0.35)))
            painter.setPen(QtGui.QPen(chk_col, 1.75, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            painter.drawLine(QtCore.QPointF(cx - 4.0, cy + 0.3), QtCore.QPointF(cx - 1.2, cy + 3.2))
            painter.drawLine(QtCore.QPointF(cx - 1.2, cy + 3.2), QtCore.QPointF(cx + 4.2, cy - 3.0))


class GazeMiniMapWidget(QtWidgets.QWidget):
    """Material 3 Spatial Gaze Monitor Map that expands cleanly in fullscreen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._norm_x = 0.5
        self._norm_y = 0.5
        self._screen_x = 0
        self._screen_y = 0
        self._monitor_w = 1920
        self._monitor_h = 1080
        self._yaw = 0.0
        self._pitch = 0.0
        self._active = False
        self._trail = []
        self.setMinimumHeight(92)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def update_gaze(
        self,
        norm_x: float,
        norm_y: float,
        active: bool,
        screen_x: int = None,
        screen_y: int = None,
        monitor_w: int = None,
        monitor_h: int = None,
        yaw: float = None,
        pitch: float = None,
    ):
        self._norm_x = max(0.0, min(1.0, float(norm_x)))
        self._norm_y = max(0.0, min(1.0, float(norm_y)))
        self._active = bool(active)
        if screen_x is not None:
            self._screen_x = int(screen_x)
        if screen_y is not None:
            self._screen_y = int(screen_y)
        if monitor_w is not None:
            self._monitor_w = int(monitor_w)
        if monitor_h is not None:
            self._monitor_h = int(monitor_h)
        if yaw is not None:
            self._yaw = float(yaw)
        if pitch is not None:
            self._pitch = float(pitch)
        if active:
            self._trail.append((self._norm_x, self._norm_y))
            if len(self._trail) > 18:
                self._trail.pop(0)
        self.update()

    def paintEvent(self, event):
        win = self.window()
        p = win.get_m3_palette() if (win and hasattr(win, "get_m3_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        is_large = rect.height() >= 150.0
        painter.setBrush(p.surface_highest)
        border = QtGui.QColor(p.outline_variant)
        border.setAlpha(165)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawRoundedRect(rect, 14.0, 14.0)

        grid_color = QtGui.QColor(p.outline)
        grid_color.setAlpha(72 if p.is_dark else 65)
        painter.setPen(QtGui.QPen(grid_color, 1.0, QtCore.Qt.DashLine))
        painter.drawLine(
            QtCore.QPointF(rect.center().x(), rect.top() + 8),
            QtCore.QPointF(rect.center().x(), rect.bottom() - 8),
        )
        painter.drawLine(
            QtCore.QPointF(rect.left() + 8, rect.center().y()),
            QtCore.QPointF(rect.right() - 8, rect.center().y()),
        )

        if is_large:
            sub_col = QtGui.QColor(grid_color)
            sub_col.setAlpha(38)
            painter.setPen(QtGui.QPen(sub_col, 1.0, QtCore.Qt.DotLine))
            for frac in (0.25, 0.75):
                vx = rect.left() + rect.width() * frac
                hy = rect.top() + rect.height() * frac
                painter.drawLine(QtCore.QPointF(vx, rect.top() + 8), QtCore.QPointF(vx, rect.bottom() - 8))
                painter.drawLine(QtCore.QPointF(rect.left() + 8, hy), QtCore.QPointF(rect.right() - 8, hy))
            c = rect.center()
            ring_r = min(rect.width(), rect.height()) * 0.28
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(c, ring_r, ring_r)
            painter.drawEllipse(c, ring_r * 0.5, ring_r * 0.5)

        if len(self._trail) > 1:
            for i in range(1, len(self._trail)):
                alpha = int(195 * (i / len(self._trail)))
                p0 = QtCore.QPointF(
                    rect.left() + self._trail[i - 1][0] * rect.width(),
                    rect.top() + self._trail[i - 1][1] * rect.height(),
                )
                p1 = QtCore.QPointF(
                    rect.left() + self._trail[i][0] * rect.width(),
                    rect.top() + self._trail[i][1] * rect.height(),
                )
                t_col = QtGui.QColor(p.accent_blue)
                t_col.setAlpha(alpha)
                painter.setPen(
                    QtGui.QPen(t_col, 2.5 if is_large else 2.2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
                )
                painter.drawLine(p0, p1)

        gx = rect.left() + self._norm_x * rect.width()
        gy = rect.top() + self._norm_y * rect.height()
        glow_col = p.accent_green if self._active else p.accent_cyan

        glow_r = 22.0 if is_large else 15.0
        radial = QtGui.QRadialGradient(QtCore.QPointF(gx, gy), glow_r)
        c0 = QtGui.QColor(glow_col)
        c0.setAlpha(155 if self._active else 85)
        c1 = QtGui.QColor(glow_col)
        c1.setAlpha(0)
        radial.setColorAt(0.0, c0)
        radial.setColorAt(1.0, c1)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(radial)
        painter.drawEllipse(QtCore.QPointF(gx, gy), glow_r, glow_r)

        dot_r = 5.8 if is_large else 4.6
        painter.setBrush(QtGui.QColor(255, 255, 255, 248))
        painter.setPen(QtGui.QPen(glow_col, 2.0))
        painter.drawEllipse(QtCore.QPointF(gx, gy), dot_r, dot_r)

        hud_font = self.font()
        hud_font.setPointSize(8)
        hud_font.setWeight(QtGui.QFont.Medium)
        painter.setFont(hud_font)
        painter.setPen(p.on_surface_variant)
        painter.drawText(
            QtCore.QRectF(rect.left() + 10, rect.top() + 7, rect.width() - 20, 16),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            f"DISPLAY  {self._monitor_w}×{self._monitor_h}",
        )
        if is_large:
            painter.drawText(
                QtCore.QRectF(rect.left() + 10, rect.bottom() - 23, rect.width() - 20, 16),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                f"YAW {self._yaw:+.1f}°   PITCH {self._pitch:+.1f}°",
            )
            painter.drawText(
                QtCore.QRectF(rect.left() + 10, rect.bottom() - 23, rect.width() - 20, 16),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                f"X {self._screen_x}  •  Y {self._screen_y}",
            )


class LiquidGlassCursorOverlay(QtWidgets.QWidget):
    """Click-through translucent M3/Liquid cursor halo that softly follows the system cursor."""

    def __init__(self, radius: int = 44, parent=None):
        super().__init__(parent)
        self._radius = radius
        self._mouse_active = False

        self.setWindowFlags(
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.WindowTransparentForInput
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._resize_for_radius()

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(12)
        self._timer.timeout.connect(self._follow_cursor)

    def _resize_for_radius(self):
        pad = 16
        d = (self._radius + pad) * 2
        self.setFixedSize(d, d)

    def set_radius(self, radius: int):
        self._radius = max(20, min(110, int(radius)))
        self._resize_for_radius()
        self.update()

    def set_mouse_active(self, active: bool):
        self._mouse_active = bool(active)
        self.update()

    def start(self):
        self._follow_cursor()
        self.show()
        self._timer.start()

    def stop(self):
        self._timer.stop()
        self.hide()

    def _follow_cursor(self):
        try:
            x, y = pyautogui.position()
            self.move(x - self.width() // 2, y - self.height() // 2)
        except Exception:
            pass

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        r = float(self._radius)
        accent = QtGui.QColor(48, 209, 88) if self._mouse_active else QtGui.QColor(176, 198, 255)

        for dr, alpha in ((10.0, 22), (6.0, 42), (3.0, 68)):
            glow_col = QtGui.QColor(accent)
            glow_col.setAlpha(alpha)
            painter.setPen(QtGui.QPen(glow_col, dr))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(center, r, r)

        ring_grad = QtGui.QLinearGradient(
            center.x() - r, center.y() - r, center.x() + r, center.y() + r
        )
        ring_grad.setColorAt(0.0, QtGui.QColor(255, 255, 255, 235))
        ring_grad.setColorAt(0.45, QtGui.QColor(accent.red(), accent.green(), accent.blue(), 205))
        ring_grad.setColorAt(1.0, QtGui.QColor(180, 210, 255, 215))

        painter.setPen(QtGui.QPen(QtGui.QBrush(ring_grad), 3.6))
        painter.drawEllipse(center, r, r)

        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 140), 1.1))
        painter.drawEllipse(center, r - 2.6, r - 2.6)
