import ctypes
import math
import sys
from dataclasses import dataclass

import pyautogui
from PyQt5 import QtCore, QtGui, QtWidgets


# --- Windows 11 Native DWM Liquid Glass (Acrylic) Backdrop Helpers ---
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_SYSTEMBACKDROP_TYPE = 38

DWMWCP_ROUND = 2
DWMSBT_NONE = 1
DWMSBT_MAINWINDOW = 2       # Mica
DWMSBT_TRANSIENTWINDOW = 3  # Acrylic (true live desktop blur-behind)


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
    """Apply native Windows 11 DWM Acrylic live blur-behind, rounded corners, and hide OS caption buttons."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_STYLE)
        # Keep thick frame + caption + min/max for Aero Snap & Acrylic, strip WS_SYSMENU to hide default OS buttons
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
class LiquidPalette:
    name: str
    is_dark: bool
    # Window crystal glaze over live DWM Acrylic
    window_glaze_top: QtGui.QColor
    window_glaze_bottom: QtGui.QColor
    # Text
    text_primary: QtGui.QColor
    text_secondary: QtGui.QColor
    text_muted: QtGui.QColor
    # Glass surfaces (true alpha transparency over DWM Acrylic)
    glass_top: QtGui.QColor
    glass_bottom: QtGui.QColor
    glass_hover_top: QtGui.QColor
    glass_hover_bottom: QtGui.QColor
    meniscus_top: QtGui.QColor
    border_highlight: QtGui.QColor
    border_mid: QtGui.QColor
    border_caustic: QtGui.QColor
    inner_shadow: QtGui.QColor
    drop_shadow: QtGui.QColor
    # Accents (iOS 26 system vibrant palette)
    accent_blue: QtGui.QColor
    accent_cyan: QtGui.QColor
    accent_mint: QtGui.QColor
    accent_amber: QtGui.QColor
    accent_coral: QtGui.QColor
    accent_violet: QtGui.QColor
    # Controls
    track_bg: QtGui.QColor
    thumb_fill: QtGui.QColor
    thumb_border: QtGui.QColor
    viewport_bg: QtGui.QColor


DARK_PALETTE = LiquidPalette(
    name="dark",
    is_dark=True,
    window_glaze_top=QtGui.QColor(12, 20, 36, 58),
    window_glaze_bottom=QtGui.QColor(6, 12, 24, 72),
    text_primary=QtGui.QColor(248, 251, 255, 250),
    text_secondary=QtGui.QColor(222, 236, 255, 198),
    text_muted=QtGui.QColor(192, 212, 240, 150),
    glass_top=QtGui.QColor(255, 255, 255, 30),
    glass_bottom=QtGui.QColor(190, 222, 255, 14),
    glass_hover_top=QtGui.QColor(255, 255, 255, 48),
    glass_hover_bottom=QtGui.QColor(200, 232, 255, 24),
    meniscus_top=QtGui.QColor(255, 255, 255, 48),
    border_highlight=QtGui.QColor(255, 255, 255, 152),
    border_mid=QtGui.QColor(175, 220, 255, 44),
    border_caustic=QtGui.QColor(145, 222, 255, 98),
    inner_shadow=QtGui.QColor(0, 6, 18, 60),
    drop_shadow=QtGui.QColor(0, 4, 14, 72),
    accent_blue=QtGui.QColor(10, 132, 255),
    accent_cyan=QtGui.QColor(90, 200, 250),
    accent_mint=QtGui.QColor(48, 209, 88),
    accent_amber=QtGui.QColor(255, 159, 10),
    accent_coral=QtGui.QColor(255, 69, 58),
    accent_violet=QtGui.QColor(142, 114, 255),
    track_bg=QtGui.QColor(255, 255, 255, 38),
    thumb_fill=QtGui.QColor(255, 255, 255, 242),
    thumb_border=QtGui.QColor(255, 255, 255, 255),
    viewport_bg=QtGui.QColor(8, 13, 24, 155),
)

LIGHT_PALETTE = LiquidPalette(
    name="light",
    is_dark=False,
    window_glaze_top=QtGui.QColor(246, 251, 255, 44),
    window_glaze_bottom=QtGui.QColor(228, 240, 255, 58),
    text_primary=QtGui.QColor(12, 22, 42, 245),
    text_secondary=QtGui.QColor(22, 40, 72, 190),
    text_muted=QtGui.QColor(42, 64, 102, 148),
    glass_top=QtGui.QColor(255, 255, 255, 128),
    glass_bottom=QtGui.QColor(238, 247, 255, 76),
    glass_hover_top=QtGui.QColor(255, 255, 255, 172),
    glass_hover_bottom=QtGui.QColor(244, 250, 255, 112),
    meniscus_top=QtGui.QColor(255, 255, 255, 160),
    border_highlight=QtGui.QColor(255, 255, 255, 242),
    border_mid=QtGui.QColor(170, 205, 245, 115),
    border_caustic=QtGui.QColor(115, 185, 255, 148),
    inner_shadow=QtGui.QColor(45, 82, 145, 22),
    drop_shadow=QtGui.QColor(22, 48, 96, 30),
    accent_blue=QtGui.QColor(0, 122, 255),
    accent_cyan=QtGui.QColor(38, 175, 245),
    accent_mint=QtGui.QColor(36, 186, 84),
    accent_amber=QtGui.QColor(245, 146, 0),
    accent_coral=QtGui.QColor(255, 59, 48),
    accent_violet=QtGui.QColor(115, 86, 245),
    track_bg=QtGui.QColor(20, 46, 92, 42),
    thumb_fill=QtGui.QColor(255, 255, 255, 252),
    thumb_border=QtGui.QColor(255, 255, 255, 255),
    viewport_bg=QtGui.QColor(12, 18, 30, 170),
)


def draw_liquid_glass_surface(
    painter: QtGui.QPainter,
    rect: QtCore.QRectF,
    radius: float,
    palette: LiquidPalette,
    backdrop_pixmap: QtGui.QPixmap = None,
    backdrop_offset: QtCore.QPoint = None,
    tint_color: QtGui.QColor = None,
    hover_amount: float = 0.0,
    border_width: float = 1.25,
    draw_shadow: bool = True,
):
    """Render an authentic iOS 26 Liquid Glass surface with true alpha translucency, specular sheen, and prismatic rim."""
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)

    # 1. Soft diffused outer shadow for floating elevation
    if draw_shadow:
        for i, alpha_scale in ((3, 0.18), (2, 0.28), (1, 0.40)):
            sh_rect = rect.adjusted(-i * 0.5, i * 1.1, i * 0.5, i * 2.0)
            sh_path = QtGui.QPainterPath()
            sh_path.addRoundedRect(sh_rect, radius + i, radius + i)
            sh_color = QtGui.QColor(palette.drop_shadow)
            sh_color.setAlpha(int(sh_color.alpha() * alpha_scale))
            painter.fillPath(sh_path, sh_color)

    # 2. Clipped glass interior
    painter.save()
    painter.setClipPath(path)

    # Optional live-blurred video refraction (used for floating HUD/dock over live webcam feed)
    if backdrop_pixmap is not None and not backdrop_pixmap.isNull() and backdrop_offset is not None:
        src_rect = QtCore.QRectF(
            backdrop_offset.x() + rect.x(),
            backdrop_offset.y() + rect.y(),
            rect.width(),
            rect.height(),
        )
        painter.drawPixmap(rect, backdrop_pixmap, src_rect)

    # 3. True translucent vertical glass luminance fill
    top_col = QtGui.QColor(palette.glass_top)
    bot_col = QtGui.QColor(palette.glass_bottom)
    if hover_amount > 0.01:
        ht = palette.glass_hover_top
        hb = palette.glass_hover_bottom
        top_col = QtGui.QColor(
            int(top_col.red() + (ht.red() - top_col.red()) * hover_amount),
            int(top_col.green() + (ht.green() - top_col.green()) * hover_amount),
            int(top_col.blue() + (ht.blue() - top_col.blue()) * hover_amount),
            int(top_col.alpha() + (ht.alpha() - top_col.alpha()) * hover_amount),
        )
        bot_col = QtGui.QColor(
            int(bot_col.red() + (hb.red() - bot_col.red()) * hover_amount),
            int(bot_col.green() + (hb.green() - bot_col.green()) * hover_amount),
            int(bot_col.blue() + (hb.blue() - bot_col.blue()) * hover_amount),
            int(bot_col.alpha() + (hb.alpha() - bot_col.alpha()) * hover_amount),
        )

    fill_grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomLeft())
    fill_grad.setColorAt(0.0, top_col)
    fill_grad.setColorAt(1.0, bot_col)
    painter.fillRect(rect, fill_grad)

    # Optional chromatic glass tint (active buttons / notifications)
    if tint_color is not None and tint_color.alpha() > 0:
        t_top = QtGui.QColor(tint_color)
        t_bot = QtGui.QColor(tint_color)
        t_bot.setAlpha(max(10, int(tint_color.alpha() * 0.62)))
        tint_grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        tint_grad.setColorAt(0.0, t_top)
        tint_grad.setColorAt(1.0, t_bot)
        painter.fillRect(rect, tint_grad)

    # 4. Signature iOS 26 top curved specular meniscus reflection
    meniscus_h = max(14.0, min(rect.height() * 0.42, 46.0))
    meniscus_rect = QtCore.QRectF(rect.x(), rect.y(), rect.width(), meniscus_h)
    meniscus_grad = QtGui.QLinearGradient(meniscus_rect.topLeft(), meniscus_rect.bottomLeft())
    m_top = QtGui.QColor(palette.meniscus_top)
    m_top.setAlpha(min(255, int(m_top.alpha() * (1.0 + 0.35 * hover_amount))))
    m_end = QtGui.QColor(m_top.red(), m_top.green(), m_top.blue(), 0)
    meniscus_grad.setColorAt(0.0, m_top)
    meniscus_grad.setColorAt(1.0, m_end)
    painter.fillRect(meniscus_rect, meniscus_grad)

    # 5. Subtle bottom internal caustic bounce
    bounce_h = max(8.0, min(rect.height() * 0.22, 22.0))
    bounce_rect = QtCore.QRectF(rect.x(), rect.bottom() - bounce_h, rect.width(), bounce_h)
    bounce_grad = QtGui.QLinearGradient(bounce_rect.bottomLeft(), bounce_rect.topLeft())
    b_col = QtGui.QColor(palette.border_caustic)
    b_col.setAlpha(int(b_col.alpha() * (0.30 if palette.is_dark else 0.22)))
    bounce_grad.setColorAt(0.0, b_col)
    bounce_grad.setColorAt(1.0, QtGui.QColor(b_col.red(), b_col.green(), b_col.blue(), 0))
    painter.fillRect(bounce_rect, bounce_grad)

    painter.restore()

    # 6. Prismatic directional specular rim border
    rim_rect = rect.adjusted(
        border_width / 2.0, border_width / 2.0, -border_width / 2.0, -border_width / 2.0
    )
    rim_path = QtGui.QPainterPath()
    rim_path.addRoundedRect(rim_rect, max(1.0, radius - 0.5), max(1.0, radius - 0.5))

    rim_grad = QtGui.QLinearGradient(rim_rect.topLeft(), rim_rect.bottomRight())
    rim_grad.setColorAt(0.0, palette.border_highlight)
    rim_grad.setColorAt(0.35, palette.border_mid)
    rim_grad.setColorAt(0.72, palette.border_mid)
    rim_grad.setColorAt(1.0, palette.border_caustic)

    pen = QtGui.QPen(QtGui.QBrush(rim_grad), border_width)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawPath(rim_path)

    painter.restore()


class LiquidGlassPanel(QtWidgets.QWidget):
    """True translucent iOS 26 Liquid Glass panel over native DWM Acrylic (or live blurred video)."""

    def __init__(
        self,
        radius: float = 22.0,
        tint_color: QtGui.QColor = None,
        draw_shadow: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self._radius = radius
        self._tint_color = tint_color
        self._draw_shadow = draw_shadow
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)

    def set_tint_color(self, color: QtGui.QColor):
        self._tint_color = color
        self.update()

    def _get_backdrop(self):
        # If nested inside a viewport that provides live blurred video refraction, use that!
        p = self.parentWidget()
        if p is not None and hasattr(p, "get_live_video_blur"):
            palette, blur_pm = p.get_live_video_blur()
            if blur_pm is not None:
                return palette, blur_pm, self.pos()
        win = self.window()
        if win is not None and hasattr(win, "get_liquid_palette"):
            return win.get_liquid_palette(), None, None
        return DARK_PALETTE, None, None

    def paintEvent(self, event):
        palette, blur_pm, offset = self._get_backdrop()
        painter = QtGui.QPainter(self)
        inset = 2.5 if self._draw_shadow else 0.5
        rect = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        draw_liquid_glass_surface(
            painter,
            rect,
            radius=self._radius,
            palette=palette,
            backdrop_pixmap=blur_pm,
            backdrop_offset=offset,
            tint_color=self._tint_color,
            draw_shadow=self._draw_shadow,
        )


class LiquidGlassButton(QtWidgets.QAbstractButton):
    """Tactile iOS 26 Liquid Glass capsule button with smooth hover/press physics and crisp vector icons."""

    def __init__(
        self,
        text: str = "",
        icon_name: str = None,
        accent: str = None,
        radius: float = 18.0,
        checkable: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setText(text)
        self._icon_name = icon_name
        self._accent = accent
        self._radius = radius
        self._hover_val = 0.0
        self._pressed = False
        self.setCheckable(checkable)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumHeight(38)

        self._hover_anim = QtCore.QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_anim)

    def _on_hover_anim(self, val):
        self._hover_val = float(val)
        self.update()

    def set_accent(self, accent: str):
        self._accent = accent
        self.update()

    def set_icon_name(self, icon_name: str):
        self._icon_name = icon_name
        self.update()

    def enterEvent(self, event):
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_val)
        self._hover_anim.setEndValue(1.0)
        self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_val)
        self._hover_anim.setEndValue(0.0)
        self._hover_anim.start()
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
        label = self.text()
        icon_w = 15 if self._icon_name else 0
        gap = 7 if (self._icon_name and label) else 0
        text_w = fm.horizontalAdvance(label) if label else 0
        pad_x = 28 if label else 18
        return QtCore.QSize(max(36, icon_w + gap + text_w + pad_x), max(36, self.minimumHeight()))

    def _resolve_accent(self, palette: LiquidPalette):
        mapping = {
            "blue": palette.accent_blue,
            "cyan": palette.accent_cyan,
            "mint": palette.accent_mint,
            "amber": palette.accent_amber,
            "coral": palette.accent_coral,
            "violet": palette.accent_violet,
        }
        return mapping.get(self._accent)

    def _draw_vector_icon(self, painter: QtGui.QPainter, cx: float, cy: float, size: float, color: QtGui.QColor):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pen = QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        r = size * 0.5

        name = self._icon_name
        if name == "play":
            pts = QtGui.QPolygonF([
                QtCore.QPointF(cx - r * 0.55, cy - r * 0.72),
                QtCore.QPointF(cx + r * 0.78, cy),
                QtCore.QPointF(cx - r * 0.55, cy + r * 0.72),
            ])
            painter.setBrush(color)
            painter.drawPolygon(pts)
        elif name == "pause":
            bw = r * 0.34
            bh = r * 1.25
            painter.setBrush(color)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawRoundedRect(QtCore.QRectF(cx - r * 0.58, cy - bh / 2, bw, bh), 1.5, 1.5)
            painter.drawRoundedRect(QtCore.QRectF(cx + r * 0.24, cy - bh / 2, bw, bh), 1.5, 1.5)
        elif name == "cursor":
            pts = QtGui.QPolygonF([
                QtCore.QPointF(cx - r * 0.55, cy - r * 0.75),
                QtCore.QPointF(cx - r * 0.55, cy + r * 0.65),
                QtCore.QPointF(cx - r * 0.12, cy + r * 0.26),
                QtCore.QPointF(cx + r * 0.20, cy + r * 0.78),
                QtCore.QPointF(cx + r * 0.42, cy + r * 0.66),
                QtCore.QPointF(cx + r * 0.10, cy + r * 0.16),
                QtCore.QPointF(cx + r * 0.62, cy + r * 0.14),
            ])
            painter.setBrush(color)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawPolygon(pts)
        elif name == "crosshair":
            painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.62, r * 0.62)
            painter.drawLine(QtCore.QPointF(cx - r, cy), QtCore.QPointF(cx - r * 0.32, cy))
            painter.drawLine(QtCore.QPointF(cx + r * 0.32, cy), QtCore.QPointF(cx + r, cy))
            painter.drawLine(QtCore.QPointF(cx, cy - r), QtCore.QPointF(cx, cy - r * 0.32))
            painter.drawLine(QtCore.QPointF(cx, cy + r * 0.32), QtCore.QPointF(cx, cy + r))
            painter.setBrush(color)
            painter.drawEllipse(QtCore.QPointF(cx, cy), 1.6, 1.6)
        elif name == "halo":
            painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.78, r * 0.78)
            painter.setPen(QtGui.QPen(color, 1.2))
            painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.36, r * 0.36)
        elif name == "sun":
            painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.42, r * 0.42)
            for deg in range(0, 360, 45):
                rad = math.radians(deg)
                painter.drawLine(
                    QtCore.QPointF(cx + math.cos(rad) * r * 0.68, cy + math.sin(rad) * r * 0.68),
                    QtCore.QPointF(cx + math.cos(rad) * r * 0.96, cy + math.sin(rad) * r * 0.96),
                )
        elif name == "moon":
            path = QtGui.QPainterPath()
            path.addEllipse(QtCore.QPointF(cx, cy), r * 0.72, r * 0.72)
            cut = QtGui.QPainterPath()
            cut.addEllipse(QtCore.QPointF(cx + r * 0.34, cy - r * 0.24), r * 0.62, r * 0.62)
            crescent = path.subtracted(cut)
            painter.setBrush(color)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawPath(crescent)
        elif name == "refresh":
            arc_rect = QtCore.QRectF(cx - r * 0.72, cy - r * 0.72, r * 1.44, r * 1.44)
            painter.drawArc(arc_rect, 35 * 16, 285 * 16)
            painter.drawLine(QtCore.QPointF(cx + r * 0.56, cy - r * 0.42), QtCore.QPointF(cx + r * 0.80, cy - r * 0.14))
            painter.drawLine(QtCore.QPointF(cx + r * 0.56, cy - r * 0.42), QtCore.QPointF(cx + r * 0.28, cy - r * 0.30))
        elif name == "reset":
            arc_rect = QtCore.QRectF(cx - r * 0.68, cy - r * 0.68, r * 1.36, r * 1.36)
            painter.drawArc(arc_rect, 130 * 16, 270 * 16)
            painter.drawLine(QtCore.QPointF(cx - r * 0.44, cy - r * 0.52), QtCore.QPointF(cx - r * 0.76, cy - r * 0.52))
            painter.drawLine(QtCore.QPointF(cx - r * 0.44, cy - r * 0.52), QtCore.QPointF(cx - r * 0.44, cy - r * 0.20))
        elif name == "minimize":
            painter.drawLine(QtCore.QPointF(cx - r * 0.6, cy), QtCore.QPointF(cx + r * 0.6, cy))
        elif name == "maximize":
            painter.drawRoundedRect(QtCore.QRectF(cx - r * 0.52, cy - r * 0.52, r * 1.04, r * 1.04), 2.0, 2.0)
        elif name == "close":
            painter.drawLine(QtCore.QPointF(cx - r * 0.52, cy - r * 0.52), QtCore.QPointF(cx + r * 0.52, cy + r * 0.52))
            painter.drawLine(QtCore.QPointF(cx + r * 0.52, cy - r * 0.52), QtCore.QPointF(cx - r * 0.52, cy + r * 0.52))
        painter.restore()

    def paintEvent(self, event):
        win = self.window()
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        inset = 2.0 if not self._pressed else 3.0
        rect = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        radius = min(self._radius, rect.height() / 2.0)

        accent_col = self._resolve_accent(palette)
        tint = None
        text_col = palette.text_primary

        is_active = (self.isCheckable() and self.isChecked()) or (not self.isCheckable() and accent_col is not None)
        if is_active and accent_col is not None:
            tint = QtGui.QColor(accent_col)
            alpha = 185 if not self._pressed else 215
            if not self.isCheckable():
                alpha = 148 + int(32 * self._hover_val)
            tint.setAlpha(alpha)
            text_col = QtGui.QColor(255, 255, 255, 250)
        elif not self.isEnabled():
            text_col = palette.text_muted

        draw_liquid_glass_surface(
            painter,
            rect,
            radius=radius,
            palette=palette,
            tint_color=tint,
            hover_amount=self._hover_val,
            border_width=1.2,
            draw_shadow=False,
        )

        font = self.font()
        font.setPointSize(9)
        font.setWeight(QtGui.QFont.DemiBold)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        label = self.text()
        icon_size = 14.0 if label else 13.0
        gap = 7.0 if (self._icon_name and label) else 0.0
        text_w = fm.horizontalAdvance(label) if label else 0
        total_w = (icon_size if self._icon_name else 0.0) + gap + text_w
        start_x = max(rect.left() + 10.0, rect.center().x() - total_w / 2.0)

        if self._icon_name:
            self._draw_vector_icon(painter, start_x + icon_size / 2.0, rect.center().y(), icon_size, text_col)
            start_x += icon_size + gap

        if label:
            painter.setPen(text_col)
            avail_w = max(10.0, rect.right() - start_x - 8.0)
            text_rect = QtCore.QRectF(start_x, rect.y(), avail_w, rect.height())
            painter.drawText(text_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)


class LiquidGlassToggle(QtWidgets.QAbstractButton):
    """Authentic iOS 26 pill toggle switch with smooth animated translucent glass knob."""

    def __init__(self, checked: bool = False, accent: str = "mint", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self._accent = accent
        self._pos = 1.0 if checked else 0.0
        self.setFixedSize(46, 26)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        self._anim = QtCore.QVariantAnimation(self)
        self._anim.setDuration(200)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutBack)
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
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        r = rect.height() / 2.0

        accent = palette.accent_mint if self._accent == "mint" else palette.accent_blue
        off_col = palette.track_bg
        track_col = QtGui.QColor(
            int(off_col.red() + (accent.red() - off_col.red()) * self._pos),
            int(off_col.green() + (accent.green() - off_col.green()) * self._pos),
            int(off_col.blue() + (accent.blue() - off_col.blue()) * self._pos),
            int(off_col.alpha() + (225 - off_col.alpha()) * self._pos),
        )

        painter.setBrush(track_col)
        painter.setPen(QtGui.QPen(palette.border_highlight, 1.0))
        painter.drawRoundedRect(rect, r, r)

        thumb_h = rect.height() - 5.0
        thumb_w = thumb_h + 4.0
        x_min = rect.x() + 2.5
        x_max = rect.right() - thumb_w - 2.5
        tx = x_min + (x_max - x_min) * self._pos
        ty = rect.y() + 2.5
        thumb_rect = QtCore.QRectF(tx, ty, thumb_w, thumb_h)

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(0, 0, 0, 50))
        painter.drawRoundedRect(thumb_rect.translated(0, 1.2), thumb_h / 2.0, thumb_h / 2.0)

        tgrad = QtGui.QLinearGradient(thumb_rect.topLeft(), thumb_rect.bottomLeft())
        tgrad.setColorAt(0.0, QtGui.QColor(255, 255, 255, 252))
        tgrad.setColorAt(1.0, QtGui.QColor(232, 242, 255, 232))
        painter.setBrush(tgrad)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 255), 0.9))
        painter.drawRoundedRect(thumb_rect, thumb_h / 2.0, thumb_h / 2.0)


class LiquidGlassSegmentedControl(QtWidgets.QWidget):
    """iOS 26 floating liquid capsule segmented control with sliding frosted lens thumb."""

    currentIndexChanged = QtCore.pyqtSignal(int)

    def __init__(self, items: list, parent=None):
        super().__init__(parent)
        self._items = list(items)
        self._index = 0
        self._thumb_pos = 0.0
        self._hover_idx = -1
        self.setFixedHeight(36)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        self._anim = QtCore.QVariantAnimation(self)
        self._anim.setDuration(230)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def _on_anim(self, val):
        self._thumb_pos = float(val)
        self.update()

    def currentIndex(self) -> int:
        return self._index

    def setCurrentIndex(self, idx: int):
        idx = max(0, min(len(self._items) - 1, int(idx)))
        if idx == self._index:
            return
        self._index = idx
        self._anim.stop()
        self._anim.setStartValue(self._thumb_pos)
        self._anim.setEndValue(float(idx))
        self._anim.start()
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
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        outer = QtCore.QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        draw_liquid_glass_surface(
            painter,
            outer,
            radius=outer.height() / 2.0,
            palette=palette,
            border_width=1.1,
            draw_shadow=False,
        )

        if not self._items:
            return

        pad = 3.0
        inner = outer.adjusted(pad, pad, -pad, -pad)
        seg_w = inner.width() / len(self._items)

        thumb_rect = QtCore.QRectF(
            inner.x() + self._thumb_pos * seg_w,
            inner.y(),
            seg_w,
            inner.height(),
        )
        thumb_tint = (
            QtGui.QColor(255, 255, 255, 44) if palette.is_dark else QtGui.QColor(255, 255, 255, 190)
        )
        draw_liquid_glass_surface(
            painter,
            thumb_rect,
            radius=thumb_rect.height() / 2.0,
            palette=palette,
            tint_color=thumb_tint,
            border_width=1.15,
            draw_shadow=False,
        )

        font = self.font()
        font.setPointSize(9)
        for i, label in enumerate(self._items):
            s_rect = QtCore.QRectF(inner.x() + i * seg_w, inner.y(), seg_w, inner.height())
            is_sel = i == self._index
            font.setWeight(QtGui.QFont.DemiBold if is_sel else QtGui.QFont.Medium)
            painter.setFont(font)
            if is_sel or i == self._hover_idx:
                painter.setPen(palette.text_primary)
            else:
                painter.setPen(palette.text_secondary)
            painter.drawText(s_rect, QtCore.Qt.AlignCenter, label)


class LiquidGlassSlider(QtWidgets.QWidget):
    """Sleek iOS 26 glass slider with translucent rail, cyan-blue glow fill, and floating liquid capsule knob."""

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
        margin = 14.0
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
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        margin = 14.0
        track_h = 6.0
        cy = self.height() / 2.0
        track_rect = QtCore.QRectF(margin, cy - track_h / 2.0, self.width() - 2 * margin, track_h)

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(palette.track_bg)
        painter.drawRoundedRect(track_rect, track_h / 2.0, track_h / 2.0)

        ratio = (self._val - self._min) / max(1, self._max - self._min)
        fill_w = max(track_h, track_rect.width() * ratio)
        fill_rect = QtCore.QRectF(track_rect.x(), track_rect.y(), fill_w, track_h)
        grad = QtGui.QLinearGradient(fill_rect.topLeft(), fill_rect.topRight())
        grad.setColorAt(0.0, palette.accent_blue)
        grad.setColorAt(1.0, palette.accent_cyan)
        painter.setBrush(grad)
        painter.drawRoundedRect(fill_rect, track_h / 2.0, track_h / 2.0)

        knob_w = 24.0 if (self._dragging or self._hovered) else 22.0
        knob_h = 16.0 if (self._dragging or self._hovered) else 15.0
        kx = track_rect.x() + track_rect.width() * ratio - knob_w / 2.0
        ky = cy - knob_h / 2.0
        knob_rect = QtCore.QRectF(kx, ky, knob_w, knob_h)

        painter.setBrush(QtGui.QColor(0, 0, 0, 58))
        painter.drawRoundedRect(knob_rect.translated(0, 1.5), knob_h / 2.0, knob_h / 2.0)

        kgrad = QtGui.QLinearGradient(knob_rect.topLeft(), knob_rect.bottomLeft())
        kgrad.setColorAt(0.0, QtGui.QColor(255, 255, 255, 252))
        kgrad.setColorAt(1.0, QtGui.QColor(220, 236, 255, 235))
        painter.setBrush(kgrad)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 255), 1.1))
        painter.drawRoundedRect(knob_rect, knob_h / 2.0, knob_h / 2.0)


class GazeMiniMapWidget(QtWidgets.QWidget):
    """Responsive Liquid Glass spatial monitor map that expands with rich detail in fullscreen."""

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
        self.setMinimumHeight(86)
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
        palette = win.get_liquid_palette() if (win and hasattr(win, "get_liquid_palette")) else DARK_PALETTE

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = QtCore.QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -2.0)
        is_large = rect.height() >= 155.0
        bg = QtGui.QColor(6, 12, 24, 102) if palette.is_dark else QtGui.QColor(255, 255, 255, 102)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(palette.border_mid, 1.0))
        painter.drawRoundedRect(rect, 14.0 if is_large else 12.0, 14.0 if is_large else 12.0)

        # Subtle rule-of-thirds / center crosshair grid
        grid_color = QtGui.QColor(255, 255, 255, 24) if palette.is_dark else QtGui.QColor(20, 45, 95, 26)
        grid_pen = QtGui.QPen(grid_color, 1.0, QtCore.Qt.DashLine)
        painter.setPen(grid_pen)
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
            sub_col.setAlpha(max(12, sub_col.alpha() // 2))
            painter.setPen(QtGui.QPen(sub_col, 1.0, QtCore.Qt.DotLine))
            for frac in (0.25, 0.75):
                vx = rect.left() + rect.width() * frac
                hy = rect.top() + rect.height() * frac
                painter.drawLine(QtCore.QPointF(vx, rect.top() + 8), QtCore.QPointF(vx, rect.bottom() - 8))
                painter.drawLine(QtCore.QPointF(rect.left() + 8, hy), QtCore.QPointF(rect.right() - 8, hy))

            # Subtle concentric calibration rings in center
            c = rect.center()
            ring_r = min(rect.width(), rect.height()) * 0.28
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(c, ring_r, ring_r)
            painter.drawEllipse(c, ring_r * 0.5, ring_r * 0.5)

        if len(self._trail) > 1:
            for i in range(1, len(self._trail)):
                alpha = int(160 * (i / len(self._trail)))
                p0 = QtCore.QPointF(
                    rect.left() + self._trail[i - 1][0] * rect.width(),
                    rect.top() + self._trail[i - 1][1] * rect.height(),
                )
                p1 = QtCore.QPointF(
                    rect.left() + self._trail[i][0] * rect.width(),
                    rect.top() + self._trail[i][1] * rect.height(),
                )
                t_col = QtGui.QColor(palette.accent_cyan)
                t_col.setAlpha(alpha)
                painter.setPen(
                    QtGui.QPen(t_col, 2.6 if is_large else 2.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
                )
                painter.drawLine(p0, p1)

        gx = rect.left() + self._norm_x * rect.width()
        gy = rect.top() + self._norm_y * rect.height()
        glow_col = palette.accent_mint if self._active else palette.accent_cyan

        glow_r = 24.0 if is_large else 16.0
        radial = QtGui.QRadialGradient(QtCore.QPointF(gx, gy), glow_r)
        c0 = QtGui.QColor(glow_col)
        c0.setAlpha(165 if self._active else 90)
        c1 = QtGui.QColor(glow_col)
        c1.setAlpha(0)
        radial.setColorAt(0.0, c0)
        radial.setColorAt(1.0, c1)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(radial)
        painter.drawEllipse(QtCore.QPointF(gx, gy), glow_r, glow_r)

        if is_large:
            # Outer thin target ring in fullscreen
            ring_col = QtGui.QColor(glow_col)
            ring_col.setAlpha(150)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(ring_col, 1.3))
            painter.drawEllipse(QtCore.QPointF(gx, gy), 11.5, 11.5)

        dot_r = 6.0 if is_large else 4.5
        painter.setBrush(QtGui.QColor(255, 255, 255, 245))
        painter.setPen(QtGui.QPen(glow_col, 2.0 if is_large else 1.8))
        painter.drawEllipse(QtCore.QPointF(gx, gy), dot_r, dot_r)

        if is_large:
            hud_font = self.font()
            hud_font.setPointSize(8)
            hud_font.setWeight(QtGui.QFont.Medium)
            painter.setFont(hud_font)
            painter.setPen(palette.text_muted)
            painter.drawText(
                QtCore.QRectF(rect.left() + 10, rect.top() + 8, rect.width() - 20, 18),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                f"DISPLAY  {self._monitor_w}×{self._monitor_h}",
            )
            painter.drawText(
                QtCore.QRectF(rect.left() + 10, rect.bottom() - 24, rect.width() - 20, 18),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                f"YAW {self._yaw:+.1f}°   PITCH {self._pitch:+.1f}°",
            )
            painter.drawText(
                QtCore.QRectF(rect.left() + 10, rect.bottom() - 24, rect.width() - 20, 18),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                f"X {self._screen_x}  •  Y {self._screen_y}",
            )


class LiquidGlassCursorOverlay(QtWidgets.QWidget):
    """Click-through iOS 26 Liquid Glass halo that softly follows the system cursor."""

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
        accent = QtGui.QColor(48, 209, 88) if self._mouse_active else QtGui.QColor(90, 200, 250)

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
        ring_grad.setColorAt(0.45, QtGui.QColor(accent.red(), accent.green(), accent.blue(), 195))
        ring_grad.setColorAt(1.0, QtGui.QColor(180, 225, 255, 215))

        painter.setPen(QtGui.QPen(QtGui.QBrush(ring_grad), 3.6))
        painter.drawEllipse(center, r, r)

        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 140), 1.1))
        painter.drawEllipse(center, r - 2.6, r - 2.6)
