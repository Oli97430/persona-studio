"""Look of the Persona Studio window: colors, style sheet, icons and switches."""

from __future__ import annotations

import os

from PySide6.QtCore import Property, QByteArray, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QCheckBox

WINDOW = "#0f1216"
PANEL = "#171b21"
RAISED = "#20262e"
HOVER = "#2a313b"
BORDER = "#2c343f"
TEXT = "#e9edf1"
MUTED = "#98a3b0"
ACCENT = "#5fe3a8"
ACCENT_TEXT = "#08150f"
LIVE = "#ff5a5f"

_MEDIA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")
LOGO_PATH = os.path.join(_MEDIA, "logo.svg")
# Style sheets want forward slashes, on Windows too.
_CHEVRON = os.path.join(_MEDIA, "chevron.svg").replace("\\", "/")

# 24 x 24 outlines. "currentColor" is replaced when an icon is drawn.
_ICONS = {
    "face": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.400 3.600-7 8-7s8 2.600 8 7"/>',
    "media": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.500" cy="9.500" r="1.500"/>'
             '<path d="M4 18l5-5 3 3 4-5 4 5"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "create": '<path d="M12 3l1.800 5.200L19 10l-5.200 1.800L12 17l-1.800-5.200L5 10l5.200-1.800z"/>'
              '<path d="M19 16v5M16.500 18.500h5"/>',
    "gallery": '<rect x="3" y="3" width="7.500" height="7.500" rx="2"/><rect x="13.500" y="3" width="7.500" height="7.500" rx="2"/>'
               '<rect x="3" y="13.500" width="7.500" height="7.500" rx="2"/><rect x="13.500" y="13.500" width="7.500" height="7.500" rx="2"/>',
    "random": '<path d="M3 7h3c5 0 7 10 12 10h3M3 17h3c2 0 3.500-1.600 4.800-3.700M13.500 10C14.800 8.200 16 7 18 7h3"/>'
              '<path d="M18.500 4.500L21 7l-2.500 2.500M18.500 14.500L21 17l-2.500 2.500"/>',
    "swap": '<path d="M7 4v15M3.500 15.500L7 19l3.500-3.500M17 20V5M13.500 8.500L17 5l3.500 3.500"/>',
    "refresh": '<path d="M20 12a8 8 0 1 1-2.500-5.800M20 3v4.500h-4.500"/>',
    "camera": '<rect x="2.500" y="6" width="13" height="12" rx="3"/><path d="M15.500 11l6-3.500v9l-6-3.500"/>',
    "play": '<path d="M7 4.500v15l12-7.500z" fill="currentColor"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/>',
    "pause": '<path d="M8.500 5.500v13M15.500 5.500v13" stroke-width="3.600"/>',
    "eye": '<path d="M2 12s3.600-7 10-7 10 7 10 7-3.600 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
}


def _render(svg: bytes, size: int) -> QPixmap:
    # Twice the size, so that it stays sharp on a scaled display.
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg)).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return pixmap


def icon_pixmap(name: str, size: int = 18, color: str = TEXT) -> QPixmap:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.800" stroke-linecap="round" '
        f'stroke-linejoin="round">{_ICONS[name]}</svg>'
    )
    return _render(svg.replace("currentColor", color).encode(), size)


def icon(name: str, color: str = TEXT) -> QIcon:
    result = QIcon(icon_pixmap(name, color=color))
    result.addPixmap(icon_pixmap(name, color="#626c78"), QIcon.Mode.Disabled)
    return result


def logo_pixmap(size: int) -> QPixmap:
    try:
        with open(LOGO_PATH, "rb") as file:
            return _render(file.read(), size)
    except OSError:
        return QPixmap()


def app_icon() -> QIcon:
    result = QIcon()
    for size in (16, 24, 32, 64, 128):
        result.addPixmap(logo_pixmap(size))
    return result


class Switch(QCheckBox):
    """A check box drawn as a sliding switch, at the right of its text."""

    _WIDTH, _HEIGHT = 36, 20

    def __init__(self, text: str, initial: bool = False, tooltip: str = ""):
        super().__init__(text)
        self.setChecked(initial)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._position = float(initial)
        self._animation = QPropertyAnimation(self, b"position", self)
        self._animation.setDuration(140)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._slide)

    def _slide(self, checked: bool) -> None:
        self._animation.stop()
        if self.isVisible():
            self._animation.setEndValue(float(checked))
            self._animation.start()
        else:
            self._set_position(float(checked))

    def _get_position(self) -> float:
        return self._position

    def _set_position(self, value: float) -> None:
        self._position = value
        self.update()

    position = Property(float, _get_position, _set_position)

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        return QSize(metrics.horizontalAdvance(self.text()) + self._WIDTH + 14,
                     max(metrics.height(), self._HEIGHT) + 8)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, position) -> bool:
        return self.rect().contains(position)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled = self.isEnabled()
        painter.setPen(QColor(TEXT if enabled else "#626c78"))
        painter.drawText(self.rect().adjusted(0, 0, -self._WIDTH - 8, 0),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())

        track = QRectF(self.width() - self._WIDTH - 1, (self.height() - self._HEIGHT) / 2,
                       self._WIDTH, self._HEIGHT)
        off, on = QColor("#3a4450"), QColor(ACCENT)
        amount = self._position if enabled else 0.0
        color = QColor.fromRgbF(*(a + (b - a) * amount for a, b in zip(
            off.getRgbF()[:3], on.getRgbF()[:3])))
        painter.setPen(QColor(TEXT) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(track, self._HEIGHT / 2, self._HEIGHT / 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT_TEXT if self._position > 0.5 and enabled else "#d5dbe1"))
        knob = self._HEIGHT - 6
        travel = self._WIDTH - knob - 6
        painter.drawEllipse(QRectF(track.left() + 3 + travel * self._position, track.top() + 3, knob, knob))


QSS = f"""
QWidget {{
    color: {TEXT};
    font-family: "Segoe UI", "Noto Sans", Arial, sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog, QWidget#simple, QWidget#mapper {{ background: {WINDOW}; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 18px; font-weight: 600; }}
QLabel#heading {{ font-size: 14px; font-weight: 600; }}
QLabel#stageTitle {{ font-size: 22px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#value {{ color: {ACCENT}; font-weight: 600; }}
QLabel#linkLabel {{ color: {MUTED}; }}
QLabel#linkLabel:hover {{ color: {ACCENT}; }}
QLabel#badge {{
    background: {RAISED}; color: {MUTED};
    border-radius: 12px; padding: 4px 12px; font-weight: 600;
}}
QLabel#badge[live="paused"] {{ background: #f2b84b; color: #1f1503; }}
QLabel#badge[live="true"] {{ background: {LIVE}; color: #1c0506; }}
QFrame#card, QGroupBox {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QWidget#stage, QWidget#preview {{ background: #090b0e; border-radius: 12px; }}
QPushButton, QComboBox, QLineEdit {{
    background: {RAISED};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 22px;
}}
QPushButton:hover, QComboBox:hover {{ background: {HOVER}; border-color: #3d4855; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled, QComboBox:disabled {{ color: #626c78; background: {PANEL}; }}
QPushButton#primary {{
    background: {ACCENT}; border-color: {ACCENT}; color: {ACCENT_TEXT}; font-weight: 600;
}}
QPushButton#primary:hover {{ background: #7cedba; border-color: #7cedba; }}
QPushButton#primary:pressed {{ background: #48c98f; }}
QPushButton#primary:focus {{ border-color: {TEXT}; }}
QPushButton#primary:disabled {{ background: {RAISED}; border-color: {BORDER}; color: #626c78; }}
QPushButton#primary[live="true"] {{ background: {LIVE}; border-color: {LIVE}; color: #1c0506; }}
QPushButton#primary[live="true"]:hover {{ background: #ff777b; }}
QPushButton#exit {{ background: transparent; border: none; color: {MUTED}; }}
QPushButton#exit:hover {{ color: {LIVE}; }}
QPushButton#icon {{ padding: 5px; }}
QPushButton#picture {{ min-width: 194px; min-height: 194px; padding: 0; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url("{_CHEVRON}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {BORDER}; outline: none;
    selection-background-color: {HOVER}; selection-color: {ACCENT};
}}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
QListWidget {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; padding: 8px; outline: none;
}}
QListWidget::item {{ border-radius: 8px; padding: 4px; }}
QListWidget::item:hover {{ background: {RAISED}; }}
QListWidget::item:selected {{ background: {HOVER}; color: {ACCENT}; }}
QTabWidget::pane {{ border: none; }}
QTabWidget::tab-bar {{ left: 0; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; border: none;
    border-bottom: 2px solid transparent; padding: 9px 13px; font-weight: 600;
}}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:focus {{ color: {ACCENT}; }}
QSlider {{ min-height: 22px; background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: #3a4450; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {TEXT}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {ACCENT}; }}
QLabel#mappedFace {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 10px; color: {MUTED};
}}
QStatusBar {{ background: {WINDOW}; color: {MUTED}; }}
QStatusBar::item {{ border: none; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #3a4450; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
"""
