"""PySide6 UI for Persona Studio.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import ctypes
import os
import platform
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QEvent,
    QFile,
    QObject,
    QSize,
    QThread,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    detect_many_faces_fast,
    ensure_landmarks,
    get_one_face,
    get_photo_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    masking_needs_landmarks,
    reset_face_analyser,
    simplify_maps,
)
from modules import face_gallery, face_generator, theme
from modules.gettext import LanguageManager
from modules.hotkey import GlobalHotkey
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.processors.frame.core import get_frame_processors_modules, needs_faces
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode
from modules.video_capture import VideoCapturer
from modules.virtual_camera import VirtualCamera

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 800
ROOT_WIDTH = 1280

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
THUMBNAIL_SIZE = (640, 640)

LANGUAGE_NAMES = {
    "en": "English", "de": "Deutsch", "es": "Español", "fi": "Suomi", "fr": "Français",
    "id": "Bahasa Indonesia", "km": "ខ្មែរ", "ko": "한국어", "pt-br": "Português (Brasil)",
    "ru": "Русский", "th": "ไทย", "tr": "Türkçe", "zh": "中文",
}

BACKGROUND_MODES = {"None": "none", "Blur": "blur", "Solid color": "color", "Image": "image", "Video": "video"}


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
# How long the face may go undetected before the live preview drops the last
# async swap result. A short detector miss keeps it, so the swap resumes at
# once instead of showing the real face for a whole inference.
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
FPS_UPDATE_INTERVAL_S = 0.5
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_FACE_CREATOR: Optional["FaceCreatorDialog"] = None
_FACE_GALLERY: Optional["FaceGalleryDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.contain(ImageOps.exif_transpose(image), size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.contain(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


# ─── persistence ─────────────────────────────────────────────────────────


def available_languages() -> dict:
    """Language code -> name, for English and every file in locales/."""
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "locales")
    codes = sorted(name[:-5] for name in os.listdir(folder) if name.endswith(".json"))
    return {code: LANGUAGE_NAMES.get(code, code) for code in ["en", *codes]}


def save_switch_states():
    state = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "virtual_camera": modules.globals.virtual_camera,
        "precise_swap": modules.globals.precise_swap,
        "face_loss_blur": modules.globals.face_loss_blur,
        "live_async_swap": modules.globals.live_async_swap,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "forehead_height": modules.globals.forehead_height,
        "capture_resolution": list(modules.globals.capture_resolution),
        "det_size": modules.globals.det_size,
        "language": modules.globals.ui_language,
        "background_mode": modules.globals.background_mode,
        "background_image_path": modules.globals.background_image_path,
        "background_video_path": modules.globals.background_video_path,
        "background_precise": modules.globals.background_precise,
        "background_blur": modules.globals.background_blur,
        "background_color": modules.globals.background_color,
    }
    try:
        with open("switch_states.json", "w") as f:
            json.dump(state, f)
    except OSError:
        pass


def load_switch_states():
    try:
        with open("switch_states.json", "r") as f:
            state = json.load(f)
        modules.globals.keep_fps = state.get("keep_fps", True)
        modules.globals.keep_audio = state.get("keep_audio", True)
        modules.globals.keep_frames = state.get("keep_frames", False)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.map_faces = state.get("map_faces", False)
        modules.globals.poisson_blend = state.get("poisson_blend", False)
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.nsfw_filter = state.get("nsfw_filter", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.live_resizable = state.get("live_resizable", False)
        modules.globals.fp_ui = state.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = state.get("show_fps", False)
        modules.globals.virtual_camera = state.get("virtual_camera") is True
        modules.globals.precise_swap = state.get("precise_swap") is True
        modules.globals.face_loss_blur = state.get("face_loss_blur") is not False
        modules.globals.live_async_swap = state.get("live_async_swap", False)
        # Mouth mask always starts disabled (slider at 0) on launch,
        # regardless of the persisted value — enable it explicitly each session.
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        modules.globals.show_mouth_mask_box = False
        height = state.get("forehead_height", 1.0)
        modules.globals.forehead_height = (
            float(height) if type(height) in (int, float) and 0 <= height <= 1 else 1.0
        )
        # Validate persisted camera settings before trusting them — a hand-
        # edited/corrupt file shouldn't push a bad size into cv2/insightface.
        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        language = state.get("language")
        modules.globals.ui_language = language if language in available_languages() else None
        image = state.get("background_image_path")
        if isinstance(image, str):
            modules.globals.background_image_path = image
        video = state.get("background_video_path")
        if isinstance(video, str):
            modules.globals.background_video_path = video
        modules.globals.background_precise = state.get("background_precise") is True
        blur = state.get("background_blur")
        if type(blur) is int and 0 <= blur <= 100:
            modules.globals.background_blur = blur
        color = state.get("background_color")
        if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            modules.globals.background_color = color
        mode = state.get("background_mode")
        if mode == "green":  # Name used before the colour became selectable
            mode = "color"
        if mode is None:
            mode = "none"
        elif mode not in BACKGROUND_MODES.values():
            mode = "blur"
        # Keep "image" and "video" even if the file is gone: the processor then
        # blurs. Switching the mode off here would expose the real background.
        modules.globals.background_mode = mode
        modules.globals.fp_ui["background"] = mode != "none"
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


# ─── public API ──────────────────────────────────────────────────────────


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous start() runs.
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── camera enumeration (unchanged from tk version) ──────────────────────


def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No cameras found"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No cameras found"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux probe
    indices: List[int] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


# ─── main window ─────────────────────────────────────────────────────────


class _Card(QFrame):
    """A rounded panel with an optional heading."""

    def __init__(self, title: str = ""):
        super().__init__()
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 14)
        self.body.setSpacing(9)
        if title:
            heading = QLabel(title)
            heading.setObjectName("heading")
            self.body.addWidget(heading)


class _MediaCard(_Card):
    """Accept one local file anywhere in the source or target panel."""

    dropped = Signal(str)

    def __init__(self, title: str, placeholder: str, allow_video: bool = False):
        super().__init__(title)
        self.setAcceptDrops(True)
        self.allow_video = allow_video
        self.label = _MediaLabel(placeholder, allow_video)
        self.body.addWidget(self.label, 1)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = urls[0].toLocalFile()
            if is_image(path) or (self.allow_video and is_video(path)):
                event.acceptProposedAction()
                self.label.set_highlighted(True)

    def dragLeaveEvent(self, event):
        self.label.set_highlighted(False)

    def dropEvent(self, event):
        self.label.set_highlighted(False)
        self.dropped.emit(event.mimeData().urls()[0].toLocalFile())
        event.acceptProposedAction()


class _MediaLabel(QLabel):
    """Fit the thumbnail to its panel without cropping or distorting the selection."""

    def __init__(self, placeholder: str, video: bool):
        super().__init__()
        self.setAccessibleName(placeholder)
        self.setMinimumSize(140, 90)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._placeholder = placeholder
        self._allow_video = video
        self._pixmap = QPixmap()
        self._highlighted = False

    def set_highlighted(self, highlighted: bool) -> None:
        self._highlighted = highlighted
        self.update()

    def setPixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        frame = self.rect().adjusted(1, 1, -1, -1)
        empty = self._pixmap.isNull()
        line = QPen(QColor(theme.ACCENT if self._highlighted else theme.BORDER), 1.5)
        if empty:
            line.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(line)
        painter.setBrush(QColor(theme.HOVER if self._highlighted else theme.WINDOW))
        painter.drawRoundedRect(frame, 10, 10)
        if not empty:
            bounds = frame.adjusted(5, 5, -5, -5)
            bounds.setSize(self._pixmap.size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio))
            bounds.moveCenter(frame.center())
            shape = QPainterPath()
            shape.addRoundedRect(bounds, 7, 7)
            painter.setClipPath(shape)
            painter.drawPixmap(bounds, self._pixmap)
            return

        symbol = theme.icon_pixmap("media" if self._allow_video else "face", 34, theme.ACCENT)
        middle = frame.center()
        painter.drawPixmap(middle.x() - 17, middle.y() - 36, symbol)
        painter.setPen(QColor(theme.MUTED))
        frame.setTop(middle.y() + 8)
        painter.drawText(frame.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignHCenter |
                         Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self._placeholder)


class _Stage(QWidget):
    """The large area in the middle: one page at a time, the welcome page by default.

    A page takes the whole area when it is shown, and gives it back once it is
    hidden or closed.
    """

    changed = Signal()

    def __init__(self, welcome: QWidget):
        super().__init__()
        self.setObjectName("stage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._welcome = welcome
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(welcome)

    def add_page(self, page: QWidget) -> None:
        page.hide()
        page.installEventFilter(self)
        self.layout().addWidget(page)

    def eventFilter(self, page, event) -> bool:
        # The "ToParent" events ignore the window being minimized or hidden.
        if event.type() == QEvent.Type.ShowToParent:
            self._welcome.hide()
            self.changed.emit()
        elif event.type() == QEvent.Type.HideToParent:
            self._welcome.show()
            self.changed.emit()
        return False


class _ComboBox(QComboBox):
    def wheelEvent(self, event):
        # Let scrolling reach the surrounding settings panel.
        event.ignore()


class _Slider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class MainWindow(QMainWindow):
    sourceFaceMissing = Signal(str)

    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        self.sourceFaceMissing.connect(self._on_source_face_missing)
        load_switch_states()
        self._start_cb = start_cb
        self._exporting = False
        self._destroy_cb = destroy_cb

        self.setWindowTitle(f"{modules.metadata.name} {modules.metadata.version}")
        self.setMinimumSize(1060, 600)
        available = self.screen().availableGeometry()
        self.resize(min(ROOT_WIDTH, available.width() - 40),
                    min(ROOT_HEIGHT, available.height() - 64))

        root = QWidget()
        root.setObjectName("simple")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 12, 16, 4)
        layout.setSpacing(12)
        layout.addLayout(self._build_header())
        columns = QHBoxLayout()
        columns.setSpacing(12)
        layout.addLayout(columns, 1)

        media = QWidget()
        media.setFixedWidth(272)
        media.setLayout(self._build_media_column())
        columns.addWidget(media)
        middle = QVBoxLayout()
        middle.setSpacing(12)
        self.stage = _Stage(self._build_welcome())
        self.stage.changed.connect(self._show_live_state)
        middle.addWidget(self.stage, 1)
        middle.addWidget(self._build_camera_bar())
        columns.addLayout(middle, 1)
        columns.addWidget(self._build_settings())

        # In our window when another application already uses the combination.
        self._pause_hotkey = GlobalHotkey("P", self._on_pause)
        QShortcut(QKeySequence("Ctrl+Alt+P"), self, activated=self._on_pause)
        self._show_live_state()

        self.statusBar().showMessage(_("Ready"))
        footer = QLabel(_("Based on Deep-Live-Cam"))
        footer.setObjectName("linkLabel")
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://github.com/hacksider/Deep-Live-Cam")
        self.statusBar().addPermanentWidget(footer)
        self.btn_destroy = QPushButton(_("Exit"))
        self.btn_destroy.setObjectName("exit")
        self.btn_destroy.setToolTip(_("Stop processing and close the application"))
        self.btn_destroy.clicked.connect(self.close)
        self.statusBar().addPermanentWidget(self.btn_destroy)

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(theme.logo_pixmap(34))
        row.addWidget(logo)
        name = QLabel(modules.metadata.name)
        name.setObjectName("title")
        row.addWidget(name)
        self.badge = QLabel(_("Offline"))
        self.badge.setObjectName("badge")
        row.addSpacing(6)
        row.addWidget(self.badge)
        row.addStretch(1)
        label = QLabel(_("Language"))
        label.setObjectName("muted")
        row.addWidget(label)
        self.cb_language = _ComboBox()
        label.setBuddy(self.cb_language)
        for code, name in available_languages().items():
            self.cb_language.addItem(name, code)
        current = _LANG.current_language if _LANG is not None else "en"
        self.cb_language.setCurrentIndex(max(0, self.cb_language.findData(current)))
        self.cb_language.currentIndexChanged.connect(self._on_language_change)
        row.addWidget(self.cb_language)
        return row

    def _build_welcome(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)
        layout.addStretch(1)
        logo = QLabel()
        logo.setPixmap(theme.logo_pixmap(84))
        layout.addWidget(logo, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(6)
        title = QLabel(_("Choose a face, then start the live"))
        title.setObjectName("stageTitle")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        hint = QLabel(_("The camera picture appears here. To change a photo or a video, "
                        "add a target on the left."))
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        layout.addStretch(1)
        return page

    def _show_live_state(self) -> None:
        """Match the badge and the buttons to what the stage shows."""
        live = _WEBCAM_PREVIEW is not None and not _WEBCAM_PREVIEW.isHidden()
        paused = live and _WEBCAM_PREVIEW.is_paused()
        self.badge.setText(_("Paused") if paused else _("On air") if live else _("Offline"))
        self.btn_pause.setText(_("Resume") if paused else _("Pause"))
        self.btn_pause.setIcon(theme.icon("play" if paused else "pause"))
        self.btn_pause.setVisible(live)
        self.btn_refresh.setVisible(not live)
        if not live:
            self._pause_hotkey.turn_off()
        elif not self._pause_hotkey.turn_on():
            print("Ctrl+Alt+P only works while the Persona Studio window is active.")
        self.btn_live.setText(_("Stop") if live else _("Start live"))
        self.btn_live.setIcon(theme.icon("stop" if live else "play", theme.ACCENT_TEXT))
        for widget in (self.badge, self.btn_live):
            widget.setProperty("live", "paused" if paused and widget is self.badge else live)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        for widget in (self.cb_camera, self.btn_refresh, self.cb_resolution):
            widget.setEnabled(not live)
        if not live:
            self.cb_camera.setEnabled(bool(self._camera_indices))
        # Loading the other model would freeze the picture sent to the call.
        self.cb_swap_model.setEnabled(not live and not self._exporting)
        # A single page fits on the stage, and the live must stay visible.
        self.btn_preview.setEnabled(not live)
        self.btn_preview.setText(
            _("Close preview") if _PREVIEW is not None and not _PREVIEW.isHidden() else _("Preview"))

    def _on_language_change(self, _index: int) -> None:
        code = self.cb_language.currentData()
        modules.globals.ui_language = code
        save_switch_states()
        # Say it in the language that was just picked.
        self.set_status(LanguageManager(code)._("Restart the application to change the language"))

    def _build_media_column(self) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        source = _MediaCard(_("Source Face"), _("Drop a face image"))
        source.dropped.connect(self._load_source)
        self.source_label = source.label
        self.btn_select_source = self._button(
            "Select a face", "folder", self._on_select_source,
            "Choose the source face image to swap onto the target")
        source.body.addWidget(self.btn_select_source)
        more = QHBoxLayout()
        more.setSpacing(6)
        self.btn_create_face = self._button(
            "Create", "create", self._on_create_face,
            "Create a fictional face: sex, age, skin, hair, eyes...")
        self.btn_gallery = self._button("Gallery", "gallery", self._on_gallery, "My saved faces")
        self.btn_random_face = self._button(
            "", "random", self._on_random_face, "Get a random face from thispersondoesnotexist.com")
        more.addWidget(self.btn_create_face, 1)
        more.addWidget(self.btn_gallery, 1)
        more.addWidget(self.btn_random_face)
        source.body.addLayout(more)

        self.btn_swap = self._button("", "swap", self._on_swap_paths, "Swap source and target images")

        target = _MediaCard(_("Target Face"), _("Drop an image or video"), allow_video=True)
        target.dropped.connect(self._load_target)
        self.target_label = target.label
        self.btn_select_target = self._button(
            "Select a target", "folder", self._on_select_target,
            "Choose the target image or video to apply face swap to")
        target.body.addWidget(self.btn_select_target)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.btn_preview = self._button(
            "Preview", "eye", self._on_toggle_preview, "Show/hide a preview of the processed output")
        self.btn_start = self._button(
            "Start", "play", self._on_start,
            "Begin processing the target image/video with selected face")
        actions.addWidget(self.btn_preview, 1)
        actions.addWidget(self.btn_start, 1)
        target.body.addLayout(actions)

        column.addWidget(source, 1)
        column.addWidget(self.btn_swap, alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(target, 1)
        return column

    def _button(self, text: str, icon: str, action: Callable, tip: str) -> QPushButton:
        button = QPushButton(_(text) if text else "")
        button.setIcon(theme.icon(icon))
        button.setToolTip(_(tip))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if not text:
            button.setObjectName("icon")
            button.setFixedWidth(36)
            button.setAccessibleName(_(tip))
        button.clicked.connect(action)
        return button

    def _build_settings(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.setFixedWidth(340)
        tabs.setDocumentMode(True)
        tabs.tabBar().setDrawBase(False)
        for title, cards in (
            ("Face", (self._build_swapper_card(), self._build_enhancer_card(),
                      self._build_masking_card())),
            ("Background", (self._build_background_card(),)),
            ("Live", (self._build_live_card(),)),
            ("Export", (self._build_export_card(),)),
        ):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 10, 4, 0)
            layout.setSpacing(10)
            for card in cards:
                layout.addWidget(card)
            layout.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            tabs.addTab(scroll, _(title))
        return tabs

    def _switch(self, field, label, tip):
        switch = theme.Switch(_(label), getattr(modules.globals, field), _(tip))

        def apply(checked):
            setattr(modules.globals, field, checked)
            save_switch_states()

        switch.toggled.connect(apply)
        return switch

    def _build_swapper_card(self) -> _Card:
        card = _Card(_("Face Swapper"))
        layout = card.body

        row = QHBoxLayout()
        label = QLabel(_("Model"))
        label.setMinimumWidth(100)
        row.addWidget(label)
        self.cb_swap_model = _ComboBox()
        label.setBuddy(self.cb_swap_model)
        self.cb_swap_model.addItem(_("Standard (128 px)"), False)
        self.cb_swap_model.addItem(_("Precise (256 px)"), True)
        from modules.processors.frame.face_swapper import precise_model_present
        self.cb_swap_model.setCurrentIndex(
            int(modules.globals.precise_swap and precise_model_present()))
        self.cb_swap_model.setToolTip(_(
            "Precise gives a sharper face with cleaner edges. Standard looks a little more "
            "like the source photo. Cannot be changed during a live or an export."
        ))
        self.cb_swap_model.currentIndexChanged.connect(self._on_swap_model_change)
        row.addWidget(self.cb_swap_model, 1)
        layout.addLayout(row)

        self.sw_map_faces = theme.Switch(
            _("Map faces"), modules.globals.map_faces,
            _("Manually assign which source face maps to which target face")
        )
        self.sw_map_faces.toggled.connect(self._on_map_faces_toggled)
        self.sw_many_faces = self._switch(
            "many_faces", "Many faces", "Swap every detected face, not just the primary one"
        )
        self.sw_poisson = self._switch(
            "poisson_blend", "Poisson Blend", "Blend face edges smoothly using Poisson blending"
        )
        self.sw_color_fix = self._switch(
            "color_correction", "Fix Blueish Cam", "Fix blue/green color cast from some webcams"
        )
        self.sw_swap_faces = theme.Switch(
            _("Swap faces"), _swap_enabled(),
            _("Turn off to keep the real face, for example to change only the background"),
        )
        self.sw_swap_faces.toggled.connect(self._on_swap_faces_toggled)
        for switch in (self.sw_swap_faces, self.sw_many_faces, self.sw_map_faces,
                       self.sw_poisson, self.sw_color_fix):
            layout.addWidget(switch)

        self.s_transparency = self._add_slider(
            layout, "Opacity", 100, round(modules.globals.opacity * 100),
            lambda n: self._on_transparency_change(n / 100),
            "Blend between original and swapped face (0% = original, 100% = fully swapped)",
        )
        self.s_sharpness = self._add_slider(
            layout, "Sharpness", 50, round(modules.globals.sharpness * 10),
            lambda n: self._on_sharpness_change(n / 10), "Sharpen the enhanced face output",
            display=lambda n: f"{n / 10:.1f}",
        )
        return card

    def _build_enhancer_card(self) -> _Card:
        card = _Card(_("Face Enhancer"))
        layout = QHBoxLayout()
        card.body.addLayout(layout)
        label = QLabel(_("Model"))
        label.setMinimumWidth(100)
        layout.addWidget(label)
        self.cb_enhancer = _ComboBox()
        label.setBuddy(self.cb_enhancer)
        self.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        initial = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer.setCurrentText(initial)
        # Any text missing from key_map means no enhancement.
        self.cb_enhancer.setItemText(0, _("None"))
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        self.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
        layout.addWidget(self.cb_enhancer, 1)
        return card

    def _add_slider(self, layout, title, maximum, initial, change, tip, display=lambda n: f"{n}%"):
        row = QHBoxLayout()
        label = QLabel(_(title))
        label.setMinimumWidth(100)
        slider = _Slider(Qt.Orientation.Horizontal)
        label.setToolTip(_(tip))
        slider.setRange(0, maximum)
        slider.setValue(initial)
        slider.setAccessibleName(_(title))
        slider.setToolTip(_(tip))
        value = QLabel(display(initial))
        value.setObjectName("value")
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value.setFixedWidth(40)
        slider.valueChanged.connect(lambda n: value.setText(display(n)))
        slider.valueChanged.connect(change)
        slider.valueChanged.connect(self._schedule_preview)
        row.addWidget(label)
        row.addWidget(slider, 1)
        row.addWidget(value)
        layout.addLayout(row)
        return slider

    def _build_masking_card(self) -> _Card:
        card = _Card(_("Face Masking"))
        layout = card.body
        self.s_mouth = self._add_slider(
            layout, "Mouth Mask", 100, 0, self._on_mouth_mask_change,
            "0 = use swapped mouth, 100 = expose original mouth to chin area",
        )
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        self.s_forehead = self._add_slider(
            layout, "Forehead", 100, round(100 * (1 - modules.globals.forehead_height)),
            self._on_forehead_change, "Move right to keep more of the original hairline and forehead.",
        )
        self.s_forehead.sliderReleased.connect(save_switch_states)
        return card

    def _build_background_card(self) -> _Card:
        card = self.background_card = _Card(_("Background"))
        card_layout = layout = card.body
        label = QLabel(_("Replace with"))
        label.setObjectName("muted")
        layout.addWidget(label)
        self.cb_background = _ComboBox()
        label.setBuddy(self.cb_background)
        for text, mode in BACKGROUND_MODES.items():
            self.cb_background.addItem(_(text), mode)
        self.cb_background.setCurrentIndex(
            self.cb_background.findData(modules.globals.background_mode)
        )
        self.cb_background.setToolTip(_("Replace what is behind the people in the picture"))
        self.cb_background.currentIndexChanged.connect(self._on_background_change)
        layout.addWidget(self.cb_background)
        self.btn_background = QPushButton(_("Select an image"))
        self.btn_background.setToolTip(
            modules.globals.background_image_path or _("Choose the background image")
        )
        self.btn_background.clicked.connect(self._on_select_background)
        layout.addWidget(self.btn_background)
        self.btn_background_video = QPushButton(_("Select a video"))
        self.btn_background_video.setToolTip(
            modules.globals.background_video_path or _("Choose the background video")
        )
        self.btn_background_video.clicked.connect(self._on_select_background_video)
        layout.addWidget(self.btn_background_video)
        self.btn_background_color = QPushButton(_("Select a color"))
        self.btn_background_color.setToolTip(_("Choose the background color"))
        self.btn_background_color.clicked.connect(self._on_select_background_color)
        layout.addWidget(self.btn_background_color)
        self.background_blur_row = QWidget()
        row_layout = QVBoxLayout(self.background_blur_row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.addWidget(self.background_blur_row)
        self.s_background_blur = self._add_slider(
            row_layout, "Strength", 100, modules.globals.background_blur,
            self._on_background_blur_change, "How strongly the background is blurred",
        )
        self.s_background_blur.sliderReleased.connect(save_switch_states)
        self.sw_background_precise = self._switch(
            "background_precise", "Precise cutout",
            "Larger model that keeps more of the person (arms, clothing), but is slower",
        )
        self.sw_background_precise.toggled.connect(self._schedule_preview)
        card_layout.addWidget(self.sw_background_precise)
        self._show_background_options()
        return card

    def _show_background_options(self) -> None:
        """Only show the setting that belongs to the selected mode."""
        mode = modules.globals.background_mode
        self.btn_background.setVisible(mode == "image")
        self.btn_background_video.setVisible(mode == "video")
        self.btn_background_color.setVisible(mode == "color")
        self.background_blur_row.setVisible(mode == "blur")
        self.sw_background_precise.setVisible(mode != "none")
        swatch = QPixmap(16, 16)
        swatch.fill(QColor(modules.globals.background_color))
        self.btn_background_color.setIcon(QIcon(swatch))

    def _build_export_card(self) -> _Card:
        card = _Card(_("Video Swapping"))
        self.sw_keep_fps = self._switch("keep_fps", "Keep fps", "Output video keeps the original frame rate")
        self.sw_keep_audio = self._switch("keep_audio", "Keep audio", "Copy the audio track to the output")
        self.sw_keep_frames = self._switch("keep_frames", "Keep frames", "Keep extracted frames after processing")
        for option in (self.sw_keep_fps, self.sw_keep_audio, self.sw_keep_frames):
            card.body.addWidget(option)
        return card

    def _build_camera_bar(self) -> _Card:
        card = _Card()
        row = QHBoxLayout()
        row.setSpacing(8)
        card.body.setContentsMargins(14, 10, 14, 10)
        card.body.addLayout(row)
        symbol = QLabel()
        symbol.setPixmap(theme.icon_pixmap("camera", 20, theme.MUTED))
        row.addWidget(symbol)

        self.cb_camera = _ComboBox()
        self.cb_camera.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        row.addWidget(self.cb_camera, 1)
        self.btn_refresh = self._button("", "refresh", self._refresh_cameras, "Refresh cameras")
        row.addWidget(self.btn_refresh)

        self.btn_live = self._button(
            "Start live", "play", self._on_live, "Start real-time face swap using webcam")
        self.btn_live.setObjectName("primary")
        self.btn_live.setIcon(theme.icon("play", theme.ACCENT_TEXT))
        self.btn_live.setMinimumWidth(150)
        row.addSpacing(6)
        self.btn_pause = self._button(
            "Pause", "pause", self._on_pause,
            "Keep sending the last picture, without ending the call (Ctrl+Alt+P, even in "
            "another application). Your microphone stays on.")
        row.addWidget(self.btn_pause)
        row.addWidget(self.btn_live)
        self._refresh_cameras()
        return card

    def _build_live_card(self) -> _Card:
        card = _Card(_("Live Settings"))
        layout = card.body
        layout.addWidget(self._caption("Resolution:"))
        self.cb_resolution = _ComboBox()
        # 640x480 is native on virtually every webcam and the safest 30fps
        # mode on USB 2.0. Higher tiers are 16:9 and useful when the camera
        # supports them natively (DSLR + capture card, USB 3.0 webcams).
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(modules.globals.capture_resolution)
        idx = next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_(
            "Requested webcam resolution. Camera may negotiate to its "
            "nearest supported size — actual size printed in console as "
            "'[VideoCapturer] WxH @ FPS'. Applies on next Live start.\n\n"
            "640x480 is native on virtually every webcam and the safest "
            "30fps choice. qHD often works too. HD/FHD typically drop to "
            "~10fps on USB 2.0 webcams due to isochronous bandwidth limits."
        ))
        layout.addWidget(self.cb_resolution)
        layout.addWidget(self._caption("Det size:"))
        self.cb_det_size = _ComboBox()
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v}")
        cur_det = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
        # Normalize to a valid option first so .index() can never raise: fall back
        # to the default size, then to the last (highest) option if even that is
        # somehow missing.
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        idx = self._det_size_options.index(cur_det)
        self.cb_det_size.setCurrentIndex(idx)
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_(
            "Face detection input resolution. Lower = faster, less accurate at "
            "distance. Changes take effect on next face analyser init."
        ))
        layout.addWidget(self.cb_det_size)

        self.sw_async_swap = self._switch(
            "live_async_swap", "Async swap",
            "Run the swap model in the background so the live preview stays "
            "responsive when the model is slow (CPU, Apple Silicon, older "
            "GPUs). The face follows the head's position on every frame, but "
            "expressions update only as fast as the model runs — on a slow "
            "CPU the face can lag a second or more behind the preview. "
            "Single-face mode only: not used with Many faces or Map faces.",
        )
        self.sw_show_fps = self._switch("show_fps", "Show FPS", "Display the frame rate in Live")
        self.sw_virtual_camera = self._switch(
            "virtual_camera", "Virtual camera",
            "Send the Live result to Discord, Zoom, Teams or WhatsApp: choose "
            "OBS Virtual Camera as the camera there. OBS must be installed, "
            "but does not need to be open.",
        )
        self.sw_face_loss_blur = self._switch(
            "face_loss_blur", "Blur if the face is lost",
            "Blur the whole Live picture while any face in it is not replaced: head turned, hand in "
            "front of it, someone else in the picture... Only when Swap faces is on.",
        )
        for switch in (self.sw_virtual_camera, self.sw_face_loss_blur, self.sw_show_fps,
                       self.sw_async_swap):
            layout.addWidget(switch)
        return card

    def _caption(self, text: str) -> QLabel:
        label = QLabel(_(text))
        label.setObjectName("muted")
        return label
    def _refresh_cameras(self) -> None:
        previous = self.cb_camera.currentText()
        self._camera_indices, names = get_available_cameras()
        self.cb_camera.clear()
        self.cb_camera.addItems(names if self._camera_indices else [_("No cameras found")])
        self.cb_camera.setCurrentText(previous)
        self.cb_camera.setEnabled(bool(self._camera_indices))
        self.btn_live.setEnabled(bool(self._camera_indices))

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            save_switch_states()
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        text = _(text)
        self.statusBar().showMessage(text)
        self.statusBar().setToolTip(text)

    def _on_select_source(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a source image"), _RECENT_SOURCE_DIR or "", _IMAGE_FILE_FILTER,
        )
        if path:
            self._load_source(path)

    def _load_source(self, path: str) -> None:
        global _RECENT_SOURCE_DIR
        try:
            pixmap = render_image_preview(path, THUMBNAIL_SIZE)
        except (OSError, ValueError):
            self.set_status(_("Could not read source image"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        modules.globals.source_path = path
        _RECENT_SOURCE_DIR = os.path.dirname(path)
        self.source_label.setPixmap(pixmap)
        self._check_source_face()

    def _check_source_face(self) -> None:
        """Warn, without blocking the window, when the source photo has no face."""
        path = modules.globals.source_path
        if not path or not modules.globals.fp_ui.get("face_swapper", True):
            return
        from modules.processors.frame.face_swapper import THREAD_LOCK as swap_model_lock

        def check() -> None:
            try:
                frame = imread_unicode(path)
                # Never while the swap model loads: it could not record its CUDA
                # graph, and the live would stay slower until the next start.
                with swap_model_lock:
                    missing = frame is not None and get_photo_face(frame) is None
            except Exception as error:
                print(f"Could not check the source photo: {error}")
                return
            if missing:
                self.sourceFaceMissing.emit(path)

        threading.Thread(target=check, daemon=True).start()

    def _on_source_face_missing(self, path: str) -> None:
        if path != modules.globals.source_path:
            return    # Another photo was chosen meanwhile
        self.set_status(_("No face detected in the source photo"))
        box = QMessageBox(
            QMessageBox.Icon.Warning, _("No face detected in the source photo"),
            _("The face swap will do nothing with this photo. Choose one where the whole "
              "face is visible, with some space around it."),
            QMessageBox.StandardButton.Ok, self,
        )
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_select_target(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a target image or video"), _RECENT_TARGET_DIR or "", _MEDIA_FILE_FILTER,
        )
        if path:
            self._load_target(path)

    def _load_target(self, path: str) -> None:
        global _RECENT_TARGET_DIR
        try:
            render = render_video_preview if is_video(path) else render_image_preview
            pixmap = render(path, THUMBNAIL_SIZE)
        except (OSError, ValueError, cv2.error):
            pixmap = None
        if pixmap is None:
            self.set_status(_("Could not read target image or video"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        modules.globals.target_path = path
        _RECENT_TARGET_DIR = os.path.dirname(path)
        self.target_label.setPixmap(pixmap)

    def _on_create_face(self) -> None:
        global _FACE_CREATOR
        if _FACE_CREATOR is None:
            _FACE_CREATOR = FaceCreatorDialog(self)
        _FACE_CREATOR.show()
        _FACE_CREATOR.raise_()

    def _on_gallery(self) -> None:
        global _FACE_GALLERY
        if _FACE_GALLERY is None:
            _FACE_GALLERY = FaceGalleryDialog(self)
        _FACE_GALLERY.show()
        _FACE_GALLERY.raise_()

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, THUMBNAIL_SIZE)
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
            self._check_source_face()
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        global _RECENT_SOURCE_DIR, _RECENT_TARGET_DIR
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        _RECENT_SOURCE_DIR = os.path.dirname(tp)
        _RECENT_TARGET_DIR = os.path.dirname(sp)
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, THUMBNAIL_SIZE))
        self.target_label.setPixmap(render_image_preview(sp, THUMBNAIL_SIZE))
        self._check_source_face()

    def _on_swap_faces_toggled(self, value: bool) -> None:
        _update_tumbler("face_swapper", value)
        if value:
            self._check_source_face()
        self._schedule_preview()

    def _on_map_faces_toggled(self, value: bool) -> None:
        modules.globals.map_faces = value
        save_switch_states()
        if not value:
            close_mapper_window()

    def _on_swap_model_change(self, _index: int) -> None:
        from modules.processors.frame import face_swapper
        precise = self.cb_swap_model.currentData()
        if precise and not face_swapper.precise_model_present():
            self.cb_swap_model.setCurrentIndex(0)
            update_status(_("Put {file} in the models folder first. It can be found at {page}").format(
                file=face_swapper.PRECISE_MODEL, page=face_swapper.PRECISE_MODEL_PAGE))
            return
        modules.globals.precise_swap = precise
        save_switch_states()
        self._schedule_preview()

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            _update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            _update_tumbler(selected, True)
        save_switch_states()

    def _on_background_change(self, _index: int) -> None:
        mode = self.cb_background.currentData()
        select = None
        if mode == "image" and not modules.globals.background_image_path:
            select = self._on_select_background
        elif mode == "video" and not modules.globals.background_video_path:
            select = self._on_select_background_video
        if select is not None:
            if not select():
                # Cancelled: show the mode that is still active.
                self.cb_background.setCurrentIndex(
                    self.cb_background.findData(modules.globals.background_mode)
                )
            return
        self._set_background_mode(mode)

    def _on_select_background(self) -> bool:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a background image"),
            os.path.dirname(modules.globals.background_image_path or ""), _IMAGE_FILE_FILTER,
        )
        if not path:
            return False
        if imread_unicode(path) is None:
            self.set_status(_("Could not read background image"))
            return False
        modules.globals.background_image_path = path
        self.btn_background.setToolTip(path)
        self._set_background_mode("image")
        return True

    def _on_select_background_video(self) -> bool:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a background video"),
            os.path.dirname(modules.globals.background_video_path or ""), _VIDEO_FILE_FILTER,
        )
        if not path:
            return False
        if render_video_preview(path, (64, 64)) is None:
            self.set_status(_("Could not read background video"))
            return False
        modules.globals.background_video_path = path
        from modules.processors.frame.background import live_video_path
        live_video_path()  # Start converting a large video before it is needed
        self.btn_background_video.setToolTip(path)
        self._set_background_mode("video")
        return True

    def _on_select_background_color(self) -> None:
        color = QColorDialog.getColor(
            QColor(modules.globals.background_color), self, _("Select a background color")
        )
        if color.isValid():
            modules.globals.background_color = color.name()
            self._set_background_mode("color")

    def _on_background_blur_change(self, percent: int) -> None:
        modules.globals.background_blur = percent
        if not self.s_background_blur.isSliderDown():
            save_switch_states()

    def _set_background_mode(self, mode: str) -> None:
        modules.globals.background_mode = mode
        self.cb_background.blockSignals(True)
        self.cb_background.setCurrentIndex(self.cb_background.findData(mode))
        self.cb_background.blockSignals(False)
        self._show_background_options()
        _update_tumbler("background", mode != "none")
        self._schedule_preview()

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value
        pct = round(value * 100)
        if pct == 0:
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            modules.globals.face_swapper_enabled = True
            update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        update_status(f"Sharpness set to {value:.1f}")

    def _on_forehead_change(self, percent: int) -> None:
        modules.globals.forehead_height = (100 - percent) / 100
        if not self.s_forehead.isSliderDown():
            save_switch_states()

    def _schedule_preview(self) -> None:
        if _PREVIEW is not None and _PREVIEW.isVisible():
            _PREVIEW.refresh_timer.start()

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False
        self._schedule_preview()

    def _on_start(self) -> None:
        if self._exporting:
            return
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces and _swap_enabled():
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        global _RECENT_OUTPUT_DIR
        if self._exporting:
            return    # A second export would unlock the settings of the first
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save image output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
                _IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save video output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
                _VIDEO_FILE_FILTER,
            )
        else:
            return
        if path:
            modules.globals.output_path = path
            _RECENT_OUTPUT_DIR = os.path.dirname(path)
            # Clicks are handled during the export: switching the background off
            # halfway would put the real one in the rest of the file.
            self._lock_for_export(True)
            try:
                self._start_cb()
            finally:
                self._lock_for_export(False)

    def _lock_for_export(self, exporting: bool) -> None:
        self._exporting = exporting
        self.background_card.setEnabled(not exporting)
        self.btn_start.setEnabled(not exporting)
        self.cb_swap_model.setEnabled(not exporting and _WEBCAM_PREVIEW is None)

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
        elif modules.globals.target_path and (modules.globals.source_path or not _swap_enabled()):
            _PREVIEW.init_for_target()
            _PREVIEW.show()
            _PREVIEW.refresh_frame(0)

    def _on_pause(self) -> None:
        if _WEBCAM_PREVIEW is not None and not _WEBCAM_PREVIEW.isHidden():
            _WEBCAM_PREVIEW.toggle_pause()
            self._show_live_state()

    def _on_live(self) -> None:
        if _WEBCAM_PREVIEW is not None:
            _WEBCAM_PREVIEW.close()
            return
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        camera_index = self._camera_indices[idx]
        if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
            update_status("Source x Target Mapper is already open.")
            _LIVE_MAPPER.raise_()
            return
        if not _swap_enabled():
            _open_webcam_preview(camera_index)
        elif not modules.globals.map_faces:
            if modules.globals.source_path is None:
                update_status("Select a source image, or turn off Swap faces")
                return
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper
            get_face_analyser()
            get_face_swapper()
            _open_webcam_preview(camera_index)
        else:
            modules.globals.source_target_map = []
            _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def closeEvent(self, event):
        # Treat OS-level close as Destroy click
        self._destroy_cb()
        event.accept()


def _swap_enabled() -> bool:
    return modules.globals.fp_ui.get("face_swapper", True)


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, refresh frame processors so
    # toggling enhancers takes effect immediately.
    if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
        get_frame_processors_modules(modules.globals.frame_processors)


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("preview")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowTitle(_("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ignored: a shown picture must not keep the window from shrinking.
        self._image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)
        # Coalesce slider drags so file inference only runs after a pause.
        self.refresh_timer = QTimer(self, interval=150, singleShot=True)
        self.refresh_timer.timeout.connect(self._refresh_visible_frame)
        self._refreshing = False

    def _refresh_visible_frame(self) -> None:
        if self.isVisible():
            self.refresh_frame(self._slider.value())

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        if self._refreshing:
            # Called by an event handled during a status update: a model may be
            # half loaded. Show the latest position once this frame is done.
            self.refresh_timer.start()
            return
        self._refreshing = True
        try:
            self._render_frame(frame_number)
        finally:
            self._refreshing = False

    def _render_frame(self, frame_number: int) -> None:
        self.refresh_timer.stop()
        swap = _swap_enabled()
        if not modules.globals.target_path or (swap and not modules.globals.source_path):
            return
        update_status("Processing...")
        if is_image(modules.globals.target_path):
            temp_frame = imread_unicode(modules.globals.target_path)
        else:
            # The scrubber is zero-based and get_video_frame is one-based.
            temp_frame = get_video_frame(modules.globals.target_path, frame_number + 1)
        if temp_frame is None:
            update_status("Could not read target frame")
            return
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_face = None
        if swap:
            source_frame = imread_unicode(modules.globals.source_path)
            if source_frame is None:
                update_status(
                    f"Could not read source image: {modules.globals.source_path}"
                )
                return
            source_face = get_photo_face(source_frame)
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            temp_frame = fp.process_frame(source_face, temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                self._stop.set()
                break
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


def _can_overlap_stages(active) -> bool:
    """Whether the swap may start on a frame while the previous one is finished.

    Only on CUDA, and only once the swap model has loaded: see
    ``can_overlap_other_models`` in face_swapper.
    """
    return any("CUDAExecutionProvider" in p for p in modules.globals.execution_providers) and all(
        fp.can_overlap_other_models() for fp in active if fp.NAME == "DLC.FACE-SWAPPER"
    )


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float,
                 camera_name: str = ""):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps
        self._prev_time = time.time()
        self._frame_count = 0
        self._shown_fps = 0.0
        self._virtual_camera = VirtualCamera(camera_fps, camera_name, update_status)
        self._async_swapper = None
        self.paused = threading.Event()
        self._last_frame = None    # As sent, so without the frame rate

    def _finish(self, temp_frame, processors, active, faces, source_image, exposed=False) -> None:
        """Run the processors that follow the swap, then output the frame."""
        for fp in processors:
            if fp.NAME == "DLC.FACE-ENHANCER":
                if modules.globals.fp_ui["face_enhancer"]:
                    temp_frame = fp.process_frame(
                        None, temp_frame, detected_faces=faces
                    )
            elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                    temp_frame = fp.process_frame(
                        None, temp_frame, detected_faces=faces
                    )
            elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                    temp_frame = fp.process_frame(
                        None, temp_frame, detected_faces=faces
                    )
            else:
                temp_frame = fp.process_frame(source_image, temp_frame)

        if modules.globals.background_mode != "none" and not any(
            fp.NAME == "DLC.BACKGROUND" for fp in active
        ):
            # Just switched on, or failed to load: drop the frame rather
            # than show the real background.
            return

        if exposed:
            # Last, so that no processor can bring a part of the face back.
            from modules.processors.frame.background import _fully_blurred
            temp_frame = _fully_blurred(temp_frame)

        self._last_frame = temp_frame
        self._output(temp_frame)

    def _output(self, temp_frame) -> None:
        """Send a finished frame to the virtual camera and to the preview."""
        # Before the frame rate is drawn: it is only for the preview.
        if modules.globals.virtual_camera:
            self._virtual_camera.send(temp_frame)
        else:
            self._virtual_camera.close()

        current_time = time.time()
        self._frame_count += 1
        if current_time - self._prev_time >= FPS_UPDATE_INTERVAL_S:
            self._shown_fps = self._frame_count / (current_time - self._prev_time)
            self._frame_count = 0
            self._prev_time = current_time

        if modules.globals.show_fps and not self.paused.is_set():
            temp_frame = temp_frame.copy()
            cv2.putText(
                temp_frame, f"FPS: {self._shown_fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
            )

        try:
            self._pq.put_nowait(temp_frame)
        except queue.Full:
            try:
                self._pq.get_nowait()
            except queue.Empty:
                pass
            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                pass

    def run(self) -> None:
        finisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-finish")
        try:
            self._process_frames(finisher)
        except Exception as error:
            traceback.print_exc()
            self._stop.set()    # The window closes, rather than stay frozen
            update_status(_("The live stopped: ") + str(error))
        finally:
            finisher.shutdown(wait=True)
            self._virtual_camera.close()
            if self._async_swapper is not None:
                self._async_swapper.close()

    def _process_frames(self, finisher: ThreadPoolExecutor) -> None:
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        face_lost_at = None
        source_image = None
        last_source_path = None
        reported_source_error = None
        finishing = None
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        found = 0    # Faces in the picture, whether or not they are to be swapped
        det_interval = max(1, round(self._fps * 0.08))

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue

            if self.paused.is_set():
                if finishing is not None:
                    finishing.result()
                    finishing = None
                if self._last_frame is not None:
                    self._output(self._last_frame)
                # The face will have moved: start again from a new detection.
                cached_target_face = None
                cached_many_faces = None
                det_count = det_interval - 1
                if self._async_swapper is not None:
                    self._async_swapper.clear()
                continue

            temp_frame = frame
            if modules.globals.live_mirror:
                temp_frame = gpu_flip(temp_frame, 1)
            # A copy: switching a processor off mid-frame must not make the
            # loops below skip the next one (which may hide the background).
            active = list(frame_processors)
            for fp in active:
                if fp.NAME == "DLC.FACE-SWAPPER":
                    fp.take_swap_counts()    # Count this frame's swaps only
            if finishing is not None and not _can_overlap_stages(active):
                finishing.result()
                finishing = None

            if not modules.globals.map_faces:
                source_path = modules.globals.source_path
                if not source_path:
                    # Clearing the selection also invalidates cached and
                    # in-flight swaps before processing another frame.
                    source_image = None
                    last_source_path = None
                    reported_source_error = None
                    if self._async_swapper is not None:
                        self._async_swapper.clear()
                elif source_path != last_source_path:
                    source_frame = imread_unicode(source_path)
                    if source_frame is None:
                        # Clear the cached path along with the image. It keeps
                        # a source that is only transiently unreadable (still
                        # being written, on a volume that just went away) from
                        # being given up on, and it keeps a bad pick from
                        # sticking: with the path cached, A -> unreadable B -> A
                        # never reloaded A, so swapping stayed off. Retrying
                        # every frame is cheap; the message is reported once per
                        # path so it cannot flood the status line.
                        source_image = None
                        last_source_path = None
                        if reported_source_error != source_path:
                            reported_source_error = source_path
                            update_status(
                                f"Could not read source image: {source_path}"
                            )
                    else:
                        last_source_path = source_path
                        reported_source_error = None
                        source_image = get_photo_face(source_frame)

                det_count += 1
                if not needs_faces(active):
                    cached_target_face = None
                    cached_many_faces = None
                    found = 0
                elif det_count % det_interval == 0:
                    faces = detect_many_faces_fast(temp_frame) or []
                    found = len(faces)
                    if modules.globals.many_faces:
                        cached_target_face = None
                        cached_many_faces = faces
                    else:
                        cached_target_face = get_one_face(temp_frame, faces)
                        cached_many_faces = None

                cached_faces = None
                if cached_many_faces:
                    cached_faces = cached_many_faces
                elif cached_target_face is not None:
                    cached_faces = [cached_target_face]

                # Fast detection skips landmarks. Attach them once per detection
                # cycle while either mask needs them.
                if cached_faces and masking_needs_landmarks():
                    ensure_landmarks(temp_frame, cached_faces)

                remaining = []
                for fp in active:
                    if fp.NAME == "DLC.FACE-SWAPPER":
                        swapped_bboxes = []
                        if modules.globals.many_faces and cached_many_faces:
                            result = temp_frame.copy()
                            for t_face in cached_many_faces:
                                result = fp.swap_face(source_image, t_face, result)
                                if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                            temp_frame = result
                        elif cached_target_face is not None:
                            if modules.globals.live_async_swap:
                                if self._async_swapper is None:
                                    self._async_swapper = fp.AsyncLiveSwapper()
                                temp_frame = self._async_swapper.swap(
                                    source_image, cached_target_face, temp_frame
                                )
                            else:
                                temp_frame = fp.swap_face(
                                    source_image, cached_target_face, temp_frame
                                )
                            if (
                                hasattr(cached_target_face, "bbox")
                                and cached_target_face.bbox is not None
                            ):
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                    else:
                        remaining.append(fp)

                # Once the face has been gone for a while, or async swap is
                # switched off, the last async result is stale.
                if cached_target_face is not None:
                    face_lost_at = None
                elif face_lost_at is None:
                    face_lost_at = time.monotonic()
                if self._async_swapper is not None and (
                    not modules.globals.live_async_swap
                    or (
                        face_lost_at is not None
                        and time.monotonic() - face_lost_at > ASYNC_SWAP_FACE_LOSS_GRACE_S
                    )
                ):
                    self._async_swapper.clear()
            else:
                modules.globals.target_path = None
                # Single-face state goes stale while map-faces runs: resume
                # from a fresh detection and a fresh async result.
                cached_target_face = None
                cached_many_faces = None
                cached_faces = None
                remaining = []
                if self._async_swapper is not None:
                    self._async_swapper.clear()
                for fp in active:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                        fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                        if modules.globals.fp_ui.get(fp_key, False):
                            temp_frame = fp.process_frame_v2(temp_frame)
                    else:
                        temp_frame = fp.process_frame_v2(temp_frame)

            # A single face left as it is may be the user's own.
            replaced = 0
            for fp in active:
                if fp.NAME == "DLC.FACE-SWAPPER":
                    replaced, found_by_map = fp.take_swap_counts()
                    if modules.globals.map_faces:
                        found = found_by_map
            exposed = (
                modules.globals.face_loss_blur and _swap_enabled() and modules.globals.opacity > 0
                and replaced < max(1, found)
            )

            # One frame at a time in the second stage: order is kept, and the
            # preview is never more than one frame behind.
            if finishing is not None:
                finishing.result()
                finishing = None
            stage = (temp_frame, remaining, active, cached_faces, source_image, exposed)
            if remaining and _can_overlap_stages(active):
                finishing = finisher.submit(self._finish, *stage)
            else:
                self._finish(*stage)


class WebcamPreviewWindow(QWidget):
    def __init__(self, camera_index: int):
        super().__init__()
        self.setObjectName("preview")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowTitle(_("Live Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ignored: a shown picture must not keep the window from shrinking.
        self._image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self._image_label, 1)
        self._image_label.setObjectName("muted")
        # Until the first picture: the models may still be loading.
        self._image_label.setText(_("Starting the live..."))

        self._cap = VideoCapturer(camera_index)
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            update_status("Failed to start camera")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps,
            getattr(self._cap, "device_name", ""),
        )
        self._capture_worker.start()
        self._processing_worker.start()

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def is_paused(self) -> bool:
        worker = getattr(self, "_processing_worker", None)
        return worker is not None and worker.paused.is_set()

    def toggle_pause(self) -> None:
        worker = getattr(self, "_processing_worker", None)
        if worker is None:
            return    # The camera did not start
        if worker.paused.is_set():
            worker.paused.clear()
        else:
            worker.paused.set()

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        bgr_frame = fit_image_to_size(bgr_frame, self.width(), self.height())
        self._image_label.setPixmap(_bgr_to_qpixmap(bgr_frame))

    def closeEvent(self, event) -> None:
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
        event.accept()
        if self.parent() is not None:
            self.deleteLater()    # A page of the stage: nothing else would free it


def _open_webcam_preview(camera_index: int) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    if _MAIN is not None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        _MAIN.stage.add_page(_WEBCAM_PREVIEW)
    _WEBCAM_PREVIEW.show()


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    size = MAPPER_PREVIEW_SIZE - 6
    image = ImageOps.contain(Image.fromarray(rgb), (size, size), Image.LANCZOS)
    return _pil_to_qpixmap(image)


def _mapped_face(item: dict, kind: str, row: int) -> QLabel:
    label = QLabel(f"{kind[0].upper()}-{row}")
    label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setObjectName("mappedFace")
    if kind in item:
        label.setPixmap(_make_thumb(item[kind]["cv2"]))
    return label


class FaceCreatorDialog(QDialog):
    """Fictional source faces drawn to order. The choices stay until the app quits;
    the drawing process only lives while the window is open."""

    answered = Signal(object)

    def __init__(self, main: "MainWindow"):
        super().__init__(main)
        self._main = main
        self._generator = None
        self._folder = None
        self._request = 0
        self._ready = False
        self._paths: List[str] = []
        self.answered.connect(self._on_answer)
        self.setWindowTitle(_("Create a face"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self._choices = {}
        for index, (name, options) in enumerate(face_generator.CRITERIA.items()):
            combo = _ComboBox()
            combo.addItem(_(face_generator.ANY), None)
            for option in options:
                combo.addItem(_(option), option)
            label = QLabel(_(name))
            label.setBuddy(combo)
            row, column = divmod(index, 2)
            form.addWidget(label, row, column * 2)
            form.addWidget(combo, row, column * 2 + 1)
            self._choices[name] = combo
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addLayout(form)

        self._age = _Slider(Qt.Orientation.Horizontal)
        self._age.setRange(face_generator.MIN_AGE, face_generator.MAX_AGE)
        self._age.setValue(30)
        age_value = QLabel("30")
        age_value.setObjectName("value")
        self._age.valueChanged.connect(lambda age: age_value.setText(str(age)))
        age_row = QHBoxLayout()
        age_row.addWidget(QLabel(_("Age")))
        age_row.addWidget(self._age, 1)
        age_row.addWidget(age_value)
        layout.addLayout(age_row)

        self._btn_draw = QPushButton(_("Create 4 faces"))
        self._btn_draw.setObjectName("primary")
        self._btn_draw.clicked.connect(self._draw)
        layout.addWidget(self._btn_draw)

        pictures = QHBoxLayout()
        self._pictures = []
        for index in range(face_generator.PICTURES_PER_BATCH):
            button = QPushButton()
            button.setObjectName("picture")
            button.setIconSize(QSize(190, 190))
            button.setEnabled(False)
            button.setToolTip(_("Use this face"))
            button.clicked.connect(lambda _checked, n=index: self._use(n))
            pictures.addWidget(button)
            self._pictures.append(button)
        layout.addLayout(pictures)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        note = QLabel(_("Only the features go onto the video: your own hair and most of your skin tone stay."))
        note.setWordWrap(True)
        layout.addWidget(note)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._generator is None:
            self._ready = False
            self._folder = tempfile.mkdtemp(prefix="deep_live_cam_faces_")
            self._btn_draw.setEnabled(False)
            self._status.setText(_("Loading the generator, 20 to 60 seconds..."))
            self._generator = face_generator.FaceGenerator(self.answered.emit)

    def _draw(self) -> None:
        self._request += 1
        self._paths = []
        for button in self._pictures:
            button.setIcon(QIcon())
            button.setEnabled(False)
        self._btn_draw.setEnabled(False)
        self._status.setText(_("Creating the faces, 10 to 25 seconds..."))
        self._generator.draw(
            self._request,
            {name: combo.currentData() for name, combo in self._choices.items()},
            self._age.value(), self._folder)

    def _on_answer(self, answer: dict) -> None:
        if self._generator is None:
            return    # Sent just before the window was closed
        event = answer["event"]
        if event == "image" and len(self._paths) < len(self._pictures):
            button = self._pictures[len(self._paths)]
            self._paths.append(answer["path"])
            button.setIcon(QIcon(QPixmap(answer["path"])))
            button.setEnabled(True)
        elif event == "ready":
            self._ready = True
            self._btn_draw.setEnabled(True)
            self._status.setText(_("Choose the criteria, then create the faces."))
        elif event == "done":
            self._btn_draw.setEnabled(True)
            self._status.setText(_("Click the face to use."))
        elif event == "missing":
            self._status.setText(_("The generator needs a Python with diffusers, transformers "
                                   "and accelerate."))
        elif event == "error":
            print(f"Face generator: {answer['message']}")
            # One failed drawing can be tried again; a process that never loaded cannot.
            self._btn_draw.setEnabled(self._ready and "id" in answer)
            self._status.setText(_("The generator failed. Close and reopen this window. Details: ")
                                 + answer["message"][:200])

    def _use(self, index: int) -> None:
        os.makedirs(face_generator.OUTPUT_DIR, exist_ok=True)
        path = shutil.copy(self._paths[index], face_generator.OUTPUT_DIR)
        self._main._load_source(path)
        if _FACE_GALLERY is not None and _FACE_GALLERY.isVisible():
            _FACE_GALLERY.refresh()
        self._status.setText(_("Face in use, saved in the generated_faces folder."))

    def _stop(self) -> None:
        generator, self._generator = self._generator, None
        if generator is not None:
            generator.close()
            shutil.rmtree(self._folder, ignore_errors=True)
            self._paths = []
            for button in self._pictures:
                button.setIcon(QIcon())
                button.setEnabled(False)

    def done(self, result: int) -> None:
        # Escape, the close button and close() all end here.
        self._stop()
        super().done(result)


class FaceGalleryDialog(QDialog):
    """The faces kept in the generated_faces folder: use, name or delete them."""

    _PATH = Qt.ItemDataRole.UserRole

    def __init__(self, main: "MainWindow"):
        super().__init__(main)
        self._main = main
        self.setWindowTitle(_("My saved faces"))
        self.resize(720, 560)
        layout = QVBoxLayout(self)

        self._list = QListWidget()
        self._list.setViewMode(QListWidget.ViewMode.IconMode)
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._list.setMovement(QListWidget.Movement.Static)
        self._list.setIconSize(QSize(150, 150))
        self._list.setGridSize(QSize(166, 184))
        self._list.setEditTriggers(QListWidget.EditTrigger.EditKeyPressed)
        self._list.itemActivated.connect(lambda _item: self._use())
        self._list.itemChanged.connect(self._on_renamed)
        self._list.itemSelectionChanged.connect(self._show_buttons)
        layout.addWidget(self._list, 1)

        row = QHBoxLayout()
        self._buttons = []
        for text, action in (("Use this face", self._use), ("Rename", self._rename),
                             ("Delete", self._delete)):
            button = QPushButton(_(text))
            # Enter must confirm a name, not press a button.
            button.setAutoDefault(False)
            button.clicked.connect(action)
            row.addWidget(button)
            self._buttons.append(button)
        self._buttons[0].setObjectName("primary")
        layout.addLayout(row)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        # Pictures are read one at a time, so a large gallery opens at once.
        self._thumbnails = QTimer(self)
        self._thumbnails.timeout.connect(self._load_next_thumbnail)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for path in face_gallery.saved_faces():
            item = QListWidgetItem(face_gallery.face_name(path) or _("Unnamed"))
            item.setData(self._PATH, path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self._list.addItem(item)
        self._list.blockSignals(False)
        self._next_thumbnail = 0
        self._thumbnails.start(0)
        count = self._list.count()
        self._status.setText(_("Double-click a face to use it.") if count
                             else _("No saved face yet. Create one with the Create button."))
        self._show_buttons()

    def _load_next_thumbnail(self) -> None:
        item = self._list.item(self._next_thumbnail)
        if item is None:
            self._thumbnails.stop()
            return
        self._next_thumbnail += 1
        try:
            icon = QIcon(render_image_preview(item.data(self._PATH), (150, 150)))
        except (OSError, ValueError):
            return    # Not a readable picture: the name alone stays
        self._list.blockSignals(True)
        item.setIcon(icon)
        self._list.blockSignals(False)
        self._list.viewport().update()

    def _show_buttons(self) -> None:
        for button in self._buttons:
            button.setEnabled(bool(self._list.selectedItems()))

    def _use(self) -> None:
        self._main._load_source(self._list.currentItem().data(self._PATH))
        self._status.setText(_("Face in use."))

    def _rename(self) -> None:
        self._list.editItem(self._list.currentItem())

    def _on_renamed(self, item: QListWidgetItem) -> None:
        path = item.data(self._PATH)
        old_name = face_gallery.face_name(path)
        new_path = path
        in_use = face_gallery.is_in_use(path)
        if item.text() != (old_name or _("Unnamed")):
            try:
                new_path = face_gallery.rename_face(path, item.text())
                self._status.setText(_("Name saved."))
            except (OSError, ValueError) as error:
                print(f"Could not rename the face: {error}")
                self._status.setText(_("This name cannot be used."))
        if in_use and new_path != path:
            modules.globals.source_path = new_path
        self._list.blockSignals(True)
        item.setData(self._PATH, new_path)
        item.setText(face_gallery.face_name(new_path) or _("Unnamed"))
        self._list.blockSignals(False)

    def _delete(self) -> None:
        item = self._list.currentItem()
        path = item.data(self._PATH)
        if face_gallery.is_in_use(path):
            self._status.setText(_("This face is in use: choose another one before deleting it."))
            return
        answer = QMessageBox.question(
            self, _("Delete"), _("Move this face to the recycle bin?") + "\n" + item.text())
        if answer != QMessageBox.StandardButton.Yes:
            return
        moved = QFile.moveToTrash(path)
        if isinstance(moved, tuple):
            moved = moved[0]
        if moved:
            row = self._list.row(item)
            self._list.takeItem(row)
            if row < self._next_thumbnail:
                self._next_thumbnail -= 1
            self._status.setText(_("Face moved to the recycle bin."))
        else:
            self._status.setText(_("Could not delete this face."))


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, min(POPUP_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.setObjectName("primary")
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            grid.addWidget(_mapped_face(item, "target", row), row, 3)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_photo_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: int, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, min(POPUP_LIVE_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            if slot == self._on_submit:
                b.setObjectName("primary")
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            grid.addWidget(_mapped_face(item, "target", row), row, 4)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_photo_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: int, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER, _FACE_CREATOR):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    load_switch_states()
    # An explicit --lang wins over the language saved from the window.
    _LANG = LanguageManager(lang if lang != "en" else modules.globals.ui_language or "en")
    if QApplication.instance() is None:
        if platform.system() == "Windows":
            # Without an identity of its own, the taskbar shows the Python icon.
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PersonaStudio")
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _APP.setStyle("Fusion")
    _APP.setStyleSheet(theme.QSS)
    _APP.setWindowIcon(theme.app_icon())

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        return destroy(*args, **kwargs)

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _PREVIEW = PreviewWindow()
    _MAIN.stage.add_page(_PREVIEW)

    # Route status updates onto the UI thread regardless of caller.
    _BRIDGE.statusChanged.connect(_MAIN.set_status)

    return _Window(_APP, _MAIN)
