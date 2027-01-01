"""Background replacement — blur, solid colour, custom image or looping video behind people.

Uses Robust Video Matting (https://github.com/PeterL1n/RobustVideoMatting),
a recurrent matting model: its state is carried from one frame to the next, so
edges stay stable in live and video modes.
"""

from typing import Any, List
import atexit
import hashlib
import os
import subprocess
import threading
import time

import cv2
import numpy as np

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.paths import MODELS_DIR, ROOT_DIR
from modules.processors.frame import _background_gpu as gpu
from modules.processors.frame._onnx_enhancer import create_onnx_session
from modules.typing import Face, Frame
from modules.utilities import detect_fps, is_image, is_video

NAME = "DLC.BACKGROUND"
FAST_MODEL = "rvm_mobilenetv3_fp32.onnx"
PRECISE_MODEL = "rvm_resnet50_fp32.onnx"
MODEL_SIZES = {FAST_MODEL: 14975696, PRECISE_MODEL: 107479165}
MODEL_BASE_URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
DOWNLOAD_RETRY_S = 60.0

MAX_MATTING_SIDE = 960   # Larger frames are matted at this size, then upscaled
BLUR_SIDE = 320          # Blurring is done at this size, then upscaled
COARSE_SIDE = 512        # Size of the model's internal coarse pass
WARMUP_PASSES = 3        # Repeats on a new scene, so its first frame is clean too
SCENE_CUT_THRESHOLD = 30.0
MAX_STATE_AGE_S = 1.0
MAX_LIVE_SKIP = 5        # Background frames decoded at most per live frame
LIVE_VIDEO_SIDE = 1920   # Larger background videos get a smaller copy for live use
VIDEO_CACHE_SIZE = 32    # Must exceed how far export threads get out of order

MATTING_SESSION: tuple[str, Any] | None = None  # (model name, session)
# (recurrent tensors, thumbnail, timestamp, (frame shape, model name, code path)), for live and
# previews. The video pipeline resets any processor attribute with this name before each video.
PREVIOUS_FRAME_RESULT = None
_EXPORT_STATE = None     # The same for an export, which may run while the live is open
# Reentrant: reporting a download handles window events, which may need the model too.
THREAD_LOCK = threading.RLock()
STATE_LOCK = threading.Lock()

_IMAGE_CACHE: Any = None  # (key, fitted image or None)
_LAST_ERROR: str | None = None
_RETRY_AT: dict[str, float] = {}
_GPU_FAILED = False
_LOADER: threading.Thread | None = None


def _report_once(message: str) -> None:
    """The live loop calls us for every frame: do not flood the status line."""
    global _LAST_ERROR
    if message != _LAST_ERROR:
        _LAST_ERROR = message
        update_status(message, NAME)


def _is_downloaded(name: str) -> bool:
    path = os.path.join(MODELS_DIR, name)
    return os.path.isfile(path) and os.path.getsize(path) == MODEL_SIZES[name]


def _obtain_model(name: str) -> str | None:
    from modules.model_downloader import _download

    path = os.path.join(MODELS_DIR, name)
    if _is_downloaded(name):
        return path
    # Called for every live frame: do not hammer the network while offline.
    if time.monotonic() < _RETRY_AT.get(name, 0.0):
        return None
    update_status(f"Downloading {name}...", NAME)
    # That handled window events, one of which may have downloaded it meanwhile.
    if _is_downloaded(name):
        return path
    if _download(name, MODEL_BASE_URL + name, path, MODEL_SIZES[name]):
        return path
    _RETRY_AT[name] = time.monotonic() + DOWNLOAD_RETRY_S
    return None


def pre_check() -> bool:
    if _obtain_model(FAST_MODEL) is None:
        update_status(f"Could not obtain {FAST_MODEL}. Place it in the models folder manually.", NAME)
        return False
    return True


def pre_start() -> bool:
    if not is_image(modules.globals.target_path) and not is_video(modules.globals.target_path):
        update_status("Select an image or video for target path.", NAME)
        return False
    return True


def _load_session(wanted: str) -> None:
    """Load a model, then make it the current one. Caller holds THREAD_LOCK."""
    global MATTING_SESSION
    path = _obtain_model(wanted)
    if path is None and wanted != FAST_MODEL:
        _report_once(f"Could not obtain {wanted}, using the fast model instead.")
        wanted = FAST_MODEL
        if MATTING_SESSION is not None and MATTING_SESSION[0] == wanted:
            return
        path = _obtain_model(wanted)
    if path is None:
        raise FileNotFoundError(f"Could not obtain {wanted}")
    if MATTING_SESSION is not None and MATTING_SESSION[0] == wanted:
        return    # Loaded by a window event while the download was reported
    with modules.globals.cuda_record_lock:
        session = create_onnx_session(path)
        if MATTING_SESSION is not None:
            _warm_up(session)
    MATTING_SESSION = (wanted, session)


def _warm_up(session: Any) -> None:
    """The first runs of a session are slow: do them before it is used live."""
    previous = PREVIOUS_FRAME_RESULT
    if previous is None:
        return
    shape, _model, infer = previous[3]
    try:
        blank = gpu.blank(shape) if infer is _infer_gpu else np.zeros(shape, np.float32)
        state = _fresh_state()
        for _ in range(WARMUP_PASSES):
            _foreground, _alpha, state = infer(session, blank, state)
    except Exception as error:
        print(f"[{NAME}] Warm-up skipped: {error}")


def _load_in_background(wanted: str) -> None:
    with THREAD_LOCK:
        if MATTING_SESSION is not None and MATTING_SESSION[0] == wanted:
            return
        try:
            _load_session(wanted)
        except Exception as error:
            _RETRY_AT[wanted] = time.monotonic() + DOWNLOAD_RETRY_S
            _report_once(f"Could not load {wanted}: {error}")


def get_matting_session(wait: bool | None = None) -> tuple[str, Any]:
    """The selected model as (name, session). Only one is kept in memory.

    The live loop runs in its own thread. When another model is selected, it
    keeps using the current one until the new one is loaded, so the picture
    does not freeze. Everything else waits for the selected model.
    """
    global _LOADER
    if wait is None:
        wait = threading.current_thread() is threading.main_thread()
    wanted = PRECISE_MODEL if modules.globals.background_precise else FAST_MODEL
    current = MATTING_SESSION
    if current is not None and current[0] == wanted:
        return current
    if current is not None and not wait:
        retry_later = time.monotonic() < _RETRY_AT.get(wanted, 0.0)
        if not retry_later and (_LOADER is None or not _LOADER.is_alive()):
            _LOADER = threading.Thread(target=_load_in_background, args=(wanted,), daemon=True)
            _LOADER.start()
        return current
    with THREAD_LOCK:
        if MATTING_SESSION is None or MATTING_SESSION[0] != wanted:
            _load_session(wanted)
        return MATTING_SESSION


def _fresh_state() -> List[np.ndarray]:
    return [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]


def _coarse_ratio(height: int, width: int) -> np.ndarray:
    return np.array([min(1.0, COARSE_SIDE / max(height, width))], np.float32)


def _infer(session: Any, rgb: np.ndarray, state: List[np.ndarray]):
    inputs = {"src": rgb, "downsample_ratio": _coarse_ratio(*rgb.shape[2:])}
    inputs.update({f"r{i}i": tensor for i, tensor in enumerate(state, 1)})
    foreground, alpha, *state = session.run(None, inputs)
    return foreground, alpha, state


def _infer_gpu(session: Any, rgb: Any, state: List[Any]):
    return gpu.infer(session, rgb, state, _coarse_ratio(*rgb.shape[2:]))


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    shrinking = image.shape[0] > height
    return cv2.resize(image, (width, height),
                      interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


def _scaled_size(frame: Frame, max_side: int) -> tuple[int, int]:
    """(height, width) of the frame once its longest side fits max_side."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def _run_matting(infer: Any, model: str, session: Any, rgb: Any, thumb: np.ndarray, stateful: bool,
                 exporting: bool = False):
    """Return (foreground, alpha), carrying the recurrent state if asked to."""
    global PREVIOUS_FRAME_RESULT, _EXPORT_STATE
    if not stateful:
        state = _fresh_state()
        for _ in range(WARMUP_PASSES):
            foreground, alpha, state = infer(session, rgb, state)
        return foreground, alpha

    # The state only makes sense for the same model, size and code path.
    key = (tuple(rgb.shape), model, infer)
    with STATE_LOCK:
        previous = _EXPORT_STATE if exporting else PREVIOUS_FRAME_RESULT
        reusable = (
            previous is not None
            and previous[3] == key
            # An export has no pauses, only slow frames.
            and (exporting or time.monotonic() - previous[2] < MAX_STATE_AGE_S)
            and float(np.abs(previous[1] - thumb).mean()) < SCENE_CUT_THRESHOLD
        )
        state = previous[0] if reusable else _fresh_state()
        for _ in range(1 if reusable else WARMUP_PASSES):
            foreground, alpha, state = infer(session, rgb, state)
        current = (state, thumb, time.monotonic(), key)
        if exporting:
            _EXPORT_STATE = current
        else:
            PREVIOUS_FRAME_RESULT = current
    return foreground, alpha


def matte(frame: Frame, stateful: bool = True, exporting: bool = False):
    """Return (foreground without background spill, alpha in 0..1)."""
    model, session = get_matting_session()
    height, width = frame.shape[:2]
    small_height, small_width = _scaled_size(frame, MAX_MATTING_SIDE)
    small = _resize(frame, small_width, small_height)
    rgb = np.ascontiguousarray(
        small[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    thumb = cv2.resize(small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    with modules.globals.cuda_record_lock:
        foreground, alpha = _run_matting(_infer, model, session, rgb, thumb, stateful, exporting)

    # Apply the model's colour correction as a residual, so upscaling it does
    # not cost any detail of the full-resolution frame.
    residual = ((foreground - rgb)[0].transpose(1, 2, 0)[:, :, ::-1] * 255.0)
    residual = _resize(np.ascontiguousarray(residual), width, height)
    clean = cv2.add(frame, residual, dtype=cv2.CV_8U)
    alpha = np.clip(_resize(np.ascontiguousarray(alpha[0, 0]), width, height), 0.0, 1.0)
    return clean, alpha


def _blur_small(small: np.ndarray, alpha: np.ndarray, strength: float) -> Frame:
    """Blur only background pixels, so no halo of the person leaks out."""
    # Exclude soft edges, which still contain some of the person.
    weight = np.clip((0.5 - alpha) * 2.0, 0.0, 1.0) + 1e-3
    sigma = max(0.5, max(small.shape) * strength / 2000)
    colour = cv2.GaussianBlur(small * weight[:, :, None], (0, 0), sigma)
    total = cv2.GaussianBlur(weight, (0, 0), sigma)
    return np.clip(colour / total[:, :, None], 0, 255).astype(np.uint8)


def _blurred_background(frame: Frame, alpha: np.ndarray, strength: float) -> Frame:
    height, width = frame.shape[:2]
    size = _scaled_size(frame, BLUR_SIDE)[::-1]
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    blurred = _blur_small(small, alpha, strength)
    return cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)


def _fully_blurred(frame: Frame) -> Frame:
    """Hide everything, at full strength whatever the user's blur setting."""
    return _blurred_background(frame, np.zeros(frame.shape[:2], np.float32), 100)


def _solid_color() -> tuple[int, int, int]:
    red, green, blue = bytes.fromhex(modules.globals.background_color[1:])
    return blue, green, red


def _fill(image: Frame, width: int, height: int) -> Frame:
    """Resize and centre-crop so the image covers the whole frame."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    image = _resize(image, max(width, round(w * scale)), max(height, round(h * scale)))
    top, left = (image.shape[0] - height) // 2, (image.shape[1] - width) // 2
    return np.ascontiguousarray(image[top:top + height, left:left + width])


class LoopingVideo:
    """Reads a video forward, forever. Frame numbers keep growing across loops."""

    def __init__(self, path: str, cache_size: int = 1):
        self.path = path
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self._capture = cv2.VideoCapture(path)
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 0 < fps <= 1000 else 30.0
        self._number = -1
        self._frames: dict[int, Frame] = {}
        self._started = 0.0

    def close(self) -> None:
        with self._lock:
            self._capture.release()

    def _advance(self) -> bool:
        if not self._capture.grab():
            # End of file (or unreadable): start over once.
            self._capture.release()
            self._capture = cv2.VideoCapture(self.path)
            if not self._capture.grab():
                return False
        self._number += 1
        return True

    def _read(self, number: int, width: int, height: int) -> Frame | None:
        if number > self._number:
            while self._number < number:
                if not self._advance():
                    return None
            ok, image = self._capture.retrieve()
            if not ok:
                return None
            self._frames[number] = _fill(image, width, height)
            while len(self._frames) > self._cache_size:
                del self._frames[min(self._frames)]
        if not self._frames:
            return None
        # The number asked for, else the nearest one: the background may be
        # slower than the frames it is put behind.
        frame = self._frames[min(self._frames, key=lambda n: abs(n - number))]
        return frame if frame.shape[:2] == (height, width) else _fill(frame, width, height)

    def at(self, seconds: float, width: int, height: int) -> Frame | None:
        """The frame at a given time. Used by exports, so speed is exact."""
        with self._lock:
            return self._read(int(seconds * self.fps + 1e-6), width, height)

    def now(self, width: int, height: int) -> Frame | None:
        """The frame for the current time. Used live and in previews."""
        with self._lock:
            clock = time.monotonic()
            number = int((clock - self._started) * self.fps + 1e-6)
            if number > self._number + MAX_LIVE_SKIP:
                # First frame, a pause, or a slow machine: slow the background
                # down rather than stall the picture to catch up.
                number = self._number + 1
                self._started = clock - number / self.fps
            return self._read(number, width, height)


_LIVE_VIDEO: LoopingVideo | None = None
_EXPORT_VIDEO: LoopingVideo | None = None
_EXPORT_FPS = 30.0
_EXPORT_FRAME = 0
VIDEO_LOCK = threading.Lock()


def _open_video(path: str | None, current: LoopingVideo | None, cache_size: int = 1) -> LoopingVideo | None:
    if current is not None:
        if current.path == path:
            return current
        current.close()
    return LoopingVideo(path, cache_size) if path and os.path.isfile(path) else None


# Background video -> file to play live: a smaller copy once it is ready.
_LIVE_COPIES: dict[tuple, str] = {}
# Not the system temp folder: other users may be able to write there.
COPIES_DIR = os.path.join(ROOT_DIR, ".tmp", "backgrounds")
_CONVERSIONS: set[subprocess.Popen] = set()    # Those running
_QUITTING = False
CONVERSION_LOCK = threading.Lock()


def _stop_conversions() -> None:
    global _QUITTING
    with CONVERSION_LOCK:
        _QUITTING = True    # Or a stopped one would try its next encoder
        for process in _CONVERSIONS:
            process.kill()


atexit.register(_stop_conversions)


def _make_smaller_copy(path: str, key: tuple, target: str) -> None:
    part = f"{target}.{os.getpid()}.part.mp4"
    side = LIVE_VIDEO_SIDE
    try:
        update_status("Preparing a smaller copy of the background video...", NAME)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        for encoder in (["h264_nvenc", "-cq", "21"], ["libx264", "-preset", "veryfast", "-crf", "20"]):
            with CONVERSION_LOCK:
                if _QUITTING:
                    return
                process = subprocess.Popen(
                    ["ffmpeg", "-y", "-v", "error", "-hwaccel", "auto", "-i", path, "-an",
                     "-vf", f"scale={side}:{side}:force_original_aspect_ratio=decrease:force_divisible_by=2",
                     "-pix_fmt", "yuv420p", "-c:v", *encoder, part],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                _CONVERSIONS.add(process)
            converted = process.wait() == 0
            with CONVERSION_LOCK:
                _CONVERSIONS.discard(process)
            if converted:
                os.replace(part, target)
                _LIVE_COPIES[key] = target
                update_status("Background video ready.", NAME)
                return
        print(f"[{NAME}] Could not convert {path}, playing it at full size.")
    except OSError as error:
        print(f"[{NAME}] Could not convert {path}: {error}")
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


def live_video_path() -> str | None:
    """The file to play live. Starts the conversion of a large video if needed."""
    path = modules.globals.background_video_path
    if not path or not os.path.isfile(path):
        return None
    info = os.stat(path)
    key = (path, info.st_mtime_ns, info.st_size)
    known = _LIVE_COPIES.get(key)
    if known is not None:
        # The user may delete the copies at any time to free space.
        return known if os.path.isfile(known) else path
    _LIVE_COPIES[key] = path
    capture = cv2.VideoCapture(path)
    side = max(capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if side > LIVE_VIDEO_SIDE:
        name = hashlib.sha256(repr(key).encode()).hexdigest()[:24] + ".mp4"
        target = os.path.join(COPIES_DIR, name)
        if os.path.isfile(target):
            _LIVE_COPIES[key] = target
        else:
            threading.Thread(target=_make_smaller_copy, args=(path, key, target), daemon=True).start()
    return _LIVE_COPIES[key]


def start_export() -> None:
    """Called before each export, so that it begins at the background video's first frame."""
    global _EXPORT_VIDEO, _EXPORT_FPS, _EXPORT_FRAME, _EXPORT_STATE
    with VIDEO_LOCK:
        if _EXPORT_VIDEO is not None:
            _EXPORT_VIDEO.close()
        _EXPORT_VIDEO = None
        _EXPORT_FRAME = 0
        _EXPORT_FPS = 30.0
        _EXPORT_STATE = None
        # Same choice as core.start().
        if modules.globals.background_mode == "video" and modules.globals.keep_fps:
            _EXPORT_FPS = detect_fps(modules.globals.target_path)
    try:
        # The whole export must use the selected model.
        get_matting_session(wait=True)
    except Exception:
        pass  # Reported, and handled, when the first frame is processed


def _video_background(width: int, height: int, export_frame: int | None) -> Frame | None:
    global _LIVE_VIDEO, _EXPORT_VIDEO
    with VIDEO_LOCK:
        if export_frame is None:
            video = _LIVE_VIDEO = _open_video(live_video_path(), _LIVE_VIDEO)
        else:
            video = _EXPORT_VIDEO = _open_video(
                modules.globals.background_video_path, _EXPORT_VIDEO, VIDEO_CACHE_SIZE)
    if video is None:
        return None
    if export_frame is None:
        return video.now(width, height)
    return video.at(export_frame / _EXPORT_FPS, width, height)


def _image_background(width: int, height: int) -> Frame | None:
    """The chosen image, centre-cropped to fill the frame. None if unreadable."""
    global _IMAGE_CACHE
    path = modules.globals.background_image_path
    try:
        key = (path, os.path.getmtime(path), width, height)
    except (OSError, TypeError):
        return None
    cached = _IMAGE_CACHE
    if cached is not None and cached[0] == key:
        return cached[1]
    image = imread_unicode(path)
    if image is not None:
        image = _fill(image, width, height)
    _IMAGE_CACHE = (key, image)
    return image


def replace_background(frame: Frame, stateful: bool = True, export_frame: int | None = None) -> Frame:
    """``export_frame`` is the frame's number in an export, None when live."""
    mode = modules.globals.background_mode
    if mode == "none":
        return frame
    try:
        return _composite(frame, mode, stateful, export_frame)
    except Exception as error:
        # Never fall back to the original frame: it shows the real background.
        _report_once(f"Background replacement failed, blurring everything: {error}")
        return _fully_blurred(frame)


def _make_background(mode: str, width: int, height: int, export_frame: int | None):
    """A frame, a BGR colour, or None when the real background must be blurred."""
    if mode == "color":
        return _solid_color()
    background = None
    if mode == "image":
        background = _image_background(width, height)
    elif mode == "video":
        background = _video_background(width, height, export_frame)
    if background is None and mode != "blur":
        # Blur rather than expose the real background.
        _report_once(f"Could not read the background {mode}, blurring instead.")
    return background


def _composite(frame: Frame, mode: str, stateful: bool, export_frame: int | None) -> Frame:
    global _GPU_FAILED
    height, width = frame.shape[:2]
    # A missing file is a fallback, so it gets the strongest blur.
    strength = modules.globals.background_blur if mode == "blur" else 100
    # Read once, so that a GPU failure does not skip a background video frame.
    background = _make_background(mode, width, height, export_frame)

    model, session = get_matting_session()
    if not _GPU_FAILED and gpu.is_supported(session):
        try:
            with modules.globals.cuda_record_lock:
                return gpu.composite(
                    frame,
                    _scaled_size(frame, MAX_MATTING_SIDE),
                    lambda rgb, thumb: _run_matting(
                        _infer_gpu, model, session, rgb, thumb, stateful, export_frame is not None),
                    background,
                    lambda small, alpha: _blur_small(small, alpha, strength),
                    _scaled_size(frame, BLUR_SIDE),
                )
        except Exception as error:
            _GPU_FAILED = True
            _report_once(f"GPU compositing failed, using the CPU: {error}")

    foreground, alpha = matte(frame, stateful, export_frame is not None)
    if background is None:
        background = _blurred_background(frame, alpha, strength)
    elif isinstance(background, tuple):
        background = np.full_like(frame, background)
    return cv2.blendLinear(foreground, background, alpha, 1.0 - alpha)


_NOT_GIVEN = object()


def process_frame(source_face: Face | None, temp_frame: Frame, target_face: Any = _NOT_GIVEN) -> Frame:
    global _EXPORT_FRAME
    if target_face is _NOT_GIVEN:
        return replace_background(temp_frame)
    # Only the in-memory video export passes target_face, one frame after the
    # other, after calling start_export.
    number = _EXPORT_FRAME
    _EXPORT_FRAME += 1
    return replace_background(temp_frame, export_frame=number)


def process_frame_v2(temp_frame: Frame) -> Frame:
    return replace_background(temp_frame)


def _frame_number(path: str) -> int:
    """Extracted frames are named 0001.png, 0002.png, ..."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return max(0, int(stem) - 1) if stem.isdigit() else 0


def _replace_in_file(path: str, output_path: str, export_frame: int) -> None:
    """Raises rather than leave a file that shows the real background unnoticed."""
    frame = imread_unicode(path)
    if frame is None:
        raise RuntimeError("Could not read the picture whose background must be replaced")
    if not imwrite_unicode(output_path, replace_background(
            frame, stateful=False, export_frame=export_frame)):
        raise RuntimeError("Could not save the result: choose a .png or .jpg name, or another folder")


def process_frames(source_path: str | None, temp_frame_paths: List[str], progress: Any = None) -> None:
    for path in temp_frame_paths:
        # Frames arrive out of order from several threads: no shared state.
        _replace_in_file(path, path, _frame_number(path))
        if progress:
            progress.update(1)


def process_image(source_path: str | None, target_path: str, output_path: str) -> None:
    start_export()
    _replace_in_file(target_path, output_path, 0)


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    start_export()
    # The background video is read forward only, and past 9999 frames the
    # alphabetical order is no longer the frame order.
    paths = sorted(temp_frame_paths, key=_frame_number)
    failures = []

    def process(source: str | None, batch: List[str], progress: Any = None) -> None:
        try:
            process_frames(source, batch, progress)
        except Exception as error:
            failures.append(error)
            raise

    modules.processors.frame.core.process_video(source_path, paths, process)
    if failures:
        raise failures[0]    # The video would show the real background
