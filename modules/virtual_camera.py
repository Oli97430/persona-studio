"""Send the live result to the OBS virtual camera, for video call apps."""
import time
from typing import Any, Callable

from modules.typing import Frame

DEVICE_NAME = "OBS Virtual Camera"
RETRY_DELAY_S = 3.0


def _open(width: int, height: int, fps: float) -> Any:
    import pyvirtualcam

    return pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")


class VirtualCamera:
    """Opened by the first frame. A failure is reported once and never stops the live."""

    def __init__(self, fps: float, input_name: str, report: Callable[[str], None]):
        self._fps = fps
        self._is_input = DEVICE_NAME.lower() in input_name.lower()
        self._report = report
        self._camera = None
        self._retry_at = 0.0
        self._last_message = None

    def send(self, frame: Frame) -> None:
        if self._is_input:
            self._say("The virtual camera cannot be the Live camera too: choose your real webcam")
            return
        # The camera stores one colour value per 2x2 pixels.
        height, width = (side // 2 * 2 for side in frame.shape[:2])
        try:
            if self._camera is not None and (self._camera.width, self._camera.height) != (width, height):
                self._disconnect()
            if self._camera is None:
                if time.monotonic() < self._retry_at:
                    return
                self._camera = _open(width, height, self._fps)
                self._say("Virtual camera on: choose OBS Virtual Camera in your call app")
            self._camera.send(frame[:height, :width])
        except ImportError:
            self._fail("Virtual camera: the pyvirtualcam module is missing, run update.bat")
        except Exception as error:
            print(f"Virtual camera: {error}")
            self._fail("Virtual camera unavailable: stop it in OBS if OBS is using it")

    def close(self) -> None:
        """Turn the camera off; the next frame sent turns it on again."""
        self._disconnect()
        self._retry_at = 0.0
        self._last_message = None

    def _disconnect(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            camera.close()

    def _fail(self, message: str) -> None:
        self._disconnect()
        self._retry_at = time.monotonic() + RETRY_DELAY_S
        self._say(message)

    def _say(self, message: str) -> None:
        if message != self._last_message:
            self._last_message = message
            self._report(message)
