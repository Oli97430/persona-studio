"""Virtual camera output, with a stand-in for the OBS device."""
import os
import queue
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

import modules.globals as settings
from modules import ui, virtual_camera


class FakeCamera:
    def __init__(self, width, height, _fps):
        self.width, self.height = width, height
        self.frames, self.closed = [], False

    def send(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        self.closed = True


def frame(height=48, width=64):
    return np.full((height, width, 3), 90, np.uint8)


class VirtualCameraTest(unittest.TestCase):
    def setUp(self):
        self.opened, self.messages = [], []
        self.error = None
        self.enterContext(patch.object(virtual_camera, "_open", self.open))

    def open(self, *size):
        if self.error:
            raise self.error
        self.opened.append(FakeCamera(*size))
        return self.opened[-1]

    def camera(self, name="Webcam"):
        return virtual_camera.VirtualCamera(30, name, self.messages.append)

    def test_opens_once_and_follows_the_frame_size(self):
        camera = self.camera()
        for shape in ((48, 64), (48, 64), (51, 65)):
            camera.send(frame(*shape))
        self.assertEqual([(c.width, c.height, len(c.frames)) for c in self.opened],
                         [(64, 48, 2), (64, 50, 1)])
        self.assertTrue(self.opened[0].closed)
        camera.close()
        self.assertTrue(self.opened[1].closed)
        self.assertEqual(len(self.messages), 1)

    def test_a_busy_camera_is_reported_once_then_tried_again(self):
        self.error = RuntimeError("busy")
        camera = self.camera()
        with patch.object(virtual_camera, "RETRY_DELAY_S", 0):
            camera.send(frame())
            camera.send(frame())
            self.assertEqual(len(self.messages), 1)
            self.error = None
            camera.send(frame())
        self.assertEqual(len(self.opened[0].frames), 1)

    def test_missing_module_and_loop_are_explained(self):
        self.error = ImportError()
        self.camera().send(frame())
        self.assertIn("update.bat", self.messages.pop())
        self.error = None
        self.camera("OBS Virtual Camera").send(frame())
        self.assertIn("real webcam", self.messages.pop())
        self.assertEqual(self.opened, [])

    def finish(self, **options):
        shown = queue.Queue()
        with patch.object(ui, "update_status"), \
                patch.multiple(settings, **{"virtual_camera": True, "show_fps": True,
                                            "background_mode": "none", **options}):
            worker = ui._ProcessingWorker(queue.Queue(), shown, threading.Event(), 30.0)
            worker._finish(frame(), [], [], None, None)
        return shown

    def test_live_sends_the_frame_without_the_frame_rate(self):
        shown = self.finish().get()
        np.testing.assert_array_equal(self.opened[0].frames[0], frame())
        self.assertTrue((shown != frame()).any())

    def test_nothing_is_sent_when_off_or_when_the_background_would_show(self):
        self.finish(virtual_camera=False)
        self.finish(background_mode="blur")
        self.assertEqual(self.opened, [])


if __name__ == "__main__":
    unittest.main()
