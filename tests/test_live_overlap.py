"""The live preview finishes one frame while it swaps the next; no model is loaded."""
import os
import queue
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

import modules.globals as settings
from modules import ui

FRAMES = 8


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class LiveOverlapTest(unittest.TestCase):
    def run_live(self, ready=True, providers=("CUDAExecutionProvider",), background="none"):
        """Swap then enhance FRAMES frames; return (shown frame numbers, stages overlapped)."""
        captured, shown, stop = queue.Queue(), queue.Queue(), threading.Event()
        for number in range(FRAMES):
            captured.put(np.full((4, 4, 3), number, np.uint8))
        enhancing = threading.Event()
        overlaps, finished = [], []

        def swap(_source, _face, frame):
            time.sleep(0.02)
            overlaps.append(enhancing.is_set())
            return frame

        def enhance(_source, frame, detected_faces=None):
            enhancing.set()
            time.sleep(0.04)
            enhancing.clear()
            finished.append(int(frame[0, 0, 0]))
            return frame

        processors = [
            SimpleNamespace(NAME="DLC.FACE-SWAPPER", swap_face=swap,
                            apply_post_processing=lambda frame, _boxes: frame,
                            can_overlap_other_models=lambda: ready),
            SimpleNamespace(NAME="DLC.FACE-ENHANCER-GPEN256", process_frame=enhance),
        ]
        face = SimpleNamespace(bbox=np.zeros(4))
        with patch.object(ui, "get_frame_processors_modules", return_value=processors), \
                patch.object(ui, "needs_faces", return_value=True), \
                patch.object(ui, "detect_one_face_fast", return_value=face), \
                patch.object(ui, "masking_needs_landmarks", return_value=False), \
                patch.multiple(settings, execution_providers=list(providers), source_path=None,
                               map_faces=False, many_faces=False, live_mirror=False,
                               live_async_swap=False, show_fps=False, background_mode=background,
                               fp_ui={"face_swapper": True, "face_enhancer_gpen256": True}):
            worker = ui._ProcessingWorker(captured, shown, stop, 1.0)
            thread = threading.Thread(target=worker.run)
            thread.start()
            deadline = time.monotonic() + 5
            while len(finished) < FRAMES and time.monotonic() < deadline:
                time.sleep(0.005)
            stop.set()
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(finished, list(range(FRAMES)))
        return [int(shown.get()[0, 0, 0]) for _ in range(shown.qsize())], any(overlaps)

    def test_stages_overlap_and_frames_stay_in_order(self):
        self.assertEqual(self.run_live(), (list(range(FRAMES)), True))

    def test_no_overlap_while_the_swap_model_loads(self):
        self.assertEqual(self.run_live(ready=False), (list(range(FRAMES)), False))

    def test_no_overlap_without_cuda(self):
        self.assertEqual(self.run_live(providers=["CPUExecutionProvider"]),
                         (list(range(FRAMES)), False))

    def test_real_background_is_never_shown(self):
        self.assertEqual(self.run_live(background="blur")[0], [])


class SourceFaceWarningTest(unittest.TestCase):
    def check(self, face, swapping=True, frame=np.zeros((4, 4, 3), np.uint8)):
        """Return the paths a warning was sent for."""
        warned = []
        window = SimpleNamespace(sourceFaceMissing=SimpleNamespace(emit=warned.append))
        with patch.object(ui, "get_photo_face", return_value=face), \
                patch.object(ui, "imread_unicode", return_value=frame), \
                patch.multiple(settings, source_path="photo.jpg", fp_ui={"face_swapper": swapping}):
            before = set(threading.enumerate())
            ui.MainWindow._check_source_face(window)
            for thread in set(threading.enumerate()) - before:
                thread.join(5)
        return warned

    def test_warns_only_when_the_swap_has_no_face_to_use(self):
        self.assertEqual(self.check(None), ["photo.jpg"])
        self.assertEqual(self.check(object()), [])
        self.assertEqual(self.check(None, swapping=False), [])
        self.assertEqual(self.check(None, frame=None), [])


if __name__ == "__main__":
    unittest.main()
