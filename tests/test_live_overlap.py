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
from modules.processors.frame import background, face_swapper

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
                            take_swap_counts=lambda: (1, 0), can_overlap_other_models=lambda: ready),
            SimpleNamespace(NAME="DLC.FACE-ENHANCER-GPEN256", process_frame=enhance),
        ]
        face = SimpleNamespace(bbox=np.zeros(4))
        with patch.object(ui, "get_frame_processors_modules", return_value=processors), \
                patch.object(ui, "needs_faces", return_value=True), \
                patch.object(ui, "detect_many_faces_fast", return_value=[face]), \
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


class LiveErrorTest(unittest.TestCase):
    def test_an_error_closes_the_virtual_camera_and_the_live(self):
        """Callers must not be left looking at a frozen picture."""
        for overlapped in (False, True):
            captured, stop, calls = queue.Queue(), threading.Event(), []
            for _ in range(3):
                captured.put(np.zeros((4, 4, 3), np.uint8))

            def fail(*_args, **_kwargs):
                raise FileNotFoundError("model missing")

            processor = SimpleNamespace(NAME="DLC.FACE-ENHANCER-GPEN256", process_frame=fail)
            providers = ["CUDAExecutionProvider" if overlapped else "CPUExecutionProvider"]
            with patch.object(ui, "get_frame_processors_modules", return_value=[processor]), \
                    patch.object(ui, "needs_faces", return_value=False), \
                    patch.object(ui, "update_status") as status, \
                    patch.object(ui.traceback, "print_exc"), \
                    patch.multiple(settings, execution_providers=providers, source_path=None,
                                   map_faces=False, live_mirror=False, background_mode="none",
                                   fp_ui={"face_enhancer_gpen256": True}):
                worker = ui._ProcessingWorker(captured, queue.Queue(), stop, 30.0)
                worker._virtual_camera = SimpleNamespace(close=lambda: calls.append("closed"))
                worker._async_swapper = SimpleNamespace(close=lambda: calls.append("swapper"),
                                                        clear=lambda: None)
                thread = threading.Thread(target=worker.run, daemon=True)
                thread.start()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(calls, ["closed", "swapper"])
            self.assertTrue(stop.is_set())
            self.assertIn("model missing", status.call_args.args[0])


class CudaRecordingTest(unittest.TestCase):
    def setUp(self):
        self.swapper = face_swapper
        self.enterContext(patch.dict(face_swapper._cuda_graph_session, recorded=False))

    def test_a_failed_recording_is_tried_again(self):
        def record(_path, _swapper):
            if recorder.call_count < 3:
                raise RuntimeError("CUDA failure 901")
            self.swapper._cuda_graph_session["recorded"] = True

        with patch.object(self.swapper, "_record_cuda_graph", side_effect=record) as recorder:
            self.swapper._init_cuda_graph_session("model", None)
        self.assertTrue(self.swapper._cuda_graph_session["recorded"])
        with patch.object(self.swapper, "_record_cuda_graph", side_effect=RuntimeError) as recorder:
            self.swapper._init_cuda_graph_session("model", None)
        self.assertEqual(recorder.call_count, self.swapper.CUDA_RECORD_ATTEMPTS)
        self.assertFalse(self.swapper._cuda_graph_session["recorded"])

    def test_matting_waits_for_the_recording(self):
        ran = threading.Event()

        def infer(_session, rgb, state):
            ran.set()
            return rgb, np.zeros((1, 1) + rgb.shape[2:], np.float32), state

        frame = np.zeros((20, 20, 3), np.uint8)
        with patch.object(background, "get_matting_session", return_value=("model", None)), \
                patch.object(background, "PREVIOUS_FRAME_RESULT", None), \
                patch.object(background, "_infer", infer):
            thread = threading.Thread(target=background.matte, args=(frame,))
            with settings.cuda_record_lock:
                thread.start()
                self.assertFalse(ran.wait(0.3))
            thread.join(5)
        self.assertTrue(ran.is_set())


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

    def test_waits_while_the_swap_model_loads(self):
        """Another model running meanwhile breaks the recording of its CUDA graph."""
        checked = threading.Event()
        window = SimpleNamespace(sourceFaceMissing=SimpleNamespace(emit=lambda _path: None))
        with patch.object(ui, "get_photo_face", side_effect=lambda _frame: checked.set()), \
                patch.object(ui, "imread_unicode", return_value=np.zeros((4, 4, 3), np.uint8)), \
                patch.multiple(settings, source_path="photo.jpg", fp_ui={"face_swapper": True}):
            with face_swapper.THREAD_LOCK:
                ui.MainWindow._check_source_face(window)
                self.assertFalse(checked.wait(0.3))
            self.assertTrue(checked.wait(5))

    def test_warns_only_when_the_swap_has_no_face_to_use(self):
        self.assertEqual(self.check(None), ["photo.jpg"])
        self.assertEqual(self.check(object()), [])
        self.assertEqual(self.check(None, swapping=False), [])
        self.assertEqual(self.check(None, frame=None), [])


if __name__ == "__main__":
    unittest.main()
