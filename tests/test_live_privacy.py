"""The live never shows the real face by accident, and can be paused; no model is loaded."""
import os
import queue
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import modules.globals as settings  # noqa: E402
from modules import ui  # noqa: E402
from modules.processors.frame import background, face_swapper  # noqa: E402

BLURRED = 255


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class LivePrivacyTest(unittest.TestCase):
    def setUp(self):
        self.faces = 1           # Found in the picture
        self.swapped = None      # Really replaced; None: every face found
        self.sent = []
        self._count = self._found = 0
        self.captured, self.shown, self.stop = queue.Queue(), queue.Queue(maxsize=2), threading.Event()
        processor = SimpleNamespace(
            NAME="DLC.FACE-SWAPPER", swap_face=self._swap, process_frame_v2=self._swap_mapped,
            take_swap_counts=self._take, apply_post_processing=lambda frame, _boxes: frame,
            can_overlap_other_models=lambda: True)
        for patcher in (
            patch.object(ui, "get_frame_processors_modules", return_value=[processor]),
            patch.object(ui, "detect_many_faces_fast",
                         lambda _f: [self._face() for _ in range(self.faces)] or None),
            patch.object(ui, "needs_faces", return_value=True),
            patch.object(ui, "masking_needs_landmarks", return_value=False),
            patch.object(background, "_fully_blurred", lambda frame: np.full_like(frame, BLURRED)),
            patch.multiple(settings, execution_providers=["CPUExecutionProvider"], source_path=None,
                           map_faces=False, many_faces=False, live_mirror=False, opacity=1.0,
                           live_async_swap=False, show_fps=False, background_mode="none",
                           virtual_camera=True, face_loss_blur=True, target_path=None,
                           fp_ui={"face_swapper": True}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        # 1 frame per second: the detector runs on every frame.
        self.worker = ui._ProcessingWorker(self.captured, self.shown, self.stop, 1.0)
        self.worker._virtual_camera = SimpleNamespace(
            send=lambda frame: self.sent.append(int(frame[0, 0, 0])), close=lambda: None)
        thread = threading.Thread(target=self.worker.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.stop.set)

    def _face(self):
        return SimpleNamespace(bbox=np.zeros(4))

    def _swap(self, _source, _face, frame):
        if self.swapped is None or self._count < self.swapped:
            self._count += 1
        return frame

    def _swap_mapped(self, frame):
        self._found = self.faces
        for _ in range(self.faces):
            self._swap(None, None, frame)
        return frame

    def _take(self):
        counts = self._count, self._found
        self._count = self._found = 0
        return counts

    def send(self, number):
        """What the call receives for the camera picture ``number``."""
        before = len(self.sent)
        self.captured.put(np.full((4, 4, 3), number, np.uint8))
        deadline = time.monotonic() + 5
        while len(self.sent) == before and time.monotonic() < deadline:
            time.sleep(0.002)
        return self.sent[-1]

    def test_everything_is_blurred_until_the_face_is_back(self):
        self.assertEqual(self.send(1), 1)
        self.faces = 0
        self.assertEqual(self.send(2), BLURRED)
        self.faces = 1
        self.assertEqual(self.send(3), 3)

    def test_a_face_that_could_not_be_swapped_is_blurred(self):
        self.swapped = 0    # Model failure, source photo without a face...
        self.assertEqual(self.send(1), BLURRED)
        settings.map_faces = True
        self.assertEqual(self.send(2), BLURRED)
        self.swapped = None
        self.assertEqual(self.send(3), 3)

    def test_one_real_face_among_several_is_enough(self):
        settings.many_faces, self.faces, self.swapped = True, 3, 2
        self.assertEqual(self.send(1), BLURRED)
        self.swapped = None
        self.assertEqual(self.send(2), 2)

    def test_someone_else_in_the_picture_is_enough_in_single_face_mode(self):
        self.faces = 2    # Only one is swapped, maybe not the user's
        self.assertEqual(self.send(1), BLURRED)
        self.faces = 1
        self.assertEqual(self.send(2), 2)

    def test_a_face_without_a_match_is_enough_in_map_mode(self):
        settings.map_faces, self.faces, self.swapped = True, 3, 2
        self.assertEqual(self.send(1), BLURRED)
        self.swapped = None
        self.assertEqual(self.send(2), 2)

    def test_no_blur_when_the_real_face_is_wanted(self):
        self.faces = 0
        for name, value, normal in (("face_loss_blur", False, True), ("opacity", 0, 1.0),
                                    ("fp_ui", {"face_swapper": False}, {"face_swapper": True})):
            setattr(settings, name, value)
            self.assertEqual(self.send(1), 1, name)
            setattr(settings, name, normal)

    def test_pause_repeats_the_last_picture(self):
        settings.show_fps = True
        self.send(1)
        self.worker.paused.set()
        self.assertEqual([self.send(2), self.send(3)], [1, 1])
        self.faces = 0
        self.worker.paused.clear()
        # The face seen before the pause must not be trusted.
        self.assertEqual(self.send(4), BLURRED)

    def test_the_frame_rate_is_never_sent(self):
        settings.show_fps = True
        self.send(1)
        self.assertEqual(int(self.worker._last_frame.max()), 1)


class SwapCountTest(unittest.TestCase):
    def test_only_a_pasted_face_counts(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        fake = np.zeros((4, 4, 3), np.uint8)
        face_swapper.take_swap_counts()
        with patch.multiple(settings, opacity=1.0, mouth_mask=False, poisson_blend=False), \
                patch.object(face_swapper, "_forehead_gradient", return_value=None):
            with patch.object(face_swapper, "_fast_paste_back", side_effect=ValueError):
                face_swapper.paste_swapped_face(frame, fake, None, None)
            self.assertEqual(face_swapper.take_swap_counts(), (0, 0))
            with patch.object(face_swapper, "_fast_paste_back", return_value=frame):
                face_swapper.paste_swapped_face(frame, fake, None, None)
            self.assertEqual(face_swapper.take_swap_counts(), (1, 0))
            self.assertEqual(face_swapper.take_swap_counts(), (0, 0))

    def test_mapped_faces_are_counted_even_when_no_target_matches(self):
        faces = [SimpleNamespace(bbox=np.zeros(4), normed_embedding=np.eye(3)[i]) for i in range(3)]
        mapped = {"source_faces": [object()], "target_embeddings": [np.eye(3)[1]]}
        frame = np.zeros((8, 8, 3), np.uint8)

        def swap(_source, _target, picture):
            face_swapper._SWAPS.count = getattr(face_swapper._SWAPS, "count", 0) + 1
            return picture

        face_swapper.take_swap_counts()
        with patch.multiple(settings, opacity=1.0, many_faces=False, target_path=None,
                            source_target_map=[], simple_map=mapped), \
                patch.object(face_swapper, "swap_face", swap), \
                patch.object(face_swapper, "get_many_faces", return_value=faces):
            face_swapper.process_frame_v2(frame)
            self.assertEqual(face_swapper.take_swap_counts(), (1, 3))
            mapped["target_embeddings"] = []
            face_swapper.process_frame_v2(frame)
            self.assertEqual(face_swapper.take_swap_counts(), (0, 3))


class PauseButtonTest(unittest.TestCase):
    def test_button_follows_the_live(self):
        class Live(QWidget):
            paused = False

            def is_paused(self):
                return self.paused

            def toggle_pause(self):
                self.paused = not self.paused

        for name in ("load_switch_states", "save_switch_states"):
            patcher = patch.object(ui, name, lambda: None)
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch.object(ui, "get_available_cameras", lambda: ([0], ["Camera"])), \
                patch.object(ui, "GlobalHotkey") as hotkey:
            window = ui.MainWindow(lambda: None, lambda: None)
        self.addCleanup(window.deleteLater)
        window._on_pause()    # Nothing to pause
        self.assertTrue(window.btn_pause.isHidden())
        live = Live()
        window.stage.add_page(live)
        with patch.object(ui, "_WEBCAM_PREVIEW", live):
            live.show()
            hotkey.return_value.turn_on.assert_called()
            self.assertFalse(window.btn_pause.isHidden())
            window._on_pause()
            self.assertEqual((window.badge.text(), window.btn_pause.text()), ("Paused", "Resume"))
            window._on_pause()
            self.assertEqual((window.badge.text(), window.btn_pause.text()), ("On air", "Pause"))
            hotkey.return_value.turn_off.reset_mock()
            live.hide()
        hotkey.return_value.turn_off.assert_called()
        self.assertTrue(window.btn_pause.isHidden())


if __name__ == "__main__":
    unittest.main()
