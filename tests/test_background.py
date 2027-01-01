"""Background replacement, with the matting model stubbed out."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

import modules.globals as settings
from modules import ui
from modules.processors.frame import background, core


def fake_infer(session, rgb, state):
    """Left half is a person, right half is background."""
    alpha = np.zeros((1, 1) + rgb.shape[2:], np.float32)
    alpha[..., : rgb.shape[3] // 2] = 1.0
    fake_infer.states.append(float(state[0].flat[0]))
    return rgb.copy(), alpha, [tensor + 1 for tensor in state]


class BackgroundTest(unittest.TestCase):
    def setUp(self):
        fake_infer.states = []
        self.enterContext(patch.object(background, "_infer", fake_infer))
        self.enterContext(patch.object(background, "create_onnx_session", side_effect=lambda path: path))
        self.enterContext(patch.object(background, "MATTING_SESSION", None))
        self.enterContext(patch.object(background, "_RETRY_AT", {}))
        self.enterContext(patch.object(background, "_GPU_FAILED", False))
        self.enterContext(patch.object(background, "_LAST_ERROR", None))
        self.obtain = self.enterContext(patch.object(background, "_obtain_model", side_effect=lambda name: name))
        self.enterContext(patch.object(background, "PREVIOUS_FRAME_RESULT", None))
        self.enterContext(patch.object(background, "_EXPORT_STATE", None))
        self.enterContext(patch.object(background, "_IMAGE_CACHE", None))
        self.enterContext(patch.object(background, "update_status"))
        self.enterContext(patch.multiple(settings, background_mode="none", background_image_path=None,
                                         background_video_path=None, background_precise=False,
                                         background_blur=50, background_color="#00ff00"))
        self.frame = np.full((120, 200, 3), 90, np.uint8)
        self.frame[:, 100:] = (10, 20, 200)

    def test_none_leaves_the_frame_alone(self):
        self.assertIs(background.process_frame(None, self.frame), self.frame)
        self.assertEqual(fake_infer.states, [])

    def test_chosen_color_replaces_only_the_background(self):
        settings.background_mode = "color"
        settings.background_color = "#0a80ff"
        result = background.process_frame(None, self.frame, target_face=None)
        np.testing.assert_array_equal(result[:, :95], self.frame[:, :95])
        self.assertTrue((result[:, 105:] == (255, 128, 10)).all())

    def test_large_frames_keep_their_size_and_detail(self):
        settings.background_mode = "color"
        frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
        result = background.process_frame(None, frame)
        self.assertEqual(result.shape, frame.shape)
        np.testing.assert_array_equal(result[:, :950], frame[:, :950])

    def test_blur_does_not_leak_the_person(self):
        settings.background_mode = "blur"
        result = background.process_frame(None, self.frame)
        np.testing.assert_allclose(result[:, 110:], self.frame[:, 110:], atol=3)

    def test_image_fills_the_frame_and_missing_image_never_exposes_the_room(self):
        settings.background_mode = "image"
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plage_é.png")
            cv2.imencode(".png", np.full((50, 300, 3), 77, np.uint8))[1].tofile(path)
            settings.background_image_path = path
            self.assertTrue((background.process_frame(None, self.frame)[:, 105:] == 77).all())
        with patch.object(background, "_blurred_background", return_value=np.zeros_like(self.frame)) as blur:
            background.process_frame(None, self.frame)
        blur.assert_called_once()

    def test_switching_model_restarts_the_recurrent_state(self):
        settings.background_mode = "color"
        background.process_frame(None, self.frame)
        settings.background_precise = True
        background.process_frame(None, self.frame)
        # Warm-up of the new session, then a fresh start: never state 3.
        self.assertEqual(fake_infer.states, [0, 1, 2] * 3)
        self.assertEqual(background.MATTING_SESSION[0], background.PRECISE_MODEL)

    def test_missing_precise_model_falls_back_to_the_fast_one(self):
        settings.background_mode, settings.background_precise = "color", True
        self.obtain.side_effect = lambda name: name if name == background.FAST_MODEL else None
        for _ in range(2):
            result = background.process_frame(None, self.frame)
        self.assertTrue((result[:, 105:] == (0, 255, 0)).all())
        self.assertEqual(background.create_onnx_session.call_count, 1)
        background.update_status.assert_called_once()

    def test_gpu_failure_uses_the_cpu_from_then_on(self):
        settings.background_mode = "color"
        with patch.object(background.gpu, "is_supported", return_value=True), \
                patch.object(background.gpu, "composite", side_effect=RuntimeError("out of memory")) as composite:
            for _ in range(3):
                result = background.process_frame(None, self.frame)
                self.assertTrue((result[:, 105:] == (0, 255, 0)).all())
        composite.assert_called_once()

    @unittest.skipUnless(background.gpu.HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_and_cpu_give_the_same_picture(self):
        import torch

        def fake_infer_gpu(session, rgb, state):
            foreground, alpha, state = fake_infer(session, rgb.cpu().numpy(), state)
            return torch.from_numpy(foreground).cuda(), torch.from_numpy(alpha).cuda(), state

        noise = np.random.default_rng(0).integers(0, 255, (54, 96, 3), np.uint8)
        frame = cv2.resize(noise, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        for mode in ("color", "blur"):
            settings.background_mode = mode
            results = []
            for on_gpu in (False, True):
                with patch.object(background.gpu, "is_supported", return_value=on_gpu), \
                        patch.object(background, "_infer_gpu", fake_infer_gpu):
                    results.append(background.process_frame(None, frame).astype(int))
            self.assertFalse(background._GPU_FAILED)
            self.assertLess(np.abs(results[0] - results[1]).mean(), 1.0)

    @unittest.skipUnless(background.gpu.HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_blurs_the_filmed_background_whatever_the_frame_size(self):
        import torch

        def white_foreground(session, rgb, state):
            """What the model says of the background must not matter."""
            return torch.ones_like(rgb), torch.zeros_like(rgb[:, :1]), state

        settings.background_mode = "blur"
        with patch.object(background.gpu, "is_supported", return_value=True), \
                patch.object(background, "_infer_gpu", white_foreground):
            for size in ((540, 960), (720, 1280)):
                result = background.process_frame(None, np.full((*size, 3), 100, np.uint8))
                np.testing.assert_allclose(result, 100, atol=1)
        self.assertFalse(background._GPU_FAILED)

    def test_live_frames_do_not_disturb_an_export(self):
        self._make_video(frames=10, fps=10)
        live = 255 - self.frame
        for _ in range(2):
            with patch.object(background, "detect_fps", return_value=10.0):
                core._reset_video_state([background])
                shown = []
                for _ in range(4):
                    with patch.object(background, "_video_background", return_value=self.frame):
                        background.process_frame(None, live)
                    fake_infer.states.clear()
                    shown.append(self._shown(background.process_frame(None, self.frame, target_face=None)))
            self.assertEqual(shown, [0, 1, 2, 3])
            # The export went on from its own state, not the live's.
            self.assertEqual(len(fake_infer.states), 1)

    def test_slow_export_keeps_the_state(self):
        settings.background_mode = "color"
        background.start_export()
        with patch.object(background, "MAX_STATE_AGE_S", -1.0):    # Every frame is too old
            for _ in range(3):
                background.process_frame(None, self.frame, target_face=None)
            self.assertEqual(len(fake_infer.states), background.WARMUP_PASSES + 2)
            fake_infer.states.clear()
            for _ in range(2):
                background.process_frame(None, self.frame)
            self.assertEqual(len(fake_infer.states), 2 * background.WARMUP_PASSES)

    def _export_picture(self, folder, output_name):
        import modules.core as app
        target = os.path.join(folder, "room.png")
        cv2.imwrite(target, self.frame)
        output = os.path.join(folder, output_name)
        settings.background_mode = "color"
        with patch.object(app, "get_frame_processors_modules", return_value=[background]), \
                patch.object(app, "update_status") as status, \
                patch.multiple(settings, target_path=target, output_path=output, source_path=None,
                               nsfw_filter=False, execution_providers=["CPUExecutionProvider"]):
            app.start()
        self.assertTrue(os.path.exists(target))
        return output, status.call_args.args[0]

    def test_failed_picture_export_never_leaves_the_real_background(self):
        with tempfile.TemporaryDirectory() as folder:
            output, status = self._export_picture(folder, "out.png")
            self.assertTrue(os.path.exists(output))
            self.assertIn("succeed", status)
            for name in ("out.jfif", "out.heic"):
                output, status = self._export_picture(folder, name)
                self.assertFalse(os.path.exists(output), name)
                self.assertIn("Could not save", status)
            # Over the original itself: it is kept, but the failure is told.
            with patch.object(background, "imwrite_unicode", return_value=False):
                _output, status = self._export_picture(folder, "room.png")
            self.assertIn("Could not save", status)

    def _start_export(self, folder, processors, target_name="room.png", **patches):
        import modules.core as app
        target = os.path.join(folder, target_name)
        cv2.imwrite(os.path.join(folder, "room.png"), self.frame)
        output = os.path.join(folder, "out" + os.path.splitext(target_name)[1])
        settings.background_mode = "color"
        with patch.object(app, "get_frame_processors_modules", return_value=processors), \
                patch.object(app, "update_status") as status, \
                patch.multiple(app, **patches), \
                patch.multiple(settings, target_path=target, output_path=output, source_path=None,
                               nsfw_filter=False, map_faces=False, keep_fps=False,
                               execution_providers=["CPUExecutionProvider"]):
            app.start()
        return output, status.call_args.args[0]

    def test_nothing_is_exported_when_the_background_module_is_missing(self):
        pipe = MagicMock(return_value=True)
        with tempfile.TemporaryDirectory() as folder:
            for name in ("room.png", "room.mp4"):
                output, status = self._start_export(folder, [], name, process_video_in_memory=pipe)
                self.assertFalse(os.path.exists(output), name)
                self.assertIn("nothing was exported", status)
        pipe.assert_not_called()

    def test_setting_changed_during_an_export_does_not_skip_the_background(self):
        shared = []
        # Like an enhancer switched off while it runs: it leaves the shared list.
        enhancer = SimpleNamespace(NAME="DLC.FACE-ENHANCER", pre_start=lambda: True,
                                   process_image=lambda *_: shared.pop(0))
        shared[:] = [enhancer, background]
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(background, "process_image", wraps=background.process_image) as replaced:
            output, _status = self._start_export(folder, shared, release_resources=MagicMock())
            replaced.assert_called_once()
            self.assertTrue(os.path.exists(output))

    def test_video_export_receives_its_own_list(self):
        shared = [background]
        pipe = MagicMock(return_value=True)
        nothing = MagicMock()
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(background, "pre_start", return_value=True):
            self._start_export(folder, shared, "room.mp4", process_video_in_memory=pipe,
                               create_temp=nothing, clean_temp=nothing, move_temp=nothing,
                               restore_audio=nothing)
        self.assertEqual(pipe.call_args.args[3], [background])
        self.assertIsNot(pipe.call_args.args[3], shared)

    def test_failed_frame_stops_the_video_export(self):
        settings.background_mode = "color"
        with tempfile.TemporaryDirectory() as folder, patch.object(settings, "execution_threads", 2):
            paths = [os.path.join(folder, f"{n:04d}.png") for n in range(1, 4)]
            for path in paths:
                cv2.imwrite(path, self.frame)
            background.process_video(None, paths)
            with patch.object(background, "imwrite_unicode", return_value=False), \
                    self.assertRaises(RuntimeError):
                background.process_video(None, paths)

    def test_quitting_stops_every_conversion(self):
        import subprocess
        import sys
        import threading
        import time
        real, started = subprocess.Popen, []

        def slow(*_args, **_kwargs):
            started.append(real([sys.executable, "-c", "import time; time.sleep(30)"]))
            return started[-1]

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(background, "_QUITTING", False), \
                patch.object(background.subprocess, "Popen", side_effect=slow):
            threads = [threading.Thread(target=background._make_smaller_copy,
                                        args=(name, (name,), os.path.join(folder, name)))
                       for name in ("a.mp4", "b.mp4")]
            try:
                for thread in threads:
                    thread.start()
                deadline = time.monotonic() + 5
                while len(background._CONVERSIONS) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                background._stop_conversions()
                for thread in threads:
                    thread.join(5)
                self.assertEqual([process.poll() is not None for process in started], [True, True])
            finally:
                for process in started:
                    process.kill()
                    process.wait()

    def _make_video(self, frames=10, fps=10):
        """Frame n is a flat grey of level 20 * n + 10."""
        folder = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        path = os.path.join(folder, "forêt.mkv")
        ascii_path = os.path.join(folder, "v.avi")
        writer = cv2.VideoWriter(ascii_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
        for n in range(frames):
            writer.write(np.full((48, 64, 3), 20 * n + 10, np.uint8))
        writer.release()
        os.replace(ascii_path, path)
        settings.background_mode, settings.background_video_path = "video", path
        for name in ("_LIVE_VIDEO", "_EXPORT_VIDEO"):
            self.enterContext(patch.object(background, name, None))
            self.addCleanup(lambda n=name: getattr(background, n) and getattr(background, n).close())
        return path

    @staticmethod
    def _shown(result):
        return round((float(result[:, 110:].mean()) - 10) / 20)

    def test_video_export_keeps_real_speed_loops_and_restarts(self):
        self._make_video(frames=10, fps=10)
        for _ in range(2):
            with patch.object(background, "detect_fps", return_value=20.0):
                core._reset_video_state([background])  # What the export does before each video
                shown = [self._shown(background.process_frame(None, self.frame, target_face=None))
                         for _ in range(44)]
            # 20 fps target, 10 fps background: each frame shows twice.
            self.assertEqual(shown, [n // 2 % 10 for n in range(44)])

    def test_video_export_accepts_frames_out_of_order(self):
        self._make_video(frames=10, fps=10)
        with patch.object(background, "detect_fps", return_value=10.0):
            background.start_export()
        order = [2, 0, 1, 5, 3, 4, 7, 6]
        shown = {n: self._shown(background.replace_background(self.frame, False, n)) for n in order}
        self.assertEqual(shown[2], 2)
        self.assertEqual([shown[n] for n in (5, 7)], [5, 7])
        self.assertTrue(all(abs(shown[n] - n) <= 2 for n in order), shown)

    def test_live_video_follows_the_clock_and_survives_a_pause(self):
        self._make_video(frames=10, fps=10)
        with patch.object(background.time, "monotonic") as clock:
            shown = []
            for now in (100.0, 100.05, 100.1, 100.3, 500.0, 500.1):
                clock.return_value = now
                shown.append(self._shown(background.process_frame(None, self.frame)))
        self.assertEqual(shown, [0, 0, 1, 3, 4, 5])

    def test_missing_video_is_blurred(self):
        settings.background_mode, settings.background_video_path = "video", "gone.mp4"
        with patch.object(background, "_blurred_background", return_value=np.zeros_like(self.frame)) as blur:
            background.process_frame(None, self.frame)
        self.assertEqual(blur.call_args.args[2], 100)

    def test_state_is_carried_over_then_reset_on_a_scene_cut(self):
        settings.background_mode = "color"
        background.process_frame(None, self.frame)
        background.process_frame(None, self.frame)
        self.assertEqual(fake_infer.states, [0, 1, 2, 3])
        background.process_frame(None, 255 - self.frame)
        self.assertEqual(fake_infer.states[4:], [0, 1, 2])

    def test_blur_strength_changes_the_blur(self):
        settings.background_mode = "blur"
        self.frame[:, 100:] = np.random.default_rng(0).integers(0, 255, (120, 100, 3), np.uint8)
        spread = []
        for settings.background_blur in (0, 50, 100):
            spread.append(background.process_frame(None, self.frame)[20:100, 120:180].std())
        self.assertGreater(spread[0], spread[1])
        self.assertGreater(spread[1], spread[2])

    def test_any_failure_blurs_the_whole_frame(self):
        room = np.random.default_rng(0).integers(0, 255, (120, 200, 3), np.uint8)
        settings.background_blur = 0  # The fallback must not follow this setting
        for mode in ("blur", "color", "image"):
            for broken in ("_infer", "matte", "_composite"):
                settings.background_mode = mode
                with patch.object(background, broken, side_effect=RuntimeError("boom")):
                    result = background.process_frame(None, room)
                self.assertEqual(result.shape, room.shape)
                self.assertLess(result.std(), room.std() / 5)


class BackgroundUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        previous = os.getcwd()
        os.chdir(folder)
        self.addCleanup(os.chdir, previous)
        self.enterContext(patch.multiple(
            settings, background_mode="none", background_image_path=None,
            background_video_path=None, background_precise=False,
            background_blur=50, background_color="#00ff00", fp_ui=dict(settings.fp_ui)))
        self.enterContext(patch.object(ui, "get_available_cameras", return_value=([], ["None"])))
        self.window = ui.MainWindow(lambda: None, lambda: None)
        self.addCleanup(self.window.deleteLater)

    def test_choice_is_applied_and_saved(self):
        self.window.cb_background.setCurrentText("Blur")
        self.assertEqual(settings.background_mode, "blur")
        self.assertTrue(settings.fp_ui["background"])
        with open("switch_states.json") as f:
            self.assertEqual(json.load(f)["background_mode"], "blur")
        self.window.cb_background.setCurrentText("None")
        self.assertFalse(settings.fp_ui["background"])

    def test_only_the_relevant_setting_is_shown(self):
        widgets = {"image": self.window.btn_background, "color": self.window.btn_background_color,
                   "video": self.window.btn_background_video,
                   "blur": self.window.background_blur_row}
        for mode in ("none", "blur", "color", "image", "video"):
            self.window._set_background_mode(mode)
            for name, widget in widgets.items():
                self.assertEqual(widget.isHidden(), name != mode, (mode, name))

    def test_color_and_strength_survive_a_restart(self):
        with patch.object(ui.QColorDialog, "getColor", return_value=ui.QColor("#123456")):
            self.window._on_select_background_color()
        self.window.s_background_blur.setValue(80)
        settings.background_color, settings.background_blur = "#00ff00", 50
        ui.load_switch_states()
        self.assertEqual((settings.background_color, settings.background_blur), ("#123456", 80))
        self.assertEqual(settings.background_mode, "color")

    def test_precise_option_is_saved_and_hidden_when_off(self):
        self.assertTrue(self.window.sw_background_precise.isHidden())
        self.window.cb_background.setCurrentText("Blur")
        self.assertFalse(self.window.sw_background_precise.isHidden())
        self.window.sw_background_precise.setChecked(True)
        settings.background_precise = False
        ui.load_switch_states()
        self.assertTrue(settings.background_precise)

    def test_cancelling_the_color_picker_changes_nothing(self):
        with patch.object(ui.QColorDialog, "getColor", return_value=ui.QColor()):
            self.window._on_select_background_color()
        self.assertEqual((settings.background_mode, settings.background_color), ("none", "#00ff00"))

    def test_invalid_saved_values_are_ignored_and_old_green_is_migrated(self):
        with open("switch_states.json", "w") as f:
            json.dump({"background_mode": "green", "background_color": "red", "background_blur": 900}, f)
        ui.load_switch_states()
        self.assertEqual((settings.background_mode, settings.background_color, settings.background_blur),
                         ("color", "#00ff00", 50))

    def test_cancelling_the_image_picker_keeps_the_previous_mode(self):
        self.window.cb_background.setCurrentText("Blur")
        with patch.object(ui.QFileDialog, "getOpenFileName", return_value=("", "")):
            self.window.cb_background.setCurrentText("Image")
            self.assertEqual(settings.background_mode, "blur")
            self.window.cb_background.setCurrentText("Video")
        self.assertEqual(settings.background_mode, "blur")
        self.assertEqual(self.window.cb_background.currentText(), "Blur")

    def test_saved_image_that_disappeared_is_blurred_not_exposed(self):
        with open("switch_states.json", "w") as f:
            json.dump({"background_mode": "image", "background_image_path": "gone.png"}, f)
        ui.load_switch_states()
        self.assertTrue(settings.fp_ui["background"])
        frame = np.random.default_rng(0).integers(0, 255, (120, 200, 3), np.uint8)
        with patch.object(background, "get_matting_session", return_value=("fake", None)), \
                patch.object(background, "_infer", fake_infer), \
                patch.object(background, "PREVIOUS_FRAME_RESULT", None), \
                patch.object(background, "update_status"):
            fake_infer.states = []
            result = background.process_frame(None, frame)
        self.assertLess(result[:, 105:].std(), frame.std() / 5)


    def test_language_choice_is_saved_and_used(self):
        self.window.cb_language.setCurrentIndex(self.window.cb_language.findData("fr"))
        settings.ui_language = None
        ui.load_switch_states()
        self.assertEqual(settings.ui_language, "fr")

    def test_french_covers_the_whole_window(self):
        with patch.object(ui, "_LANG", ui.LanguageManager("fr")):
            missing = set()
            original = ui._LANG._

            def record(key, default=None):
                if key not in ui._LANG.translations:
                    missing.add(key)
                return original(key, default)

            with patch.object(ui._LANG, "_", record):
                window = ui.MainWindow(lambda: None, lambda: None)
                window.deleteLater()
        self.assertEqual(missing, set())

    def test_swap_switch_is_saved(self):
        self.window.sw_swap_faces.setChecked(False)
        settings.fp_ui = {}
        ui.load_switch_states()
        self.assertFalse(settings.fp_ui["face_swapper"])

    def test_live_needs_a_source_only_when_swapping(self):
        self.window._camera_indices = [0]
        self.window.cb_camera.addItem("cam")
        self.window.cb_camera.setCurrentIndex(0)
        with patch.object(ui, "_open_webcam_preview") as live, patch.object(settings, "source_path", None):
            self.window._on_live()
            live.assert_not_called()
            self.window.sw_swap_faces.setChecked(False)
            self.window._on_live()
            live.assert_called_once()


class ProcessorOrderTest(unittest.TestCase):
    def test_processors_keep_their_order_when_toggled(self):
        from modules.processors.frame import core

        def names():
            return [m.__name__.split(".")[-1] for m in core.get_frame_processors_modules(settings.frame_processors)]

        with patch.object(core, "FRAME_PROCESSORS_MODULES", []), \
                patch.object(settings, "frame_processors", ["face_swapper"]), \
                patch.object(settings, "fp_ui", {"background": True, "face_swapper": True}):
            self.assertEqual(names(), ["face_swapper", "background"])
            settings.fp_ui["face_swapper"] = False
            self.assertEqual(names(), ["background"])
            self.assertFalse(core.needs_faces(core.FRAME_PROCESSORS_MODULES))
            settings.fp_ui.update(face_swapper=True, face_enhancer=True)
            self.assertEqual(names(), ["face_swapper", "face_enhancer", "background"])


class LiveWorkerTest(unittest.TestCase):
    def test_no_frame_is_shown_without_its_background(self):
        import queue
        import threading
        captured, shown, stop = queue.Queue(), queue.Queue(), threading.Event()
        frame = np.zeros((48, 64, 3), np.uint8)
        for _ in range(3):
            captured.put(frame)
        with patch.object(ui, "get_frame_processors_modules", return_value=[]), \
                patch.multiple(settings, background_mode="blur", map_faces=False, source_path=None):
            worker = ui._ProcessingWorker(captured, shown, stop, 30.0)
            thread = threading.Thread(target=worker.run)
            thread.start()
            while not captured.empty():
                pass
            stop.set()
            thread.join(5)
        self.assertTrue(shown.empty())


class LiveModelSwitchTest(unittest.TestCase):
    def test_live_keeps_the_old_model_until_the_new_one_is_ready(self):
        import threading
        release = threading.Event()

        def slow_create(path):
            release.wait(5)
            return path

        with patch.object(background, "MATTING_SESSION", (background.FAST_MODEL, "fast")), \
                patch.object(background, "_LOADER", None), \
                patch.object(background, "_RETRY_AT", {}), \
                patch.object(background, "PREVIOUS_FRAME_RESULT", None), \
                patch.object(background, "_obtain_model", side_effect=lambda name: name), \
                patch.object(background, "create_onnx_session", side_effect=slow_create) as create, \
                patch.object(settings, "background_precise", True):
            for _ in range(5):
                self.assertEqual(background.get_matting_session(wait=False)[0], background.FAST_MODEL)
            release.set()
            background._LOADER.join(5)
            self.assertEqual(background.get_matting_session(wait=False)[0], background.PRECISE_MODEL)
            create.assert_called_once()


class DownloadTest(unittest.TestCase):
    def test_a_window_event_during_the_download_message_does_not_freeze(self):
        """The status line handles waiting events, and one may refresh the preview."""
        import threading
        nested = []

        def report(*_args):
            if not nested:
                nested.append(None)
                nested[0] = background.get_matting_session()

        def download(_name, _url, path, _size):
            with open(path, "wb") as file:
                file.write(b"x")
            return True

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(background, "MODELS_DIR", folder), \
                patch.object(background, "MODEL_SIZES", dict.fromkeys(background.MODEL_SIZES, 1)), \
                patch.object(background, "MATTING_SESSION", None), \
                patch.object(background, "_RETRY_AT", {}), \
                patch.object(settings, "background_precise", False), \
                patch.object(background, "create_onnx_session", side_effect=lambda path: path) as create, \
                patch.object(background, "update_status", side_effect=report), \
                patch("modules.model_downloader._download", side_effect=download) as downloads:
            thread = threading.Thread(target=background.get_matting_session, daemon=True)
            thread.start()
            thread.join(5)
            self.assertFalse(thread.is_alive(), "frozen")
            self.assertEqual(nested[0][0], background.FAST_MODEL)
            downloads.assert_called_once()
            create.assert_called_once()

    def test_preview_refresh_waits_for_the_one_in_progress(self):
        _app = QApplication.instance() or QApplication([])
        window = ui.PreviewWindow()
        self.addCleanup(window.deleteLater)
        frames = []

        def render(number):
            frames.append(number)
            window.refresh_frame(number + 1)    # The slider moved meanwhile

        with patch.object(window, "_render_frame", side_effect=render):
            window.refresh_frame(3)
            self.assertEqual(frames, [3])
            self.assertTrue(window.refresh_timer.isActive())
            window.refresh_timer.stop()

    def test_failed_download_is_not_retried_for_every_frame(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(background, "MODELS_DIR", folder), \
                patch.object(background, "_RETRY_AT", {}), \
                patch.object(background, "update_status"), \
                patch("modules.model_downloader._download", return_value=False) as download:
            for _ in range(5):
                self.assertIsNone(background._obtain_model(background.PRECISE_MODEL))
            download.assert_called_once()


if __name__ == "__main__":
    unittest.main()
