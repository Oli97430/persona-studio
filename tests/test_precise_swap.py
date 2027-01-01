"""The choice between the 128x128 and the 256x256 swap model."""
import types
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

import modules.globals
from modules import ui
from modules.processors.frame import face_swapper


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class _Session:
    """Gives the crop back, and remembers what it was given."""

    def run(self, _names, inputs):
        self.inputs = inputs
        return [inputs["target"]]


def _precise():
    swapper = face_swapper._PreciseSwapper.__new__(face_swapper._PreciseSwapper)
    swapper.session = _Session()
    return swapper


class SwapModelTest(unittest.TestCase):
    def setUp(self):
        for target, name, value in (
            (modules.globals, "precise_swap", True),
            (modules.globals, "execution_providers", ["CPUExecutionProvider"]),
            (face_swapper, "precise_model_present", lambda: True),
            (face_swapper, "FACE_SWAPPER", None),
            (face_swapper, "update_status", lambda *_args: None),
        ):
            self.enterContext(patch.object(target, name, value))
        self.source = types.SimpleNamespace(normed_embedding=np.arange(512, dtype=np.float32))

    def test_pixels_survive_the_round_trip_and_the_embedding_is_not_projected(self):
        crop = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        swapper = _precise()
        result = face_swapper._swap_aligned_face(swapper, self.source, crop)
        self.assertLessEqual(int(np.abs(result.astype(int) - crop).max()), 1)
        target = swapper.session.inputs["target"]
        self.assertEqual(target.shape, (1, 3, 256, 256))
        self.assertLess(target.min(), -0.9)
        # Blue, green, red in; red, green, blue for the model.
        self.assertAlmostEqual(target[0, 0, 5, 5], crop[5, 5, 2] / 127.5 - 1, places=4)
        np.testing.assert_array_equal(swapper.session.inputs["source"][0], self.source.normed_embedding)

    def test_changing_the_choice_loads_the_other_model(self):
        standard, precise = object(), _precise()
        with patch.object(face_swapper, "_HAS_TORCH_CUDA", False), \
             patch.object(face_swapper.os.path, "exists", lambda _path: True), \
             patch.object(face_swapper, "_PreciseSwapper", lambda *_args: precise), \
             patch.object(face_swapper.insightface.model_zoo, "get_model", lambda *_a, **_k: standard):
            self.assertIs(face_swapper.get_face_swapper(), precise)
            self.assertTrue(face_swapper.can_overlap_other_models())
            modules.globals.precise_swap = False
            self.assertFalse(face_swapper.can_overlap_other_models())
            self.assertIs(face_swapper.get_face_swapper(), standard)
            self.assertIs(face_swapper.get_face_swapper(), standard)

    def test_a_missing_file_falls_back_to_the_standard_model(self):
        standard = object()
        with patch.object(face_swapper, "precise_model_present", lambda: False), \
             patch.object(face_swapper, "FACE_SWAPPER", standard):
            self.assertIs(face_swapper.get_face_swapper(), standard)

    def test_the_recorded_graph_of_the_other_model_is_not_used(self):
        session = _Session()
        adapter = face_swapper._CudaGraphSessionAdapter(session)
        inputs = {"target": np.zeros((1, 3, 256, 256), np.float32), "source": np.zeros((1, 512), np.float32)}
        with patch.dict(face_swapper._cuda_graph_session, recorded=True, input_shape=(1, 3, 128, 128)), \
             patch.object(face_swapper, "_cuda_graph_swap_inference") as replay:
            adapter.run(["output"], inputs)
            replay.assert_not_called()
        self.assertIs(session.inputs, inputs)

    def test_the_face_edge_is_as_soft_with_both_models(self):
        small, large = (face_swapper._get_soft_alpha(size)[size // 2] / 255 for size in (128, 256))
        self.assertLess(np.abs(large[::2] - small).max(), 0.06)


class SwapModelChoiceTest(unittest.TestCase):
    def setUp(self):
        for target, name, value in (
            (ui, "load_switch_states", lambda: None),
            (ui, "save_switch_states", lambda: None),
            (ui, "get_available_cameras", lambda: ([0], ["Camera"])),
            (modules.globals, "precise_swap", False),
        ):
            self.enterContext(patch.object(target, name, value))
        self.window = ui.MainWindow(lambda: None, lambda: None)
        self.addCleanup(self.window.deleteLater)

    def test_the_choice_is_applied_when_the_file_is_there(self):
        with patch.object(face_swapper, "precise_model_present", lambda: True):
            self.window.cb_swap_model.setCurrentIndex(1)
        self.assertTrue(modules.globals.precise_swap)

    def test_without_the_file_the_choice_goes_back_to_standard(self):
        with patch.object(face_swapper, "precise_model_present", lambda: False), \
             patch.object(ui, "update_status") as status:
            self.window.cb_swap_model.setCurrentIndex(1)
        self.assertFalse(modules.globals.precise_swap)
        self.assertEqual(self.window.cb_swap_model.currentIndex(), 0)
        self.assertIn(face_swapper.PRECISE_MODEL, status.call_args.args[0])

    def test_the_choice_is_locked_during_an_export(self):
        self.window._lock_for_export(True)
        self.assertFalse(self.window.cb_swap_model.isEnabled())
        self.window._lock_for_export(False)
        self.assertTrue(self.window.cb_swap_model.isEnabled())


if __name__ == "__main__":
    unittest.main()
