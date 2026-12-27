"""The enhanced face and the Poisson blend are computed on the face area only."""
import unittest

import cv2
import numpy as np

from modules.processors.frame import _onnx_enhancer as enhancer
from modules.processors.frame import face_swapper as swapper


def full_frame_paste(frame, enhanced, matrix):
    """Reference: the same blend, computed on the whole frame."""
    size = (frame.shape[1], frame.shape[0])
    face = cv2.warpAffine(enhanced, matrix, size).astype(np.float32)
    mask = cv2.warpAffine(enhancer._feathered_mask(len(enhanced)), matrix, size)[..., None]
    return face * mask + frame * (1 - mask)


class PasteFaceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 256, (120, 160, 3), np.uint8)
        self.enhanced = cv2.GaussianBlur(rng.integers(0, 256, (64, 64, 3), np.uint8), (0, 0), 2)

    def test_matches_a_full_frame_blend(self):
        for name, x, y in (("inside", 60, 30), ("top left", -20, -15), ("bottom right", 130, 90)):
            with self.subTest(name):
                matrix = np.array([[0.9, -0.2, x], [0.2, 0.9, y]])
                before = self.frame.copy()
                result = enhancer._paste_face(self.frame, self.enhanced, matrix)
                expected = full_frame_paste(self.frame, self.enhanced, matrix)
                self.assertLessEqual(np.abs(result - expected).max(), 2)
                np.testing.assert_array_equal(self.frame, before)

    def test_face_outside_the_frame_changes_nothing(self):
        matrix = np.array([[1.0, 0, 500], [0, 1.0, 500]])
        np.testing.assert_array_equal(
            enhancer._paste_face(self.frame, self.enhanced, matrix), self.frame)

    def test_model_input_and_output_conversions(self):
        blob = enhancer.preprocess_face(self.enhanced, 64)
        expected = self.enhanced[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        np.testing.assert_allclose(blob, expected, atol=1e-5)
        self.assertLessEqual(
            np.abs(enhancer.postprocess_face(blob).astype(int) - self.enhanced).max(), 1)
        extreme = np.zeros((1, 3, 8, 8), np.float32)
        extreme[0, 0], extreme[0, 2] = 3, -3
        np.testing.assert_array_equal(enhancer.postprocess_face(extreme)[0, 0, [0, 2]], [0, 255])


class PoissonCloneTest(unittest.TestCase):
    def test_small_and_large_faces_take_the_surrounding_colour(self):
        for side in (swapper.POISSON_MAX_SIDE - 20, swapper.POISSON_MAX_SIDE * 3):
            with self.subTest(side=side):
                original = np.full((side, side, 3), 90, np.uint8)
                swapped = np.full((side, side, 3), 170, np.uint8)
                swapped[side // 2, side // 2 - 10:side // 2 + 10] = 200
                mask = np.zeros((side, side), np.uint8)
                cv2.circle(mask, (side // 2, side // 2), side // 2 - 4, 255, -1)
                result = swapper._poisson_clone(swapped, original, mask).astype(int)
                self.assertEqual(result.shape, original.shape)
                self.assertLess(abs(result[side // 4, side // 2] - 90).max(), 12)
                # The fine line of the swapped face is still there.
                self.assertGreater((result[side // 2, side // 2] - result[side // 2 + 8, side // 2]).min(), 15)


if __name__ == "__main__":
    unittest.main()
