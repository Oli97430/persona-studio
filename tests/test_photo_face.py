"""A portrait that fills the photo is found by adding a margin; no model is loaded."""
import unittest
from unittest.mock import patch

import numpy as np
from insightface.app.common import Face

from modules import face_analyser


def face(box):
    box = np.float32(box)
    return Face(bbox=box, kps=np.float32([box[:2], box[2:]]))


class PhotoFaceTest(unittest.TestCase):
    def setUp(self):
        self.photo = np.full((100, 80, 3), 200, np.uint8)

    def test_a_face_found_directly_is_returned_as_is(self):
        found = face([1, 2, 3, 4])
        with patch.object(face_analyser, "get_one_face", return_value=found) as detect:
            self.assertIs(face_analyser.get_photo_face(self.photo), found)
        detect.assert_called_once()

    def test_retry_adds_a_margin_and_returns_photo_coordinates(self):
        # 25 pixels of margin; the box sticks out on the left and at the bottom.
        with patch.object(face_analyser, "get_one_face",
                          side_effect=[None, face([20, 35, 95, 130])]) as detect:
            found = face_analyser.get_photo_face(self.photo)
        padded = detect.call_args.args[0]
        self.assertEqual(padded.shape, (150, 130, 3))
        np.testing.assert_array_equal(padded[25:125, 25:105], self.photo)
        np.testing.assert_array_equal(found.bbox, [0, 10, 70, 100])
        np.testing.assert_array_equal(found.kps, [[-5, 10], [70, 105]])

    def test_a_photo_without_a_face_gives_none(self):
        with patch.object(face_analyser, "get_one_face", return_value=None):
            self.assertIsNone(face_analyser.get_photo_face(self.photo))


if __name__ == "__main__":
    unittest.main()
