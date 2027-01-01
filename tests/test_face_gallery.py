import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

import modules.globals
from modules import face_gallery, face_generator, ui


class GalleryTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        for patcher in (patch.object(face_generator, "OUTPUT_DIR", self.folder),
                        patch.object(modules.globals, "source_path", None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def add(self, name, age=0):
        path = os.path.join(self.folder, name)
        ok, data = cv2.imencode(".png", np.full((32, 32, 3), 128, np.uint8))
        self.assertTrue(ok)
        with open(path, "wb") as file:
            file.write(data)
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return path

    def open_gallery(self):
        class Main(QMainWindow):
            def _load_source(self, path):
                modules.globals.source_path = path

        self.main = Main()
        gallery = ui.FaceGalleryDialog(self.main)
        self.addCleanup(gallery.close)
        gallery.show()
        return gallery

    def test_newest_first_and_pictures_only(self):
        old, new = self.add("face_1.png", age=10), self.add("Léa.png")
        open(os.path.join(self.folder, "notes.txt"), "w").close()
        self.assertEqual(face_gallery.saved_faces(), [new, old])
        self.assertEqual([face_gallery.face_name(p) for p in (new, old)], ["Léa", ""])

    def test_missing_folder_is_an_empty_gallery(self):
        with patch.object(face_generator, "OUTPUT_DIR", os.path.join(self.folder, "none")):
            self.assertEqual(self.open_gallery()._list.count(), 0)

    def test_rename_never_replaces_another_face(self):
        first, second = self.add("face_1.png"), self.add("face_2.png")
        self.assertEqual(os.path.basename(face_gallery.rename_face(first, "Léa")), "Léa.png")
        self.assertEqual(os.path.basename(face_gallery.rename_face(second, "Léa")), "Léa 2.png")
        self.assertEqual(len(os.listdir(self.folder)), 2)

    def test_rename_stays_in_the_folder(self):
        path = face_gallery.rename_face(self.add("face_1.png"), "../..\\Léa: 1?")
        self.assertEqual(os.path.dirname(path), self.folder)
        self.assertTrue(os.path.exists(path))

    def test_unusable_names_change_nothing(self):
        path = self.add("face_1.png")
        for name in ("", "  ", "...", "NUL", "con.x", "???"):
            with self.assertRaises(ValueError, msg=name):
                face_gallery.rename_face(path, name)
        self.assertTrue(os.path.exists(path))

    def test_renaming_the_face_in_use_keeps_it_in_use(self):
        self.add("face_1.png")
        gallery = self.open_gallery()
        gallery._list.setCurrentRow(0)
        gallery._use()
        gallery._list.item(0).setText("Léa")
        self.assertEqual(os.path.basename(modules.globals.source_path), "Léa.png")
        self.assertTrue(os.path.exists(modules.globals.source_path))
        gallery._list.item(0).setText("???")
        self.assertEqual(gallery._list.item(0).text(), "Léa")

    def test_delete_asks_and_spares_the_face_in_use(self):
        path = self.add("face_1.png")
        gallery = self.open_gallery()
        gallery._list.setCurrentRow(0)
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        with patch.object(ui.QFile, "moveToTrash", return_value=True) as trash:
            modules.globals.source_path = path
            with patch.object(QMessageBox, "question", return_value=yes):
                gallery._delete()
            modules.globals.source_path = None
            with patch.object(QMessageBox, "question", return_value=no):
                gallery._delete()
            trash.assert_not_called()
            with patch.object(QMessageBox, "question", return_value=yes):
                gallery._delete()
            trash.assert_called_once_with(path)
        self.assertEqual(gallery._list.count(), 0)

    def test_face_in_use_is_recognised_however_its_path_is_written(self):
        """File dialogs and drag and drop write C:/..., the gallery C:\\..."""
        path = self.add("face_1.png")
        gallery = self.open_gallery()
        gallery._list.setCurrentRow(0)
        modules.globals.source_path = path.replace(os.sep, "/")
        with patch.object(ui.QFile, "moveToTrash", return_value=True) as trash, \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            gallery._delete()
        trash.assert_not_called()
        gallery._list.item(0).setText("Léa")
        self.assertTrue(os.path.exists(modules.globals.source_path))
        self.assertEqual(os.path.basename(modules.globals.source_path), "Léa.png")

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_no_saved_picture_can_be_committed(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.exists(os.path.join(root, ".git")):
            self.skipTest("not a git checkout")
        names = [f"generated_faces/x{ext}" for ext in modules.globals.IMAGE_EXTENSIONS]
        ignored = subprocess.run(["git", "check-ignore", *names], cwd=root, capture_output=True, text=True)
        self.assertEqual(ignored.stdout.split(), names)

    def test_unreadable_picture_does_not_stop_the_others(self):
        with open(os.path.join(self.folder, "bad.png"), "wb") as file:
            file.write(b"not a picture")
        self.add("face_1.png", age=2_000)
        gallery = self.open_gallery()
        for _step in range(3):
            gallery._load_next_thumbnail()
        self.assertTrue(gallery._list.item(0).icon().isNull())
        self.assertFalse(gallery._list.item(1).icon().isNull())


if __name__ == "__main__":
    unittest.main()
