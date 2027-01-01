import json
import os
import random
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QMainWindow

from modules import face_generator, ui

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKE_WORKER = """
import json, sys
print(json.dumps({"event": "ready"}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    for path in request["paths"]:
        print(json.dumps({"event": "image", "id": request["id"], "path": path}), flush=True)
    print(json.dumps({"event": "done", "id": request["id"]}), flush=True)
"""


class PromptTest(unittest.TestCase):
    def prompt(self, age=30, **choices):
        return face_generator.build_prompt(
            {name.replace("_", " "): value for name, value in choices.items()},
            age, random.Random(1))[0]

    def test_every_choice_reaches_the_description(self):
        for name, options in face_generator.CRITERIA.items():
            for label, words in options.items():
                prompt, _avoid = face_generator.build_prompt(
                    {"Sex": "Man", name: label}, 30, random.Random(1))
                self.assertIn(words, prompt)

    def test_light_colors_alone_pick_countries_where_they_are_common(self):
        countries = face_generator.pick_countries({"Hair color": "Blond"}, 12, random.Random(1))
        self.assertNotIn("India", countries)
        # A chosen skin still wins.
        countries = face_generator.pick_countries(
            {"Hair color": "Blond", "Skin": "Dark"}, 4, random.Random(1))
        self.assertLessEqual(set(countries), set(face_generator._COUNTRIES["Dark"]))

    def test_a_beard_alone_describes_a_man(self):
        for label in ("Stubble", "Mustache", "Short beard", "Full beard"):
            for seed in range(20):
                prompt, avoid = face_generator.build_prompt({"Beard": label}, 30, random.Random(seed))
                self.assertIn(face_generator.CRITERIA["Beard"][label], prompt)
                self.assertNotIn("beard", avoid)
        sexes = {"woman" in face_generator.build_prompt({"Beard": "No beard"}, 30, random.Random(seed))[0]
                 for seed in range(20)}
        self.assertEqual(sexes, {True, False})

    def test_only_adults(self):
        self.assertIn("18 year old adult", self.prompt(age=5))

    def test_contradictions_are_dropped(self):
        self.assertNotIn("ginger", self.prompt(Hair_length="No hair", Hair_color="Red"))
        self.assertNotIn("beard", self.prompt(Sex="Woman", Beard="Full beard"))

    def test_nothing_chosen_still_describes_someone(self):
        self.assertRegex(self.prompt(), "adult (wo)?man")

    def test_no_beard_is_also_said_as_something_to_avoid(self):
        for choices, avoided in (({"Sex": "Man", "Beard": "No beard"}, True),
                                 ({"Sex": "Woman"}, True), ({"Sex": "Man"}, False)):
            _prompt, avoid = face_generator.build_prompt(choices, 30, random.Random(1))
            self.assertEqual("beard" in avoid, avoided, choices)

    def test_one_batch_mixes_countries_that_fit(self):
        rng = random.Random(1)
        for name in ("Skin", "Origin"):
            for label in face_generator.CRITERIA[name]:
                countries = face_generator.pick_countries(
                    {name: label}, face_generator.PICTURES_PER_BATCH, rng)
                self.assertEqual(len(set(countries)), face_generator.PICTURES_PER_BATCH)
                self.assertLessEqual(set(countries), set(face_generator._COUNTRIES[label]))

    def test_french_covers_every_label(self):
        with open(os.path.join(ROOT, "locales", "fr.json"), encoding="utf-8") as file:
            french = json.load(file)
        labels = {face_generator.ANY, *face_generator.CRITERIA}
        for options in face_generator.CRITERIA.values():
            labels.update(options)
        self.assertEqual(labels - set(french), set())


class FaceGeneratorTest(unittest.TestCase):
    def start(self, python=sys.executable, source=FAKE_WORKER):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        worker = os.path.join(folder.name, "worker.py")
        with open(worker, "w") as file:
            file.write(source)
        for target, value in (("WORKER", worker), ("find_python", lambda: python)):
            patcher = patch.object(face_generator, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.answers = []
        self.changed = threading.Condition()

        def report(answer):
            with self.changed:
                self.answers.append(answer)
                self.changed.notify_all()

        generator = face_generator.FaceGenerator(report)
        self.addCleanup(generator.close)
        return generator

    def wait_for(self, event):
        with self.changed:
            self.assertTrue(self.changed.wait_for(
                lambda: any(a["event"] == event for a in self.answers), 20), self.answers)

    def test_draws_then_stops_with_the_window(self):
        generator = self.start()
        self.wait_for("ready")
        generator.draw(1, {}, 30, "folder")
        self.wait_for("done")
        paths = [a["path"] for a in self.answers if a["event"] == "image"]
        self.assertEqual(len(set(paths)), face_generator.PICTURES_PER_BATCH)
        generator.close()
        self.assertIsNotNone(generator._process.poll())
        self.assertNotIn("error", [a["event"] for a in self.answers])

    def test_no_suitable_python(self):
        self.start(python=None)
        self.wait_for("missing")

    def test_dead_process_is_reported(self):
        self.start(source="raise SystemExit(1)")
        self.wait_for("error")


class DialogTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.requests = requests = []

        class Generator:
            closed = False

            def __init__(self, report):
                self.report = report

            def draw(self, *request):
                requests.append(request)

            def close(self):
                self.closed = True

        class Main(QMainWindow):
            loaded = None

            def _load_source(self, path):
                self.loaded = path

        saved = tempfile.TemporaryDirectory()
        self.addCleanup(saved.cleanup)
        for target, value in (("FaceGenerator", Generator), ("OUTPUT_DIR", saved.name)):
            patcher = patch.object(face_generator, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.main = Main()
        self.dialog = ui.FaceCreatorDialog(self.main)
        self.addCleanup(self.dialog.close)
        self.dialog.show()

    def test_choose_draw_and_use(self):
        dialog = self.dialog
        self.assertFalse(dialog._btn_draw.isEnabled())
        dialog._on_answer({"event": "ready"})
        combo = dialog._choices["Skin"]
        combo.setCurrentIndex(combo.findData("Dark"))
        dialog._age.setValue(52)
        dialog._btn_draw.click()
        _id, choices, age, folder = self.requests[0]
        self.assertEqual((choices["Skin"], choices["Sex"], age), ("Dark", None, 52))

        path = os.path.join(folder, "face_1.png")
        cv2.imwrite(path, np.full((32, 32, 3), 128, np.uint8))
        dialog._on_answer({"event": "image", "id": 1, "path": path})
        dialog._on_answer({"event": "done", "id": 1})
        self.assertTrue(dialog._btn_draw.isEnabled())
        self.assertFalse(dialog._pictures[1].isEnabled())
        dialog._pictures[0].click()

        generator = dialog._generator
        dialog.close()
        self.assertTrue(generator.closed)
        self.assertFalse(os.path.exists(folder))
        self.assertTrue(os.path.exists(self.main.loaded), "the face in use was deleted")

    def test_escape_stops_the_generator(self):
        generator = self.dialog._generator
        self.dialog.reject()
        self.assertTrue(generator.closed)
        self.dialog._on_answer({"event": "ready"})    # Late answer: ignored
        self.assertFalse(self.dialog._btn_draw.isEnabled())

    def test_failure_before_loading_keeps_the_button_off(self):
        self.dialog._on_answer({"event": "error", "message": "no model"})
        self.assertFalse(self.dialog._btn_draw.isEnabled())
        self.assertIn("no model", self.dialog._status.text())


if __name__ == "__main__":
    unittest.main()
