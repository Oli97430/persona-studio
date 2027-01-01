"""The main window: its name, and the stage that holds the live and the preview."""
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import modules.ui as ui  # noqa: E402
from modules import theme  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class StageTest(unittest.TestCase):
    def setUp(self):
        self.welcome, self.page = QWidget(), QWidget()
        self.stage = ui._Stage(self.welcome)
        self.stage.add_page(self.page)
        self.stage.show()
        self.addCleanup(self.stage.deleteLater)

    def test_a_shown_page_replaces_the_welcome_page_until_closed(self):
        self.assertTrue(self.welcome.isVisible())
        self.page.show()
        self.assertFalse(self.welcome.isVisible())
        self.page.close()
        self.assertTrue(self.welcome.isVisible())

    def test_hiding_the_window_does_not_end_the_page(self):
        self.page.show()
        self.stage.hide()
        self.stage.show()
        self.assertTrue(self.page.isVisible())
        self.assertFalse(self.welcome.isVisible())


class MainWindowTest(unittest.TestCase):
    def setUp(self):
        for name in ("load_switch_states", "save_switch_states"):
            patcher = patch.object(ui, name, lambda: None)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(ui, "get_available_cameras", lambda: ([0], ["Camera"]))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.window = ui.MainWindow(lambda: None, lambda: None)
        self.addCleanup(self.window.deleteLater)

    def test_title_is_the_new_name(self):
        self.assertTrue(self.window.windowTitle().startswith("Persona Studio"))

    def test_live_button_stops_a_running_live(self):
        live = QWidget()
        live.is_paused = lambda: False
        self.window.stage.add_page(live)
        with patch.object(ui, "_WEBCAM_PREVIEW", live), \
             patch.object(ui, "_open_webcam_preview") as opened:
            live.show()
            self.assertEqual(self.window.btn_live.text(), "Stop")
            self.assertFalse(self.window.btn_preview.isEnabled())
            self.window._on_live()
            self.assertTrue(live.isHidden())
            opened.assert_not_called()
        self.window._show_live_state()
        self.assertEqual(self.window.btn_live.text(), "Start live")
        self.assertTrue(self.window.btn_preview.isEnabled())


    def test_background_settings_are_locked_during_an_export(self):
        seen = []

        def export():
            # A second start meanwhile must neither run nor unlock the settings.
            self.window._on_start()
            self.window._select_output_and_start()
            seen.append(self.window.cb_background.isEnabled())
            seen.append(self.window.btn_start.isEnabled())
            raise RuntimeError("failed")

        self.window._start_cb = export
        with patch.object(ui, "is_image", lambda _path: True), \
             patch.object(ui.modules.globals, "output_path", None), \
             patch.object(ui.QFileDialog, "getSaveFileName", lambda *_: ("out.png", "")), \
             self.assertRaises(RuntimeError):
            self.window._select_output_and_start()
        self.assertEqual(seen, [False, False])
        self.assertTrue(self.window.btn_start.isEnabled())
        self.assertTrue(self.window.cb_background.isEnabled())    # Even after a failure


class ThemeTest(unittest.TestCase):
    def test_every_icon_and_the_logo_can_be_drawn(self):
        for name in theme._ICONS:
            with self.subTest(name=name):
                image = theme.icon_pixmap(name).toImage()
                self.assertTrue(any(image.pixelColor(x, y).alpha() for x in range(image.width())
                                    for y in range(image.height())))
        self.assertFalse(theme.logo_pixmap(32).isNull())


if __name__ == "__main__":
    unittest.main()
