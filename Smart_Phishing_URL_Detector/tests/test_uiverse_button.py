"""Tests for the reusable Uiverse animated button component.

The frontend JavaScript cannot run under unittest/AppTest, so these tests
cover the Python click-once logic, the component declaration, and the
static frontend contract (credit, scoped classes, Streamlit protocol
messages, letter animation, no external assets, safe label rendering).
"""

import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from components.uiverse_button import _FRONTEND_DIR, _is_new_click  # noqa: E402

FRONTEND_HTML = (_FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
COMPONENT_PY = (APP_DIR / "components" / "uiverse_button.py").read_text(
    encoding="utf-8")


class TestClickOnceLogic(unittest.TestCase):
    def test_first_render_is_not_a_click(self):
        self.assertFalse(_is_new_click(0, None))
        self.assertFalse(_is_new_click(None, None))
        self.assertFalse(_is_new_click("", None))

    def test_new_click_value_fires_once(self):
        self.assertTrue(_is_new_click("1-1700000000000", None))
        # Same value on the following rerun must not fire again.
        self.assertFalse(
            _is_new_click("1-1700000000000", "1-1700000000000"))

    def test_each_distinct_click_fires(self):
        self.assertTrue(
            _is_new_click("2-1700000001000", "1-1700000000000"))
        # Iframe remount: count restarts but timestamp differs.
        self.assertTrue(
            _is_new_click("1-1700000002000", "3-1700000000000"))

    def test_unknown_variant_rejected(self):
        from components.uiverse_button import uiverse_button
        with self.assertRaises(ValueError):
            uiverse_button("SCAN URL", key="some_key", variant="neon")

    def test_missing_key_and_label_rejected(self):
        from components.uiverse_button import uiverse_button
        with self.assertRaises(ValueError):
            uiverse_button("SCAN URL", key="")
        with self.assertRaises(ValueError):
            uiverse_button("SCAN URL", key=None)
        with self.assertRaises(ValueError):
            uiverse_button("", key="some_key")


class TestComponentDeclaration(unittest.TestCase):
    def test_frontend_dir_resolves_relative_to_module(self):
        self.assertTrue((_FRONTEND_DIR / "index.html").is_file())
        self.assertEqual(_FRONTEND_DIR.name, "uiverse_button_frontend")
        self.assertIn("declare_component", COMPONENT_PY)
        self.assertIn("Path(__file__)", COMPONENT_PY)

    def test_credit_comment_present(self):
        credit = ("From Uiverse.io by doniaskima - "
                  "https://uiverse.io/doniaskima/happy-turtle-32")
        self.assertIn(credit, COMPONENT_PY)
        self.assertIn(credit, FRONTEND_HTML)
        self.assertIn("MIT License, Copyright (c) doniaskima",
                      COMPONENT_PY)
        self.assertIn("MIT License, Copyright (c) doniaskima",
                      FRONTEND_HTML)


class TestFrontendContract(unittest.TestCase):
    def test_scoped_class_names(self):
        for cls in ("phg-btn-53", "phg-btn-53__original",
                    "phg-btn-53__letters", "phg-btn-53__letter"):
            self.assertIn(cls, FRONTEND_HTML)
        # No unscoped original class that could collide with the host page.
        self.assertNotIn('class="btn-53"', FRONTEND_HTML)
        self.assertNotIn(".btn-53 {", FRONTEND_HTML)

    def test_streamlit_protocol_messages(self):
        for token in ("streamlit:componentReady",
                      "streamlit:setComponentValue",
                      "streamlit:setFrameHeight",
                      "streamlit:render",
                      "apiVersion: 1",
                      'dataType: "json"',
                      "isStreamlitMessage"):
            self.assertIn(token, FRONTEND_HTML)

    def test_letter_animation_preserved(self):
        self.assertIn("cubic-bezier(0.87, 0, 0.13, 1)", FRONTEND_HTML)
        self.assertIn("translateY(100%)", FRONTEND_HTML)
        self.assertIn("translateY(-15px)", FRONTEND_HTML)
        self.assertIn("translateY(15px)", FRONTEND_HTML)
        self.assertIn("border-radius: 999px", FRONTEND_HTML)
        self.assertIn("font-weight: 900", FRONTEND_HTML)
        self.assertIn("text-transform: uppercase", FRONTEND_HTML)
        # Per-letter stagger, capped for long labels.
        self.assertIn("transitionDelay", FRONTEND_HTML)
        self.assertIn("Math.min(index * 0.03, 0.6)", FRONTEND_HTML)

    def test_label_rendered_safely(self):
        self.assertIn("textContent", FRONTEND_HTML)
        self.assertNotIn("innerHTML", FRONTEND_HTML)

    def test_disabled_state(self):
        self.assertIn("button.disabled", FRONTEND_HTML)
        self.assertIn(":disabled", FRONTEND_HTML)

    def test_no_external_assets(self):
        self.assertNotIn("<script src", FRONTEND_HTML)
        self.assertNotIn("<link", FRONTEND_HTML)
        self.assertNotIn("url(http", FRONTEND_HTML)
        self.assertNotIn("src=\"http", FRONTEND_HTML)
        self.assertNotIn("href=\"http", FRONTEND_HTML)


class TestAppIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = (APP_DIR / "app.py").read_text(encoding="utf-8")

    def test_component_used_for_existing_actions(self):
        self.assertIn("from components.uiverse_button import uiverse_button",
                      self.app)
        for key in ("dashboard_open_scanner", "scanner_scan_url",
                    "history_open_scanner", "history_clear_filters",
                    "history_rescan"):
            self.assertIn(f'key="{key}"', self.app)

    def test_download_and_destructive_actions_preserved(self):
        # CSV export stays a real download button (a component click
        # cannot deliver a file); destructive actions use the animated
        # component's danger variant with the same confirmations.
        self.assertIn("st.download_button(", self.app)
        self.assertIn('"CLEAR HISTORY"', self.app)
        self.assertIn('"YES, DELETE ALL HISTORY"', self.app)
        self.assertIn('"YES, DELETE THIS SCAN"', self.app)
        self.assertGreaterEqual(self.app.count('variant="danger"'), 4)

    def test_every_button_is_the_animated_component(self):
        # No plain st.button remains in app or ui (sidebar nav included);
        # the CSV download button is the only exception.
        ui = (APP_DIR / "ui.py").read_text(encoding="utf-8")
        for source in (self.app, ui):
            self.assertNotIn("st.button(", source)
            self.assertNotIn("column.button(", source)
        self.assertIn('key=f"nav_{page_key}"', ui)
        self.assertIn('variant="primary" if page_key == active_page', ui)
        for key in ("scanner_clear", "history_clear", "history_clear_yes",
                    "history_clear_cancel", "history_delete_yes",
                    "history_delete_cancel"):
            self.assertIn(f'key="{key}"', self.app)
        self.assertIn('key=f"history_delete_{selected_id}"', self.app)
        self.assertIn("scanner_sample_", self.app)

    def test_static_component_keys_unique(self):
        import re
        ui = (APP_DIR / "ui.py").read_text(encoding="utf-8")
        keys = re.findall(r'uiverse_button\([^)]*?key="([^"]+)"',
                          self.app + ui, flags=re.S)
        self.assertEqual(len(keys), len(set(keys)), keys)

    def test_variant_frontend_classes(self):
        for cls in ("phg-btn-53--primary", "phg-btn-53--danger",
                    "#ff321f", "#ef4444"):
            self.assertIn(cls, FRONTEND_HTML)
        self.assertIn("args.variant", FRONTEND_HTML)
        self.assertIn('variant=variant', COMPONENT_PY)
        self.assertIn('VARIANTS = ("default", "primary", "danger")',
                      COMPONENT_PY)


if __name__ == "__main__":
    unittest.main()
