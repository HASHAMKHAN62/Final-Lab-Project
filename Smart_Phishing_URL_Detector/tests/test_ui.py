"""Unit tests for PHISHGUARD AI ui.py pure helpers (Phase 1).

Run from Smart_Phishing_URL_Detector/:
    python -m unittest discover -s tests

ui.py must import without Streamlit installed; these tests exercise only
the pure helpers (formatting, aggregation, HTML builders, status mapping).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ui  # noqa: E402


class TestDesignTokens(unittest.TestCase):
    def test_exact_palette(self):
        self.assertEqual(ui.COLORS["background"], "#080808")
        self.assertEqual(ui.COLORS["sidebar"], "#111111")
        self.assertEqual(ui.COLORS["panel"], "#1C1C1C")
        self.assertEqual(ui.COLORS["card"], "#202020")
        self.assertEqual(ui.COLORS["accent"], "#FF321F")
        self.assertEqual(ui.COLORS["accent_secondary"], "#FF6548")
        self.assertEqual(ui.COLORS["text"], "#F5F5F5")
        self.assertEqual(ui.COLORS["text_secondary"], "#A1A1AA")
        self.assertEqual(ui.COLORS["border"], "#303030")

    def test_nav_items(self):
        keys = [key for key, _, _ in ui.NAV_ITEMS]
        self.assertEqual(
            keys, ["dashboard", "scanner", "analytics", "history", "about"])
        self.assertEqual(ui.PAGE_TITLES["scanner"][0], "URL Threat Scanner")

    def test_shield_logo_uses_accent(self):
        svg = ui.shield_logo_svg()
        self.assertIn("<svg", svg)
        self.assertIn(ui.COLORS["accent"], svg)


class TestFormatting(unittest.TestCase):
    def test_format_count(self):
        self.assertEqual(ui.format_count(641119), "641,119")
        self.assertEqual(ui.format_count(0), "0")
        self.assertEqual(ui.format_count(None), "0")

    def test_format_percent(self):
        self.assertEqual(ui.format_percent(0.9391), "93.9%")
        self.assertEqual(ui.format_percent(0.0498), "5.0%")
        self.assertEqual(ui.format_percent(None), "—")


class TestAggregation(unittest.TestCase):
    def test_empty_history_is_all_zero(self):
        counts = ui.aggregate_history([])
        self.assertEqual(counts["total"], 0)
        for name in ui.CATEGORY_ORDER:
            self.assertEqual(counts[name], 0)

    def test_counts_by_category(self):
        history = [
            {"category": "benign"}, {"category": "phishing"},
            {"category": "phishing"}, {"category": "malware"},
            {"category": "something-else"},
        ]
        counts = ui.aggregate_history(history)
        self.assertEqual(counts["total"], 5)
        self.assertEqual(counts["benign"], 1)
        self.assertEqual(counts["phishing"], 2)
        self.assertEqual(counts["malware"], 1)
        self.assertEqual(counts["defacement"], 0)


FAKE_METRICS = {
    "dataset": {"final_class_distribution": {
        "benign": 60, "defacement": 15, "phishing": 15, "malware": 10}},
    "evaluation": {
        "Logistic Regression": {
            "test_accuracy": 0.75, "phishing_recall": 0.05,
            "classification_report": {"macro avg": {
                "precision": 0.70, "recall": 0.57, "f1-score": 0.58}}},
        "Random Forest": {
            "test_accuracy": 0.94, "phishing_recall": 0.78,
            "classification_report": {"macro avg": {
                "precision": 0.93, "recall": 0.90, "f1-score": 0.91}}},
    },
}


class TestMetricsHelpers(unittest.TestCase):
    def test_dataset_distribution_order_and_shares(self):
        distribution = ui.dataset_distribution(FAKE_METRICS)
        self.assertEqual([name for name, _, _ in distribution], ui.CATEGORY_ORDER)
        self.assertAlmostEqual(distribution[0][2], 0.60)
        self.assertAlmostEqual(sum(share for _, _, share in distribution), 1.0)

    def test_dataset_distribution_missing_metrics(self):
        self.assertEqual(ui.dataset_distribution(None), [])
        self.assertEqual(ui.dataset_distribution({}), [])

    def test_performance_rows_best_first(self):
        rows = ui.model_performance_rows(FAKE_METRICS)
        self.assertEqual(rows[0]["model"], "Random Forest")
        self.assertEqual(rows[0]["macro_f1"], 0.91)
        self.assertEqual(rows[1]["phishing_recall"], 0.05)
        self.assertEqual(ui.model_performance_rows(None), [])



class TestHtmlBuilders(unittest.TestCase):
    def test_html_escaping(self):
        card = ui.stat_card_html("link", "<script>", "1", "a & b")
        self.assertNotIn("<script>", card)
        self.assertIn("&lt;script&gt;", card)

    def test_category_badge(self):
        self.assertIn("Phishing", ui.category_badge_html("phishing"))


class TestButtonStyle(unittest.TestCase):
    """Uiverse happy-turtle-32 buttons: Python-only, scoped selectors."""

    def test_credit_comment_present(self):
        source = (Path(__file__).resolve().parent.parent / "ui.py").read_text(
            encoding="utf-8")
        self.assertIn(
            "# From Uiverse.io by doniaskima - "
            "https://uiverse.io/doniaskima/happy-turtle-32", source)
        self.assertIn(
            "# MIT License, Copyright (c) doniaskima (doniaskima)", source)

    def test_button_css_shape_and_animation(self):
        css = ui.button_css()
        for needle in ("border-radius: 999px", "text-transform: uppercase",
                       "font-weight: 900", "overflow: hidden",
                       "cubic-bezier(0.87, 0, 0.13, 1)",
                       "transform: translateY(101%)",
                       "transform: translateY(0)"):
            self.assertIn(needle, css)

    def test_button_css_scoped_to_streamlit_buttons(self):
        css = ui.button_css()
        for selector in (".stButton > button",
                         '[data-testid="stDownloadButton"] > button',
                         '[data-testid="stFormSubmitButton"] > button',
                         '[data-testid="stSidebar"] .stButton > button',
                         'button[kind="primary"]',
                         ":focus-visible", ":disabled", ":active"):
            self.assertIn(selector, css)
        # No generic Uiverse class that could collide with other styles.
        self.assertNotIn(".btn-53", css)

    def test_button_css_in_global_css_after_legacy_rules(self):
        css = ui.global_css()
        self.assertIn("pg-btn", css)
        self.assertGreater(css.index("pg-btn"),
                           css.index("border-radius: 10px; font-weight: 650"))

    def test_sidebar_reopen_control_always_visible(self):
        # Regression: stToolbar{display:none} hid the reopen control
        # (stExpandSidebarButton lives inside the toolbar in 1.68),
        # trapping users with a closed sidebar.
        css = ui.global_css()
        for selector in ('[data-testid="stExpandSidebarButton"]',
                         '[data-testid="stSidebarCollapsedControl"]',
                         '[data-testid="collapsedControl"]',
                         '[data-testid="stSidebarCollapseButton"]'):
            self.assertIn(selector, css)
        self.assertIn("visibility: visible !important", css)
        self.assertIn("position: fixed !important", css)
        self.assertIn("z-index: 1000001 !important", css)
        self.assertIn("#FF321F", css)
        # Toolbar and reopen control must never be display:none.
        for rule in css.split("}"):
            if ('stToolbar"]' in rule or "stExpandSidebarButton" in rule
                    or "stSidebarCollapsedControl" in rule
                    or '"collapsedControl"' in rule):
                self.assertNotIn("display: none", rule, rule)

    def test_no_status_pills_in_shell(self):
        # User request: all status pills removed from top bar + sidebar.
        # Page titles, branding, nav and university footer text remain;
        # scanner toggles/panels and dashboard VT card are untouched.
        self.assertFalse(hasattr(ui, "status_pill_html"))
        css = ui.global_css()
        self.assertNotIn(".pg-pill", css)
        self.assertNotIn(".pg-topbar-right", css)
        import inspect
        self.assertEqual(list(inspect.signature(ui.render_sidebar).parameters),
                         ["active_page"])
        self.assertEqual(list(inspect.signature(ui.render_top_bar).parameters),
                         ["page_key"])
        src = Path(ui.__file__).read_text(encoding="utf-8")
        for label in ("Operational", "VirusTotal not configured",
                      "Gemini AI not configured", "AI Lab \u00b7 COMSATS Abbottabad"):
            self.assertNotIn(label, src)
        self.assertIn("COMSATS University Islamabad", src)

    def test_no_css_or_html_files_in_app_dir(self):
        # The only HTML allowed is the isolated Uiverse custom-component
        # frontend; no loose .css/.html files elsewhere in the app.
        app_dir = Path(__file__).resolve().parent.parent
        allowed = app_dir / "components" / "uiverse_button_frontend" / "index.html"
        offenders = [str(p) for p in app_dir.rglob("*")
                     if p.suffix.lower() in (".css", ".html", ".htm")
                     and "__pycache__" not in p.parts
                     and p != allowed]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
