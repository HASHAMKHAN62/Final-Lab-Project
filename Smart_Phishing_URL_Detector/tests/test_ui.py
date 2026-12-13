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


if __name__ == "__main__":
    unittest.main()
