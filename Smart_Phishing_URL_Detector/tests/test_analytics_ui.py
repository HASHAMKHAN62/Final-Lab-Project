"""Unit tests for PHISHGUARD AI Model Analytics helpers (Phase 3).

Run from Smart_Phishing_URL_Detector/:
    python -m unittest discover -s tests

All fixtures are small synthetic metrics dicts shaped like the real
models/metrics.json; no Streamlit, models, or network needed.
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ui  # noqa: E402


def _report(per_class, macro, weighted):
    report = dict(per_class)
    report["macro avg"] = macro
    report["weighted avg"] = weighted
    return report


def fixture_metrics():
    rf_classes = {
        "benign": {"precision": 0.96, "recall": 0.97, "f1-score": 0.96, "support": 100},
        "defacement": {"precision": 0.94, "recall": 0.98, "f1-score": 0.96, "support": 50},
        "phishing": {"precision": 0.83, "recall": 0.78, "f1-score": 0.80, "support": 40},
        "malware": {"precision": 0.97, "recall": 0.90, "f1-score": 0.93, "support": 10},
    }
    lr_classes = {
        "benign": {"precision": 0.76, "recall": 0.96, "f1-score": 0.85, "support": 100},
        "defacement": {"precision": 0.72, "recall": 0.53, "f1-score": 0.61, "support": 50},
        "phishing": {"precision": 0.53, "recall": 0.05, "f1-score": 0.09, "support": 40},
        "malware": {"precision": 0.82, "recall": 0.75, "f1-score": 0.79, "support": 10},
    }
    return {
        "dataset": {
            "total_original_records": 1050,
            "final_usable_records": 1000,
            "removed_duplicates": 50,
            "final_class_distribution": {
                "benign": 500, "defacement": 250, "phishing": 200, "malware": 50},
        },
        "training": {
            "training_samples": 800,
            "testing_samples": 200,
            "train_class_counts": {
                "benign": 400, "defacement": 200, "phishing": 160, "malware": 40},
            "test_class_counts": {
                "benign": 100, "defacement": 50, "phishing": 40, "malware": 10},
        },
        "evaluation": {
            "Logistic Regression": {
                "test_accuracy": 0.75, "train_accuracy": 0.75,
                "phishing_recall": 0.05, "phishing_actual": 40,
                "phishing_missed": 38,
                "classification_report": _report(
                    lr_classes,
                    {"precision": 0.71, "recall": 0.57, "f1-score": 0.58, "support": 200},
                    {"precision": 0.72, "recall": 0.75, "f1-score": 0.70, "support": 200}),
                "confusion_matrix": [
                    [96, 3, 1, 0], [20, 26, 2, 2], [30, 5, 2, 3], [1, 1, 0, 8]],
            },
            "Random Forest": {
                "test_accuracy": 0.94, "train_accuracy": 0.97,
                "phishing_recall": 0.78, "phishing_actual": 40,
                "phishing_missed": 9,
                "classification_report": _report(
                    rf_classes,
                    {"precision": 0.93, "recall": 0.90, "f1-score": 0.91, "support": 200},
                    {"precision": 0.94, "recall": 0.94, "f1-score": 0.94, "support": 200}),
                "confusion_matrix": [
                    [97, 1, 2, 0], [1, 49, 0, 0], [6, 2, 31, 1], [0, 1, 0, 9]],
            },
        },
        "cross_validation": {
            "Random Forest": {
                "mean_accuracy": 0.937, "mean_macro_precision": 0.924,
                "mean_macro_recall": 0.900, "mean_macro_f1": 0.911,
                "fold_accuracy": [0.936, 0.937, 0.938],
                "fold_macro_f1": [0.910, 0.911, 0.912],
            },
            "Logistic Regression": {
                "mean_accuracy": 0.752, "mean_macro_precision": 0.707,
                "mean_macro_recall": 0.574, "mean_macro_f1": 0.584,
                "fold_accuracy": [0.753, 0.752, 0.751],
                "fold_macro_f1": [0.585, 0.584, 0.583],
            },
        },
        "feature_importance": {
            "url_length": 0.14, "num_slashes": 0.23, "hostname_entropy": 0.03,
            "has_at_symbol": 0.001, "broken": "not-a-number",
        },
    }


class TestHeadlineKpis(unittest.TestCase):
    def test_kpis_from_best_model(self):
        kpis = ui.headline_kpis(fixture_metrics())
        self.assertEqual(kpis["best_model"], "Random Forest")
        self.assertAlmostEqual(kpis["accuracy"], 0.94)
        self.assertAlmostEqual(kpis["macro_f1"], 0.91)
        self.assertAlmostEqual(kpis["phishing_recall"], 0.78)
        self.assertAlmostEqual(kpis["phishing_precision"], 0.83)
        self.assertEqual(kpis["dataset_size"], 1000)
        self.assertEqual(kpis["training_size"], 800)
        self.assertEqual(kpis["test_size"], 200)

    def test_model_display_order_primary_first(self):
        self.assertEqual(ui.analytics_model_names(fixture_metrics()),
                         ["Random Forest", "Logistic Regression"])

    def test_missing_or_malformed_metrics(self):
        for bad in (None, {}, {"evaluation": None}, {"evaluation": {}},
                    {"evaluation": {"Random Forest": "nope"}},
                    "not-a-dict", 42):
            self.assertFalse(ui.analytics_available(bad))
            self.assertIsNone(ui.headline_kpis(bad))
            self.assertEqual(ui.analytics_insights(bad), [])


class TestComparisonRows(unittest.TestCase):
    def test_winners_and_gap_direction(self):
        rows = {row["key"]: row for row in ui.comparison_rows(fixture_metrics())}
        self.assertEqual(rows["accuracy"]["winner"], "Random Forest")
        self.assertEqual(rows["phishing_recall"]["winner"], "Random Forest")
        # Lower train-test gap wins: LR 0.00 beats RF 0.03.
        self.assertEqual(rows["train_test_gap"]["winner"], "Logistic Regression")
        self.assertAlmostEqual(
            rows["train_test_gap"]["values"]["Random Forest"], 0.03)

    def test_tie_has_no_winner(self):
        metrics = fixture_metrics()
        metrics["evaluation"]["Logistic Regression"]["test_accuracy"] = 0.94
        rows = {row["key"]: row for row in ui.comparison_rows(metrics)}
        self.assertIsNone(rows["accuracy"]["winner"])

    def test_chart_data_percentages(self):
        data = ui.comparison_chart_data(fixture_metrics())
        self.assertEqual(data["labels"][0], "Accuracy")
        self.assertAlmostEqual(data["series"]["Random Forest"][0], 94.0)
        self.assertAlmostEqual(data["series"]["Logistic Regression"][0], 75.0)

    def test_table_html_highlights_winner_and_escapes(self):
        html_out = ui.comparison_table_html(
            ui.comparison_rows(fixture_metrics()),
            ["Random Forest", "Logistic Regression"])
        self.assertIn("pg-table-winner", html_out)
        self.assertIn("94.0%", html_out)
        self.assertIn("Random Forest (Primary model)", html_out)
        self.assertIn("Logistic Regression (Baseline)", html_out)


class TestPerClass(unittest.TestCase):
    def test_rows_order_colours_values(self):
        rows = ui.per_class_rows(fixture_metrics(), "Random Forest")
        self.assertEqual([r["category"] for r in rows], ui.CATEGORY_ORDER)
        self.assertEqual(rows[2]["color"], ui.COLORS["danger"])  # phishing
        self.assertEqual(rows[3]["color"], "#A855F7")            # malware
        self.assertAlmostEqual(rows[2]["recall"], 0.78)
        self.assertEqual(rows[2]["support"], 40)

    def test_recall_comparison(self):
        rows = ui.per_class_recall_comparison(fixture_metrics())
        phishing = [r for r in rows if r["category"] == "phishing"][0]
        self.assertAlmostEqual(phishing["values"]["Random Forest"], 0.78)
        self.assertAlmostEqual(phishing["values"]["Logistic Regression"], 0.05)

    def test_unknown_model_yields_none_values(self):
        rows = ui.per_class_rows(fixture_metrics(), "No Such Model")
        self.assertTrue(all(r["recall"] is None for r in rows))


class TestConfusionMatrix(unittest.TestCase):
    def test_valid_matrix_and_support_match(self):
        metrics = fixture_metrics()
        matrix = ui.confusion_matrix_data(metrics, "Random Forest")
        self.assertEqual(ui.confusion_row_totals(matrix), [100, 50, 40, 10])
        self.assertTrue(ui.confusion_support_matches(metrics, "Random Forest"))
        self.assertTrue(ui.confusion_support_matches(metrics, "Logistic Regression"))

    def test_malformed_matrices_rejected(self):
        for bad in (None, [[1, 2]], [[1] * 4] * 3,
                    [[1, 2, 3, "x"]] * 4, [[-1, 0, 0, 0]] * 4, "nope"):
            metrics = fixture_metrics()
            metrics["evaluation"]["Random Forest"]["confusion_matrix"] = bad
            self.assertIsNone(
                ui.confusion_matrix_data(metrics, "Random Forest"), repr(bad))
            self.assertFalse(
                ui.confusion_support_matches(metrics, "Random Forest"))


class TestFeatureImportance(unittest.TestCase):
    def test_sorted_descending_with_percent_and_labels(self):
        rows = ui.feature_importance_rows(fixture_metrics())
        self.assertEqual([r["feature"] for r in rows],
                         ["num_slashes", "url_length", "hostname_entropy", "has_at_symbol"])
        self.assertAlmostEqual(rows[0]["percent"], 23.0)
        self.assertEqual(rows[0]["label"], "Number of slashes")

    def test_missing_importance(self):
        self.assertEqual(ui.feature_importance_rows({}), [])
        self.assertEqual(ui.feature_importance_rows(None), [])


class TestCrossValidationAndSplit(unittest.TestCase):
    def test_cv_rows(self):
        rows = ui.cross_validation_rows(fixture_metrics())
        self.assertEqual(rows[0]["model"], "Random Forest")
        self.assertAlmostEqual(rows[0]["mean_macro_f1"], 0.911)
        self.assertEqual(len(rows[0]["fold_accuracy"]), 3)
        self.assertIn("93.6%", ui.cross_validation_table_html(rows))

    def test_split_rows_shares(self):
        rows = ui.dataset_split_rows(fixture_metrics())
        benign = rows[0]
        self.assertEqual((benign["total"], benign["train"], benign["test"]),
                         (500, 400, 100))
        self.assertAlmostEqual(benign["share"], 0.5)
        self.assertAlmostEqual(sum(r["share"] for r in rows), 1.0)


class TestInsights(unittest.TestCase):
    def test_insights_derived_from_fixture(self):
        text = "\n".join(ui.analytics_insights(fixture_metrics()))
        self.assertIn("19.0 percentage points", text)       # 94 - 75
        self.assertIn("missed 38 of 40 phishing URLs", text)
        self.assertIn("gap 3.0 points", text)               # 97 - 94
        self.assertIn("10.0×", text)                        # 500 / 50
        self.assertIn("Number of slashes", text)
        self.assertIn("domain-group split", text)

    def test_insights_change_with_data(self):
        metrics = fixture_metrics()
        metrics["evaluation"]["Logistic Regression"]["phishing_recall"] = 0.70
        metrics["evaluation"]["Logistic Regression"]["phishing_missed"] = 12
        text = "\n".join(ui.analytics_insights(metrics))
        self.assertIn("catches 70.0%", text)
        self.assertNotIn("missed 38 of 40", text)

    def test_insights_html_escapes(self):
        self.assertIn("&lt;script&gt;",
                      ui.insights_html(["<script>alert(1)</script>"]))


class TestMalformedMetricsResilience(unittest.TestCase):
    def test_partial_metrics_do_not_raise(self):
        metrics = {"evaluation": {"Random Forest": {
            "test_accuracy": "high",
            "classification_report": {"phishing": {"recall": None}},
            "confusion_matrix": [[1]],
        }}}
        self.assertTrue(ui.analytics_available(metrics))
        self.assertIsNone(ui.best_model_name(metrics))
        self.assertIsNone(ui.headline_kpis(metrics))
        ui.comparison_rows(metrics)
        ui.per_class_rows(metrics, "Random Forest")
        ui.cross_validation_rows(metrics)
        ui.dataset_split_rows(metrics)
        ui.analytics_insights(metrics)

    def test_fixture_not_mutated(self):
        metrics = fixture_metrics()
        snapshot = copy.deepcopy(metrics)
        ui.headline_kpis(metrics)
        ui.comparison_rows(metrics)
        ui.analytics_insights(metrics)
        self.assertEqual(metrics, snapshot)


if __name__ == "__main__":
    unittest.main()
