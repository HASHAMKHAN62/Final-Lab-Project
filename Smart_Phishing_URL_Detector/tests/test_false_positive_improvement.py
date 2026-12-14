"""Regression tests for the false-positive investigation changes.

Covers corrected benign false-positive accounting (hand-computed),
uncertainty wording bands, the improved TF-IDF+lexical pipeline shape,
and additive scan-history migration. No network, no trained artifacts:
the pipeline is fitted on a tiny synthetic set here.
"""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import benign_false_positives
from uncertainty import assess_uncertainty


class TestBenignFalsePositives(unittest.TestCase):
    def test_hand_computed(self):
        # benign x10: 7 correct, 2 -> phishing, 1 -> malware
        # defacement x2: 1 -> phishing (cross-threat, NOT a benign FP)
        # phishing x2: 1 -> benign; malware x1: correct
        y_true = [0] * 10 + [1, 1] + [2, 2] + [3]
        y_pred = [0] * 7 + [2, 2, 3] + [1, 2] + [2, 0] + [3]
        result = benign_false_positives(y_true, y_pred)
        self.assertEqual(result["benign_support"], 10)
        self.assertEqual(result["benign_as_phishing"], 2)
        self.assertEqual(result["benign_as_malware"], 1)
        self.assertEqual(result["benign_as_defacement"], 0)
        self.assertEqual(result["benign_as_any_malicious"], 3)
        self.assertAlmostEqual(result["benign_to_phishing_rate"], 0.2)
        self.assertAlmostEqual(result["benign_to_malware_rate"], 0.1)
        self.assertAlmostEqual(result["benign_false_positive_rate"], 0.3)

    def test_no_benign_support(self):
        result = benign_false_positives([2, 3], [2, 3])
        self.assertEqual(result["benign_support"], 0)
        self.assertEqual(result["benign_false_positive_rate"], 0.0)


class TestUncertainty(unittest.TestCase):
    def test_diagnostic_disagreement_wording(self):
        # Shape of the observed COMSATS portal case: RF phishing 52.2%,
        # LR benign 53.3% -- must not read as a confirmed threat.
        result = assess_uncertainty(
            "phishing",
            {"benign": 0.40, "defacement": 0.02,
             "phishing": 0.522, "malware": 0.058},
            {"Random Forest": {"category": "phishing"},
             "Logistic Regression": {"category": "benign"}})
        self.assertEqual(result["status"], "disagreement")
        self.assertIn("further verification", result["headline"])
        self.assertTrue(result["disagreement"])

    def test_clear_benign_not_guarantee(self):
        result = assess_uncertainty(
            "benign",
            {"benign": 0.95, "defacement": 0.01,
             "phishing": 0.03, "malware": 0.01},
            {"A": {"category": "benign"}, "B": {"category": "benign"}})
        self.assertEqual(result["status"], "clear")
        self.assertIn("not a guarantee", result["headline"])

    def test_clear_phishing_wording(self):
        result = assess_uncertainty(
            "phishing",
            {"benign": 0.02, "defacement": 0.01,
             "phishing": 0.96, "malware": 0.01},
            {"A": {"category": "phishing"}})
        self.assertEqual(result["status"], "clear")
        self.assertIn("Potential phishing", result["headline"])

    def test_coin_flip_insufficient(self):
        result = assess_uncertainty(
            "malware",
            {"benign": 0.30, "defacement": 0.10,
             "phishing": 0.25, "malware": 0.35},
            {"A": {"category": "malware"}})
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_low_confidence(self):
        result = assess_uncertainty(
            "phishing",
            {"benign": 0.30, "defacement": 0.05,
             "phishing": 0.60, "malware": 0.05},
            {"A": {"category": "phishing"}, "B": {"category": "phishing"}})
        self.assertEqual(result["status"], "low_confidence")
        self.assertIn("low model confidence", result["headline"])


class TestImprovedPipeline(unittest.TestCase):
    def test_pipeline_raw_url_in_four_classes_out(self):
        try:
            from ml_pipeline import build_improved_pipeline
        except ImportError:
            self.skipTest("scikit-learn unavailable")
        urls = (["example.com/", "wikipedia.org/wiki/Cat",
                 "university.edu.pk/portal/login"] * 4
                + ["site.example/index.php?option=com_content"] * 12
                + ["paypal-secure-login.example.com/verify"] * 12
                + ["192.168.1.5/free-update.exe"] * 12)
        labels = [0] * 12 + [1] * 12 + [2] * 12 + [3] * 12
        model = build_improved_pipeline()
        model.fit(urls, labels)
        proba = model.predict_proba(
            ["https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx"])
        self.assertEqual(proba.shape, (1, 4))
        self.assertAlmostEqual(float(proba.sum()), 1.0, places=5)
        # Scheme invariance: https/http/bare identical probabilities.
        bare = model.predict_proba(["example.com/"])
        https = model.predict_proba(["https://example.com/"])
        self.assertTrue(abs(bare - https).max() < 1e-9)


class TestHistoryMigration(unittest.TestCase):
    def test_old_database_gains_columns_and_keeps_rows(self):
        import scan_history
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "old.db"
            conn = sqlite3.connect(str(db))
            conn.execute(
                "CREATE TABLE scans (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " url TEXT NOT NULL, timestamp TEXT NOT NULL,"
                " primary_category TEXT, primary_model TEXT,"
                " logistic_regression_prediction TEXT,"
                " random_forest_prediction TEXT, ml_probabilities_json TEXT,"
                " virustotal_status TEXT, vt_malicious INTEGER,"
                " vt_suspicious INTEGER, vt_harmless INTEGER,"
                " vt_undetected INTEGER, vt_total_vendors INTEGER,"
                " vt_message TEXT, vt_last_analysis_date INTEGER,"
                " vt_reputation INTEGER, vt_times_submitted INTEGER,"
                " vt_http_status INTEGER, vt_from_cache INTEGER,"
                " hybrid_status TEXT, hybrid_level TEXT,"
                " hybrid_headline TEXT, hybrid_explanation TEXT,"
                " hybrid_conflict INTEGER, agreement_json TEXT,"
                " features_json TEXT)")
            conn.execute(
                "INSERT INTO scans (url, timestamp, primary_category)"
                " VALUES (?, ?, ?)",
                ("https://example.com/", "2026-12-14T00:00:00+00:00",
                 "benign"))
            conn.commit(); conn.close()
            records = scan_history.list_scans(db_path=db)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["category"], "benign")
            self.assertEqual(records[0]["uncertainty_status"], "")
            scan_id = scan_history.add_scan({
                "url": "https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx",
                "category": "benign",
                "primary_model": "Improved (TF-IDF + lexical)",
                "ml_predictions": {
                    "Improved (TF-IDF + lexical)": {
                        "category": "benign",
                        "probabilities": {"benign": 0.8}}},
                "uncertainty": {"status": "low_confidence"},
            }, db_path=db)
            stored = scan_history.get_scan(scan_id, db_path=db)
            self.assertEqual(stored["improved_prediction"], "benign")
            self.assertEqual(stored["uncertainty_status"], "low_confidence")
            self.assertIn("Improved (TF-IDF + lexical)",
                          stored["ml_predictions"])


if __name__ == "__main__":
    unittest.main()
