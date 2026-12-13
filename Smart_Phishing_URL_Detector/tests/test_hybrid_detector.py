"""Tests for the hybrid ML + VirusTotal combination logic (pure, no HTTP)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybrid_detector import combine_results  # noqa: E402
from threat_intel import VirusTotalResult  # noqa: E402


def ml(category, model="Random Forest"):
    return {model: {"category": category, "probabilities": {category: 0.9}}}


def vt(status, malicious=0, suspicious=0):
    return VirusTotalResult(
        status=status, message="test", malicious=malicious, suspicious=suspicious
    )


class HybridTests(unittest.TestCase):
    def test_benign_ml_plus_vt_threat_is_conflict(self):
        result = combine_results(ml("benign"), vt("threat_detected", malicious=5))
        self.assertTrue(result.conflict)
        self.assertEqual(result.level, "danger")
        self.assertIn("disagrees", result.explanation)

    def test_ml_threat_plus_vt_threat_agrees(self):
        result = combine_results(ml("phishing"), vt("threat_detected", malicious=5))
        self.assertFalse(result.conflict)
        self.assertEqual(result.level, "danger")

    def test_ml_phishing_plus_clean_vt_keeps_warning(self):
        result = combine_results(ml("phishing"), vt("no_known_threat"))
        self.assertTrue(result.conflict)
        self.assertEqual(result.level, "warning")
        self.assertIn("does not override", result.explanation)

    def test_benign_plus_clean_vt_is_ok(self):
        result = combine_results(ml("benign"), vt("no_known_threat"))
        self.assertFalse(result.conflict)
        self.assertEqual(result.level, "ok")

    def test_unknown_is_never_safe(self):
        result = combine_results(ml("benign"), vt("unknown"))
        self.assertNotEqual(result.level, "ok")
        self.assertIn("does not mean safe", result.explanation)

    def test_unavailable_is_never_safe(self):
        result = combine_results(ml("benign"), vt("api_unavailable"))
        self.assertNotEqual(result.level, "ok")
        self.assertIn("nothing about the URL", result.explanation)

    def test_not_configured_is_ml_only(self):
        result = combine_results(ml("malware"), vt("not_configured"))
        self.assertEqual(result.level, "warning")
        self.assertIn("only", result.explanation)

    def test_suspicious_vt_warns(self):
        result = combine_results(ml("benign"), vt("suspicious", suspicious=2))
        self.assertEqual(result.level, "warning")
        self.assertTrue(result.conflict)

    def test_all_four_ml_categories_preserved_in_text(self):
        for category in ("benign", "defacement", "phishing", "malware"):
            result = combine_results(ml(category), vt("unknown"))
            self.assertIn(category, result.explanation)

    def test_both_models_considered(self):
        predictions = {
            "Random Forest": {"category": "phishing", "probabilities": {}},
            "Logistic Regression (baseline - poor phishing recall)": {
                "category": "benign",
                "probabilities": {},
            },
        }
        result = combine_results(predictions, vt("threat_detected", malicious=3))
        # One model already warns, so this is not a pure benign conflict.
        self.assertFalse(result.conflict)
        self.assertEqual(result.level, "danger")


if __name__ == "__main__":
    unittest.main()
