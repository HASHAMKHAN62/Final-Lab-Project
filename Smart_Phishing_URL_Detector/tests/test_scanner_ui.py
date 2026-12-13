"""Unit tests for PHISHGUARD AI Phase 2 scanner UI helpers.

Run from Smart_Phishing_URL_Detector/:
    python -m unittest discover -s tests

All VirusTotal data here is mocked/fake result objects -- no live API
calls, no real key, and no navigation to any submitted URL. Backend
error mapping itself is covered by test_threat_intel.py and
test_hybrid_detector.py; these tests cover the scanner presentation
logic and the eight Phase 2 spec cases at logic level.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ui  # noqa: E402
from features import validate_url  # noqa: E402


def ml(rf=None, lr=None):
    predictions = {}
    if rf:
        predictions["Random Forest"] = {"category": rf, "probabilities": {}}
    if lr:
        predictions["Logistic Regression"] = {"category": lr, "probabilities": {}}
    return predictions


def vt(status, malicious=0, suspicious=0, harmless=0, undetected=0):
    return SimpleNamespace(
        status=status, malicious=malicious, suspicious=suspicious,
        harmless=harmless, undetected=undetected,
        total_vendors=malicious + suspicious + harmless + undetected,
    )


class TestSpecInputCases(unittest.TestCase):
    """Spec cases 1-3: empty, invalid, and syntactically valid input."""

    def test_empty_input_rejected(self):
        for value in ("", "   ", None):
            valid, message = validate_url(value)
            self.assertFalse(valid)
            self.assertTrue(message)

    def test_invalid_input_rejected(self):
        for value in ("not a url", "http://[broken", "javascript:alert(1)",
                      "ftp://example.com/login", "https://", "example"):
            valid, message = validate_url(value)
            self.assertFalse(valid, value)
            self.assertTrue(message, value)

    def test_valid_input_accepted(self):
        for value in ("https://example.com", "example.com/login",
                      "http://192.168.1.50/login"):
            valid, message = validate_url(value)
            self.assertTrue(valid, (value, message))


class TestHybridStatusMapping(unittest.TestCase):
    """All five Phase 2 assessment labels, incl. spec cases 4-6 and 8."""

    def test_vt_report_threat_is_potential_threat(self):  # case 4
        status = ui.hybrid_status(ml(rf="benign", lr="benign"), "threat_detected")
        self.assertEqual(status["label"], ui.HYBRID_POTENTIAL_THREAT)
        self.assertEqual(status["level"], "danger")

    def test_ml_phishing_is_potential_threat_even_if_vt_clean(self):
        status = ui.hybrid_status(ml(rf="phishing", lr="benign"), "no_known_threat")
        self.assertEqual(status["label"], ui.HYBRID_POTENTIAL_THREAT)

    def test_suspicious_vendors_or_defacement_is_suspicious(self):
        self.assertEqual(
            ui.hybrid_status(ml(rf="benign"), "suspicious")["label"],
            ui.HYBRID_SUSPICIOUS)
        self.assertEqual(
            ui.hybrid_status(ml(rf="defacement", lr="benign"),
                             "no_known_threat")["label"],
            ui.HYBRID_SUSPICIOUS)

    def test_clean_vt_and_benign_ml_is_no_known_threat(self):
        status = ui.hybrid_status(ml(rf="benign", lr="benign"), "no_known_threat")
        self.assertEqual(status["label"], ui.HYBRID_NO_KNOWN_THREAT)
        self.assertNotIn("safe", status["label"].lower())

    def test_no_vt_report_is_inconclusive_not_safe(self):  # case 5
        status = ui.hybrid_status(ml(rf="benign", lr="benign"), "unknown")
        self.assertEqual(status["label"], ui.HYBRID_INCONCLUSIVE)

    def test_skipped_vt_is_inconclusive_when_ml_benign(self):
        self.assertEqual(ui.hybrid_status(ml(rf="benign"), "skipped")["label"],
                         ui.HYBRID_INCONCLUSIVE)

    def test_api_unavailable_and_missing_key(self):  # cases 6 and 8
        for vt_status in ("api_unavailable", "not_configured"):
            status = ui.hybrid_status(ml(rf="benign", lr="benign"), vt_status)
            self.assertEqual(status["label"], ui.HYBRID_API_UNAVAILABLE, vt_status)

    def test_api_unavailable_does_not_mask_ml_threat(self):
        status = ui.hybrid_status(ml(rf="malware"), "api_unavailable")
        self.assertEqual(status["label"], ui.HYBRID_POTENTIAL_THREAT)


class TestModelAgreement(unittest.TestCase):
    """Spec case 7: model disagreement is surfaced, not hidden."""

    def test_agree(self):
        agreement = ui.model_agreement(ml(rf="phishing", lr="phishing"))
        self.assertEqual(agreement["status"], "agree")
        self.assertIn("Phishing", agreement["message"])

    def test_disagree(self):
        agreement = ui.model_agreement(ml(rf="phishing", lr="benign"))
        self.assertEqual(agreement["status"], "disagree")
        self.assertIn("disagree", agreement["message"].lower())
        self.assertIn("Phishing", agreement["message"])
        self.assertIn("Benign", agreement["message"])

    def test_single_and_none(self):
        self.assertEqual(ui.model_agreement(ml(lr="benign"))["status"], "single")
        self.assertEqual(ui.model_agreement({})["status"], "none")
        self.assertEqual(ui.model_agreement(None)["status"], "none")


class TestProbabilityBars(unittest.TestCase):
    def test_rows_ordered_and_clamped(self):
        rows = ui.probability_rows(
            {"phishing": 1.4, "benign": -0.2, "malware": 0.05})
        self.assertEqual([r[0] for r in rows], ui.CATEGORY_ORDER)
        values = {r[0]: r[2] for r in rows}
        self.assertEqual(values["phishing"], 1.0)
        self.assertEqual(values["benign"], 0.0)
        self.assertEqual(values["defacement"], 0.0)

    def test_bars_html_uses_real_percentages(self):
        bars = ui.probability_bars_html({"benign": 0.9, "phishing": 0.1})
        self.assertIn("90.0%", bars)
        self.assertIn("10.0%", bars)
        self.assertIn(ui.CATEGORY_COLORS["phishing"], bars)


class TestVirusTotalProportions(unittest.TestCase):
    def test_proportions_from_real_counts(self):
        segments = ui.vt_proportions(
            vt("threat_detected", malicious=10, suspicious=5,
               harmless=70, undetected=15))
        shares = {key: share for key, _l, _c, share, _col in segments}
        self.assertAlmostEqual(shares["malicious"], 0.10)
        self.assertAlmostEqual(sum(shares.values()), 1.0)

    def test_no_report_means_zero_shares(self):
        segments = ui.vt_proportions(vt("unknown"))
        self.assertTrue(all(share == 0.0 for *_x, share, _c in
                            [(k, l, c, s, col) for k, l, c, s, col in segments]))
        self.assertIn("pg-stacked-empty", ui.vt_proportion_bar_html(vt("unknown")))

    def test_dict_result_supported(self):
        segments = ui.vt_proportions(
            {"malicious": 1, "suspicious": 0, "harmless": 3, "undetected": 0})
        self.assertAlmostEqual(segments[0][3], 0.25)


class TestResultStateHygiene(unittest.TestCase):
    def test_cleared_state(self):
        state = ui.cleared_scan_state()
        self.assertEqual(state["scanner_url"], "")
        self.assertIsNone(state["last_scan"])
        self.assertIsNone(state["scan_error"])

    def test_result_only_current_for_same_url(self):
        result = {"url": "https://example.com"}
        self.assertTrue(ui.scan_result_is_current(result, "https://example.com"))
        self.assertTrue(ui.scan_result_is_current(result, " https://example.com "))
        self.assertFalse(ui.scan_result_is_current(result, "https://other.example"))
        self.assertFalse(ui.scan_result_is_current(result, ""))
        self.assertFalse(ui.scan_result_is_current(None, "https://example.com"))


class TestScannerHtmlBuilders(unittest.TestCase):
    def test_model_card_and_unavailable_card(self):
        card = ui.model_card_html(
            "Random Forest", "Primary model", "phishing",
            {"phishing": 0.91, "benign": 0.06, "malware": 0.02,
             "defacement": 0.01})
        self.assertIn("Phishing", card)
        self.assertIn("91.0%", card)
        missing = ui.model_card_html(
            "Random Forest", "Primary model", None, None,
            unavailable_reason="Train it first.")
        self.assertIn("Unavailable", missing)
        self.assertIn("Train it first.", missing)

    def test_hybrid_banner_escapes_and_flags_conflict(self):
        banner = ui.hybrid_banner_html(
            ui.HYBRID_POTENTIAL_THREAT, "danger",
            "<script>headline</script>", "ML benign, VT malicious.",
            conflict=True)
        self.assertNotIn("<script>", banner)
        self.assertIn("Potential Threat Detected", banner)
        self.assertIn("disagree", banner)

    def test_feature_rows_all_nineteen(self):
        features = {name: 1 for name in ui.FEATURE_ORDER}
        rows = ui.feature_rows(features)
        self.assertEqual(len(rows), 19)
        labels = [label for label, _value in rows]
        self.assertIn("URL length", labels)
        self.assertIn("Suspicious word count", labels)
        values = dict(rows)
        self.assertEqual(values["Digit in hostname"], "Yes")
        self.assertEqual(values["IP address hostname"], "Yes")

    def test_scanner_page_title(self):
        self.assertEqual(ui.PAGE_TITLES["scanner"][0], "URL Threat Scanner")
        self.assertIn("VirusTotal", ui.PAGE_TITLES["scanner"][1])


if __name__ == "__main__":
    unittest.main()
