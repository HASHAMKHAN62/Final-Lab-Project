"""Tests for URL canonicalisation, feature extraction, and input validation.

Run from the Smart_Phishing_URL_Detector directory:
    python -m unittest discover -s tests
or from the repository root:
    python -m unittest discover -s Smart_Phishing_URL_Detector/tests -t Smart_Phishing_URL_Detector
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import (  # noqa: E402
    FEATURE_NAMES,
    canonicalise_url,
    extract_url_features,
    feature_vector,
    validate_url,
)


class CanonicalisationTests(unittest.TestCase):
    def test_https_and_bare_form_differ_only_in_is_https(self):
        with_scheme = extract_url_features("https://www.wikipedia.org/")
        bare = extract_url_features("www.wikipedia.org/")
        for name in FEATURE_NAMES:
            if name == "is_https":
                self.assertEqual(with_scheme[name], 1)
                self.assertEqual(bare[name], 0)
            else:
                self.assertEqual(with_scheme[name], bare[name], name)

    def test_http_and_bare_form_are_identical(self):
        self.assertEqual(
            extract_url_features("http://example.com/login"),
            extract_url_features("example.com/login"),
        )

    def test_example_org_scheme_does_not_change_counts(self):
        # Regression test for the train/serve skew that classified
        # https://www.example.org/index.html as phishing/malware: the scheme
        # must not add length, slashes, or special characters.
        with_scheme = extract_url_features("https://www.example.org/index.html")
        bare = extract_url_features("www.example.org/index.html")
        for name in ("url_length", "num_slashes", "num_special_chars", "num_dots"):
            self.assertEqual(with_scheme[name], bare[name], name)

    def test_protocol_relative_url(self):
        self.assertEqual(canonicalise_url("//example.com/login"), ("example.com/login", 0))

    def test_canonicalise_empty_and_none(self):
        self.assertEqual(canonicalise_url(""), ("", 0))
        self.assertEqual(canonicalise_url(None), ("", 0))

    def test_feature_vector_shape_and_types(self):
        vector = feature_vector("https://secure-paypal-login.example.com/verify-account")
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertTrue(all(isinstance(value, int) for value in vector))

    def test_empty_input_features_are_zero(self):
        self.assertTrue(all(value == 0 for value in feature_vector("")))

    def test_malformed_input_does_not_crash_feature_extraction(self):
        # Training data may contain malformed rows; extraction stays tolerant
        # even though validate_url rejects such input in the app.
        self.assertEqual(len(feature_vector("http://[broken")), len(FEATURE_NAMES))

    def test_ip_hostname_and_suspicious_words(self):
        features = extract_url_features("http://192.168.1.50/login")
        self.assertEqual(features["has_ip_address"], 1)
        self.assertGreaterEqual(features["suspicious_word_count"], 1)

    def test_at_symbol_in_userinfo(self):
        features = extract_url_features("https://example.com@evil.example.net/login")
        self.assertEqual(features["has_at_symbol"], 1)


class ValidateUrlTests(unittest.TestCase):
    def assertValid(self, url):
        is_valid, message = validate_url(url)
        self.assertTrue(is_valid, f"{url!r} should be valid: {message}")

    def assertInvalid(self, url):
        is_valid, message = validate_url(url)
        self.assertFalse(is_valid, f"{url!r} should be rejected")
        self.assertTrue(message, "rejection must explain why")

    def test_accepts_full_urls_and_bare_domains(self):
        for url in (
            "https://www.wikipedia.org/",
            "http://example.com/deface/update.html",
            "example.com/login",
            "www.example.org/index.html",
            "sub.domain.example.co.uk/path?x=1#frag",
            "example.com:8080/login",
            "localhost:8501",
            "https://example.com@evil.example.net/login",
            "https://xn--pypal-4ve.example.com/login",
        ):
            self.assertValid(url)

    def test_accepts_ip_hosts(self):
        self.assertValid("http://192.168.1.50/login")
        self.assertValid("192.168.1.50/login")
        self.assertValid("http://[2001:db8::1]/login")

    def test_rejects_empty_and_whitespace(self):
        for url in ("", "   ", None, "not a url", "https://exa mple.com", "example .com"):
            self.assertInvalid(url)

    def test_rejects_non_http_schemes(self):
        for url in (
            "javascript:alert(1)",
            "data:text/html;base64,SGVsbG8=",
            "ftp://example.com/file",
            "ftp:example.com",
            "mailto:someone@example.com",
            "file:///etc/passwd",
        ):
            self.assertInvalid(url)

    def test_rejects_malformed_urls(self):
        for url in (
            "http://[broken",
            "https://",
            "http://example.com:99999/login",
            "example",
            "https://.example.com/",
            "https://exa_mple.com/",
            "https://example..com/",
        ):
            self.assertInvalid(url)


class IllustrativeSummaryTests(unittest.TestCase):
    def test_match_summary_counts(self):
        try:
            from train_models import illustrative_match_summary
        except ImportError:
            self.skipTest("training dependencies (pandas/scikit-learn) not installed")
        metrics = {
            "disk_loaded_predictions": {
                "Random Forest": [{"matches": True}, {"matches": False}],
                "Logistic Regression": [{"matches": False}],
            }
        }
        self.assertEqual(
            illustrative_match_summary(metrics),
            {"Random Forest": (1, 2), "Logistic Regression": (0, 1)},
        )
        self.assertEqual(illustrative_match_summary({}), {})


if __name__ == "__main__":
    unittest.main()
