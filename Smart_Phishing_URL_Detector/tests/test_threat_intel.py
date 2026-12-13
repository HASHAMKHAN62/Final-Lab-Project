"""Tests for the VirusTotal lookup layer. All HTTP is faked; no live calls
and no real API key are used anywhere in this suite.

Run from the Smart_Phishing_URL_Detector directory:
    python -m unittest discover -s tests
"""

import base64
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

import threat_intel  # noqa: E402
from threat_intel import (  # noqa: E402
    lookup_url,
    normalise_url_for_lookup,
    url_identifier,
)

FAKE_KEY = "test-key-not-a-real-credential"


class FakeResponse:
    def __init__(self, status_code, payload=None, json_error=False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("not json")
        return self._payload


def report_payload(malicious=0, suspicious=0, harmless=70, undetected=20):
    return {
        "data": {
            "id": "example",
            "type": "url",
            "attributes": {
                "last_analysis_stats": {
                    "malicious": malicious,
                    "suspicious": suspicious,
                    "harmless": harmless,
                    "undetected": undetected,
                    "timeout": 0,
                },
                "last_analysis_date": 1700000000,
                "reputation": -5,
                "times_submitted": 3,
            },
        }
    }


class UrlIdentifierTests(unittest.TestCase):
    def test_urlsafe_base64_without_padding(self):
        url = "https://example.com/login?next=/home"
        expected = (
            base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
        )
        self.assertEqual(url_identifier(url), expected)
        self.assertNotIn("=", url_identifier(url))
        self.assertNotIn("+", url_identifier(url))
        self.assertNotIn("/", url_identifier(url))

    def test_bare_domain_gets_https_for_lookup(self):
        self.assertEqual(
            normalise_url_for_lookup("example.com/login"),
            "https://example.com/login",
        )
        self.assertEqual(
            normalise_url_for_lookup("http://example.com/"),
            "http://example.com/",
        )


class LookupTests(unittest.TestCase):
    def setUp(self):
        threat_intel.clear_cache()
        # Ensure a developer's real env key can never leak into tests.
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        os.environ.pop("VIRUSTOTAL_API_KEY", None)
        self.addCleanup(env.stop)

    def lookup(self, response=None, side_effect=None, url="https://example.com/"):
        calls = []

        def fake_get(endpoint, headers=None, timeout=None):
            calls.append((endpoint, headers, timeout))
            if side_effect is not None:
                raise side_effect
            return response

        result = lookup_url(url, api_key=FAKE_KEY, http_get=fake_get)
        return result, calls

    def test_threat_detected_and_stats_parsed(self):
        result, calls = self.lookup(
            FakeResponse(200, report_payload(malicious=4, suspicious=1))
        )
        self.assertEqual(result.status, "threat_detected")
        self.assertEqual(result.malicious, 4)
        self.assertEqual(result.suspicious, 1)
        self.assertEqual(result.harmless, 70)
        self.assertEqual(result.undetected, 20)
        self.assertEqual(result.total_vendors, 95)
        self.assertEqual(result.last_analysis_date, 1700000000)
        self.assertEqual(result.reputation, -5)
        self.assertEqual(result.times_submitted, 3)
        # Correct endpoint, header-only key, and a timeout were used.
        endpoint, headers, timeout = calls[0]
        self.assertTrue(endpoint.startswith("https://www.virustotal.com/api/v3/urls/"))
        self.assertEqual(headers["x-apikey"], FAKE_KEY)
        self.assertNotIn(FAKE_KEY, endpoint)
        self.assertEqual(timeout, threat_intel.DEFAULT_TIMEOUT_SECONDS)

    def test_suspicious_only(self):
        result, _ = self.lookup(FakeResponse(200, report_payload(suspicious=2)))
        self.assertEqual(result.status, "suspicious")

    def test_no_known_threat(self):
        result, _ = self.lookup(FakeResponse(200, report_payload()))
        self.assertEqual(result.status, "no_known_threat")

    def test_404_is_unknown_not_safe(self):
        result, _ = self.lookup(FakeResponse(404, {}))
        self.assertEqual(result.status, "unknown")
        self.assertIn("does not mean", result.message)
        self.assertEqual(result.http_status, 404)

    def test_auth_and_permission_errors(self):
        for code in (401, 403):
            threat_intel.clear_cache()
            result, _ = self.lookup(FakeResponse(code, {}))
            self.assertEqual(result.status, "api_unavailable", code)
            self.assertEqual(result.http_status, code)
            self.assertNotIn(FAKE_KEY, result.message)

    def test_rate_limit(self):
        result, _ = self.lookup(FakeResponse(429, {}))
        self.assertEqual(result.status, "api_unavailable")
        self.assertEqual(result.http_status, 429)

    def test_server_error(self):
        result, _ = self.lookup(FakeResponse(500, {}))
        self.assertEqual(result.status, "api_unavailable")
        self.assertEqual(result.http_status, 500)

    def test_timeout(self):
        result, _ = self.lookup(side_effect=requests.Timeout())
        self.assertEqual(result.status, "api_unavailable")

    def test_connection_error(self):
        result, _ = self.lookup(side_effect=requests.ConnectionError())
        self.assertEqual(result.status, "api_unavailable")

    def test_malformed_json(self):
        result, _ = self.lookup(FakeResponse(200, json_error=True))
        self.assertEqual(result.status, "api_unavailable")

    def test_unexpected_shape(self):
        for payload in ({}, {"data": {}}, {"data": {"attributes": {}}}, []):
            threat_intel.clear_cache()
            result, _ = self.lookup(FakeResponse(200, payload))
            self.assertEqual(result.status, "api_unavailable", payload)

    def test_missing_key_makes_no_call(self):
        calls = []

        def fake_get(*args, **kwargs):
            calls.append(args)
            return FakeResponse(200, report_payload())

        result = lookup_url("https://example.com/", api_key=None, http_get=fake_get)
        self.assertEqual(result.status, "not_configured")
        self.assertEqual(calls, [])

    def test_env_key_is_used(self):
        with mock.patch.dict(os.environ, {"VIRUSTOTAL_API_KEY": FAKE_KEY}):
            result, calls = self.lookup(FakeResponse(200, report_payload()))
            # lookup() passes an explicit key; test env resolution directly:
            self.assertEqual(threat_intel.resolve_api_key(), FAKE_KEY)
        self.assertEqual(result.status, "no_known_threat")
        self.assertEqual(len(calls), 1)

    def test_invalid_url_makes_no_call(self):
        for bad in ("", "javascript:alert(1)", "ftp://example.com", "not a url"):
            threat_intel.clear_cache()
            result, calls = self.lookup(
                FakeResponse(200, report_payload()), url=bad
            )
            self.assertEqual(result.status, "invalid_url", bad)
            self.assertEqual(calls, [], bad)

    def test_cache_avoids_second_call(self):
        calls = []

        def fake_get(endpoint, headers=None, timeout=None):
            calls.append(endpoint)
            return FakeResponse(200, report_payload(malicious=1))

        first = lookup_url("https://example.com/", api_key=FAKE_KEY, http_get=fake_get)
        second = lookup_url("https://example.com/", api_key=FAKE_KEY, http_get=fake_get)
        self.assertEqual(len(calls), 1)
        self.assertFalse(first.from_cache)
        self.assertTrue(second.from_cache)
        self.assertEqual(second.status, "threat_detected")

    def test_errors_are_not_cached(self):
        responses = [FakeResponse(429, {}), FakeResponse(200, report_payload())]
        calls = []

        def fake_get(endpoint, headers=None, timeout=None):
            calls.append(endpoint)
            return responses.pop(0)

        first = lookup_url("https://example.com/", api_key=FAKE_KEY, http_get=fake_get)
        second = lookup_url("https://example.com/", api_key=FAKE_KEY, http_get=fake_get)
        self.assertEqual(first.status, "api_unavailable")
        self.assertEqual(second.status, "no_known_threat")
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
