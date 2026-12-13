"""Phase 4 Scan History helper tests (stdlib unittest, no Streamlit).

Records persist in SQLite (scan_history.py, tested separately); these
tests exercise the pure helpers in ui.py with fixture records shaped
like the stored ones, plus legacy records with summary fields only.
"""

import csv
import io
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ui  # noqa: E402


def full_record(url="https://secure-login.example.com/verify",
                category="phishing", vt_status="threat_detected",
                timestamp="2026-12-13 20:15 UTC"):
    return {
        "timestamp": timestamp,
        "url": url,
        "category": category,
        "primary_model": "Random Forest",
        "virustotal": ui.vt_status_label(vt_status),
        "vt_status": vt_status,
        "vt": {
            "status": vt_status, "message": "fixture",
            "malicious": 12, "suspicious": 3, "harmless": 71,
            "undetected": 4, "total_vendors": 90,
            "last_analysis_date": 1765000000, "reputation": -20,
            "times_submitted": 5, "http_status": 200, "from_cache": False,
        },
        "vt_enabled": vt_status != "skipped",
        "hybrid_status": "Potential Threat Detected",
        "hybrid_level": "danger",
        "hybrid": {"headline": "Threat", "explanation": "Because.",
                   "conflict": False},
        "ml_predictions": {
            "Random Forest": {"category": category,
                              "probabilities": {"phishing": 0.9}},
            "Logistic Regression": {"category": "benign",
                                    "probabilities": {"benign": 0.6}},
        },
        "agreement": {"status": "disagree", "message": "They disagree."},
        "features": {"url_length": 42, "hostname_entropy": 2.5},
    }


def legacy_record(url="https://www.wikipedia.org/", category="benign",
                  label="Unknown (no VirusTotal report)",
                  timestamp="2026-12-13 19:00 UTC"):
    """Pre-Phase-4 record: summary fields only."""
    return {"timestamp": timestamp, "url": url, "category": category,
            "virustotal": label}


HISTORY = [
    legacy_record(),
    full_record(),
    full_record(url="http://example.com/deface/update.html",
                category="defacement", vt_status="no_known_threat",
                timestamp="2026-12-13 20:20 UTC"),
    full_record(url="https://downloads.example.net/free-update.exe",
                category="malware", vt_status="skipped",
                timestamp="2026-12-13 20:25 UTC"),
]


class RecordFromResultTests(unittest.TestCase):
    def test_full_payload_stored_without_secrets(self):
        result = {
            "url": "https://secure-login.example.com/verify",
            "timestamp": "2026-12-13 20:15 UTC",
            "primary_category": "phishing",
            "primary_model": "Random Forest",
            "vt_enabled": True,
            "vt_result": SimpleNamespace(
                status="threat_detected", message="12 vendors",
                malicious=12, suspicious=3, harmless=71, undetected=4,
                total_vendors=90, last_analysis_date=1765000000,
                reputation=-20, times_submitted=5, http_status=200,
                from_cache=True),
            "hybrid": SimpleNamespace(headline="Threat",
                                      explanation="Because.", conflict=False),
            "hybrid_status": {"label": "Potential Threat Detected",
                              "level": "danger"},
            "ml_predictions": {"Random Forest": {"category": "phishing",
                                                 "probabilities": {}}},
            "agreement": {"status": "single", "message": "One model."},
            "features": {"url_length": 42},
        }
        record = ui.history_record_from_result(result)
        self.assertEqual(record["category"], "phishing")
        self.assertEqual(record["virustotal"], "Threat detected")
        self.assertEqual(record["vt"]["malicious"], 12)
        self.assertTrue(record["vt"]["from_cache"])
        self.assertEqual(record["hybrid"]["headline"], "Threat")
        self.assertNotIn("api_key", str(record).lower())

    def test_skipped_vt_record(self):
        record = ui.history_record_from_result({
            "url": "https://example.com", "primary_category": "benign",
            "primary_model": "Random Forest", "vt_enabled": False,
            "vt_result": None, "hybrid": None,
            "hybrid_status": {"label": "Inconclusive", "level": "info"},
            "ml_predictions": {}, "features": {},
        })
        self.assertEqual(record["vt_status"], "skipped")
        self.assertIsNone(record["vt"])
        self.assertEqual(record["virustotal"], "Skipped")


class FilterHistoryTests(unittest.TestCase):
    def test_newest_first_default(self):
        urls = [r["url"] for r in ui.filter_history(HISTORY)]
        self.assertEqual(urls[0], HISTORY[-1]["url"])
        self.assertEqual(urls[-1], HISTORY[0]["url"])

    def test_oldest_first(self):
        urls = [r["url"] for r in ui.filter_history(
            HISTORY, sort="Oldest first")]
        self.assertEqual(urls, [r["url"] for r in HISTORY])

    def test_search_case_insensitive_substring(self):
        matches = ui.filter_history(HISTORY, search="WIKIPEDIA")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["category"], "benign")

    def test_category_filter(self):
        matches = ui.filter_history(HISTORY, category="Phishing")
        self.assertEqual([r["category"] for r in matches], ["phishing"])

    def test_vt_filter_by_label_and_value(self):
        by_label = ui.filter_history(HISTORY, vt_status="Threat detected")
        by_value = ui.filter_history(HISTORY, vt_status="threat_detected")
        self.assertEqual(len(by_label), 1)
        self.assertEqual(by_label, by_value)

    def test_legacy_label_normalised_for_filtering(self):
        matches = ui.filter_history(HISTORY, vt_status="Unknown")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["url"], "https://www.wikipedia.org/")

    def test_filters_combine(self):
        self.assertEqual(len(ui.filter_history(
            HISTORY, search="example", category="Malware",
            vt_status="Skipped")), 1)
        self.assertEqual(ui.filter_history(
            HISTORY, search="example", category="Benign"), [])

    def test_empty_history(self):
        self.assertEqual(ui.filter_history([], search="x"), [])
        self.assertEqual(ui.filter_history(None), [])


class SummaryTests(unittest.TestCase):
    def test_counts_and_vt_threats(self):
        summary = ui.history_summary(HISTORY)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["benign"], 1)
        self.assertEqual(summary["phishing"], 1)
        self.assertEqual(summary["malware"], 1)
        self.assertEqual(summary["defacement"], 1)
        self.assertEqual(summary["vt_threats"], 1)
        # unknown + threat + no-known-threat were checked; skipped was not.
        self.assertEqual(summary["vt_checked"], 3)
        # Fixture hybrid_status defaults to Potential Threat Detected
        # for the three full records.
        self.assertEqual(summary["threats_detected"], 3)
        self.assertEqual(summary["suspicious_or_inconclusive"], 0)

    def test_empty_summary(self):
        summary = ui.history_summary([])
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["vt_threats"], 0)


class FormattingTests(unittest.TestCase):
    def test_truncate_long_url_keeps_tail(self):
        url = "https://secure-login.example.com/" + "a" * 80 + "/verify"
        truncated = ui.truncate_url(url, 64)
        self.assertLessEqual(len(truncated), 64)
        self.assertIn("…", truncated)
        self.assertTrue(truncated.endswith("/verify"))

    def test_short_url_unchanged(self):
        self.assertEqual(ui.truncate_url("https://example.com"),
                         "https://example.com")

    def test_timestamp_formatting(self):
        self.assertEqual(
            ui.format_history_timestamp("2026-12-13 20:15 UTC"),
            "13 Dec 2026, 20:15 UTC")
        self.assertEqual(ui.format_history_timestamp(""), "—")
        self.assertEqual(ui.format_history_timestamp("whenever"), "whenever")


class CsvExportTests(unittest.TestCase):
    def test_csv_content(self):
        rows = list(csv.DictReader(io.StringIO(ui.history_csv(HISTORY))))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["predicted_category"], "Phishing")
        self.assertEqual(rows[1]["virustotal_status"], "Threat detected")
        self.assertEqual(rows[1]["vt_malicious"], "12")
        self.assertEqual(rows[1]["vt_total_vendors"], "90")
        self.assertEqual(rows[0]["vt_malicious"], "")  # legacy: not recorded

    def test_csv_formula_injection_escaped(self):
        evil = [full_record(url="=cmd|' /C calc'!A0")]
        text = ui.history_csv(evil)
        self.assertIn("'=cmd", text)

    def test_csv_empty_history_header_only(self):
        lines = ui.history_csv([]).strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("scan_id,timestamp,url,predicted_category", lines[0])


class DetailTests(unittest.TestCase):
    def test_full_record_detail(self):
        detail = ui.history_detail(full_record())
        self.assertEqual(detail["missing"], [])
        self.assertEqual(detail["vt"]["malicious"], 12)
        self.assertIn("Random Forest", detail["ml_predictions"])

    def test_legacy_record_reports_missing_sections(self):
        detail = ui.history_detail(legacy_record())
        self.assertIn("Machine learning predictions", detail["missing"])
        self.assertIn("VirusTotal counts", detail["missing"])
        self.assertIn("Hybrid assessment", detail["missing"])
        self.assertIn("Extracted URL features", detail["missing"])
        self.assertEqual(detail["record"]["vt_status"], "unknown")

    def test_row_html_escapes_url(self):
        row = ui.history_row_html(
            full_record(url='https://example.com/"><script>alert(1)</script>'))
        self.assertNotIn("<script>", row)
        self.assertIn("&lt;script&gt;", row)
        self.assertIn("Threat detected", row)


class FullSpecHistoryTests(unittest.TestCase):
    """Phase 4 full spec: masking, search fields, threat/date/priority."""

    def records(self):
        rows = []
        for index, entry in enumerate(HISTORY, start=1):
            row = dict(entry)
            row["id"] = index
            rows.append(row)
        rows[2]["hybrid_status"] = "Suspicious Activity"
        rows[3]["hybrid_status"] = "API Unavailable"
        rows[3]["vt_status"] = "api_unavailable"
        return rows

    def test_query_parameters_masked_in_previews(self):
        url = "https://example.com/login?token=abc123&next=/home#frag"
        masked = ui.mask_url_query(url)
        self.assertEqual(
            masked, "https://example.com/login?token=***&next=***#***")
        self.assertNotIn("abc123", masked)
        self.assertEqual(ui.mask_url_query("https://example.com/plain"),
                         "https://example.com/plain")
        row = ui.history_row_html(full_record(url=url))
        self.assertNotIn("abc123", row)
        table = ui.history_table_html([full_record(url=url)])
        self.assertNotIn("abc123", table)
        # Full URL remains in the user-initiated CSV export.
        self.assertIn("abc123", ui.history_csv([full_record(url=url)]))

    def test_search_by_scan_id_and_category(self):
        rows = self.records()
        self.assertEqual(
            [r["scan_id"] for r in ui.filter_history(rows, search="3")], [3])
        self.assertEqual(
            [r["category"] for r in ui.filter_history(rows, search="malware")],
            ["malware"])

    def test_threat_status_filter(self):
        rows = self.records()
        self.assertEqual(len(ui.filter_history(
            rows, threat_status="Threat Detected")), 1)
        self.assertEqual(len(ui.filter_history(
            rows, threat_status="API Unavailable")), 1)
        self.assertEqual(len(ui.filter_history(
            rows, threat_status="No Known Threat Found")), 0)

    def test_date_filter_and_invalid_custom_range(self):
        from datetime import date
        rows = self.records()
        start, end, error = ui.history_date_range_bounds(
            "Today", today=date(2026, 12, 13))
        self.assertIsNone(error)
        self.assertEqual(len(ui.filter_history(
            rows, date_from=start, date_to=end)), 4)
        start, end, error = ui.history_date_range_bounds(
            "Custom Range", custom_start=date(2026, 12, 14),
            custom_end=date(2026, 12, 13))
        self.assertIn("Invalid date range", error)

    def test_threat_priority_sorting(self):
        rows = self.records()
        highest = [r["scan_id"] for r in ui.filter_history(
            rows, sort="Highest Threat Priority")]
        self.assertEqual(highest[0], 2)   # Potential Threat Detected
        self.assertEqual(highest[-1], 1)  # legacy, no overall assessment
        lowest = [r["scan_id"] for r in ui.filter_history(
            rows, sort="Lowest Threat Priority")]
        self.assertEqual(lowest[0], 1)
        self.assertEqual(lowest[-1], 2)

    def test_table_has_spec_columns_and_badges(self):
        table = ui.history_table_html(self.records())
        for heading in ("Scan ID", "Scanned URL", "Date and Time",
                        "ML Predicted Category",
                        "Logistic Regression Result",
                        "Random Forest Result", "VirusTotal Status",
                        "Overall Assessment", "Action"):
            self.assertIn(heading, table)
        self.assertIn("#2", table)
        self.assertIn("Inspect", table)

    def test_csv_includes_ids_and_model_results(self):
        rows = list(csv.DictReader(io.StringIO(
            ui.history_csv(self.records()))))
        self.assertEqual(rows[0]["scan_id"], "1")
        self.assertEqual(rows[1]["logistic_regression_prediction"], "Benign")
        self.assertEqual(rows[1]["random_forest_prediction"], "Phishing")
        self.assertEqual(rows[1]["overall_assessment"],
                         "Potential Threat Detected")


if __name__ == "__main__":
    unittest.main()
