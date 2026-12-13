"""Phase 4 persistent scan-history storage tests (stdlib unittest).

Every test uses a temporary SQLite database. Records are fixtures shaped
like ui.history_record_from_result output; no live Streamlit, models, or
VirusTotal calls are involved.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import scan_history  # noqa: E402


def record(url="https://secure-login.example.com/verify?token=secret123",
           category="phishing", vt_status="threat_detected",
           hybrid_status="Potential Threat Detected",
           timestamp="2026-12-13T20:15:00+00:00", lr="benign", rf=None):
    rf = rf or category
    vt = None
    if vt_status != "skipped":
        vt = {
            "status": vt_status, "message": "fixture",
            "malicious": 12 if vt_status == "threat_detected" else 0,
            "suspicious": 3, "harmless": 71, "undetected": 4,
            "total_vendors": 90, "last_analysis_date": 1765000000,
            "reputation": -20, "times_submitted": 5,
            "http_status": 200, "from_cache": False,
        }
    return {
        "timestamp": timestamp,
        "url": url,
        "category": category,
        "primary_model": "Random Forest",
        "vt_status": vt_status,
        "vt": vt,
        "vt_enabled": vt_status != "skipped",
        "hybrid_status": hybrid_status,
        "hybrid_level": "danger",
        "hybrid": {"headline": "Threat", "explanation": "Because.",
                   "conflict": False},
        "ml_predictions": {
            "Random Forest": {"category": rf,
                              "probabilities": {rf: 0.9, "benign": 0.1}},
            "Logistic Regression": {"category": lr,
                                    "probabilities": {lr: 0.6}},
        },
        "agreement": {"status": "disagree", "message": "They disagree."},
        "features": {"url_length": 42, "hostname_entropy": 2.5},
    }


class StorageTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "data", "scan_history.db")

    def tearDown(self):
        self.tmp.cleanup()

    def seed(self):
        ids = []
        ids.append(scan_history.add_scan(record(
            url="https://www.wikipedia.org/", category="benign",
            vt_status="no_known_threat",
            hybrid_status="No Known Threat Found",
            timestamp="2026-12-10T09:00:00+00:00", lr="benign"), self.db))
        ids.append(scan_history.add_scan(record(), self.db))
        ids.append(scan_history.add_scan(record(
            url="http://example.com/deface/update.html",
            category="defacement", vt_status="suspicious",
            hybrid_status="Suspicious Activity",
            timestamp="2026-12-12T10:00:00+00:00", lr="defacement"), self.db))
        ids.append(scan_history.add_scan(record(
            url="https://downloads.example.net/free-update.exe",
            category="malware", vt_status="api_unavailable",
            hybrid_status="API Unavailable",
            timestamp="2026-12-13T21:00:00+00:00", lr="malware"), self.db))
        return ids


class EmptyAndRecordTests(StorageTestCase):
    def test_empty_history(self):
        self.assertEqual(scan_history.list_scans(self.db), [])
        summary = scan_history.summary(self.db)
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["threats_detected"], 0)
        self.assertEqual(summary["suspicious_or_inconclusive"], 0)

    def test_record_and_retrieve_full_detail(self):
        scan_id = scan_history.add_scan(record(), self.db)
        self.assertEqual(scan_id, 1)
        stored = scan_history.get_scan(scan_id, self.db)
        self.assertEqual(stored["url"],
                         "https://secure-login.example.com/verify?token=secret123")
        self.assertEqual(stored["category"], "phishing")
        self.assertEqual(stored["logistic_regression_prediction"], "benign")
        self.assertEqual(stored["random_forest_prediction"], "phishing")
        self.assertEqual(
            stored["ml_predictions"]["Random Forest"]["probabilities"]["phishing"],
            0.9)
        self.assertEqual(stored["vt"]["malicious"], 12)
        self.assertEqual(stored["vt"]["total_vendors"], 90)
        self.assertEqual(stored["hybrid"]["explanation"], "Because.")
        self.assertEqual(stored["features"]["url_length"], 42)
        self.assertNotIn("api_key", str(stored).lower())

    def test_multiple_records_unique_ids(self):
        ids = self.seed()
        self.assertEqual(ids, [1, 2, 3, 4])
        self.assertEqual(len(scan_history.list_scans(self.db)), 4)

    def test_persistence_across_reconnect_simulated_restart(self):
        scan_history.add_scan(record(), self.db)
        # A fresh connection (new process equivalent) sees the record.
        rows = scan_history.list_scans(self.db)
        self.assertEqual(len(rows), 1)
        raw = sqlite3.connect(self.db)
        try:
            count = raw.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
        finally:
            raw.close()
        self.assertEqual(count, 1)

    def test_virustotal_unavailable_record_preserved(self):
        scan_history.add_scan(record(
            vt_status="api_unavailable", hybrid_status="API Unavailable"),
            self.db)
        stored = scan_history.list_scans(self.db)[0]
        self.assertEqual(stored["vt_status"], "api_unavailable")
        self.assertEqual(stored["hybrid_status"], "API Unavailable")

    def test_skipped_vt_counts_stay_null_not_zero(self):
        scan_history.add_scan(record(vt_status="skipped",
                                     hybrid_status="Inconclusive"), self.db)
        stored = scan_history.list_scans(self.db)[0]
        self.assertEqual(stored["vt_status"], "skipped")
        self.assertIsNone(stored["vt"])

    def test_legacy_timestamp_normalised_to_iso(self):
        scan_history.add_scan(record(timestamp="2026-12-13 20:15 UTC"),
                              self.db)
        stored = scan_history.list_scans(self.db)[0]
        self.assertEqual(stored["timestamp"], "2026-12-13T20:15:00+00:00")


class SearchFilterSortTests(StorageTestCase):
    def setUp(self):
        super().setUp()
        self.ids = self.seed()

    def test_search_by_url_id_and_category(self):
        by_url = scan_history.list_scans(self.db, search="WIKIPEDIA")
        self.assertEqual([r["id"] for r in by_url], [self.ids[0]])
        by_id = scan_history.list_scans(self.db, search=str(self.ids[1]))
        self.assertIn(self.ids[1], [r["id"] for r in by_id])
        by_category = scan_history.list_scans(self.db, search="malware")
        self.assertEqual([r["category"] for r in by_category], ["malware"])

    def test_category_filter(self):
        rows = scan_history.list_scans(self.db, category="Phishing")
        self.assertEqual([r["category"] for r in rows], ["phishing"])

    def test_threat_status_filters(self):
        threat = scan_history.list_scans(
            self.db, threat_status="Threat Detected")
        self.assertEqual([r["category"] for r in threat], ["phishing"])
        suspicious = scan_history.list_scans(
            self.db, threat_status="Suspicious")
        self.assertEqual([r["category"] for r in suspicious], ["defacement"])
        clean = scan_history.list_scans(
            self.db, threat_status="No Known Threat Found")
        self.assertEqual([r["category"] for r in clean], ["benign"])
        unavailable = scan_history.list_scans(
            self.db, threat_status="API Unavailable")
        self.assertEqual([r["category"] for r in unavailable], ["malware"])
        self.assertEqual(scan_history.list_scans(
            self.db, threat_status="Inconclusive"), [])

    def test_date_filters_and_custom_range(self):
        start, end, error = scan_history.date_range_bounds(
            "Custom Range", custom_start=date(2026, 12, 12),
            custom_end=date(2026, 12, 13))
        self.assertIsNone(error)
        rows = scan_history.list_scans(self.db, date_from=start, date_to=end)
        self.assertEqual(len(rows), 3)  # 12th + both 13th records
        today = date(2026, 12, 13)
        start, end, _ = scan_history.date_range_bounds("Today", today=today)
        self.assertEqual(len(scan_history.list_scans(
            self.db, date_from=start, date_to=end)), 2)
        start, end, _ = scan_history.date_range_bounds(
            "Last 7 Days", today=today)
        self.assertEqual(len(scan_history.list_scans(
            self.db, date_from=start, date_to=end)), 4)
        start, end, _ = scan_history.date_range_bounds(
            "Last 30 Days", today=today)
        self.assertEqual(len(scan_history.list_scans(
            self.db, date_from=start, date_to=end)), 4)

    def test_invalid_date_range(self):
        _s, _e, error = scan_history.date_range_bounds(
            "Custom Range", custom_start=date(2026, 12, 13),
            custom_end=date(2026, 12, 12))
        self.assertIn("Invalid date range", error)
        with self.assertRaises(ValueError):
            scan_history.list_scans(
                self.db,
                date_from=datetime(2026, 12, 13, tzinfo=timezone.utc),
                date_to=datetime(2026, 12, 12, tzinfo=timezone.utc))

    def test_all_four_sortings(self):
        newest = [r["id"] for r in scan_history.list_scans(
            self.db, sort="Newest First")]
        self.assertEqual(newest, [4, 2, 3, 1])
        oldest = [r["id"] for r in scan_history.list_scans(
            self.db, sort="Oldest First")]
        self.assertEqual(oldest, [1, 3, 2, 4])
        highest = [r["id"] for r in scan_history.list_scans(
            self.db, sort="Highest Threat Priority")]
        # Potential threat, suspicious, API unavailable, no known threat.
        self.assertEqual(highest, [2, 3, 4, 1])
        lowest = [r["id"] for r in scan_history.list_scans(
            self.db, sort="Lowest Threat Priority")]
        self.assertEqual(lowest, [1, 4, 3, 2])

    def test_filters_combine(self):
        rows = scan_history.list_scans(
            self.db, search="example", category="Malware",
            threat_status="API Unavailable")
        self.assertEqual(len(rows), 1)
        self.assertEqual(scan_history.list_scans(
            self.db, search="example", category="Benign"), [])

    def test_sql_injection_input_treated_as_data(self):
        rows = scan_history.list_scans(
            self.db, search="'; DROP TABLE scans; --")
        self.assertEqual(rows, [])
        rows = scan_history.list_scans(self.db, search="%")
        self.assertEqual(rows, [])  # wildcard escaped, matched literally
        self.assertEqual(len(scan_history.list_scans(self.db)), 4)
        evil_id = scan_history.add_scan(record(
            url="https://example.com/'); DROP TABLE scans; --"), self.db)
        self.assertEqual(scan_history.get_scan(evil_id, self.db)["url"],
                         "https://example.com/'); DROP TABLE scans; --")
        self.assertFalse(scan_history.delete_scan("1 OR 1=1", self.db))
        self.assertEqual(len(scan_history.list_scans(self.db)), 5)


class DeleteClearSummaryTests(StorageTestCase):
    def setUp(self):
        super().setUp()
        self.ids = self.seed()

    def test_delete_individual_record(self):
        self.assertTrue(scan_history.delete_scan(self.ids[1], self.db))
        self.assertIsNone(scan_history.get_scan(self.ids[1], self.db))
        self.assertFalse(scan_history.delete_scan(self.ids[1], self.db))
        self.assertEqual(len(scan_history.list_scans(self.db)), 3)

    def test_clear_history_reports_count(self):
        self.assertEqual(scan_history.clear_history(self.db), 4)
        self.assertEqual(scan_history.list_scans(self.db), [])
        self.assertEqual(scan_history.clear_history(self.db), 0)

    def test_summary_card_counts(self):
        summary = scan_history.summary(self.db)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["benign"], 1)
        self.assertEqual(summary["threats_detected"], 1)
        self.assertEqual(summary["suspicious_or_inconclusive"], 1)
        self.assertEqual(summary["phishing"], 1)
        self.assertEqual(summary["malware"], 1)
        self.assertEqual(summary["defacement"], 1)

    def test_recent_scans_newest_first(self):
        recent = scan_history.recent_scans(limit=2, db_path=self.db)
        self.assertEqual([r["id"] for r in recent], [4, 2])


class StorageFailureTests(unittest.TestCase):
    def test_unwritable_path_raises_scan_history_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = os.path.join(tmp, "blocker")
            with open(blocker, "w", encoding="utf-8") as handle:
                handle.write("not a directory")
            bad_path = os.path.join(blocker, "scan_history.db")
            with self.assertRaises(scan_history.ScanHistoryError):
                scan_history.list_scans(bad_path)
            with self.assertRaises(scan_history.ScanHistoryError):
                scan_history.add_scan(record(), bad_path)

    def test_record_without_url_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(scan_history.ScanHistoryError):
                scan_history.add_scan({"url": ""},
                                      os.path.join(tmp, "h.db"))


if __name__ == "__main__":
    unittest.main()
