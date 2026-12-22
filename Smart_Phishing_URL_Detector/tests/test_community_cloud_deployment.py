"""Streamlit Community Cloud preparation tests.

Covers per-session scan-history isolation (public deployment), the
model-artifact download module (mocked HTTP only -- no live calls, no
real keys/URLs), deployment-flag parsing, and the root deployment
files. Local (session_id=None) behaviour must stay exactly as before.
"""

import hashlib
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
REPO = BASE.parent
sys.path.insert(0, str(BASE))

import model_artifacts  # noqa: E402
import scan_history  # noqa: E402


def record(url, category="benign"):
    return {
        "timestamp": "2026-12-20T10:00:00+00:00",
        "url": url,
        "category": category,
        "primary_model": "Random Forest",
        "vt_status": "skipped",
        "vt": None,
        "hybrid_status": "No Known Threat Found",
        "hybrid_level": "ok",
        "hybrid": {"headline": "h", "explanation": "e", "conflict": False},
        "ml_predictions": {
            "Random Forest": {"category": category,
                              "probabilities": {category: 0.9}}},
        "agreement": {},
        "features": {},
    }


class PerSessionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "scan_history.db")
        self.a1 = scan_history.add_scan(
            record("https://a.example.com/"), self.db, session_id="sess-a")
        self.a2 = scan_history.add_scan(
            record("https://a2.example.com/login", "phishing"),
            self.db, session_id="sess-a")
        self.b1 = scan_history.add_scan(
            record("https://b.example.com/"), self.db, session_id="sess-b")

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_isolated_per_session(self):
        a = scan_history.list_scans(self.db, session_id="sess-a")
        b = scan_history.list_scans(self.db, session_id="sess-b")
        self.assertEqual({r["id"] for r in a}, {self.a1, self.a2})
        self.assertEqual([r["id"] for r in b], [self.b1])
        # Search/filter cannot reach across sessions either.
        self.assertEqual(scan_history.list_scans(
            self.db, search="b.example", session_id="sess-a"), [])
        self.assertEqual(scan_history.list_scans(
            self.db, session_id="sess-nobody"), [])

    def test_get_isolated_per_session(self):
        self.assertIsNotNone(scan_history.get_scan(
            self.a1, self.db, session_id="sess-a"))
        self.assertIsNone(scan_history.get_scan(
            self.a1, self.db, session_id="sess-b"))

    def test_summary_and_recent_isolated_per_session(self):
        summary_a = scan_history.summary(self.db, session_id="sess-a")
        summary_b = scan_history.summary(self.db, session_id="sess-b")
        self.assertEqual(summary_a["total"], 2)
        self.assertEqual(summary_a["phishing"], 1)
        self.assertEqual(summary_b["total"], 1)
        self.assertEqual(summary_b["phishing"], 0)
        recent_a = scan_history.recent_scans(
            limit=5, db_path=self.db, session_id="sess-a")
        self.assertEqual({r["id"] for r in recent_a}, {self.a1, self.a2})

    def test_delete_isolated_per_session(self):
        self.assertFalse(scan_history.delete_scan(
            self.a1, self.db, session_id="sess-b"))
        self.assertIsNotNone(scan_history.get_scan(
            self.a1, self.db, session_id="sess-a"))
        self.assertTrue(scan_history.delete_scan(
            self.a1, self.db, session_id="sess-a"))
        self.assertEqual(len(scan_history.list_scans(
            self.db, session_id="sess-b")), 1)

    def test_clear_isolated_per_session(self):
        removed = scan_history.clear_history(self.db, session_id="sess-a")
        self.assertEqual(removed, 2)
        self.assertEqual(scan_history.list_scans(
            self.db, session_id="sess-a"), [])
        self.assertEqual(len(scan_history.list_scans(
            self.db, session_id="sess-b")), 1)

    def test_local_none_unchanged(self):
        # None = original single-user behaviour: sees and clears all.
        self.assertEqual(len(scan_history.list_scans(self.db)), 3)
        self.assertEqual(scan_history.summary(self.db)["total"], 3)
        self.assertIsNotNone(scan_history.get_scan(self.b1, self.db))
        local_id = scan_history.add_scan(
            record("https://local.example.com/"), self.db)
        self.assertEqual(len(scan_history.list_scans(self.db)), 4)
        # A local (NULL session) row is invisible to any session scope.
        self.assertIsNone(scan_history.get_scan(
            local_id, self.db, session_id="sess-a"))
        self.assertEqual(scan_history.clear_history(self.db), 4)
        self.assertEqual(scan_history.list_scans(self.db), [])

    def test_empty_session_id_rejected_not_unscoped(self):
        with self.assertRaises(scan_history.ScanHistoryError):
            scan_history.list_scans(self.db, session_id="")
        with self.assertRaises(scan_history.ScanHistoryError):
            scan_history.clear_history(self.db, session_id="  ")
        self.assertEqual(len(scan_history.list_scans(self.db)), 3)

    def test_migration_adds_session_column_to_old_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "old.db")
            connection = sqlite3.connect(db)
            # Pre-session schema: current schema minus session_id.
            connection.executescript(scan_history._SCHEMA.replace(
                ",\n    session_id TEXT", ""))
            connection.execute(
                "INSERT INTO scans (url, timestamp) VALUES (?, ?)",
                ("https://old.example.com/", "2026-12-01T00:00:00+00:00"))
            connection.commit()
            connection.close()
            rows = scan_history.list_scans(db)
            self.assertEqual([r["url"] for r in rows],
                             ["https://old.example.com/"])
            scan_id = scan_history.add_scan(
                record("https://new.example.com/"), db, session_id="s1")
            self.assertEqual(
                [r["id"] for r in scan_history.list_scans(
                    db, session_id="s1")], [scan_id])


class FakeResponse:
    def __init__(self, content=b"", status_code=200):
        self.content = content
        self.status_code = status_code

    def iter_content(self, chunk_size=8192):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class ArtifactDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models = Path(self.tmp.name) / "models"
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_get(self, content=b"model-bytes", status_code=200):
        def http_get(url, timeout=None, stream=None):
            self.calls.append((url, timeout, stream))
            return FakeResponse(content, status_code)
        return http_get

    def test_download_ok_atomic_with_checksum(self):
        content = b"model-bytes"
        digest = hashlib.sha256(content).hexdigest()
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["random_forest.joblib"],
            base_url="https://example.invalid/releases/v1/",
            checksums={"random_forest.joblib": digest},
            http_get=self.fake_get(content))
        self.assertEqual(problems, {})
        self.assertEqual(
            (self.models / "random_forest.joblib").read_bytes(), content)
        self.assertFalse(
            (self.models / "random_forest.joblib.part").exists())
        url, timeout, stream = self.calls[0]
        self.assertEqual(
            url, "https://example.invalid/releases/v1/random_forest.joblib")
        self.assertIsNotNone(timeout)
        self.assertTrue(stream)

    def test_existing_artifact_not_downloaded(self):
        self.models.mkdir(parents=True)
        (self.models / "random_forest.joblib").write_bytes(b"local")
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["random_forest.joblib"],
            base_url="https://example.invalid/v1",
            http_get=self.fake_get())
        self.assertEqual(problems, {})
        self.assertEqual(self.calls, [])
        self.assertEqual(
            (self.models / "random_forest.joblib").read_bytes(), b"local")

    def test_stale_existing_artifact_replaced_when_checksum_differs(self):
        # Regression: a stale committed logistic_regression.joblib
        # (11-feature) shadowed the release artifact on the public
        # app, so Logistic Regression was always unavailable there.
        self.models.mkdir(parents=True)
        (self.models / "logistic_regression.joblib").write_bytes(b"stale")
        content = b"fresh-model-bytes"
        digest = hashlib.sha256(content).hexdigest()
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["logistic_regression.joblib"],
            base_url="https://example.invalid/v1",
            checksums={"logistic_regression.joblib": digest},
            http_get=self.fake_get(content))
        self.assertEqual(problems, {})
        self.assertEqual(
            (self.models / "logistic_regression.joblib").read_bytes(),
            content)

    def test_missing_config_makes_no_call_and_no_problem(self):
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["random_forest.joblib"], base_url=None,
            http_get=self.fake_get())
        self.assertEqual(problems, {})
        self.assertEqual(self.calls, [])
        self.assertFalse((self.models / "random_forest.joblib").exists())

    def test_checksum_mismatch_deletes_and_reports(self):
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["random_forest.joblib"],
            base_url="https://example.invalid/v1",
            checksums={"random_forest.joblib": "0" * 64},
            http_get=self.fake_get(b"tampered"))
        self.assertIn("random_forest.joblib", problems)
        self.assertIn("SHA-256 mismatch", problems["random_forest.joblib"])
        self.assertFalse((self.models / "random_forest.joblib").exists())
        self.assertFalse(
            (self.models / "random_forest.joblib.part").exists())

    def test_http_error_reports_and_leaves_no_file(self):
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["improved_pipeline.joblib"],
            base_url="https://example.invalid/v1",
            http_get=self.fake_get(b"not found", status_code=404))
        self.assertIn("improved_pipeline.joblib", problems)
        self.assertIn("404", problems["improved_pipeline.joblib"])
        self.assertFalse(
            (self.models / "improved_pipeline.joblib").exists())
        self.assertFalse(
            (self.models / "improved_pipeline.joblib.part").exists())

    def test_network_exception_reports_and_leaves_no_file(self):
        def boom(url, timeout=None, stream=None):
            raise ConnectionError("offline")
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["logistic_regression.joblib"],
            base_url="https://example.invalid/v1", http_get=boom)
        self.assertIn("logistic_regression.joblib", problems)
        self.assertFalse(
            (self.models / "logistic_regression.joblib").exists())

    def test_invalid_checksum_config_rejected_before_download(self):
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["random_forest.joblib"],
            base_url="https://example.invalid/v1",
            checksums={"random_forest.joblib": "not-a-digest"},
            http_get=self.fake_get())
        self.assertIn("random_forest.joblib", problems)
        self.assertEqual(self.calls, [])

    def test_truncated_checksum_blocks_only_that_artifact(self):
        # Regression: a 63-character configured SHA-256 (one hex digit
        # dropped when copying) silently blocked the improved model's
        # download on the public deployment while the other artifacts,
        # with valid checksums, loaded fine.
        problems = model_artifacts.ensure_model_artifacts(
            self.models, ["improved_pipeline.joblib"],
            base_url="https://example.invalid/v1",
            checksums={"improved_pipeline.joblib": "a" * 63},
            http_get=self.fake_get())
        self.assertIn("improved_pipeline.joblib", problems)
        self.assertIn("64-character", problems["improved_pipeline.joblib"])
        self.assertEqual(self.calls, [])
        self.assertFalse(
            (self.models / "improved_pipeline.joblib").exists())


class DeploymentConfigTests(unittest.TestCase):
    def test_public_flag_env_or_secret(self):
        self.assertFalse(model_artifacts.is_public_deployment({}, {}))
        self.assertTrue(model_artifacts.is_public_deployment(
            {"PHISHGUARD_PUBLIC_DEPLOYMENT": "true"}, {}))
        self.assertTrue(model_artifacts.is_public_deployment(
            {}, {"PUBLIC": True}))
        self.assertTrue(model_artifacts.is_public_deployment(
            {}, {"PUBLIC": "yes"}))
        self.assertFalse(model_artifacts.is_public_deployment(
            {"PHISHGUARD_PUBLIC_DEPLOYMENT": "false"}, {"PUBLIC": False}))

    def test_base_url_and_checksums_env_wins_over_secret(self):
        env = {"MODEL_ARTIFACT_BASE_URL": "https://env.invalid/v1/",
               "MODEL_SHA256_RANDOM_FOREST": "A" * 64}
        secrets = {"MODEL_ARTIFACT_BASE_URL": "https://secret.invalid/v1",
                   "MODEL_SHA256_IMPROVED_PIPELINE": "b" * 64}
        self.assertEqual(
            model_artifacts.artifact_base_url(env, secrets),
            "https://env.invalid/v1")
        self.assertEqual(
            model_artifacts.artifact_base_url({}, secrets),
            "https://secret.invalid/v1")
        self.assertIsNone(model_artifacts.artifact_base_url({}, {}))
        checksums = model_artifacts.artifact_checksums(env, secrets)
        self.assertEqual(checksums["random_forest.joblib"], "a" * 64)
        self.assertEqual(checksums["improved_pipeline.joblib"], "b" * 64)
        self.assertNotIn("logistic_regression.joblib", checksums)

    def test_no_hardcoded_url_or_key_in_module(self):
        source = (BASE / "model_artifacts.py").read_text(encoding="utf-8")
        self.assertNotIn("github.com", source)
        self.assertNotIn("api_key", source.lower())


class RootDeploymentFilesTests(unittest.TestCase):
    def test_root_config_mirrors_app_config(self):
        root = (REPO / ".streamlit" / "config.toml").read_text(
            encoding="utf-8")
        app = (BASE / ".streamlit" / "config.toml").read_text(
            encoding="utf-8")
        self.assertEqual(root, app)

    def test_requirements_identical_and_pinned(self):
        root = (REPO / "requirements.txt").read_text(encoding="utf-8")
        app = (BASE / "requirements.txt").read_text(encoding="utf-8")
        self.assertEqual(root, app)
        for pin in ("numpy==2.5.5", "pandas==3.1.2",
                    "scikit-learn==1.10.0", "matplotlib==3.11.2",
                    "seaborn==0.13.2", "joblib==1.6.0",
                    "streamlit==1.68.0", "requests==2.34.2",
                    "google-genai==3.9.0"):
            self.assertIn(pin, root)

    def test_runtime_txt_python_312(self):
        self.assertEqual(
            (REPO / "runtime.txt").read_text(encoding="utf-8").strip(),
            "python-3.12")

    def test_app_paths_base_dir_relative(self):
        source = (BASE / "app.py").read_text(encoding="utf-8")
        self.assertIn("BASE_DIR = Path(__file__).resolve().parent", source)
        self.assertIn('MODELS_DIR = BASE_DIR / "models"', source)
        history = (BASE / "scan_history.py").read_text(encoding="utf-8")
        self.assertIn('DEFAULT_DB_PATH = BASE_DIR / "data"', history)

    def test_app_wires_session_scope_everywhere(self):
        source = (BASE / "app.py").read_text(encoding="utf-8")
        # record_scan, load_history_records, filtered list, clear, delete
        self.assertGreaterEqual(
            source.count("session_id=history_session_id()"), 5)
        self.assertIn("uuid.uuid4()", source)
        self.assertIn("only your session", source)
        self.assertIn("ensure_model_artifacts", source)

    def test_scanner_surfaces_artifact_problems_when_some_models_load(self):
        # A missing model must show its exact load/download problem even
        # when other models loaded; otherwise a deployment
        # misconfiguration is undiagnosable from the UI.
        source = (BASE / "app.py").read_text(encoding="utf-8")
        self.assertIn("Some model artifacts could not be loaded", source)
        self.assertIn("len(models) < expected_models", source)

    def test_public_mode_skips_comparison_forest_only(self):
        # The Improved primary already contains a Random Forest;
        # loading the separate comparison forest too OOM-killed the
        # free-tier public app. Public: Improved + LR. Local: all.
        files = ["improved_pipeline.joblib", "random_forest.joblib",
                 "logistic_regression.joblib"]
        self.assertEqual(
            model_artifacts.artifacts_for_mode(files, public=True),
            ["improved_pipeline.joblib", "logistic_regression.joblib"])
        self.assertEqual(
            model_artifacts.artifacts_for_mode(files, public=False), files)

    def test_public_scanner_labels_missing_comparison_model(self):
        source = (BASE / "app.py").read_text(encoding="utf-8")
        self.assertIn("not loaded here to fit the free hosting memory",
                      source)
        # Models load lazily on the scanner page, not at startup.
        self.assertIn('if active_page == "scanner":\n'
                      '    models, metrics, problems = load_artifacts()',
                      source)


if __name__ == "__main__":
    unittest.main()
