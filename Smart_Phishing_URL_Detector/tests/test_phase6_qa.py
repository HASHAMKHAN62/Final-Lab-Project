"""Phase 6 QA tests: integration invariants across PHISHGUARD AI.

Standard library only. VirusTotal is exercised through faked HTTP
responses (mocked, never live, no real key). Model behaviour is checked
against the recorded metrics.json and feature code because
scikit-learn/pandas/Streamlit may be unavailable in the test
environment; live model/Streamlit checks are listed in QA_REPORT.md.
"""

import ast
import json
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
REPO = BASE.parent
sys.path.insert(0, str(BASE))

import features  # noqa: E402
import ui  # noqa: E402
from hybrid_detector import combine_results  # noqa: E402
from threat_intel import VirusTotalResult, lookup_url  # noqa: E402

CATEGORIES = ["benign", "defacement", "phishing", "malware"]


def ml(*categories):
    names = ["Random Forest", "Logistic Regression"]
    return {names[i]: {"category": c, "probabilities": {c: 0.9}}
            for i, c in enumerate(categories)}


def vt(status, malicious=0, suspicious=0):
    return VirusTotalResult(status=status, message="qa",
                            malicious=malicious, suspicious=suspicious)


class HybridScenarioTests(unittest.TestCase):
    """User Phase 6 scenarios A-H."""

    def test_a_models_agree(self):
        self.assertEqual(
            ui.model_agreement(ml("phishing", "phishing"))["status"], "agree")

    def test_b_models_disagree(self):
        result = ui.model_agreement(ml("benign", "phishing"))
        self.assertEqual(result["status"], "disagree")

    def test_c_ml_benign_vt_malicious_conflict(self):
        result = combine_results(ml("benign", "benign"),
                                 vt("threat_detected", malicious=4))
        self.assertTrue(result.conflict)
        self.assertEqual(result.level, "danger")
        self.assertEqual(
            ui.hybrid_status(ml("benign"), "threat_detected")["label"],
            ui.HYBRID_POTENTIAL_THREAT)

    def test_d_ml_malicious_vt_no_report(self):
        result = combine_results(ml("malware", "phishing"), vt("unknown"))
        self.assertNotEqual(result.level, "ok")
        self.assertIn("does not mean safe", result.explanation)

    def test_e_vt_no_record_is_inconclusive_not_safe(self):
        status = ui.hybrid_status(ml("benign"), "unknown")
        self.assertEqual(status["label"], ui.HYBRID_INCONCLUSIVE)

    def test_f_vt_unavailable(self):
        result = combine_results(ml("benign"), vt("api_unavailable"))
        self.assertNotEqual(result.level, "ok")
        self.assertEqual(
            ui.hybrid_status(ml("benign"), "api_unavailable")["label"],
            ui.HYBRID_API_UNAVAILABLE)

    def test_g_rate_limit_mocked(self):
        class Resp:
            status_code = 429

            def json(self):
                return {}

        result = lookup_url("https://example.com/", api_key="qa-fake-key",
                            http_get=lambda *a, **k: Resp(),
                            use_cache=False)
        self.assertEqual(result.status, "api_unavailable")
        self.assertEqual(result.http_status, 429)

    def test_h_missing_key_mocked_no_call(self):
        def boom(*a, **k):  # must never be called without a key
            raise AssertionError("HTTP called without API key")

        result = lookup_url("https://example.com/", api_key="",
                            http_get=boom, use_cache=False)
        self.assertEqual(result.status, "not_configured")


class NavigationAndThemeTests(unittest.TestCase):
    def test_five_pages_registered(self):
        keys = [k for k, _l, _i in ui.NAV_ITEMS]
        self.assertEqual(
            keys, ["dashboard", "scanner", "analytics", "history", "about"])
        for key in keys:
            self.assertIn(key, ui.PAGE_TITLES)

    def test_palette_exact(self):
        expected = {
            "background": "#080808", "sidebar": "#111111",
            "panel": "#1C1C1C", "card": "#202020", "accent": "#FF321F",
            "accent_secondary": "#FF6548", "text": "#F5F5F5",
            "text_secondary": "#A1A1AA", "border": "#303030",
            "success": "#22C55E", "warning": "#F59E0B", "danger": "#EF4444",
        }
        for name, value in expected.items():
            self.assertEqual(ui.COLORS[name], value, name)

    def test_streamlit_config_tokens_match(self):
        config = (BASE / ".streamlit" / "config.toml").read_text(
            encoding="utf-8")
        for token in ("#FF321F", "#080808", "#111111", "#F5F5F5"):
            self.assertIn(token, config)

    def test_app_routes_all_pages_and_guards_unknown(self):
        source = (BASE / "app.py").read_text(encoding="utf-8")
        for key in ("scanner", "analytics", "history", "about"):
            self.assertIn(f'active_page == "{key}"', source)
        self.assertIn("ui.NAV_ITEMS", source)  # unknown-page guard


class MetricsConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads(
            (BASE / "models" / "metrics.json").read_text(encoding="utf-8"))

    def test_label_map_and_feature_order(self):
        self.assertEqual(self.metrics["label_map"],
                         {"benign": 0, "defacement": 1,
                          "phishing": 2, "malware": 3})
        self.assertEqual(self.metrics["feature_names"],
                         features.FEATURE_NAMES)
        self.assertEqual(len(features.FEATURE_NAMES), 19)

    def test_feature_vector_shape_and_canonicalisation(self):
        bare = features.extract_url_features("example.com/login")
        full = features.extract_url_features("https://example.com/login")
        self.assertEqual(set(bare), set(features.FEATURE_NAMES))
        self.assertNotIn("is_https", features.FEATURE_NAMES)
        for name in features.FEATURE_NAMES:
            self.assertEqual(bare[name], full[name], name)

    def test_evaluation_covers_four_categories(self):
        for model in ("Logistic Regression", "Random Forest"):
            report = self.metrics["evaluation"][model][
                "classification_report"]
            for category in CATEGORIES:
                self.assertIn(category, report)
                for metric in ("precision", "recall", "f1-score"):
                    self.assertIn(metric, report[category])
            cm = self.metrics["evaluation"][model]["confusion_matrix"]
            self.assertEqual(len(cm), 4)
            self.assertTrue(all(len(row) == 4 for row in cm))
            support = sum(report[c]["support"] for c in CATEGORIES)
            self.assertEqual(sum(sum(r) for r in cm), support)

    def test_train_and_test_metrics_distinct_keys(self):
        for model in ("Logistic Regression", "Random Forest"):
            ev = self.metrics["evaluation"][model]
            self.assertIn("train_accuracy", ev)
            self.assertIn("test_accuracy", ev)
            self.assertIn(model, self.metrics["cross_validation"])


class ProjectHygieneTests(unittest.TestCase):
    def test_entry_point_and_modules_exist(self):
        for name in ("app.py", "ui.py", "features.py", "threat_intel.py",
                     "hybrid_detector.py", "scan_history.py",
                     "model_artifacts.py", "train_models.py",
                     "requirements.txt"):
            self.assertTrue((BASE / name).is_file(), name)

    def test_requirements_cover_third_party_imports(self):
        reqs = set()
        for line in (BASE / "requirements.txt").read_text(
                encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                reqs.add(line.split("=")[0].split(">")[0].split("<")[0]
                         .strip().lower())
        import_to_pkg = {
            "streamlit": "streamlit", "pandas": "pandas", "numpy": "numpy",
            "sklearn": "scikit-learn", "matplotlib": "matplotlib",
            "seaborn": "seaborn", "joblib": "joblib",
            "requests": "requests", "google": "google-genai",
        }
        used = set()
        for module in ("app.py", "ui.py", "features.py", "threat_intel.py",
                       "hybrid_detector.py", "scan_history.py",
                       "model_artifacts.py", "train_models.py",
                       "gemini_service.py"):
            tree = ast.parse((BASE / module).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    used.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    used.add(node.module.split(".")[0])
        for imported, package in import_to_pkg.items():
            if imported in used:
                self.assertIn(package, reqs, package)
        # No unused declared dependency.
        for package in reqs:
            self.assertIn(package, set(import_to_pkg.values()))

    def test_gitignore_covers_secrets_db_models(self):
        gitignore = (REPO / ".gitignore").read_text(encoding="utf-8")
        for needle in ("secrets.toml", "scan_history.db", "*.joblib",
                       "__pycache__"):
            self.assertIn(needle, gitignore)

    def test_no_other_threat_providers_in_code(self):
        for module in ("app.py", "ui.py", "threat_intel.py",
                       "hybrid_detector.py"):
            source = (BASE / module).read_text(encoding="utf-8").lower()
            self.assertNotIn("safebrowsing", source, module)
            self.assertNotIn("urlhaus", source, module)

    def test_real_team_no_placeholders(self):
        source = (BASE / "app.py").read_text(encoding="utf-8")
        for name in ("Hasham Khan", "Noor Ullah", "Sameer Ali Khan",
                     "Areej Bashir Khan"):
            self.assertIn(name, source)
        self.assertNotIn("Group Member 1", source)

    def test_readme_required_sections(self):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        for needle in ("PHISHGUARD AI", "kaggle.com/datasets/sid321axn",
                       "streamlit run app.py", "VIRUSTOTAL_API_KEY",
                       "secrets.toml", "QA_REPORT.md", "Limitations",
                       "Hasham Khan", "Noor Ullah", "Sameer Ali Khan",
                       "Areej Bashir Khan", "benign", "defacement",
                       "phishing", "malware", "Random Forest",
                       "Logistic Regression"):
            self.assertIn(needle, readme, needle)

    def test_no_key_like_strings_in_source(self):
        # Long hex strings would look like a pasted API key.
        import re
        for module in ("app.py", "ui.py", "threat_intel.py",
                       "hybrid_detector.py", "scan_history.py",
                       "model_artifacts.py"):
            source = (BASE / module).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\b[0-9a-fA-F]{64}\b", source),
                              module)


if __name__ == "__main__":
    unittest.main()
