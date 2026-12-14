"""Phase 5 (full spec) About Project helper tests (stdlib unittest).

Numbers must come from the metrics dict passed in; missing/malformed
metrics must produce honest "not available" output, never invented
values. Team/instructor/university/dataset facts are exactly as
supplied in the Phase 5 spec; no placeholder text may remain.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ui  # noqa: E402


def fixture_metrics():
    report = {
        "benign": {"precision": 0.96, "recall": 0.97, "f1-score": 0.96,
                   "support": 85616},
        "defacement": {"precision": 0.95, "recall": 0.98,
                       "f1-score": 0.96, "support": 19062},
        "phishing": {"precision": 0.83, "recall": 0.78,
                     "f1-score": 0.80, "support": 18817},
        "malware": {"precision": 0.97, "recall": 0.90,
                    "f1-score": 0.93, "support": 4729},
        "macro avg": {"precision": 0.93, "recall": 0.90,
                      "f1-score": 0.915, "support": 128224},
        "weighted avg": {"precision": 0.94, "recall": 0.94,
                         "f1-score": 0.938, "support": 128224},
    }
    weak = {key: dict(value) for key, value in report.items()}
    weak["phishing"] = {"precision": 0.53, "recall": 0.05,
                        "f1-score": 0.09, "support": 18817}
    weak["macro avg"] = {"precision": 0.71, "recall": 0.57,
                         "f1-score": 0.583, "support": 128224}
    return {
        "dataset": {
            "total_original_records": 651191,
            "final_usable_records": 641119,
            "removed_duplicates": 10072,
            "final_class_distribution": {
                "benign": 428080, "defacement": 95308,
                "phishing": 94086, "malware": 23645,
            },
        },
        "training": {"training_samples": 512895,
                     "testing_samples": 128224},
        "evaluation": {
            "Random Forest": {
                "test_accuracy": 0.9391, "phishing_recall": 0.7790,
                "classification_report": report,
            },
            "Logistic Regression": {
                "test_accuracy": 0.7527, "phishing_recall": 0.0498,
                "classification_report": weak,
            },
        },
    }


class AboutStatsTests(unittest.TestCase):
    def test_stats_derived_from_metrics(self):
        stats = ui.about_stats(fixture_metrics())
        self.assertTrue(stats["metrics_available"])
        self.assertEqual(stats["dataset_size"], 641119)
        self.assertEqual(stats["original_size"], 651191)
        self.assertEqual(stats["duplicates_removed"], 10072)
        self.assertEqual(stats["training_size"], 512895)
        self.assertEqual(stats["test_size"], 128224)
        self.assertEqual(stats["best_model"], "Random Forest")
        self.assertAlmostEqual(stats["accuracy"], 0.9391)
        self.assertAlmostEqual(stats["macro_f1"], 0.915)
        self.assertAlmostEqual(stats["phishing_recall"], 0.7790)
        self.assertAlmostEqual(stats["phishing_precision"], 0.83)
        self.assertEqual(stats["feature_count"], 19)
        self.assertEqual(stats["category_count"], 4)

    def test_missing_metrics_honest_fallback(self):
        for metrics in (None, {}, "junk", {"dataset": "junk"}):
            stats = ui.about_stats(metrics)
            self.assertFalse(stats["metrics_available"])
            self.assertIsNone(stats["accuracy"])
            self.assertIsNone(stats["dataset_size"])
            self.assertEqual(stats["feature_count"], 19)

    def test_hero_shows_real_numbers(self):
        hero = ui.hero_html(ui.about_stats(fixture_metrics()))
        self.assertIn("641,119 cleaned URLs", hero)
        self.assertIn("93.9% accuracy", hero)
        self.assertIn("77.9% phishing recall", hero)
        self.assertIn("COMSATS University Islamabad", hero)

    def test_hero_missing_metrics_says_so(self):
        hero = ui.hero_html(ui.about_stats(None))
        self.assertIn("not available", hero)
        self.assertIn("train_models.py", hero)
        self.assertNotIn("93.9%", hero)


class CategoryAndModelCardTests(unittest.TestCase):
    def test_category_cards_counts_shares_colours(self):
        cards = ui.category_cards_data(fixture_metrics())
        self.assertEqual([c["category"] for c in cards], ui.CATEGORY_ORDER)
        benign = cards[0]
        self.assertEqual(benign["count"], 428080)
        self.assertAlmostEqual(benign["share"], 428080 / 641119)
        self.assertEqual(benign["color"], ui.COLORS["success"])
        self.assertEqual(cards[2]["color"], ui.COLORS["danger"])
        for card in cards:
            self.assertTrue(card["definition"])

    def test_category_cards_without_metrics(self):
        cards = ui.category_cards_data(None)
        self.assertEqual(len(cards), 4)
        self.assertTrue(all(c["count"] is None for c in cards))
        self.assertIn("not available", ui.category_cards_html(cards))

    def test_model_cards_real_metrics_and_roles(self):
        cards = ui.model_cards_data(fixture_metrics())
        self.assertEqual([c["model"] for c in cards],
                         ["Improved (TF-IDF + lexical)", "Random Forest",
                          "Logistic Regression"])
        self.assertEqual(cards[0]["role"], "Primary model")
        self.assertEqual(cards[1]["role"], "Comparison")
        self.assertEqual(cards[2]["role"], "Baseline")
        self.assertFalse(cards[0]["available"])  # not in fixture metrics
        self.assertAlmostEqual(cards[1]["accuracy"], 0.9391)
        self.assertAlmostEqual(cards[2]["phishing_recall"], 0.0498)
        rendered = ui.model_cards_html(cards)
        self.assertIn("Accuracy 93.9%", rendered)
        self.assertIn("Phishing recall 5.0%", rendered)

    def test_model_cards_without_metrics(self):
        cards = ui.model_cards_data(None)
        self.assertTrue(all(not c["available"] for c in cards))
        self.assertIn("not available", ui.model_cards_html(cards))


class AboutContentTests(unittest.TestCase):
    def test_dataset_facts(self):
        facts = dict(ui.dataset_facts(fixture_metrics()))
        self.assertEqual(
            facts["Dataset source"],
            "https://www.kaggle.com/datasets/sid321axn/"
            "malicious-urls-dataset")
        self.assertEqual(facts["Original dataset records"], "651,191")
        self.assertEqual(facts["Processed records (after cleaning)"],
                         "641,119")
        self.assertEqual(facts["Duplicate URLs removed"], "10,072")
        self.assertIn("18.1 to 1", facts["Class imbalance"])
        self.assertIn("malicious_phish.csv", facts["Source file"])
        # Original columns (2) kept distinct from extracted features (19).
        self.assertIn("2 (url, type)", facts["Dataset columns"])
        self.assertIn("19 lexical features",
                      facts["Extracted ML features"])
        rendered = ui.dataset_facts_html(ui.dataset_facts(fixture_metrics()))
        self.assertIn('href="https://www.kaggle.com/datasets/'
                      'sid321axn/malicious-urls-dataset"', rendered)

    def test_dataset_facts_missing_metrics(self):
        facts = dict(ui.dataset_facts(None))
        self.assertEqual(facts["Processed records (after cleaning)"],
                         "Not available")
        self.assertNotIn("Class imbalance", facts)
        # Source link is a supplied fact, shown even without metrics.
        self.assertIn("kaggle.com", facts["Dataset source"])

    def test_architecture_steps_flow(self):
        titles = [step[1] for step in ui.ARCHITECTURE_STEPS]
        self.assertEqual(titles, [
            "URL submission", "URL validation", "Feature extraction",
            "Logistic Regression", "Improved TF-IDF + lexical",
            "Random Forest", "VirusTotal lookup",
            "Hybrid assessment", "Results display",
            "Scan history storage"])
        layers = {step[3] for step in ui.ARCHITECTURE_STEPS}
        self.assertTrue({"Local ML", "External service",
                         "Hybrid assessment", "Frontend",
                         "Persistent storage"} <= layers)
        rendered = ui.architecture_html() + ui.architecture_layers_html()
        for title in titles:
            self.assertIn(title, rendered)
        self.assertIn("SQLite", rendered)
        self.assertIn("scan_history.py", rendered)
        for forbidden in ("Safe Browsing", "URLhaus"):
            self.assertNotIn(forbidden, rendered)
        self.assertIn("scan_history.py", dict(ui.MODULE_MAP))

    def test_page_title_and_hero_labels(self):
        title, subtitle = ui.PAGE_TITLES["about"]
        self.assertEqual(title, "ABOUT PHISHGUARD AI")
        self.assertIn("machine learning methodology", subtitle)
        hero = ui.hero_html(ui.about_stats(fixture_metrics()))
        self.assertIn("Artificial Intelligence Project", hero)
        self.assertIn("Hybrid detection architecture", hero)
        self.assertIn("Smart Phishing URL Detection and Threat "
                      "Intelligence", hero)

    def test_objectives_six_and_workflow_eight(self):
        self.assertEqual(len(ui.PROJECT_OBJECTIVES), 6)
        rendered = ui.objectives_html()
        for phrase in ("Detect suspicious", "four categories",
                       "Compare machine learning", "VirusTotal",
                       "Understandable threat", "Maintain scan records"):
            self.assertIn(phrase, rendered)
        self.assertEqual(len(ui.WORKFLOW_STEPS), 8)
        workflow = ui.workflow_html()
        self.assertIn("Step 1: URL Submission", workflow)
        self.assertIn("Step 8: Scan History Storage", workflow)

    def test_category_definitions_exact(self):
        cards = {c["category"]: c
                 for c in ui.category_cards_data(fixture_metrics())}
        self.assertIn("legitimate or non-malicious",
                      cards["benign"]["definition"])
        self.assertIn("defaced websites",
                      cards["defacement"]["definition"])
        self.assertIn("fraudulent attempts to obtain sensitive",
                      cards["phishing"]["definition"])
        self.assertIn("malicious software distribution",
                      cards["malware"]["definition"])

    def test_limitations_future_separation(self):
        limitations = ui.limitations_html()
        for phrase in ("training data quality",
                       "cannot identify every malicious",
                       "API", "unknown, not",
                       "not a guarantee of website safety"):
            self.assertIn(phrase, limitations)
        future = ui.future_improvements_html()
        self.assertIn("not yet implemented", future)
        for phrase in ("Character-level", "Additional threat",
                       "Expanded dataset"):
            self.assertIn(phrase, future)
            self.assertNotIn(phrase, limitations)

    def test_module_map_and_tech_stack(self):
        modules = dict(ui.MODULE_MAP)
        for name in ("app.py", "ui.py", "features.py", "threat_intel.py",
                     "hybrid_detector.py", "scan_history.py",
                     "train_models.py"):
            self.assertIn(name, modules)
        stack = dict(ui.TECH_STACK)
        for name in ("Python", "Streamlit", "scikit-learn", "Pandas",
                     "NumPy", "Matplotlib", "Seaborn", "Joblib",
                     "Requests", "VirusTotal API"):
            self.assertIn(name, stack)
        self.assertIn("threat_intel.py", ui.module_map_html())
        self.assertIn("VirusTotal API", ui.tech_stack_html())

    def test_overview_render(self):
        rendered = ui.about_overview_html()
        self.assertIn("Malicious URLs", rendered)
        self.assertIn("not a guarantee", rendered)

    def test_feature_chips_all_nineteen(self):
        rendered = ui.feature_chips_html()
        for label in ui.FEATURE_LABELS.values():
            self.assertIn(label, rendered)


class GroupMemberTests(unittest.TestCase):
    def test_real_team_instructor_university(self):
        self.assertEqual(ui.PROJECT_TEAM,
                         ["Hasham Khan", "Noor Ullah", "Sameer Ali Khan"])
        self.assertEqual(ui.INSTRUCTOR, "Areej Bashir Khan")
        self.assertEqual(
            ui.UNIVERSITY,
            "COMSATS University Islamabad, Abbottabad Campus")
        rendered = ui.project_team_html()
        for name in ui.PROJECT_TEAM + [ui.INSTRUCTOR, ui.UNIVERSITY]:
            self.assertIn(name, rendered)
        self.assertIn("HK", rendered)
        self.assertIn("Instructor", rendered)
        self.assertNotIn("Group Member", rendered)

    def test_no_placeholder_text_in_about_content(self):
        rendered = (
            ui.hero_html(ui.about_stats(fixture_metrics()))
            + ui.objectives_html() + ui.project_team_html()
            + ui.group_members_html(
                [{"name": name} for name in ui.PROJECT_TEAM]))
        self.assertNotIn("Group Member 1", rendered)
        self.assertNotIn("placeholder", rendered.lower())

    def test_member_html_is_escaped(self):
        members = [{"name": "<script>alert(1)</script>",
                    "role": "<b>lead</b>"}]
        rendered = ui.group_members_html(members)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertNotIn("<b>lead</b>", rendered)

    def test_empty_members_empty_state(self):
        rendered = ui.group_members_html([])
        self.assertIn("not listed yet", rendered)
        self.assertIn("GROUP_MEMBERS", rendered)

    def test_string_member_tolerated(self):
        rendered = ui.group_members_html(["Ada Lovelace"])
        self.assertIn("Ada Lovelace", rendered)
        self.assertIn("AL", rendered)


if __name__ == "__main__":
    unittest.main()
