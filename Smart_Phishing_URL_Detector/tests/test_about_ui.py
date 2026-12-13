"""Phase 5 About Project helper tests (stdlib unittest, no Streamlit).

Numbers must come from the metrics dict passed in; missing/malformed
metrics must produce honest "not available" output, never invented
values. Group members are placeholders until the team edits
GROUP_MEMBERS in app.py, so rendering is tested with fixture members.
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
        self.assertEqual(stats["feature_count"], 11)
        self.assertEqual(stats["category_count"], 4)

    def test_missing_metrics_honest_fallback(self):
        for metrics in (None, {}, "junk", {"dataset": "junk"}):
            stats = ui.about_stats(metrics)
            self.assertFalse(stats["metrics_available"])
            self.assertIsNone(stats["accuracy"])
            self.assertIsNone(stats["dataset_size"])
            self.assertEqual(stats["feature_count"], 11)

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
                         ["Random Forest", "Logistic Regression"])
        self.assertEqual(cards[0]["role"], "Primary model")
        self.assertEqual(cards[1]["role"], "Baseline")
        self.assertAlmostEqual(cards[0]["accuracy"], 0.9391)
        self.assertAlmostEqual(cards[1]["phishing_recall"], 0.0498)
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
        self.assertEqual(facts["Original records"], "651,191")
        self.assertEqual(facts["After cleaning"], "641,119")
        self.assertEqual(facts["Duplicate URLs removed"], "10,072")
        self.assertIn("18.1 to 1", facts["Class imbalance"])
        self.assertIn("malicious_phish.csv", facts["Source file"])

    def test_dataset_facts_missing_metrics(self):
        facts = dict(ui.dataset_facts(None))
        self.assertEqual(facts["After cleaning"], "Not available")
        self.assertNotIn("Class imbalance", facts)

    def test_architecture_steps_flow(self):
        titles = [step[1] for step in ui.ARCHITECTURE_STEPS]
        self.assertEqual(titles[0], "URL input")
        self.assertIn("VirusTotal lookup", titles)
        self.assertIn("Hybrid assessment", titles)
        rendered = ui.architecture_html()
        for title in titles:
            self.assertIn(title.replace("&", "&amp;"), rendered)

    def test_module_map_and_tech_stack(self):
        modules = dict(ui.MODULE_MAP)
        for name in ("app.py", "ui.py", "features.py", "threat_intel.py",
                     "hybrid_detector.py", "train_models.py"):
            self.assertIn(name, modules)
        stack = dict(ui.TECH_STACK)
        for name in ("Python", "Streamlit", "scikit-learn", "Pandas",
                     "NumPy", "Matplotlib", "Seaborn", "Joblib",
                     "Requests", "VirusTotal API v3"):
            self.assertIn(name, stack)
        self.assertIn("threat_intel.py", ui.module_map_html())
        self.assertIn("VirusTotal API v3", ui.tech_stack_html())

    def test_objectives_and_limitations_render(self):
        self.assertIn("Detect without visiting", ui.objectives_html())
        rendered = ui.limitations_html()
        self.assertIn("unknown, not safe", rendered)
        self.assertIn("stored locally in SQLite", rendered)

    def test_feature_chips_all_eleven(self):
        rendered = ui.feature_chips_html()
        for label in ui.FEATURE_LABELS.values():
            self.assertIn(label, rendered)


class GroupMemberTests(unittest.TestCase):
    def test_placeholder_members_render(self):
        members = [{"name": "Group Member 1", "role": "—"},
                   {"name": "Group Member 2", "role": "—"}]
        rendered = ui.group_members_html(members)
        self.assertIn("Group Member 1", rendered)
        self.assertIn("Group Member 2", rendered)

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
        self.assertIn("Ada", ui.group_members_html(["Ada"]))


if __name__ == "__main__":
    unittest.main()
