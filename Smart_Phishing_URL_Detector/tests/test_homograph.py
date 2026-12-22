"""Homograph / lookalike-domain safeguard tests.

Regression case (2026-12-22): https://www.instаgram.com/ with a
Cyrillic а (U+0430) was shown as 71% Benign. The rule layer must flag
it strongly without hardcoding any domain.
"""

import unittest

from homograph import assess_homograph, final_verdict
import ui

CYRILLIC_A = "а"  # Cyrillic small letter a, looks like Latin a
LOOKALIKE = f"https://www.inst{CYRILLIC_A}gram.com/"


class HomographTests(unittest.TestCase):
    def test_cyrillic_lookalike_flagged_strong(self):
        result = assess_homograph(LOOKALIKE)
        self.assertTrue(result["flagged"])
        self.assertEqual(result["severity"], "strong")
        self.assertEqual(result["punycode_hostname"],
                         "www.xn--instgram-46g.com")
        chars = result["non_ascii_characters"]
        self.assertEqual(len(chars), 1)
        self.assertEqual(chars[0]["codepoint"], "U+0430")
        self.assertEqual(chars[0]["looks_like"], "a")
        self.assertIn("CYRILLIC", result["scripts"])
        self.assertIn("LATIN", result["scripts"])
        self.assertIn("homograph", result["headline"].lower())

    def test_punycode_form_flagged_strong(self):
        result = assess_homograph("https://www.xn--instgram-46g.com/")
        self.assertTrue(result["flagged"])
        self.assertEqual(result["severity"], "strong")
        self.assertEqual(result["unicode_hostname"],
                         f"www.inst{CYRILLIC_A}gram.com")

    def test_real_ascii_domains_not_flagged(self):
        for url in ("https://www.instagram.com/",
                    "https://www.google.com/",
                    "https://github.com/login",
                    "https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx",
                    "http://192.168.1.1/login.php",
                    "example.com"):
            result = assess_homograph(url)
            self.assertFalse(result["flagged"], url)
            self.assertEqual(result["severity"], "none", url)

    def test_greek_lookalike_flagged(self):
        # Greek omicron imitating Latin o.
        result = assess_homograph("https://www.gοogle.com/")
        self.assertTrue(result["flagged"])
        self.assertEqual(result["severity"], "strong")

    def test_legitimate_idn_is_caution_not_strong(self):
        # Single-script internationalised domain, no script mixing.
        result = assess_homograph("https://www.bücher.de/")
        self.assertTrue(result["flagged"])
        self.assertEqual(result["severity"], "caution")

    def test_non_ascii_in_path_only_not_flagged(self):
        result = assess_homograph("https://example.com/café")
        self.assertFalse(result["flagged"])

    def test_empty_and_malformed_input(self):
        for url in ("", None, "not a url"):
            result = assess_homograph(url)
            self.assertFalse(result["flagged"])


class FinalVerdictOverrideTests(unittest.TestCase):
    PROBS = {"benign": 0.718, "defacement": 0.01,
             "phishing": 0.212, "malware": 0.06}

    def test_strong_homograph_overrides_to_phishing(self):
        verdict = final_verdict(assess_homograph(LOOKALIKE), "benign")
        self.assertTrue(verdict["override"])
        self.assertEqual(verdict["category"], "phishing")
        self.assertIn("PHISHING / LOOKALIKE", verdict["label"])
        self.assertEqual(verdict["level"], "danger")

    def test_card_never_green_benign_and_probs_unchanged(self):
        card = ui.model_card_html(
            "Random Forest", "Primary model", "benign", dict(self.PROBS),
            homograph_override=True)
        self.assertIn("Phishing (lookalike override)", card)
        self.assertIn("Model-only prediction: Benign", card)
        self.assertIn("71.8%", card)
        self.assertIn("21.2%", card)
        self.assertNotIn(ui.COLORS["success"], card.split("71.8%")[0]
                         .split("Phishing (lookalike override)")[0]
                         .rsplit("pg-model-category", 1)[-1])

    def test_caution_idn_does_not_override(self):
        verdict = final_verdict(
            assess_homograph("https://www.bücher.de/"), "benign")
        self.assertFalse(verdict["override"])
        self.assertEqual(verdict["category"], "benign")

    def test_google_unchanged(self):
        verdict = final_verdict(
            assess_homograph("https://www.google.com/"), "benign")
        self.assertFalse(verdict["override"])
        card = ui.model_card_html(
            "Random Forest", "Primary model", "benign", dict(self.PROBS))
        self.assertIn(">Benign<", card.replace(" ", ""))
        self.assertNotIn("lookalike override", card)


if __name__ == "__main__":
    unittest.main()
