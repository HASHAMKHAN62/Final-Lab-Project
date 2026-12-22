"""Homograph / lookalike-domain safeguard (transparent rule layer).

The ML models see lexical character patterns; they cannot tell that a
hostname mixes lookalike letters from different alphabets -- for example
a Cyrillic "а" (U+0430) inside an otherwise Latin domain, which renders
identically to a Latin "a" but is a completely different domain
(punycode ``xn--...``). Such mixed-script hostnames are a classic
phishing technique, and a benign ML prediction on one must never be
presented as confidently safe.

This module is a deterministic, explainable check -- not a model, not a
threat score, and not a domain allow/deny list. It never changes ML
probabilities; a ``strong`` result overrides the *final displayed
verdict* to phishing/lookalike (see ``final_verdict``), because a
mixed-script lookalike hostname is itself the phishing signal.
No domain (brand or otherwise) is hardcoded: the rule is purely about
the scripts/characters present in the hostname.

Severity:
- ``strong``: a label mixes Latin letters with non-Latin letters, or
  contains a known Latin-lookalike character from another script
  (Cyrillic/Greek confusables). Classic homograph shape.
- ``caution``: an internationalised (non-ASCII / punycode) hostname
  without script mixing. Legitimate IDNs exist, so this is a
  "verify the address" warning, not an accusation.
- ``none``: plain ASCII hostname, nothing to flag.
"""

import unicodedata
from urllib.parse import urlsplit

# Characters from other scripts that visually imitate Latin letters.
# Generic Unicode confusables (subset of UTS #39 style lookalikes),
# not tied to any particular domain or brand.
_CONFUSABLES = {
    # Cyrillic lookalikes
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d",
    "к": "k", "м": "m", "н": "h", "т": "t", "в": "b", "А": "A",
    "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J",
    "Ѕ": "S",
    # Greek lookalikes
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k",
    "τ": "t", "υ": "u", "χ": "x", "Α": "A", "Β": "B", "Ε": "E",
    "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Χ": "X", "Ζ": "Z",
    # Armenian / other lookalikes
    "օ": "o", "ո": "n", "ս": "u", "ց": "g",
}

_SCRIPT_PREFIXES = (
    "CYRILLIC", "GREEK", "ARMENIAN", "GEORGIAN", "HEBREW", "ARABIC",
    "DEVANAGARI", "BENGALI", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM",
    "THAI", "LAO", "HANGUL", "HIRAGANA", "KATAKANA", "CJK", "LATIN",
)


def _script_of(char):
    """Coarse script name for a letter, from its Unicode name."""
    if ord(char) < 128:
        return "LATIN" if char.isalpha() else None
    name = unicodedata.name(char, "")
    for prefix in _SCRIPT_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return "OTHER" if char.isalpha() else None


def _hostname_of(url):
    text = str(url or "").strip()
    if not text:
        return ""
    candidate = text if "://" in text else "http://" + text.lstrip("/")
    try:
        return (urlsplit(candidate).hostname or "").rstrip(".")
    except (TypeError, ValueError, UnicodeError):
        return ""


def _decode_label(label):
    """Return (unicode_label, was_punycode)."""
    if label.lower().startswith("xn--"):
        try:
            return label.encode("ascii").decode("idna"), True
        except (UnicodeError, ValueError):
            return label, True
    return label, False


def assess_homograph(url):
    """Assess a URL's hostname for homograph/lookalike indicators.

    Returns a JSON-safe dict. ``flagged`` is True for strong/caution.
    The ML category is never changed by this check; callers must show
    the warning and must not present a benign prediction as safe when
    ``flagged`` is True.
    """
    hostname = _hostname_of(url)
    result = {
        "flagged": False,
        "severity": "none",
        "hostname": hostname,
        "unicode_hostname": hostname,
        "punycode_hostname": hostname,
        "scripts": [],
        "non_ascii_characters": [],
        "reasons": [],
        "headline": "",
        "explanation": "",
    }
    if not hostname:
        return result

    unicode_labels, punycode_labels = [], []
    scripts, non_ascii, reasons = set(), [], []
    mixed_script = False
    confusable_found = False
    internationalised = False

    for raw_label in hostname.split("."):
        label, was_punycode = _decode_label(raw_label)
        unicode_labels.append(label)
        try:
            punycode_labels.append(label.encode("idna").decode("ascii"))
        except (UnicodeError, ValueError):
            punycode_labels.append(raw_label)
        if was_punycode:
            internationalised = True
            reasons.append(
                f"Label '{raw_label}' is punycode (xn--), the encoded "
                f"form of the internationalised label '{label}'.")
        label_scripts = set()
        for char in label:
            script = _script_of(char)
            if script:
                label_scripts.add(script)
                scripts.add(script)
            if ord(char) > 127:
                internationalised = True
                entry = {
                    "character": char,
                    "codepoint": f"U+{ord(char):04X}",
                    "name": unicodedata.name(char, "UNKNOWN"),
                    "looks_like": _CONFUSABLES.get(char),
                }
                if entry not in non_ascii:
                    non_ascii.append(entry)
                if char in _CONFUSABLES:
                    confusable_found = True
        # Latin mixed with any other script in one label is the
        # homograph shape; digits/hyphens have no script.
        if "LATIN" in label_scripts and len(label_scripts) > 1:
            mixed_script = True
            reasons.append(
                f"Label '{label}' mixes Latin letters with "
                + ", ".join(sorted(s.title() for s in label_scripts
                                   if s != "LATIN"))
                + " letters.")

    result["unicode_hostname"] = ".".join(unicode_labels)
    result["punycode_hostname"] = ".".join(punycode_labels)
    result["scripts"] = sorted(scripts)
    result["non_ascii_characters"] = non_ascii

    if not internationalised:
        return result

    lookalikes = [c for c in non_ascii if c["looks_like"]]
    for entry in lookalikes:
        reasons.append(
            f"'{entry['character']}' ({entry['codepoint']}, "
            f"{entry['name'].title()}) looks like the Latin letter "
            f"'{entry['looks_like']}' but is a different character, "
            "so this is a different domain from the one it imitates.")

    if mixed_script or confusable_found:
        severity = "strong"
        headline = ("Possible homograph / lookalike domain — do not "
                    "trust a benign prediction for this address.")
        explanation = (
            "The hostname uses lookalike characters from more than one "
            "alphabet, a classic phishing technique: it can render "
            "identically to a well-known domain while being a "
            "completely different one ("
            + result["punycode_hostname"] + "). The ML models judge "
            "character patterns and cannot verify which site this "
            "really is, so treat this address as suspicious and reach "
            "the real site by typing its address yourself or using a "
            "saved bookmark — never by following this link.")
    else:
        severity = "caution"
        headline = ("Internationalised domain name — verify this "
                    "address before trusting it.")
        explanation = (
            "The hostname contains non-ASCII characters (punycode "
            + result["punycode_hostname"] + "). Legitimate "
            "internationalised domains exist, but lookalike domains "
            "use the same mechanism, and the ML models cannot verify "
            "which site this really is. Check the address carefully "
            "through a trusted source before entering credentials.")
        if not reasons:
            reasons.append(
                "Hostname contains non-ASCII characters: "
                + ", ".join(f"'{c['character']}' ({c['codepoint']})"
                            for c in non_ascii) + ".")

    result.update({
        "flagged": True,
        "severity": severity,
        "reasons": reasons,
        "headline": headline,
        "explanation": explanation,
    })
    return result


def final_verdict(homograph, primary_category):
    """Overall displayed verdict after the homograph rule layer.

    Strong homograph => PHISHING / LOOKALIKE regardless of the ML
    category. ML probabilities are untouched and remain model-only
    evidence. Caution/none never override.
    """
    strong = bool(homograph) and homograph.get("severity") == "strong"
    if strong:
        return {
            "override": True,
            "category": "phishing",
            "label": "PHISHING / LOOKALIKE — DO NOT TRUST",
            "level": "danger",
            "explanation": (
                "Final verdict overridden by the homograph check: this "
                "hostname mixes lookalike letters from different "
                "alphabets, a classic phishing technique. The ML "
                "percentages below are model-only character-pattern "
                "predictions and are unchanged; a benign model result "
                "here does not make this address safe."),
        }
    return {
        "override": False,
        "category": primary_category,
        "label": "",
        "level": "",
        "explanation": "",
    }


def confidence_wording(uncertainty, verdict, primary_category):
    """Confidence-box wording that cannot contradict the final verdict.

    When the strong-homograph override is active, the box leads with
    PHISHING / LOOKALIKE and labels the model's own (possibly benign)
    character-pattern judgement as model-only and overridden. Model
    probabilities are never altered. Without an override the original
    uncertainty wording is returned unchanged.
    """
    uncertainty = uncertainty or {}
    if not (verdict and verdict.get("override")):
        return {
            "title": "Prediction confidence: "
                     + str(uncertainty.get("status", "")).replace("_", " "),
            "headline": uncertainty.get("headline", ""),
            "explanation": uncertainty.get("explanation", ""),
            "level": None,
        }
    category = str(primary_category or "").strip().lower() or "unknown"
    top = uncertainty.get("top_probability")
    margin = uncertainty.get("margin")
    detail = ""
    if isinstance(top, (int, float)) and isinstance(margin, (int, float)):
        detail = (f" ({category} {top:.1%}, margin {margin:.1%} over "
                  "the runner-up)")
    return {
        "title": "Final verdict — model confidence overridden",
        "headline": "PHISHING / LOOKALIKE — do not trust this address.",
        "explanation": (
            "The final verdict is phishing/lookalike because this "
            "hostname mixes lookalike letters from different alphabets. "
            f"Model-only note: the primary model's character-pattern "
            f"judgement was {category}{detail}, and that judgement is "
            "overridden by the homograph check — it is not the answer "
            "for this address. The model percentages below are "
            "unchanged."),
        "level": "danger",
    }
