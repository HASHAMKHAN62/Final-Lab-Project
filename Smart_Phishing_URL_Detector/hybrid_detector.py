"""Hybrid detection: combine local ML predictions with VirusTotal evidence.

The two signals are kept separate on purpose. The ML models classify the
URL into exactly four categories (benign, defacement, phishing, malware);
VirusTotal reports vendor detections and does not use those labels. This
module never relabels one signal with the other's vocabulary and never
invents a combined confidence score -- it produces a headline, a plain
explanation, and a conflict flag so disagreements are visible.
"""

from dataclasses import dataclass

from threat_intel import (
    STATUS_API_UNAVAILABLE,
    STATUS_INVALID_URL,
    STATUS_NOT_CONFIGURED,
    STATUS_NO_KNOWN_THREAT,
    STATUS_SUSPICIOUS,
    STATUS_THREAT_DETECTED,
    STATUS_UNKNOWN,
)

# Headline levels, most severe first. These describe the *combined advice*,
# not a new classification label.
LEVEL_DANGER = "danger"
LEVEL_WARNING = "warning"
LEVEL_CAUTION = "caution"
LEVEL_INFO = "info"
LEVEL_OK = "ok"


@dataclass
class HybridResult:
    level: str
    headline: str
    explanation: str
    conflict: bool = False


def _ml_summary(ml_predictions):
    """Return (categories, any_benign, any_threat) from model predictions.

    ``ml_predictions`` maps a model display name to a dict with at least a
    ``category`` key (one of benign/defacement/phishing/malware).
    """
    categories = []
    for prediction in (ml_predictions or {}).values():
        if isinstance(prediction, dict):
            category = prediction.get("category")
        else:
            category = getattr(prediction, "category", None)
        if category:
            categories.append(str(category).lower())
    any_benign = "benign" in categories
    any_threat = any(category != "benign" for category in categories)
    return categories, any_benign, any_threat


def combine_results(ml_predictions, vt_result):
    """Combine ML predictions with a VirusTotalResult into hybrid advice."""
    categories, any_benign, any_threat = _ml_summary(ml_predictions)
    ml_text = (
        ", ".join(sorted(set(categories))) if categories else "no ML prediction"
    )
    status = getattr(vt_result, "status", STATUS_API_UNAVAILABLE)
    malicious = getattr(vt_result, "malicious", 0) or 0
    suspicious = getattr(vt_result, "suspicious", 0) or 0

    if status == STATUS_THREAT_DETECTED:
        conflict = any_benign and not any_threat
        if conflict:
            return HybridResult(
                level=LEVEL_DANGER,
                headline="Conflict: ML says benign, VirusTotal detects a threat",
                explanation=(
                    f"The local model prediction ({ml_text}) disagrees with "
                    f"VirusTotal, where {malicious} vendor(s) flag this URL as "
                    "malicious. Trust the external detection over the local "
                    "model here: do not enter credentials or download anything "
                    "from this address. The ML label is shown separately above "
                    "and has not been changed."
                ),
                conflict=True,
            )
        return HybridResult(
            level=LEVEL_DANGER,
            headline="Threat detected by VirusTotal",
            explanation=(
                f"VirusTotal reports {malicious} malicious detection(s), and "
                f"the local ML prediction is {ml_text}. Treat this URL as "
                "dangerous: do not enter credentials or download anything "
                "from it."
            ),
            conflict=False,
        )

    if status == STATUS_SUSPICIOUS:
        return HybridResult(
            level=LEVEL_WARNING,
            headline="VirusTotal flags this URL as suspicious",
            explanation=(
                f"{suspicious} VirusTotal vendor(s) flag this URL as suspicious "
                f"(none as outright malicious), and the local ML prediction is "
                f"{ml_text}. Proceed only with caution and verify the address "
                "through a trusted source."
            ),
            conflict=any_benign and not any_threat,
        )

    if status == STATUS_NO_KNOWN_THREAT:
        if any_threat:
            return HybridResult(
                level=LEVEL_WARNING,
                headline="ML warning stands despite a clean VirusTotal report",
                explanation=(
                    f"No VirusTotal vendor flags this URL, but the local ML "
                    f"prediction is {ml_text}. A clean external report does not "
                    "override the ML warning: new or targeted malicious URLs "
                    "often have no vendor detections yet."
                ),
                conflict=True,
            )
        return HybridResult(
            level=LEVEL_OK,
            headline="No threat found by ML or VirusTotal",
            explanation=(
                f"The local ML prediction is {ml_text} and no VirusTotal vendor "
                "flags this URL. Both signals agree, but neither is a "
                "guarantee: stay alert for unexpected credential or download "
                "prompts."
            ),
            conflict=False,
        )

    if status == STATUS_UNKNOWN:
        return HybridResult(
            level=LEVEL_CAUTION if not any_threat else LEVEL_WARNING,
            headline="VirusTotal has no record of this URL",
            explanation=(
                f"VirusTotal has never analysed this URL, so there is no "
                f"external verdict. Unknown does not mean safe. Rely on the "
                f"local ML prediction ({ml_text}) and your own caution."
            ),
            conflict=False,
        )

    if status == STATUS_NOT_CONFIGURED:
        return HybridResult(
            level=LEVEL_INFO if not any_threat else LEVEL_WARNING,
            headline="External check not configured",
            explanation=(
                f"VirusTotal is not configured, so this verdict is based only "
                f"on the local ML prediction ({ml_text}). Add a VirusTotal API "
                "key to .streamlit/secrets.toml to enable the external "
                "second opinion."
            ),
            conflict=False,
        )

    if status == STATUS_INVALID_URL:
        return HybridResult(
            level=LEVEL_INFO,
            headline="URL could not be checked",
            explanation=(
                "The URL was not valid, so neither the external check nor a "
                "reliable hybrid verdict is available."
            ),
            conflict=False,
        )

    # STATUS_API_UNAVAILABLE and anything unexpected.
    return HybridResult(
        level=LEVEL_CAUTION if not any_threat else LEVEL_WARNING,
        headline="VirusTotal unavailable - ML result only",
        explanation=(
            f"The VirusTotal lookup failed or was rate-limited, so there is "
            f"no external verdict. That failure says nothing about the URL's "
            f"safety; the local ML prediction is {ml_text}."
        ),
        conflict=False,
    )
