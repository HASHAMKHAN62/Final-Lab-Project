"""Evidence-based uncertainty handling for ML predictions.

Thresholds below were selected on a validation split carved from the
training data (never the held-out test set); see
ML_FALSE_POSITIVE_REPORT.md for the validation table behind them. They
describe how much trust to place in the *displayed wording*, not a new
classification: the predicted category itself is never changed here, and
no combined threat score is invented.
"""

CATEGORIES = ("benign", "defacement", "phishing", "malware")

# Validation-derived bands (see report): a primary prediction is "clear"
# only when its top probability and its margin over the runner-up both
# clear these bars; below the low bars the evidence is insufficient for a
# firm verdict. Model disagreement always downgrades the wording.
CLEAR_MIN_PROBABILITY = 0.70
CLEAR_MIN_MARGIN = 0.40
LOW_MAX_PROBABILITY = 0.50
LOW_MAX_MARGIN = 0.15

_WORDING = {
    "benign": "Benign prediction — not a guarantee of safety.",
    "defacement": "Defacement pattern detected — model-based prediction.",
    "phishing": "Potential phishing — model-based warning.",
    "malware": "Potential malware — model-based warning.",
}


def _top_two(probabilities):
    ordered = sorted(
        ((float(probabilities.get(c, 0.0)), c) for c in CATEGORIES),
        reverse=True,
    )
    return ordered[0], ordered[1]


def assess_uncertainty(primary_category, primary_probabilities,
                       ml_predictions=None):
    """Classify prediction confidence without changing the category.

    Returns dict with status in {clear, low_confidence, disagreement,
    insufficient_evidence}, headline wording, explanation, top
    probability and margin. ``ml_predictions`` maps model name to
    {"category": ...} dicts for every available model.
    """
    primary_category = str(primary_category or "").lower()
    probabilities = primary_probabilities or {}
    (top_prob, top_cat), (second_prob, _second_cat) = _top_two(probabilities)
    margin = top_prob - second_prob

    categories = []
    for prediction in (ml_predictions or {}).values():
        category = (prediction.get("category") if isinstance(prediction, dict)
                    else getattr(prediction, "category", None))
        if category:
            categories.append(str(category).lower())
    disagree = len(set(categories)) > 1

    if primary_category not in CATEGORIES or top_prob <= 0:
        status = "insufficient_evidence"
        headline = "Insufficient evidence — further verification recommended."
        explanation = ("The primary model did not produce a usable "
                       "probability distribution for this URL.")
    elif disagree and (top_prob < CLEAR_MIN_PROBABILITY
                       or margin < CLEAR_MIN_MARGIN):
        status = "disagreement"
        headline = ("Model disagreement — further verification recommended.")
        explanation = (
            "The models do not agree on this URL and the primary model's "
            f"confidence is limited ({top_cat} {top_prob:.1%}, margin "
            f"{margin:.1%} over the runner-up). Treat this as an "
            "unresolved warning, not a confirmed threat or a clean bill "
            "of health.")
    elif top_prob <= LOW_MAX_PROBABILITY or margin <= LOW_MAX_MARGIN:
        status = "insufficient_evidence"
        headline = ("Insufficient evidence — further verification "
                    "recommended.")
        explanation = (
            f"The primary model's leading category ({top_cat}) holds only "
            f"{top_prob:.1%} with a {margin:.1%} margin over the "
            "runner-up. That is too close to present as a firm verdict.")
    elif top_prob >= CLEAR_MIN_PROBABILITY and margin >= CLEAR_MIN_MARGIN:
        status = "clear"
        headline = _WORDING[primary_category]
        explanation = (
            f"The primary model is comparatively confident ({top_cat} "
            f"{top_prob:.1%}, margin {margin:.1%}). This remains a "
            "probabilistic screening result, not proof.")
    else:
        status = "low_confidence"
        headline = _WORDING[primary_category].replace(
            "—", "— low model confidence;", 1) if primary_category != "benign" else \
            "Probably benign — low model confidence; not a guarantee of safety."
        explanation = (
            f"The primary model's confidence is limited ({top_cat} "
            f"{top_prob:.1%}, margin {margin:.1%} over the runner-up). "
            "Further verification is recommended before acting on this "
            "result.")
    if disagree and status == "clear":
        explanation += (" Note: another model disagrees with this "
                        "prediction; both are shown above.")
    return {
        "status": status,
        "headline": headline,
        "explanation": explanation,
        "top_probability": float(top_prob),
        "margin": float(margin),
        "disagreement": bool(disagree),
    }
