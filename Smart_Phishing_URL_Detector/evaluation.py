"""Correct false-positive accounting for the four-class detector.

A phishing false positive is specifically *actual benign, predicted
phishing*. The previous ``legitimate_as_phishing`` counter summed every
non-phishing actual class (benign + defacement + malware) predicted as
phishing, which overstates false positives and mixes in cross-threat
confusion. Rates here always use the actual-benign support as the
denominator.
"""

import numpy as np

CATEGORIES = ("benign", "defacement", "phishing", "malware")
LABEL_MAP = {name: index for index, name in enumerate(CATEGORIES)}


def benign_false_positives(y_true, y_pred):
    """Return benign false-positive counts and rates.

    ``y_true``/``y_pred`` are integer label arrays (benign=0,
    defacement=1, phishing=2, malware=3).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    benign = y_true == LABEL_MAP["benign"]
    support = int(benign.sum())

    def count(category):
        return int((benign & (y_pred == LABEL_MAP[category])).sum())

    def rate(numerator):
        return float(numerator / support) if support else 0.0

    to_phishing = count("phishing")
    to_malware = count("malware")
    to_defacement = count("defacement")
    to_any = to_phishing + to_malware + to_defacement
    return {
        "benign_support": support,
        "benign_as_phishing": to_phishing,
        "benign_as_malware": to_malware,
        "benign_as_defacement": to_defacement,
        "benign_as_any_malicious": to_any,
        "benign_false_positive_rate": rate(to_any),
        "benign_to_phishing_rate": rate(to_phishing),
        "benign_to_malware_rate": rate(to_malware),
        "benign_to_defacement_rate": rate(to_defacement),
    }
