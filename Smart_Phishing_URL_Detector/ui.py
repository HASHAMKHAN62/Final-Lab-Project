"""PHISHGUARD AI user-interface components.

Phase 1: branding, global dark theme, sidebar navigation, top bar,
dashboard cards/panels, and empty states. Phase 2 adds the URL Threat
Scanner components (model cards, probability bars, VirusTotal summary,
hybrid assessment banner, feature grid) and their pure helpers. Phase 3
adds the Model Analytics data-preparation helpers and tables (headline
KPIs, model comparison, per-class performance, confusion matrices,
feature importance, cross-validation, dataset split, insights), all
derived from the real ``metrics.json`` passed in by the caller. Phase 4
adds the Scan History helpers (record normalisation, search / filter /
sort, summary counts, CSV export, detail extraction) operating only on
the persistent records passed in by the caller (storage itself lives in
scan_history.py). Phase 5 adds
the About Project helpers (headline stats, category/model cards,
architecture flow, module map, tech stack, group members, limitations),
all derived from the metrics dict passed in.

This module is presentation-only. It contains no detection logic and never
touches models, metrics files, or API keys -- callers pass in plain values
(counts, booleans, metric dictionaries) and get styled components back.

The pure helpers (formatting, aggregation, HTML builders) work without
Streamlit installed so they can be unit-tested anywhere; the ``render_*``
functions use Streamlit and are only called from ``app.py``.
"""

import csv
import html
import io
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit, urlunsplit

try:  # Streamlit is only needed when actually rendering the app.
    import streamlit as st
except ImportError:  # pragma: no cover - exercised in test environments
    st = None


APP_NAME = "PHISHGUARD AI"
APP_SUBTITLE = "Smart Phishing URL Detection & Threat Intelligence"
SIDEBAR_SUBTITLE = "Threat Intelligence Platform"

# Design tokens (Phase 1 spec -- keep in sync with .streamlit/config.toml).
COLORS = {
    "background": "#080808",
    "sidebar": "#111111",
    "panel": "#1C1C1C",
    "card": "#202020",
    "accent": "#FF321F",
    "accent_secondary": "#FF6548",
    "text": "#F5F5F5",
    "text_secondary": "#A1A1AA",
    "border": "#303030",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

CATEGORY_ORDER = ["benign", "defacement", "phishing", "malware"]
CATEGORY_LABELS = {
    "benign": "Benign",
    "defacement": "Defacement",
    "phishing": "Phishing",
    "malware": "Malware",
}
CATEGORY_COLORS = {
    "benign": COLORS["success"],
    "defacement": COLORS["warning"],
    "phishing": COLORS["danger"],
    "malware": "#A855F7",  # purple: distinct from phishing red
}

# (page key, sidebar label, icon name). The key is what app.py routes on.
NAV_ITEMS = [
    ("dashboard", "Dashboard", "dashboard"),
    ("scanner", "URL Scanner", "scanner"),
    ("analytics", "Model Analytics", "analytics"),
    ("history", "Scan History", "history"),
    ("about", "About Project", "about"),
]
PAGE_TITLES = {
    "dashboard": ("Dashboard", "Threat overview and model performance at a glance"),
    "scanner": ("URL Threat Scanner",
                "Analyze suspicious URLs using machine learning and VirusTotal threat intelligence."),
    "analytics": ("Model Analytics", "Held-out evaluation of both local models"),
    "history": ("SCAN HISTORY",
                "Review previous URL scans, investigate detection results, "
                "and track threat intelligence activity."),
    "about": ("ABOUT PHISHGUARD AI",
              "Understanding our intelligent URL detection system, "
              "machine learning methodology, and threat intelligence "
              "architecture."),
}

# Minimal Lucide-style stroke icons (24x24, stroke=currentColor), drawn
# inline so the UI works fully offline with no icon dependency or CDN.
_ICON_PATHS = {
    "dashboard": (
        '<rect x="3" y="3" width="7" height="9" rx="1"/>'
        '<rect x="14" y="3" width="7" height="5" rx="1"/>'
        '<rect x="14" y="12" width="7" height="9" rx="1"/>'
        '<rect x="3" y="16" width="7" height="5" rx="1"/>'
    ),
    "scanner": (
        '<circle cx="11" cy="11" r="7"/>'
        '<path d="m21 21-4.3-4.3"/>'
        '<path d="M11 8v3l2 2"/>'
    ),
    "analytics": (
        '<path d="M3 3v18h18"/>'
        '<rect x="7" y="12" width="3" height="6"/>'
        '<rect x="12" y="8" width="3" height="10"/>'
        '<rect x="17" y="5" width="3" height="13"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>'
        '<path d="M3 3v5h5"/>'
        '<path d="M12 7v5l3 3"/>'
    ),
    "about": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 11v5"/>'
        '<path d="M12 8h.01"/>'
    ),
    "shield": (
        '<path d="M12 3l7 3v5c0 4.5-3 8.5-7 10-4-1.5-7-5.5-7-10V6z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "alert": (
        '<path d="M12 3 2 20h20z"/>'
        '<path d="M12 10v4"/>'
        '<path d="M12 17.5h.01"/>'
    ),
    "bug": (
        '<rect x="8" y="6" width="8" height="14" rx="4"/>'
        '<path d="M12 6V3M8 10H4M8 16H4M16 10h4M16 16h4"/>'
    ),
    "deface": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M3 9h18M7 15l3-3M14 12l3 3"/>'
    ),
    "link": (
        '<path d="M10 14a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-1.5 1.5"/>'
        '<path d="M14 10a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7L12.5 19"/>'
    ),
    "radar": (
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="5"/>'
        '<path d="M12 12 19 5"/>'
        '<path d="M12 12h.01"/>'
    ),
}


def icon_svg(name, size=18, color=None):
    """Return an inline SVG icon string (stroke style, offline-safe)."""
    paths = _ICON_PATHS.get(name, _ICON_PATHS["shield"])
    stroke = color or "currentColor"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{paths}</svg>'
    )


def shield_logo_svg(size=42):
    """PHISHGUARD AI shield mark: dark tile, red-orange shield stroke."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" '
        'aria-hidden="true">'
        f'<rect x="1" y="1" width="46" height="46" rx="11" '
        f'fill="{COLORS["card"]}" stroke="{COLORS["border"]}"/>'
        '<g transform="translate(11,10) scale(1.08)" fill="none" '
        f'stroke="{COLORS["accent"]}" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l7 3v5c0 4.5-3 8.5-7 10-4-1.5-7-5.5-7-10V6z"/>'
        f'<path d="m9 12 2 2 4-4" stroke="{COLORS["accent_secondary"]}"/>'
        "</g></svg>"
    )


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested, no Streamlit needed)
# ---------------------------------------------------------------------------

def format_count(value):
    """1234567 -> '1,234,567'; None/invalid -> '0'."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def format_percent(value, digits=1):
    """0.9391 -> '93.9%'; None/invalid -> '—'."""
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def aggregate_history(history):
    """Count stored scans by primary predicted category.

    ``history`` is a list of dicts with at least a ``category`` key.
    Unknown categories still count toward the total.
    """
    counts = {"total": 0, **{name: 0 for name in CATEGORY_ORDER}}
    for entry in history or []:
        counts["total"] += 1
        category = str(entry.get("category", "")).lower()
        if category in counts:
            counts[category] += 1
    return counts


def dataset_distribution(metrics):
    """Ordered [(category, count, share)] from metrics.json, or []."""
    if not metrics:
        return []
    distribution = (metrics.get("dataset") or {}).get("final_class_distribution") or {}
    total = sum(int(distribution.get(name, 0)) for name in CATEGORY_ORDER)
    if total <= 0:
        return []
    return [
        (name, int(distribution.get(name, 0)), int(distribution.get(name, 0)) / total)
        for name in CATEGORY_ORDER
    ]


def model_performance_rows(metrics):
    """Flatten metrics.json evaluation into display rows, best accuracy first."""
    if not metrics:
        return []
    rows = []
    for model_name, result in (metrics.get("evaluation") or {}).items():
        report = (result.get("classification_report") or {}).get("macro avg") or {}
        rows.append({
            "model": model_name,
            "accuracy": result.get("test_accuracy"),
            "macro_precision": report.get("precision"),
            "macro_recall": report.get("recall"),
            "macro_f1": report.get("f1-score", report.get("macro F1")),
            "phishing_recall": result.get("phishing_recall"),
            "benign_false_positive_rate":
                (result.get("benign_false_positives") or {}).get(
                    "benign_false_positive_rate"),
            "benign_to_phishing_rate":
                (result.get("benign_false_positives") or {}).get(
                    "benign_to_phishing_rate"),
        })
    rows.sort(key=lambda row: row["accuracy"] or 0, reverse=True)
    return rows


def stat_card_html(icon, title, value, description, accent=None):
    """One dashboard overview card as HTML (values are escaped)."""
    accent = accent or COLORS["accent"]
    return (
        '<div class="pg-card pg-stat">'
        f'<div class="pg-stat-icon" style="color:{accent}">'
        f"{icon_svg(icon, size=20, color=accent)}</div>"
        f'<div class="pg-stat-title">{html.escape(str(title))}</div>'
        f'<div class="pg-stat-value">{html.escape(str(value))}</div>'
        f'<div class="pg-stat-desc">{html.escape(str(description))}</div>'
        "</div>"
    )


def status_pill_html(label, ok=True):
    """Small status pill; green dot when ok, amber otherwise."""
    dot = COLORS["success"] if ok else COLORS["warning"]
    return (
        '<span class="pg-pill">'
        f'<span class="pg-dot" style="background:{dot}"></span>'
        f"{html.escape(str(label))}</span>"
    )


def empty_state_html(title, message):
    return (
        '<div class="pg-empty">'
        f'<div class="pg-empty-title">{html.escape(str(title))}</div>'
        f'<div class="pg-empty-msg">{html.escape(str(message))}</div>'
        "</div>"
    )


def section_header_html(title, subtitle=""):
    subtitle_html = (
        f'<div class="pg-section-sub">{html.escape(str(subtitle))}</div>'
        if subtitle else ""
    )
    return (
        '<div class="pg-section">'
        f'<div class="pg-section-title">{html.escape(str(title))}</div>'
        f"{subtitle_html}</div>"
    )


# ---------------------------------------------------------------------------
# Phase 2 scanner helpers (pure, unit-tested)
# ---------------------------------------------------------------------------

FEATURE_LABELS = {
    "url_length": "URL length",
    "hostname_length": "Hostname length",
    "num_dots": "Number of dots",
    "num_hyphens": "Number of hyphens",
    "num_slashes": "Number of slashes",
    "num_digits": "Number of digits",
    "num_special_chars": "Special characters",
    "has_at_symbol": "@ symbol present",
    "has_ip_address": "IP address hostname",
    "suspicious_word_count": "Suspicious word count",
    "subdomain_count": "Subdomain count",
    "digit_ratio": "Digit ratio",
    "hostname_entropy": "Hostname entropy",
    "tld_length": "TLD length",
    "hostname_vowel_ratio": "Hostname vowel ratio",
    "max_label_length": "Longest hostname label",
    "hostname_has_digit": "Digit in hostname",
    "hostname_has_hyphen": "Hyphen in hostname",
    "hostname_label_count": "Hostname labels",
}
FEATURE_ORDER = list(FEATURE_LABELS)

# Hybrid assessment labels (Phase 2 spec). These describe the combined
# evidence; they are not a fifth ML category and carry no numeric score.
HYBRID_POTENTIAL_THREAT = "Potential Threat Detected"
HYBRID_SUSPICIOUS = "Suspicious Activity"
HYBRID_NO_KNOWN_THREAT = "No Known Threat Found"
HYBRID_INCONCLUSIVE = "Inconclusive"
HYBRID_API_UNAVAILABLE = "API Unavailable"

_LEVEL_COLORS = {
    "danger": COLORS["danger"],
    "warning": COLORS["warning"],
    "caution": COLORS["warning"],
    "info": COLORS["text_secondary"],
    "ok": COLORS["success"],
}


def _ml_categories(ml_predictions):
    """Predicted categories from {model: {category, ...}}, lower-cased."""
    categories = []
    for prediction in (ml_predictions or {}).values():
        if isinstance(prediction, dict):
            category = prediction.get("category")
        else:
            category = getattr(prediction, "category", None)
        if category:
            categories.append(str(category).lower())
    return categories


def model_agreement(ml_predictions):
    """Agreement status for the ML model cards.

    Returns {"status": agree|disagree|single|none, "categories": [...],
    "message": str}. Disagreement is reported, never hidden.
    """
    categories = _ml_categories(ml_predictions)
    if not categories:
        return {"status": "none", "categories": [],
                "message": "No model prediction is available."}
    if len(categories) == 1:
        return {"status": "single", "categories": categories,
                "message": "Only one model is available, so no agreement "
                           "check is possible."}
    if len(set(categories)) == 1:
        return {"status": "agree", "categories": categories,
                "message": f"All models agree: {CATEGORY_LABELS.get(categories[0], categories[0])}."}
    labels = " vs ".join(
        CATEGORY_LABELS.get(c, c) for c in dict.fromkeys(categories))
    return {"status": "disagree", "categories": categories,
            "message": f"The models disagree ({labels}). Both predictions "
                       "are shown; neither has been hidden or overridden."}


def probability_rows(probabilities):
    """Ordered [(category, label, probability)] for probability bars.

    Missing categories default to 0 and values are clamped to [0, 1] so a
    bar can never overflow; the numbers themselves come from the model.
    """
    probabilities = probabilities or {}
    rows = []
    for name in CATEGORY_ORDER:
        try:
            value = float(probabilities.get(name, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        rows.append((name, CATEGORY_LABELS[name], min(max(value, 0.0), 1.0)))
    return rows


def probability_bars_html(probabilities):
    """Four labelled probability bars (real model probabilities only)."""
    parts = []
    for name, label, value in probability_rows(probabilities):
        color = CATEGORY_COLORS[name]
        parts.append(
            '<div class="pg-prob-row">'
            f'<span class="pg-prob-label">{html.escape(label)}</span>'
            f'<span class="pg-prob-value">{value:.1%}</span></div>'
            '<div class="pg-prob-track">'
            f'<div class="pg-prob-fill" style="width:{value * 100:.1f}%;'
            f'background:{color}"></div></div>'
        )
    return "".join(parts)


def model_card_html(title, role, category, probabilities, unavailable_reason=""):
    """One ML model card, or an honest unavailable card when category is None."""
    header = (
        f'<div class="pg-model-role">{html.escape(str(role))}</div>'
        f'<div class="pg-model-title">{html.escape(str(title))}</div>'
    )
    if not category:
        reason = unavailable_reason or "This model is not available in this checkout."
        return (
            '<div class="pg-card pg-model-card">' + header
            + '<div class="pg-model-unavailable">Unavailable</div>'
            + f'<div class="pg-stat-desc">{html.escape(str(reason))}</div></div>'
        )
    category = str(category).lower()
    color = CATEGORY_COLORS.get(category, COLORS["text_secondary"])
    label = CATEGORY_LABELS.get(category, category)
    return (
        '<div class="pg-card pg-model-card">' + header
        + f'<div class="pg-model-category" style="color:{color}">'
        + f'<span class="pg-dot" style="background:{color}"></span> '
        + f"{html.escape(label)}</div>"
        + probability_bars_html(probabilities)
        + "</div>"
    )


def _vt_value(result, name, default=0):
    if isinstance(result, dict):
        value = result.get(name, default)
    else:
        value = getattr(result, name, default)
    return default if value is None else value


def vt_proportions(result):
    """Vendor-result segments [(key, label, count, share, color)].

    Shares are computed from the real counts; an empty/absent report
    yields all-zero shares rather than invented proportions.
    """
    segments = [
        ("malicious", "Malicious", COLORS["danger"]),
        ("suspicious", "Suspicious", COLORS["warning"]),
        ("harmless", "Harmless", COLORS["success"]),
        ("undetected", "Undetected", "#52525B"),
    ]
    counts = []
    for key, _label, _color in segments:
        try:
            counts.append(max(int(_vt_value(result, key, 0)), 0))
        except (TypeError, ValueError):
            counts.append(0)
    total = sum(counts)
    return [
        (key, label, count, (count / total if total else 0.0), color)
        for (key, label, color), count in zip(segments, counts)
    ]


def vt_proportion_bar_html(result):
    """Stacked vendor-results bar; empty track when there are no counts."""
    segments = vt_proportions(result)
    if not any(count for _k, _l, count, _s, _c in segments):
        return '<div class="pg-stacked pg-stacked-empty"></div>'
    parts = []
    for _key, label, count, share, color in segments:
        if count:
            parts.append(
                f'<div class="pg-stacked-seg" title="{html.escape(label)}: {count}" '
                f'style="width:{share * 100:.2f}%;background:{color}"></div>'
            )
    return '<div class="pg-stacked">' + "".join(parts) + "</div>"


def hybrid_status(ml_predictions, vt_status):
    """Map ML categories + VirusTotal status to a Phase 2 assessment label.

    Returns {"label", "level", "color"}. Rules: external malicious
    detections or an ML phishing/malware verdict mean a potential threat;
    suspicious vendors or a defacement-only verdict mean suspicious
    activity; a clean report plus benign ML is "no known threat" (never
    "safe"); unknown/skipped external evidence is inconclusive; an
    unavailable API is labelled as such when nothing else flags a threat.
    """
    categories = _ml_categories(ml_predictions)
    vt_status = str(vt_status or "skipped").lower()
    strong_threat = any(c in ("phishing", "malware") for c in categories)
    any_threat = any(c != "benign" for c in categories)

    if vt_status == "threat_detected" or strong_threat:
        label, level = HYBRID_POTENTIAL_THREAT, "danger"
    elif vt_status == "suspicious" or any_threat:
        label, level = HYBRID_SUSPICIOUS, "warning"
    elif vt_status in ("api_unavailable", "not_configured"):
        label, level = HYBRID_API_UNAVAILABLE, "caution"
    elif vt_status == "no_known_threat" and categories:
        label, level = HYBRID_NO_KNOWN_THREAT, "ok"
    else:  # unknown, skipped, invalid, or no ML prediction
        label, level = HYBRID_INCONCLUSIVE, "info"
    return {"label": label, "level": level,
            "color": _LEVEL_COLORS.get(level, COLORS["text_secondary"])}


def hybrid_banner_html(status_label, level, headline, explanation, conflict=False):
    """HYBRID THREAT ASSESSMENT banner (text escaped, level colour-coded)."""
    color = _LEVEL_COLORS.get(level, COLORS["text_secondary"])
    conflict_html = (
        '<div class="pg-hybrid-conflict">The local ML prediction and the '
        "VirusTotal evidence disagree. Both are shown separately; neither "
        "has been relabelled.</div>" if conflict else ""
    )
    return (
        f'<div class="pg-hybrid pg-hybrid-{html.escape(str(level))}" '
        f'style="border-color:{color}">'
        f'<div class="pg-hybrid-status" style="color:{color}">'
        f"{html.escape(str(status_label))}</div>"
        f'<div class="pg-hybrid-headline">{html.escape(str(headline))}</div>'
        f'<div class="pg-hybrid-explanation">{html.escape(str(explanation))}</div>'
        f"{conflict_html}</div>"
    )


def feature_rows(features):
    """Ordered [(label, display value)] for the extracted-features grid."""
    features = features or {}
    rows = []
    for name in FEATURE_ORDER:
        value = features.get(name)
        if name in ("has_at_symbol", "has_ip_address",
                        "hostname_has_digit", "hostname_has_hyphen"):
            display = "Yes" if value else "No"
        elif value is None:
            display = "—"
        elif isinstance(value, float):
            display = f"{value:.3f}"
        else:
            display = str(value)
        rows.append((FEATURE_LABELS[name], display))
    return rows


def feature_grid_html(features):
    cells = "".join(
        '<div class="pg-feature-cell">'
        f'<div class="pg-feature-label">{html.escape(label)}</div>'
        f'<div class="pg-feature-value">{html.escape(display)}</div></div>'
        for label, display in feature_rows(features)
    )
    return f'<div class="pg-feature-grid">{cells}</div>'


def cleared_scan_state():
    """Session-state values after Clear / a failed scan (pure, testable)."""
    return {"scanner_url": "", "last_scan": None, "scan_error": None}


def scan_result_is_current(result, current_url):
    """True only when a stored result belongs to the URL in the input box."""
    if not result:
        return False
    return str(result.get("url", "")).strip() == str(current_url or "").strip()


# ---------------------------------------------------------------------------
# Phase 3 Model Analytics helpers (pure, unit-tested)
#
# Everything below derives display data from the real metrics.json dict
# passed in by app.py. Missing/malformed sections yield empty results
# (None / []) instead of raising, so the analytics page can show an
# honest unavailable state without affecting other pages. No number is
# hard-coded here: insights are computed from the metrics at runtime.
# ---------------------------------------------------------------------------

# Display order for analytics: primary model first, baseline second.
ANALYTICS_MODEL_ORDER = ["Improved (TF-IDF + lexical)", "Random Forest",
                         "Logistic Regression"]
MODEL_ROLES = {
    "Improved (TF-IDF + lexical)": "Primary model",
    "Random Forest": "Comparison",
    "Logistic Regression": "Baseline",
}

FEATURE_LABELS = {
    "url_length": "URL length",
    "hostname_length": "Hostname length",
    "num_dots": "Number of dots",
    "num_hyphens": "Number of hyphens",
    "num_slashes": "Number of slashes",
    "num_digits": "Number of digits",
    "num_special_chars": "Special characters",
    "has_at_symbol": "@ symbol present",
    "has_ip_address": "IP address hostname",
    "suspicious_word_count": "Suspicious word count",
    "subdomain_count": "Subdomain count",
    "digit_ratio": "Digit ratio",
    "hostname_entropy": "Hostname entropy",
    "tld_length": "TLD length",
    "hostname_vowel_ratio": "Hostname vowel ratio",
    "max_label_length": "Longest hostname label",
    "hostname_has_digit": "Digit in hostname",
    "hostname_has_hyphen": "Hyphen in hostname",
    "hostname_label_count": "Hostname labels",
}


def _safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None  # reject NaN


def _safe_int(value):
    number = _safe_float(value)
    return int(number) if number is not None else None


def _evaluation(metrics):
    if not isinstance(metrics, dict):
        return {}
    evaluation = metrics.get("evaluation")
    return evaluation if isinstance(evaluation, dict) else {}


def analytics_model_names(metrics):
    """Model names present in metrics evaluation, in display order."""
    evaluation = _evaluation(metrics)
    ordered = [name for name in ANALYTICS_MODEL_ORDER if name in evaluation]
    ordered += [name for name in evaluation if name not in ordered]
    return ordered


def analytics_available(metrics):
    """True when at least one model has a usable classification report."""
    for result in _evaluation(metrics).values():
        if isinstance(result, dict) and isinstance(
                result.get("classification_report"), dict):
            return True
    return False


def _report(metrics, model_name):
    result = _evaluation(metrics).get(model_name) or {}
    report = result.get("classification_report")
    return report if isinstance(report, dict) else {}


def _class_metrics(metrics, model_name, category):
    entry = _report(metrics, model_name).get(category)
    return entry if isinstance(entry, dict) else {}


def best_model_name(metrics):
    """Model with the highest held-out accuracy, or None."""
    best, best_accuracy = None, None
    for name in analytics_model_names(metrics):
        accuracy = _safe_float((_evaluation(metrics).get(name) or {}).get("test_accuracy"))
        if accuracy is not None and (best_accuracy is None or accuracy > best_accuracy):
            best, best_accuracy = name, accuracy
    return best


def headline_kpis(metrics):
    """Headline analytics numbers from metrics.json, or None if unusable."""
    if not analytics_available(metrics):
        return None
    best = best_model_name(metrics)
    if best is None:
        return None
    result = _evaluation(metrics).get(best) or {}
    macro = _class_metrics(metrics, best, "macro avg")
    phishing = _class_metrics(metrics, best, "phishing")
    dataset = metrics.get("dataset") if isinstance(metrics.get("dataset"), dict) else {}
    training = metrics.get("training") if isinstance(metrics.get("training"), dict) else {}
    return {
        "best_model": best,
        "accuracy": _safe_float(result.get("test_accuracy")),
        "macro_f1": _safe_float(macro.get("f1-score", macro.get("macro F1"))),
        "phishing_recall": _safe_float(
            result.get("phishing_recall", phishing.get("recall"))),
        "phishing_precision": _safe_float(phishing.get("precision")),
        "dataset_size": _safe_int(dataset.get("final_usable_records")),
        "training_size": _safe_int(training.get("training_samples")),
        "test_size": _safe_int(training.get("testing_samples")),
    }


# (key, label, extractor, higher_is_better). Extractors take
# (result, report) for one model and return a float or None.
_COMPARISON_SPECS = [
    ("accuracy", "Accuracy",
     lambda r, rep: _safe_float(r.get("test_accuracy")), True),
    ("macro_precision", "Macro precision",
     lambda r, rep: _safe_float((rep.get("macro avg") or {}).get("precision")), True),
    ("macro_recall", "Macro recall",
     lambda r, rep: _safe_float((rep.get("macro avg") or {}).get("recall")), True),
    ("macro_f1", "Macro F1",
     lambda r, rep: _safe_float((rep.get("macro avg") or {}).get(
         "f1-score", (rep.get("macro avg") or {}).get("macro F1"))), True),
    ("weighted_f1", "Weighted F1",
     lambda r, rep: _safe_float((rep.get("weighted avg") or {}).get("f1-score")), True),
    ("phishing_precision", "Phishing precision",
     lambda r, rep: _safe_float((rep.get("phishing") or {}).get("precision")), True),
    ("phishing_recall", "Phishing recall",
     lambda r, rep: _safe_float(r.get(
         "phishing_recall", (rep.get("phishing") or {}).get("recall"))), True),
    ("phishing_f1", "Phishing F1",
     lambda r, rep: _safe_float((rep.get("phishing") or {}).get("f1-score")), True),
    ("benign_fpr", "Benign false-positive rate (lower is better)",
     lambda r, rep: _safe_float(
         (r.get("benign_false_positives") or {}).get(
             "benign_false_positive_rate")), False),
    ("benign_to_phishing", "Benign → phishing rate (lower is better)",
     lambda r, rep: _safe_float(
         (r.get("benign_false_positives") or {}).get(
             "benign_to_phishing_rate")), False),
    ("train_accuracy", "Training accuracy",
     lambda r, rep: _safe_float(r.get("train_accuracy")), True),
    ("train_test_gap", "Train–test accuracy gap",
     lambda r, rep: (
         _safe_float(r.get("train_accuracy")) - _safe_float(r.get("test_accuracy"))
         if _safe_float(r.get("train_accuracy")) is not None
         and _safe_float(r.get("test_accuracy")) is not None else None), False),
]


def comparison_rows(metrics):
    """Side-by-side comparison rows with per-row winner detection.

    Each row: {key, label, values: {model: float|None}, winner: model|None}.
    ``winner`` is None on ties or when fewer than two values exist.
    """
    names = analytics_model_names(metrics)
    rows = []
    for key, label, extractor, higher_is_better in _COMPARISON_SPECS:
        values = {}
        for name in names:
            result = _evaluation(metrics).get(name) or {}
            values[name] = extractor(result, _report(metrics, name))
        present = {n: v for n, v in values.items() if v is not None}
        winner = None
        if len(present) >= 2:
            target = (max if higher_is_better else min)(present.values())
            leaders = [n for n, v in present.items() if v == target]
            winner = leaders[0] if len(leaders) == 1 else None
        rows.append({"key": key, "label": label, "values": values,
                     "winner": winner, "higher_is_better": higher_is_better})
    return rows


def comparison_chart_data(metrics, keys=("accuracy", "macro_f1",
                                           "phishing_precision", "phishing_recall")):
    """{labels, series: {model: [percent,...]}} for a grouped bar chart."""
    rows = {row["key"]: row for row in comparison_rows(metrics)}
    labels, series = [], {name: [] for name in analytics_model_names(metrics)}
    for key in keys:
        row = rows.get(key)
        if row is None:
            continue
        labels.append(row["label"])
        for name in series:
            value = row["values"].get(name)
            series[name].append(value * 100 if value is not None else 0.0)
    return {"labels": labels, "series": series}


def per_class_rows(metrics, model_name):
    """Precision/recall/F1/support per category for one model."""
    rows = []
    for category in CATEGORY_ORDER:
        entry = _class_metrics(metrics, model_name, category)
        rows.append({
            "category": category,
            "label": CATEGORY_LABELS[category],
            "color": CATEGORY_COLORS[category],
            "precision": _safe_float(entry.get("precision")),
            "recall": _safe_float(entry.get("recall")),
            "f1": _safe_float(entry.get("f1-score")),
            "support": _safe_int(entry.get("support")),
        })
    return rows


def per_class_recall_comparison(metrics):
    """[{category, label, color, values: {model: recall}}] for charting."""
    names = analytics_model_names(metrics)
    return [{
        "category": category,
        "label": CATEGORY_LABELS[category],
        "color": CATEGORY_COLORS[category],
        "values": {
            name: _safe_float(_class_metrics(metrics, name, category).get("recall"))
            for name in names
        },
    } for category in CATEGORY_ORDER]


def confusion_matrix_data(metrics, model_name):
    """Validated 4x4 confusion matrix (list of int rows) or None.

    Rows are actual categories, columns predicted, both in
    CATEGORY_ORDER (the label_map order used in training).
    """
    result = _evaluation(metrics).get(model_name) or {}
    matrix = result.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != len(CATEGORY_ORDER):
        return None
    cleaned = []
    for row in matrix:
        if not isinstance(row, list) or len(row) != len(CATEGORY_ORDER):
            return None
        values = [_safe_int(value) for value in row]
        if any(value is None or value < 0 for value in values):
            return None
        cleaned.append(values)
    return cleaned


def confusion_row_totals(matrix):
    return [sum(row) for row in matrix] if matrix else []


def confusion_support_matches(metrics, model_name):
    """True when confusion row totals equal per-class test support."""
    matrix = confusion_matrix_data(metrics, model_name)
    if matrix is None:
        return False
    supports = [row["support"] for row in per_class_rows(metrics, model_name)]
    return confusion_row_totals(matrix) == supports


def feature_importance_rows(metrics):
    """Random Forest importances sorted descending, with percentages."""
    if not isinstance(metrics, dict):
        return []
    importance = metrics.get("feature_importance")
    if not isinstance(importance, dict):
        return []
    rows = []
    for feature, value in importance.items():
        number = _safe_float(value)
        if number is None:
            continue
        rows.append({
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature.replace("_", " ").title()),
            "value": number,
            "percent": number * 100,
        })
    rows.sort(key=lambda row: row["value"], reverse=True)
    return rows


def cross_validation_rows(metrics):
    """Per-model 3-fold CV means and fold values, display order."""
    if not isinstance(metrics, dict):
        return []
    cv = metrics.get("cross_validation")
    if not isinstance(cv, dict):
        return []
    rows = []
    for name in analytics_model_names(metrics):
        entry = cv.get(name)
        if not isinstance(entry, dict):
            continue
        rows.append({
            "model": name,
            "mean_accuracy": _safe_float(entry.get("mean_accuracy")),
            "mean_macro_precision": _safe_float(entry.get("mean_macro_precision")),
            "mean_macro_recall": _safe_float(entry.get("mean_macro_recall")),
            "mean_macro_f1": _safe_float(entry.get("mean_macro_f1")),
            "fold_accuracy": [_safe_float(v) for v in entry.get("fold_accuracy") or []],
            "fold_macro_f1": [_safe_float(v) for v in entry.get("fold_macro_f1") or []],
        })
    return rows


def dataset_split_rows(metrics):
    """Per-category dataset/train/test counts with dataset share."""
    if not isinstance(metrics, dict):
        return []
    dataset = metrics.get("dataset") if isinstance(metrics.get("dataset"), dict) else {}
    training = metrics.get("training") if isinstance(metrics.get("training"), dict) else {}
    distribution = dataset.get("final_class_distribution") or {}
    train_counts = training.get("train_class_counts") or {}
    test_counts = training.get("test_class_counts") or {}
    total = sum(_safe_int(distribution.get(name)) or 0 for name in CATEGORY_ORDER)
    rows = []
    for category in CATEGORY_ORDER:
        count = _safe_int(distribution.get(category))
        rows.append({
            "category": category,
            "label": CATEGORY_LABELS[category],
            "color": CATEGORY_COLORS[category],
            "total": count,
            "share": (count / total) if count is not None and total > 0 else None,
            "train": _safe_int(train_counts.get(category)),
            "test": _safe_int(test_counts.get(category)),
        })
    return rows


def analytics_insights(metrics):
    """Honest, data-derived observations (strings) from metrics.json."""
    if not analytics_available(metrics):
        return []
    insights = []
    names = analytics_model_names(metrics)
    best = best_model_name(metrics)
    evaluation = _evaluation(metrics)
    if best and len(names) >= 2:
        others = [n for n in names if n != best]
        best_acc = _safe_float((evaluation.get(best) or {}).get("test_accuracy"))
        for other in others:
            other_acc = _safe_float((evaluation.get(other) or {}).get("test_accuracy"))
            if best_acc is not None and other_acc is not None:
                insights.append(
                    f"{best} leads {other} by "
                    f"{(best_acc - other_acc) * 100:.1f} percentage points of "
                    f"held-out accuracy ({format_percent(best_acc)} vs "
                    f"{format_percent(other_acc)}).")
            best_recall = _safe_float((evaluation.get(best) or {}).get("phishing_recall"))
            other_recall = _safe_float((evaluation.get(other) or {}).get("phishing_recall"))
            if best_recall is not None and other_recall is not None:
                missed = _safe_int((evaluation.get(other) or {}).get("phishing_missed"))
                actual = _safe_int((evaluation.get(other) or {}).get("phishing_actual"))
                detail = (f" — it missed {format_count(missed)} of "
                          f"{format_count(actual)} phishing URLs in the test set"
                          if missed is not None and actual else "")
                insights.append(
                    f"Phishing recall is the decisive gap: {best} catches "
                    f"{format_percent(best_recall)} of phishing URLs while "
                    f"{other} catches {format_percent(other_recall)}{detail}. "
                    f"That is why {other} is only a baseline in the scanner.")
    if best:
        result = evaluation.get(best) or {}
        train_acc = _safe_float(result.get("train_accuracy"))
        test_acc = _safe_float(result.get("test_accuracy"))
        if train_acc is not None and test_acc is not None:
            gap = (train_acc - test_acc) * 100
            insights.append(
                f"{best} training accuracy is {format_percent(train_acc)} vs "
                f"{format_percent(test_acc)} on the held-out test set "
                f"(gap {gap:.1f} points) — some overfitting to training "
                "patterns, so test metrics are the honest estimate.")
    distribution = dataset_distribution(metrics)
    if distribution:
        counts = [count for _, count, _ in distribution if count > 0]
        if len(counts) >= 2:
            largest = max(distribution, key=lambda item: item[1])
            smallest = min(distribution, key=lambda item: item[1])
            insights.append(
                f"The dataset is imbalanced: {CATEGORY_LABELS[largest[0]]} "
                f"({format_count(largest[1])} URLs) outnumbers "
                f"{CATEGORY_LABELS[smallest[0]]} ({format_count(smallest[1])}) "
                f"by about {largest[1] / smallest[1]:.1f}×, which is why macro "
                "averages and per-class recall matter more than raw accuracy.")
    importance = feature_importance_rows(metrics)
    if importance:
        top = importance[0]
        insights.append(
            f"The strongest Random Forest signal is “{top['label']}” "
            f"({top['percent']:.1f}% importance) — the model leans on URL "
            "structure, not page content, so it cannot see what a page does.")
    insights.append(
        "Methodology caveat: the split is random (stratified), so "
        "same-domain near-duplicate URLs can appear in both train and test "
        "and flatter these scores. A domain-group split would give a "
        "stricter estimate.")
    return insights


def _table_html(headers, body_rows):
    head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    return ('<div class="pg-table-wrap"><table class="pg-table">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
            "</table></div>")


def comparison_table_html(rows, model_names):
    """Comparison table; the better value per row is highlighted."""
    headers = ["Metric"] + [
        f"{name} ({MODEL_ROLES[name]})" if name in MODEL_ROLES else name
        for name in model_names
    ]
    body = []
    for row in rows:
        cells = [f'<td class="pg-table-label">{html.escape(row["label"])}</td>']
        for name in model_names:
            value = row["values"].get(name)
            css = ' class="pg-table-winner"' if row["winner"] == name else ""
            cells.append(f"<td{css}>{format_percent(value)}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return _table_html(headers, body)


def per_class_table_html(rows):
    """Per-class precision/recall/F1/support with category colour chips."""
    body = []
    for row in rows:
        chip = (f'<span class="pg-cat-dot" style="background:{row["color"]}"></span>'
                f'{html.escape(row["label"])}')
        body.append(
            f'<tr><td class="pg-table-label">{chip}</td>'
            f"<td>{format_percent(row['precision'])}</td>"
            f"<td>{format_percent(row['recall'])}</td>"
            f"<td>{format_percent(row['f1'])}</td>"
            f"<td>{format_count(row['support'])}</td></tr>")
    return _table_html(["Category", "Precision", "Recall", "F1", "Support"], body)


def cross_validation_table_html(rows):
    body = []
    for row in rows:
        folds = ", ".join(format_percent(v) for v in row["fold_accuracy"]
                          if v is not None) or "—"
        body.append(
            f'<tr><td class="pg-table-label">{html.escape(row["model"])}</td>'
            f"<td>{format_percent(row['mean_accuracy'])}</td>"
            f"<td>{format_percent(row['mean_macro_precision'])}</td>"
            f"<td>{format_percent(row['mean_macro_recall'])}</td>"
            f"<td>{format_percent(row['mean_macro_f1'])}</td>"
            f"<td>{html.escape(folds)}</td></tr>")
    return _table_html(
        ["Model", "Mean accuracy", "Mean macro precision", "Mean macro recall",
         "Mean macro F1", "Fold accuracies"], body)


def dataset_split_table_html(rows):
    body = []
    for row in rows:
        chip = (f'<span class="pg-cat-dot" style="background:{row["color"]}"></span>'
                f'{html.escape(row["label"])}')
        body.append(
            f'<tr><td class="pg-table-label">{chip}</td>'
            f"<td>{format_count(row['total'])}</td>"
            f"<td>{format_percent(row['share'])}</td>"
            f"<td>{format_count(row['train'])}</td>"
            f"<td>{format_count(row['test'])}</td></tr>")
    return _table_html(["Category", "Dataset", "Share", "Train", "Test"], body)


def insights_html(insights):
    items = "".join(f"<li>{html.escape(text)}</li>" for text in insights)
    return f'<div class="pg-panel pg-insights"><ul>{items}</ul></div>'



# ---------------------------------------------------------------------------
# Phase 4 Scan History helpers (pure, unit-tested)
#
# History lives only in st.session_state (app.py owns it); these helpers
# normalise, search, filter, sort, summarise, and export the records the
# caller passes in. Nothing here persists URLs anywhere, and no record
# ever contains an API key. Records written before Phase 4 only carry
# timestamp/url/category/virustotal label; normalisation derives what it
# can and detail extraction reports the rest as not recorded.
# ---------------------------------------------------------------------------

# VirusTotal status value -> (filter/display label, chip colour).
VT_HISTORY_STATUSES = {
    "threat_detected": ("Threat detected", COLORS["danger"]),
    "suspicious": ("Suspicious", COLORS["warning"]),
    "no_known_threat": ("No known threat found", COLORS["success"]),
    "unknown": ("Unknown", COLORS["warning"]),
    "api_unavailable": ("API unavailable", COLORS["warning"]),
    "not_configured": ("Not configured", COLORS["text_secondary"]),
    "invalid_url": ("Invalid URL", COLORS["text_secondary"]),
    "skipped": ("Skipped", COLORS["text_secondary"]),
}

# Labels stored by earlier phases -> status value, so old session records
# still filter and display correctly.
_VT_LABEL_TO_STATUS = {
    "threat detected": "threat_detected",
    "suspicious": "suspicious",
    "no known threat found": "no_known_threat",
    "unknown": "unknown",
    "unknown (no virustotal report)": "unknown",
    "api unavailable": "api_unavailable",
    "not configured": "not_configured",
    "invalid url": "invalid_url",
    "skipped": "skipped",
    "skipped (external check off)": "skipped",
}

HISTORY_SORT_OPTIONS = ("Newest First", "Oldest First",
                        "Highest Threat Priority", "Lowest Threat Priority")
HISTORY_THREAT_STATUS_OPTIONS = ("All", "Threat Detected", "Suspicious",
                                 "No Known Threat Found", "Inconclusive",
                                 "API Unavailable")
HISTORY_DATE_RANGE_OPTIONS = ("All Time", "Today", "Last 7 Days",
                              "Last 30 Days", "Custom Range")
# Threat-status filter label -> stored overall (hybrid) assessment.
_THREAT_STATUS_TO_OVERALL = {
    "threat detected": "Potential Threat Detected",
    "suspicious": "Suspicious Activity",
    "no known threat found": "No Known Threat Found",
    "inconclusive": "Inconclusive",
    "api unavailable": "API Unavailable",
}


def vt_status_label(status):
    """Display label for a VirusTotal status value (never a verdict)."""
    return VT_HISTORY_STATUSES.get(
        str(status or "").lower(), (str(status or "Unknown"), None))[0]


def _record_value(record, name, default=None):
    if isinstance(record, dict):
        value = record.get(name, default)
    else:
        value = getattr(record, name, default)
    return default if value is None else value


def history_record_from_result(result):
    """Build a history record from a completed scanner result.

    Carries the full report payload already computed by the scanner (both
    model predictions + probabilities, VirusTotal fields, hybrid
    assessment, extracted features) so scan_history.py can persist it and
    the detail view never re-runs models or the API. Contains no secrets
    and no raw VirusTotal response.
    """
    result = result or {}
    vt = result.get("vt_result")
    hybrid = result.get("hybrid")
    hybrid_status = result.get("hybrid_status") or {}
    vt_status = (_record_value(vt, "status")
                 if vt is not None else "skipped")
    return {
        "timestamp": result.get("timestamp") or "",
        "url": result.get("url") or "",
        "category": result.get("primary_category") or "",
        "primary_model": result.get("primary_model") or "",
        # Display label kept for dashboard back-compatibility.
        "virustotal": vt_status_label(vt_status),
        "vt_status": vt_status,
        "vt": {
            "status": vt_status,
            "message": _record_value(vt, "message", ""),
            "malicious": _record_value(vt, "malicious", 0),
            "suspicious": _record_value(vt, "suspicious", 0),
            "harmless": _record_value(vt, "harmless", 0),
            "undetected": _record_value(vt, "undetected", 0),
            "total_vendors": _record_value(vt, "total_vendors", 0),
            "last_analysis_date": _record_value(vt, "last_analysis_date"),
            "reputation": _record_value(vt, "reputation"),
            "times_submitted": _record_value(vt, "times_submitted"),
            "http_status": _record_value(vt, "http_status"),
            "from_cache": bool(_record_value(vt, "from_cache", False)),
        } if vt is not None else None,
        "vt_enabled": bool(result.get("vt_enabled", vt is not None)),
        "hybrid_status": hybrid_status.get("label") or "",
        "hybrid_level": hybrid_status.get("level") or "",
        "hybrid": {
            "headline": _record_value(hybrid, "headline", ""),
            "explanation": _record_value(hybrid, "explanation", ""),
            "conflict": bool(_record_value(hybrid, "conflict", False)),
        } if hybrid is not None else None,
        "ml_predictions": result.get("ml_predictions") or {},
        "agreement": result.get("agreement") or {},
        "uncertainty": result.get("uncertainty") or {},
        "features": result.get("features") or {},
        "gemini": result.get("gemini"),
    }


def normalize_history_entry(entry):
    """Return a display-ready copy of one history record.

    Derives the VirusTotal status from the stored label for pre-Phase-4
    records and fills safe defaults; never invents detail that was not
    recorded.
    """
    entry = dict(entry or {})
    vt = entry.get("vt") if isinstance(entry.get("vt"), dict) else None
    status = str(entry.get("vt_status")
                 or (vt or {}).get("status") or "").lower()
    if status not in VT_HISTORY_STATUSES:
        status = _VT_LABEL_TO_STATUS.get(
            str(entry.get("virustotal") or "").strip().lower(), "unknown")
    category = str(entry.get("category") or "").lower()
    predictions = entry.get("ml_predictions") or {}
    def _prediction(model, field):
        value = entry.get(field) or (predictions.get(model) or {}).get("category")
        return str(value or "").lower()
    scan_id = entry.get("id", entry.get("scan_id"))
    return {
        **entry,
        "id": scan_id,
        "scan_id": scan_id,
        "timestamp": str(entry.get("timestamp") or ""),
        "url": str(entry.get("url") or ""),
        "masked_url": mask_url_query(entry.get("url") or ""),
        "logistic_regression_prediction": _prediction(
            "Logistic Regression", "logistic_regression_prediction"),
        "random_forest_prediction": _prediction(
            "Random Forest", "random_forest_prediction"),
        "overall_assessment": str(entry.get("hybrid_status") or ""),
        "category": category,
        "category_label": CATEGORY_LABELS.get(category, category or "Unknown"),
        "primary_model": str(entry.get("primary_model") or ""),
        "vt_status": status,
        "virustotal": vt_status_label(status),
        "vt": vt,
        "hybrid_status": str(entry.get("hybrid_status") or ""),
        "has_detail": bool(entry.get("ml_predictions") or vt
                           or entry.get("features")),
    }


def mask_url_query(url):
    """Hide sensitive URL parts for table/dashboard previews.

    Query-parameter values (and any password in userinfo / fragment) are
    replaced with "***"; parameter names stay visible so the URL is still
    recognisable. The full URL is shown only in the detail view and in
    the user-initiated CSV export.
    """
    text = str(url or "")
    if "?" not in text and "#" not in text and "@" not in text:
        return text
    try:
        parts = urlsplit(text)
    except ValueError:
        return re.sub(r"([?&][^=&#]+)=[^&#]*", r"\1=***", text)
    netloc = parts.netloc
    if "@" in netloc:
        userinfo, host = netloc.rsplit("@", 1)
        if ":" in userinfo:
            userinfo = userinfo.split(":", 1)[0] + ":***"
        netloc = f"{userinfo}@{host}"
    query = "&".join(
        f"{name}=***" if value else name
        for name, value in parse_qsl(parts.query, keep_blank_values=True))
    fragment = "***" if parts.fragment else ""
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def parse_history_timestamp(value):
    """Parse a stored timestamp to an aware datetime, or None."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%d %H:%M:%S UTC"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def history_date_range_bounds(option, today=None, custom_start=None,
                              custom_end=None):
    """(from, to_exclusive, error) for a date-range filter option.

    Mirrors scan_history.date_range_bounds for in-memory records:
    calendar ranges in UTC including today; Custom Range is inclusive
    at both ends and an inverted range returns an error message.
    """
    option = str(option or "All Time").strip().lower()
    if option in ("all time", "all", ""):
        return None, None, None
    today = today or datetime.now(timezone.utc).date()
    start_of_today = datetime(today.year, today.month, today.day,
                              tzinfo=timezone.utc)
    if option == "today":
        return start_of_today, start_of_today + timedelta(days=1), None
    if option == "last 7 days":
        return (start_of_today - timedelta(days=6),
                start_of_today + timedelta(days=1), None)
    if option == "last 30 days":
        return (start_of_today - timedelta(days=29),
                start_of_today + timedelta(days=1), None)
    if option == "custom range":
        if custom_start is None or custom_end is None:
            return None, None, "Choose both a start and an end date."
        if custom_end < custom_start:
            return None, None, ("Invalid date range: the end date is "
                                "before the start date.")
        start = datetime(custom_start.year, custom_start.month,
                         custom_start.day, tzinfo=timezone.utc)
        end = datetime(custom_end.year, custom_end.month, custom_end.day,
                       tzinfo=timezone.utc) + timedelta(days=1)
        return start, end, None
    return None, None, f"Unknown date range: {option}."


def threat_status_matches(record, threat_status):
    """True if a record matches a Threat Status filter label."""
    value = str(threat_status or "All").strip().lower()
    if value in ("all", ""):
        return True
    overall = _THREAT_STATUS_TO_OVERALL.get(value)
    if overall is None:
        return record.get("hybrid_status") == threat_status
    if overall == "Potential Threat Detected":
        return (record.get("hybrid_status") == overall
                or record.get("vt_status") == "threat_detected")
    return record.get("hybrid_status") == overall


def threat_priority(record):
    """Deterministic sort key for threat-priority ordering.

    Derived only from the stored overall assessment, then the primary
    category. This is a presentation ordering, not a measured risk
    score, and is never displayed as a number. Lower sorts first for
    "Highest Threat Priority".
    """
    overall_rank = {
        "Potential Threat Detected": 0,
        "Suspicious Activity": 1,
        "API Unavailable": 2,
        "Inconclusive": 3,
        "No Known Threat Found": 4,
    }.get(record.get("hybrid_status"), 5)
    category_rank = {"malware": 0, "phishing": 0,
                     "defacement": 1, "benign": 2}.get(
                         record.get("category"), 3)
    return (overall_rank, category_rank)


def filter_history(history, search="", category="All", vt_status="All",
                   sort="Newest First", threat_status="All",
                   date_from=None, date_to=None):
    """Search + category/threat/date filters + sorting, combined.

    Search matches URL, scan ID, and predicted category. ``vt_status``
    is the legacy VirusTotal-result filter; ``threat_status`` is the
    Phase 4 overall-assessment filter. ``date_from`` is inclusive and
    ``date_to`` exclusive. Records may arrive in any order; sorting is
    by stored timestamp (then scan ID), except threat-priority sorts,
    which order by threat_priority() first, newest within a priority.
    """
    needle = str(search or "").strip().lower()
    category = str(category or "All").lower()
    vt_value = _VT_LABEL_TO_STATUS.get(
        str(vt_status or "All").strip().lower(),
        str(vt_status or "All").strip().lower())
    start = parse_history_timestamp(date_from) if date_from else None
    end = parse_history_timestamp(date_to) if date_to else None
    matches = []
    for entry in history or []:
        record = normalize_history_entry(entry)
        if needle and not (
                needle in record["url"].lower()
                or needle in str(record.get("scan_id") or "").lower()
                or needle in record["category"]
                or needle in record["category_label"].lower()):
            continue
        if category not in ("all", "") and record["category"] != category:
            continue
        if vt_value not in ("all", "") and record["vt_status"] != vt_value:
            continue
        if not threat_status_matches(record, threat_status):
            continue
        if start or end:
            stamp = parse_history_timestamp(record["timestamp"])
            if stamp is None:
                continue
            if start and stamp < start:
                continue
            if end and stamp >= end:
                continue
        matches.append(record)

    def chronological(record):
        stamp = parse_history_timestamp(record["timestamp"])
        return (stamp.timestamp() if stamp else 0.0,
                record.get("scan_id") or 0)

    sort_value = str(sort or "Newest First").strip().lower()
    if sort_value.startswith("oldest"):
        matches.sort(key=chronological)
    elif sort_value.startswith("highest"):
        matches.sort(key=lambda r: (threat_priority(r),
                                    -chronological(r)[0],
                                    -(r.get("scan_id") or 0)))
    elif sort_value.startswith("lowest"):
        matches.sort(key=lambda r: (tuple(-v for v in threat_priority(r)),
                                    -chronological(r)[0],
                                    -(r.get("scan_id") or 0)))
    else:
        matches.sort(key=chronological, reverse=True)
    return matches


def history_summary(history):
    """Summary-card counts from stored records (zero when empty)."""
    records = [normalize_history_entry(entry) for entry in history or []]
    counts = aggregate_history(records)
    counts["threats_detected"] = sum(
        1 for record in records
        if record["hybrid_status"] == "Potential Threat Detected"
        or record["vt_status"] == "threat_detected")
    counts["suspicious_or_inconclusive"] = sum(
        1 for record in records
        if record["hybrid_status"] in ("Suspicious Activity", "Inconclusive"))
    counts["vt_threats"] = sum(
        1 for record in records if record["vt_status"] == "threat_detected")
    counts["vt_checked"] = sum(
        1 for record in records
        if record["vt_status"] in ("threat_detected", "suspicious",
                                   "no_known_threat", "unknown"))
    return counts


def truncate_url(url, max_length=64):
    """Truncate a URL for list display, keeping the tail visible."""
    text = str(url or "")
    if max_length < 8 or len(text) <= max_length:
        return text
    keep = max_length - 1  # room for the ellipsis
    head = keep * 2 // 3
    tail = keep - head
    return f"{text[:head]}…{text[-tail:]}"


def format_history_timestamp(value):
    """'2026-12-13 20:15 UTC' -> '13 Dec 2026, 20:15 UTC'; else as-is."""
    text = str(value or "").strip()
    if not text:
        return "—"
    parsed = parse_history_timestamp(text)
    if parsed is not None:
        return parsed.strftime("%d %b %Y, %H:%M UTC")
    return text


def _csv_safe(value):
    """Neutralise spreadsheet formula injection in exported cells."""
    text = "" if value is None else str(value)
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


HISTORY_CSV_COLUMNS = [
    "scan_id", "timestamp", "url", "predicted_category",
    "logistic_regression_prediction", "random_forest_prediction",
    "primary_model", "virustotal_status", "vt_malicious",
    "vt_suspicious", "vt_harmless", "vt_undetected", "vt_total_vendors",
    "overall_assessment", "hybrid_explanation",
    "gemini_status", "gemini_assessment", "gemini_evidence_quality",
    "gemini_recommended_action", "gemini_summary",
]


def history_csv(history):
    """CSV text for the given (already filtered) records.

    Full URLs are included here because the export is explicitly
    user-initiated; no API secrets or raw responses are ever included.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(HISTORY_CSV_COLUMNS)
    for entry in history or []:
        record = normalize_history_entry(entry)
        vt = record["vt"] or {}
        hybrid = record.get("hybrid") or {}
        writer.writerow([_csv_safe(value) for value in (
            record.get("scan_id") if record.get("scan_id") is not None else "",
            record["timestamp"],
            record["url"],
            record["category_label"],
            CATEGORY_LABELS.get(record["logistic_regression_prediction"], ""),
            CATEGORY_LABELS.get(record["random_forest_prediction"], ""),
            record["primary_model"],
            record["virustotal"],
            vt.get("malicious", ""),
            vt.get("suspicious", ""),
            vt.get("harmless", ""),
            vt.get("undetected", ""),
            vt.get("total_vendors", ""),
            record["hybrid_status"],
            hybrid.get("explanation", ""),
            (record.get("gemini") or {}).get("status", ""),
            (record.get("gemini") or {}).get("ai_assessment", ""),
            (record.get("gemini") or {}).get("evidence_quality", ""),
            (record.get("gemini") or {}).get("recommended_action", ""),
            (record.get("gemini") or {}).get("summary", ""),
        )])
    return buffer.getvalue()


def history_detail(entry):
    """Stored report payload for one record, with honesty flags.

    ``missing`` lists report sections that were not recorded (older
    records), so the UI can say so instead of fabricating them.
    """
    record = normalize_history_entry(entry)
    missing = []
    if not record.get("ml_predictions"):
        missing.append("Machine learning predictions")
    if record["vt"] is None and record["vt_status"] != "skipped":
        missing.append("VirusTotal counts")
    if not record.get("hybrid") and not record["hybrid_status"]:
        missing.append("Hybrid assessment")
    if not record.get("features"):
        missing.append("Extracted URL features")
    return {
        "record": record,
        "ml_predictions": record.get("ml_predictions") or {},
        "vt": record["vt"],
        "hybrid": record.get("hybrid"),
        "hybrid_status": record["hybrid_status"],
        "hybrid_level": str(record.get("hybrid_level") or ""),
        "features": record.get("features") or {},
        "agreement": record.get("agreement") or {},
        "gemini": record.get("gemini"),
        "missing": missing,
    }


def vt_status_chip_html(status):
    label, color = VT_HISTORY_STATUSES.get(
        str(status or "").lower(),
        (str(status or "Unknown"), COLORS["text_secondary"]))
    return (
        '<span class="pg-chip" '
        f'style="border-color:{color};color:{color}">{html.escape(label)}</span>'
    )


def hybrid_chip_html(status_label, level=""):
    if not status_label:
        return ('<span class="pg-chip" '
                f'style="border-color:{COLORS["border"]};'
                f'color:{COLORS["text_secondary"]}">Not recorded</span>')
    color = _LEVEL_COLORS.get(str(level or "").lower(), COLORS["text_secondary"])
    return (
        '<span class="pg-chip" '
        f'style="border-color:{color};color:{color}">'
        f"{html.escape(str(status_label))}</span>"
    )


def history_row_html(entry):
    """One history list row; query values masked, URL truncated."""
    record = normalize_history_entry(entry)
    model = record["primary_model"] or "Primary model not recorded"
    return (
        '<div class="pg-history-row">'
        '<div class="pg-history-main">'
        f'<div class="pg-history-url" title="{html.escape(record["masked_url"], quote=True)}">'
        f'{html.escape(truncate_url(record["masked_url"]))}</div>'
        f'<div class="pg-history-meta">'
        f'{html.escape(format_history_timestamp(record["timestamp"]))}'
        f' · {html.escape(model)}</div></div>'
        '<div class="pg-history-chips">'
        + category_badge_html(record["category"])
        + vt_status_chip_html(record["vt_status"])
        + hybrid_chip_html(record["hybrid_status"],
                           record.get("hybrid_level", ""))
        + "</div></div>"
    )



# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------

def _category_cell(category):
    if not category:
        return '<span class="pg-history-na">Not recorded</span>'
    return category_badge_html(category)


def history_table_html(history):
    """Professional scan-history table (Phase 4 columns).

    URLs are query-masked and truncated here; the full URL appears only
    in the detail view / CSV export. The Action cell names the inspect
    control rendered directly below the table in app.py.
    """
    headers = ("Scan ID", "Scanned URL", "Date and Time",
               "ML Predicted Category", "Logistic Regression Result",
               "Random Forest Result", "VirusTotal Status",
               "Overall Assessment", "Action")
    head = "".join(f"<th>{html.escape(name)}</th>" for name in headers)
    rows = []
    for entry in history or []:
        record = normalize_history_entry(entry)
        scan_id = record.get("scan_id")
        rows.append(
            "<tr>"
            f"<td>#{html.escape(str(scan_id)) if scan_id is not None else '—'}</td>"
            f'<td class="pg-history-table-url" '
            f'title="{html.escape(record["masked_url"], quote=True)}">'
            f'{html.escape(truncate_url(record["masked_url"], 52))}</td>'
            f"<td>{html.escape(format_history_timestamp(record['timestamp']))}</td>"
            f"<td>{_category_cell(record['category'])}</td>"
            f"<td>{_category_cell(record['logistic_regression_prediction'])}</td>"
            f"<td>{_category_cell(record['random_forest_prediction'])}</td>"
            f"<td>{vt_status_chip_html(record['vt_status'])}</td>"
            f"<td>{hybrid_chip_html(record['hybrid_status'], record.get('hybrid_level', ''))}</td>"
            '<td><span class="pg-history-action">Inspect ↓</span></td>'
            "</tr>")
    return ('<div class="pg-table-wrap pg-history-table-wrap">'
            f'<table class="pg-table pg-history-table"><thead><tr>{head}'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


# ---------------------------------------------------------------------------
# Phase 5: About Project helpers (pure, unit-tested)
#
# Everything numeric here is derived from the metrics dict passed in by
# app.py (the real models/metrics.json). Missing/malformed metrics yield
# honest "not available" values instead of invented numbers.
# ---------------------------------------------------------------------------

PROJECT_TITLE = "Smart Phishing URL Detection and Threat Intelligence"
PROJECT_TYPE = "Artificial Intelligence Project"
UNIVERSITY = "COMSATS University Islamabad, Abbottabad Campus"
INSTRUCTOR = "Areej Bashir Khan"
PROJECT_TEAM = ["Hasham Khan", "Noor Ullah", "Sameer Ali Khan"]
DATASET_SOURCE_URL = (
    "https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset")

ABOUT_PROJECT_PARAGRAPHS = [
    "Malicious URLs are a common route to credential theft, fraud, "
    "defaced websites, and malware downloads. A link can look "
    "convincing while leading somewhere harmful, so identifying "
    "suspicious URLs before opening them matters.",
    "PHISHGUARD AI uses machine learning to classify a URL from its "
    "lexical structure -- patterns in the address itself -- without "
    "visiting the page. Two models classify each URL as Benign, "
    "Defacement, Phishing, or Malware and report class probabilities.",
    "External threat intelligence adds a second opinion: a VirusTotal "
    "lookup reports how many security vendors already flag the URL. "
    "PHISHGUARD AI combines both signals in a hybrid assessment that "
    "shows each result separately and flags disagreements, rather "
    "than hiding them behind a single invented score. It is a "
    "screening aid, not a guarantee that any website is safe.",
]

CATEGORY_DEFINITIONS = {
    "benign": "URLs classified as legitimate or non-malicious by the "
              "trained dataset model.",
    "defacement": "URLs associated with defaced websites.",
    "phishing": "URLs associated with fraudulent attempts to obtain "
                "sensitive information.",
    "malware": "URLs associated with malicious software distribution.",
}

CATEGORY_ICONS = {
    "benign": "check",
    "defacement": "deface",
    "phishing": "alert",
    "malware": "bug",
}

PROJECT_OBJECTIVES = [
    ("shield", "Detect suspicious and malicious URLs",
     "Assess a URL from its lexical structure alone, so a dangerous "
     "link never has to be opened to be screened."),
    ("analytics", "Classify into four categories",
     "Label every scanned URL Benign, Defacement, Phishing, or "
     "Malware, with class probabilities."),
    ("analytics", "Compare machine learning models",
     "Benchmark the improved TF-IDF + lexical pipeline against "
     "Random Forest and a Logistic Regression baseline on the same "
     "held-out test set."),
    ("radar", "Enrich detection with VirusTotal",
     "Cross-check local predictions against VirusTotal vendor "
     "intelligence, shown separately and never merged into an ML label."),
    ("check", "Understandable threat assessments",
     "Present both signals with probabilities and vendor counts, and "
     "flag disagreements instead of hiding them."),
    ("history", "Maintain scan records",
     "Store scans in local SQLite history so previous results can be "
     "searched, filtered, inspected, exported, or deleted later."),
]

# (icon, title, text, layer) -- mirrors the real code path in app.py:
# features.py -> both models -> threat_intel.py -> hybrid_detector.py
# -> scan_history.py. No other external provider is integrated.
ARCHITECTURE_STEPS = [
    ("link", "URL submission", "User pastes a URL or picks a sample; "
     "the address is never visited or downloaded.", "Frontend"),
    ("check", "URL validation", "Only http/https URLs and bare domains "
     "are accepted; malformed input is rejected (features.py).",
     "Frontend"),
    ("scanner", "Feature extraction", "19 lexical features are "
     "extracted from the canonicalised URL string (features.py).",
     "Local ML"),
    ("analytics", "Logistic Regression", "Baseline model predicts one "
     "of four categories with class probabilities.", "Local ML"),
    ("analytics", "Improved TF-IDF + lexical", "Primary pipeline "
     "predicts one of four categories with class probabilities.",
     "Local ML"),
    ("analytics", "Random Forest", "Comparison model predicts one of "
     "four categories with class probabilities.", "Local ML"),
    ("radar", "VirusTotal lookup", "An existing VirusTotal report is "
     "looked up (API v3, lookup only, cached for one hour).",
     "External service"),
    ("shield", "Hybrid assessment", "Both signals are combined into "
     "an explained verdict; conflicts are flagged, unknown is never "
     "labelled safe (hybrid_detector.py).", "Hybrid assessment"),
    ("check", "Results display", "ML cards, vendor counts, and the "
     "hybrid assessment are shown separately.", "Frontend"),
    ("history", "Scan history storage", "The completed scan is stored "
     "in persistent local SQLite history (scan_history.py).",
     "Persistent storage"),
]

ARCHITECTURE_LAYERS = [
    ("Local machine learning", "features.py, ml_pipeline.py (character TF-IDF + lexical), "
     "Random Forest and Logistic Regression running entirely on "
     "this machine."),
    ("External VirusTotal service", "threat_intel.py queries an "
     "existing VirusTotal API v3 report; no URL is submitted or visited."),
    ("Hybrid assessment", "hybrid_detector.py explains how the two "
     "signals relate and flags conflicts."),
    ("Frontend presentation", "app.py and ui.py render the Streamlit "
     "dashboard, scanner, analytics, history, and about pages."),
    ("Persistent storage", "scan_history.py stores completed scans in "
     "local SQLite until the user deletes them."),
]

WORKFLOW_STEPS = [
    ("Step 1: URL Submission", "The user pastes a URL or chooses a "
     "sample. The app never visits or downloads the address."),
    ("Step 2: URL Validation", "Malformed input and unsupported "
     "schemes are rejected with an explanation instead of a prediction."),
    ("Step 3: Feature Extraction", "19 lexical features are counted "
     "from the canonicalised URL string."),
    ("Step 4: Machine Learning Classification", "The improved pipeline, "
     "Random Forest and Logistic Regression each predict Benign, "
     "Defacement, Phishing, or "
     "Malware with probabilities."),
    ("Step 5: VirusTotal Lookup", "An existing VirusTotal report is "
     "looked up when the external check is enabled and configured."),
    ("Step 6: Hybrid Threat Assessment", "Local and external evidence "
     "are combined into an explained assessment with conflicts flagged."),
    ("Step 7: Results Presentation", "Both model results, vendor "
     "counts, and the hybrid assessment are displayed separately."),
    ("Step 8: Scan History Storage", "The completed scan is saved to "
     "local SQLite history for later investigation."),
]

MODULE_MAP = [
    ("app.py", "Streamlit shell and pages: dashboard, scanner, "
     "analytics, history, about."),
    ("ui.py", "PHISHGUARD AI theme, components, and pure display "
     "helpers. Presentation only."),
    ("features.py", "URL validation, canonicalisation, and the 19 "
     "lexical features shared by training and prediction."),
    ("threat_intel.py", "VirusTotal API v3 lookup, response parsing, "
     "error/rate-limit handling, in-memory cache."),
    ("hybrid_detector.py", "Pure rules combining ML predictions with "
     "the VirusTotal result into an explained assessment."),
    ("scan_history.py", "Persistent local SQLite scan-history storage "
     "(parameterised queries, no secrets stored)."),
    ("ml_pipeline.py", "Improved character TF-IDF + lexical pipeline "
     "(raw URL in, four-class probabilities out)."),
    ("uncertainty.py", "Validation-derived confidence bands and "
     "honest verdict wording."),
    ("train_models.py", "Dataset cleaning, training, evaluation, "
     "plots, metrics.json, and the verification report."),
]

TECH_STACK = [
    ("Python", "Main programming language"),
    ("Streamlit", "User interface"),
    ("scikit-learn", "Machine learning models"),
    ("Pandas", "Data processing"),
    ("NumPy", "Data processing"),
    ("Matplotlib", "Data visualization"),
    ("Seaborn", "Data visualization"),
    ("Joblib", "Model persistence"),
    ("Requests", "HTTP client for the VirusTotal API calls"),
    ("VirusTotal API", "External threat intelligence (API v3)"),
]

LIMITATIONS = [
    "Machine learning predictions depend on training data quality: "
    "dataset label noise and class imbalance (benign URLs dominate) "
    "affect performance, especially the Logistic Regression "
    "baseline's phishing recall.",
    "URL lexical features cannot identify every malicious website: "
    "there is no page-content, WHOIS/domain-age, DNS, or TLS "
    "inspection, so shortened or dynamically generated URLs may "
    "evade detection.",
    "VirusTotal results depend on its available intelligence and API "
    "limits (including free-tier rate limits).",
    "New or previously unseen malicious URLs may not appear in "
    "external databases: no VirusTotal report means unknown, not "
    "safe, and an unavailable API result is different from a clean "
    "result.",
    "The hybrid assessment is not a guarantee of website safety. "
    "Predictions are probabilistic and educational -- never use them "
    "as the sole protection against fraud, malware, or credential "
    "theft.",
    "The random stratified split can place same-domain URL variants "
    "in both train and test sets, so held-out accuracy may be "
    "somewhat optimistic.",
    "Scan history is stored locally in SQLite until you delete it; "
    "submitted URLs can be sensitive, so previews mask query "
    "parameters and deletion is always available.",
]

# Proposed only -- none of these is implemented in the current project.
FUTURE_IMPROVEMENTS = [
    "More advanced URL feature extraction.",
    "Character-level URL analysis.",
    "Additional threat intelligence providers.",
    "Improved model tuning and evaluation (including a domain-group "
    "split).",
    "Expanded dataset coverage.",
]


def about_stats(metrics):
    """Headline About numbers from metrics.json, or honest Nones.

    Always returns a dict; numeric fields are None when metrics are
    missing/malformed so the page can show "not available" instead of
    inventing values. Feature/category counts are structural facts of
    the project (19 features, 4 categories), not metrics.
    """
    stats = {
        "dataset_size": None,
        "original_size": None,
        "duplicates_removed": None,
        "training_size": None,
        "test_size": None,
        "best_model": None,
        "accuracy": None,
        "macro_f1": None,
        "phishing_recall": None,
        "phishing_precision": None,
        "feature_count": len(FEATURE_ORDER),
        "category_count": len(CATEGORY_ORDER),
        "metrics_available": False,
    }
    if not isinstance(metrics, dict):
        return stats
    dataset = metrics.get("dataset")
    if isinstance(dataset, dict):
        stats["dataset_size"] = _safe_int(dataset.get("final_usable_records"))
        stats["original_size"] = _safe_int(dataset.get("total_original_records"))
        stats["duplicates_removed"] = _safe_int(dataset.get("removed_duplicates"))
    training = metrics.get("training")
    if isinstance(training, dict):
        stats["training_size"] = _safe_int(training.get("training_samples"))
        stats["test_size"] = _safe_int(training.get("testing_samples"))
    kpis = headline_kpis(metrics)
    if kpis:
        stats.update({
            "best_model": kpis.get("best_model"),
            "accuracy": kpis.get("accuracy"),
            "macro_f1": kpis.get("macro_f1"),
            "phishing_recall": kpis.get("phishing_recall"),
            "phishing_precision": kpis.get("phishing_precision"),
            "metrics_available": True,
        })
        if stats["dataset_size"] is None:
            stats["dataset_size"] = kpis.get("dataset_size")
        if stats["training_size"] is None:
            stats["training_size"] = kpis.get("training_size")
        if stats["test_size"] is None:
            stats["test_size"] = kpis.get("test_size")
    return stats


def category_cards_data(metrics):
    """Four category cards: definition, colour, dataset count/share."""
    distribution = {
        name: (count, share)
        for name, count, share in dataset_distribution(metrics)
    }
    cards = []
    for name in CATEGORY_ORDER:
        count, share = distribution.get(name, (None, None))
        cards.append({
            "category": name,
            "label": CATEGORY_LABELS[name],
            "color": CATEGORY_COLORS[name],
            "icon": CATEGORY_ICONS[name],
            "definition": CATEGORY_DEFINITIONS[name],
            "count": count,
            "share": share,
        })
    return cards


_MODEL_DESCRIPTIONS = {
    "Improved (TF-IDF + lexical)": (
        "Primary model. Character TF-IDF (3-5 grams over the "
        "canonicalised URL) unioned with the 19 lexical features, "
        "classified by multinomial logistic regression; host-only "
        "URLs route to the lexical Random Forest. Selected on "
        "validation data for lower benign false positives with higher "
        "phishing recall; see ML_FALSE_POSITIVE_REPORT.md."
    ),
    "Random Forest": (
        "Comparison model. Classifies URLs using an ensemble of "
        "decision trees (100 trees, random_state=42, as configured in "
        "train_models.py), capturing non-linear interactions between "
        "lexical features."
    ),
    "Logistic Regression": (
        "Baseline model. Classifies URL feature patterns into the four "
        "categories with a linear model behind a StandardScaler "
        "pipeline. Kept for comparison: it misses most phishing URLs, "
        "which is exactly why it is never the default."
    ),
}


def model_cards_data(metrics):
    """Per-model About cards with real headline metrics (or Nones)."""
    cards = []
    for name in ANALYTICS_MODEL_ORDER:
        result = _evaluation(metrics).get(name) or {}
        macro = _class_metrics(metrics, name, "macro avg")
        phishing = _class_metrics(metrics, name, "phishing")
        cards.append({
            "model": name,
            "role": MODEL_ROLES.get(name, ""),
            "description": _MODEL_DESCRIPTIONS.get(name, ""),
            "accuracy": _safe_float(result.get("test_accuracy")),
            "macro_f1": _safe_float(
                macro.get("f1-score", macro.get("macro F1"))),
            "phishing_recall": _safe_float(
                result.get("phishing_recall", phishing.get("recall"))),
            "phishing_precision": _safe_float(phishing.get("precision")),
            "available": bool(result),
        })
    return cards


def dataset_facts(metrics):
    """Ordered (label, value) dataset facts; values are display strings."""
    stats = about_stats(metrics)
    def count(value):
        return format_count(value) if value is not None else "Not available"
    facts = [
        ("Dataset source", DATASET_SOURCE_URL),
        ("Source file", "malicious_phish.csv"),
        ("Original dataset records", count(stats["original_size"])),
        ("Processed records (after cleaning)",
         count(stats["dataset_size"])),
        ("Duplicate URLs removed", count(stats["duplicates_removed"])),
        ("Dataset columns", "2 (url, type) -- the original dataset "
         "columns, not the model inputs"),
        ("Extracted ML features", "19 lexical features derived from "
         "each URL by features.py"),
        ("Classification categories",
         "Benign, Defacement, Phishing, Malware"),
        ("Training samples", count(stats["training_size"])),
        ("Held-out test samples", count(stats["test_size"])),
        ("Split", "Stratified 80/20, zero train/test URL overlap"),
        ("Cross-validation", "3-fold stratified, training set only"),
    ]
    distribution = dataset_distribution(metrics)
    if distribution:
        largest = max(distribution, key=lambda row: row[1])
        smallest = min(distribution, key=lambda row: row[1])
        if smallest[1] > 0:
            facts.append((
                "Class imbalance",
                f"{CATEGORY_LABELS[largest[0]]} outnumbers "
                f"{CATEGORY_LABELS[smallest[0]]} about "
                f"{largest[1] / smallest[1]:.1f} to 1",
            ))
    return facts


def _info_card_html(icon, title, text, accent=None):
    accent = accent or COLORS["accent"]
    return (
        '<div class="pg-card pg-about-card">'
        f'<div class="pg-stat-icon" style="color:{accent}">'
        f"{icon_svg(icon, size=20, color=accent)}</div>"
        f'<div class="pg-about-card-title">{html.escape(str(title))}</div>'
        f'<div class="pg-about-card-text">{html.escape(str(text))}</div>'
        "</div>"
    )


def hero_html(stats):
    """About hero panel with real headline stats (or honest fallback)."""
    stats = stats or {}
    if stats.get("metrics_available"):
        strip = (
            f"{format_count(stats.get('dataset_size'))} cleaned URLs · "
            f"{html.escape(str(stats.get('best_model') or 'Best model'))} "
            f"{format_percent(stats.get('accuracy'))} accuracy · "
            f"{format_percent(stats.get('phishing_recall'))} phishing recall · "
            f"{stats.get('feature_count', 19)} lexical features · "
            f"{stats.get('category_count', 4)} categories"
        )
    else:
        strip = (
            "Evaluation metrics are not available yet — run "
            "python train_models.py to generate models/metrics.json. "
            f"{stats.get('feature_count', 19)} lexical features · "
            f"{stats.get('category_count', 4)} categories"
        )
    return (
        '<div class="pg-hero">'
        '<div class="pg-hero-brand">'
        + shield_logo_svg(58)
        + "<div>"
        + f'<div class="pg-hero-name">PHISHGUARD <span>AI</span></div>'
        + f'<div class="pg-hero-sub">{html.escape(PROJECT_TITLE)}</div>'
        + '<div class="pg-chip-row" style="margin:8px 0 0">'
        + f'<span class="pg-chip">{html.escape(PROJECT_TYPE)}</span>'
        + '<span class="pg-chip">Hybrid detection architecture</span>'
        + "</div>"
        + "</div></div>"
        '<p class="pg-hero-text">A hybrid detection platform built for '
        "the AI Lab at COMSATS University Islamabad, Abbottabad Campus. "
        "Local machine learning classifies a URL as benign, defacement, "
        "phishing, or malware from its lexical structure alone — the "
        "address is never visited — and an optional VirusTotal lookup "
        "adds external vendor intelligence as a second opinion. Both "
        "signals are shown separately, and disagreements are flagged "
        "instead of hidden.</p>"
        f'<div class="pg-hero-strip">{strip}</div>'
        "</div>"
    )


def objectives_html(objectives=None):
    cards = "".join(
        _info_card_html(icon, title, text)
        for icon, title, text in (objectives or PROJECT_OBJECTIVES)
    )
    return f'<div class="pg-about-grid">{cards}</div>'


def category_cards_html(cards):
    parts = []
    for card in cards or []:
        if card.get("count") is not None:
            meta = (
                f"{format_count(card['count'])} URLs · "
                f"{format_percent(card.get('share'))} of dataset"
            )
        else:
            meta = "Dataset count not available"
        parts.append(
            '<div class="pg-card pg-about-card" '
            f'style="border-top:3px solid {card["color"]}">'
            f'<div class="pg-stat-icon" style="color:{card["color"]}">'
            f"{icon_svg(card['icon'], size=20, color=card['color'])}</div>"
            f'<div class="pg-about-card-title" style="color:{card["color"]}">'
            f"{html.escape(card['label'])}</div>"
            f'<div class="pg-about-card-text">{html.escape(card["definition"])}</div>'
            f'<div class="pg-about-card-meta">{html.escape(meta)}</div>'
            "</div>"
        )
    return f'<div class="pg-about-grid">{"".join(parts)}</div>'


def model_cards_html(cards):
    parts = []
    for card in cards or []:
        if card.get("available"):
            metrics_line = (
                f"Accuracy {format_percent(card.get('accuracy'))} · "
                f"Macro F1 {format_percent(card.get('macro_f1'))} · "
                f"Phishing recall {format_percent(card.get('phishing_recall'))} · "
                f"Phishing precision {format_percent(card.get('phishing_precision'))}"
            )
        else:
            metrics_line = "Evaluation metrics not available — retrain to generate them."
        parts.append(
            '<div class="pg-card pg-about-card">'
            f'<div class="pg-model-role">{html.escape(card.get("role", ""))}</div>'
            f'<div class="pg-about-card-title">{html.escape(card["model"])}</div>'
            f'<div class="pg-about-card-text">{html.escape(card["description"])}</div>'
            f'<div class="pg-about-card-meta">{html.escape(metrics_line)}</div>'
            "</div>"
        )
    return f'<div class="pg-about-grid pg-about-grid-2">{"".join(parts)}</div>'


def feature_chips_html():
    chips = "".join(
        f'<span class="pg-chip">{html.escape(FEATURE_LABELS[name])}</span>'
        for name in FEATURE_ORDER
    )
    return f'<div class="pg-chip-row">{chips}</div>'


def architecture_html(steps=None):
    parts = []
    for index, step in enumerate(steps or ARCHITECTURE_STEPS):
        icon, title, text = step[0], step[1], step[2]
        layer = step[3] if len(step) > 3 else ""
        if index:
            parts.append('<div class="pg-arch-arrow" aria-hidden="true">\u2192</div>')
        layer_html = (
            f'<div class="pg-about-card-meta">{html.escape(layer)}</div>'
            if layer else "")
        parts.append(
            '<div class="pg-arch-step">'
            f'<div class="pg-stat-icon">{icon_svg(icon, size=20, color=COLORS["accent"])}</div>'
            f'<div class="pg-arch-title">{html.escape(title)}</div>'
            f'<div class="pg-arch-text">{html.escape(text)}</div>'
            f"{layer_html}"
            "</div>"
        )
    return f'<div class="pg-arch">{"".join(parts)}</div>'


def architecture_layers_html(layers=None):
    cards = "".join(
        _info_card_html("shield", title, text)
        for title, text in (layers or ARCHITECTURE_LAYERS)
    )
    return f'<div class="pg-about-grid">{cards}</div>'


def about_overview_html(paragraphs=None):
    body = "".join(
        f"<p>{html.escape(str(text))}</p>"
        for text in (paragraphs or ABOUT_PROJECT_PARAGRAPHS))
    return f'<div class="pg-panel pg-insights">{body}</div>'


def workflow_html(steps=None):
    cards = "".join(
        _info_card_html("check", title, text)
        for title, text in (steps or WORKFLOW_STEPS))
    return f'<div class="pg-about-grid">{cards}</div>'


def member_initials(name):
    parts = [part for part in str(name).split() if part]
    return "".join(part[0].upper() for part in parts[:2]) or "?"


def project_team_html(members=None, instructor=None, university=None):
    """Team cards (initials only) plus instructor/university cards."""
    members = PROJECT_TEAM if members is None else members
    instructor = INSTRUCTOR if instructor is None else instructor
    university = UNIVERSITY if university is None else university
    parts = []
    for member in members or []:
        name = member.get("name", "") if isinstance(member, dict) else str(member)
        parts.append(
            '<div class="pg-card pg-about-card pg-member">'
            f'<div class="pg-member-avatar">{html.escape(member_initials(name))}</div>'
            f'<div class="pg-about-card-title">{html.escape(str(name))}</div>'
            '<div class="pg-about-card-text">Group member</div>'
            "</div>")
    parts.append(
        '<div class="pg-card pg-about-card pg-member">'
        f'<div class="pg-member-avatar">{html.escape(member_initials(instructor))}</div>'
        f'<div class="pg-about-card-title">{html.escape(str(instructor))}</div>'
        '<div class="pg-about-card-text">Instructor</div>'
        "</div>")
    parts.append(
        '<div class="pg-card pg-about-card pg-member">'
        f'<div class="pg-stat-icon">{icon_svg("shield", size=20, color=COLORS["accent"])}</div>'
        f'<div class="pg-about-card-title">{html.escape(str(university))}</div>'
        '<div class="pg-about-card-text">University</div>'
        "</div>")
    return f'<div class="pg-about-grid">{"".join(parts)}</div>'


def module_map_html(modules=None):
    rows = "".join(
        "<tr>"
        f'<td class="pg-table-label">{html.escape(name)}</td>'
        f"<td>{html.escape(role)}</td>"
        "</tr>"
        for name, role in (modules or MODULE_MAP)
    )
    return (
        '<div class="pg-table-wrap"><table class="pg-table">'
        "<thead><tr><th>Module</th><th>Role</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def dataset_facts_html(facts):
    def cell(value):
        text = str(value)
        if text == DATASET_SOURCE_URL:
            return (f'<a href="{html.escape(text, quote=True)}" '
                    f'target="_blank" rel="noopener noreferrer">'
                    f"{html.escape(text)}</a>")
        return html.escape(text)
    rows = "".join(
        "<tr>"
        f'<td class="pg-table-label">{html.escape(str(label))}</td>'
        f"<td>{cell(value)}</td>"
        "</tr>"
        for label, value in (facts or [])
    )
    return (
        '<div class="pg-table-wrap"><table class="pg-table">'
        "<thead><tr><th>Item</th><th>Detail</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def tech_stack_html(stack=None):
    cards = "".join(
        _info_card_html("analytics", name, role)
        for name, role in (stack or TECH_STACK)
    )
    return f'<div class="pg-about-grid pg-about-grid-tech">{cards}</div>'


def group_members_html(members):
    """Member cards from names or {name, role} dicts (escaped).

    Initials avatars only -- no invented photos, bios, or titles.
    Empty roles are omitted rather than shown as placeholders.
    """
    parts = []
    for member in members or []:
        if isinstance(member, dict):
            name = member.get("name", "")
            role = member.get("role", "")
        else:
            name, role = str(member), ""
        role_html = (
            f'<div class="pg-about-card-text">{html.escape(str(role))}</div>'
            if role and str(role).strip() not in ("-", "\u2014") else "")
        parts.append(
            '<div class="pg-card pg-about-card pg-member">'
            f'<div class="pg-member-avatar">{html.escape(member_initials(name))}</div>'
            f'<div class="pg-about-card-title">{html.escape(str(name))}</div>'
            f"{role_html}"
            "</div>"
        )
    if not parts:
        return empty_state_html(
            "Group members not listed yet",
            "Add names to GROUP_MEMBERS in app.py to show the team here.")
    return f'<div class="pg-about-grid">{"".join(parts)}</div>'


def limitations_html(items=None):
    bullets = "".join(
        f"<li>{html.escape(str(item))}</li>"
        for item in (items or LIMITATIONS)
    )
    return f'<div class="pg-panel pg-insights"><ul>{bullets}</ul></div>'


def future_improvements_html(items=None):
    """Proposed improvements, explicitly labelled not yet implemented."""
    bullets = "".join(
        f"<li>{html.escape(str(item))}</li>"
        for item in (items or FUTURE_IMPROVEMENTS)
    )
    return (
        '<div class="pg-panel pg-insights">'
        "<p><strong>Future improvements (proposed, not yet "
        "implemented):</strong></p>"
        f"<ul>{bullets}</ul></div>")



# From Uiverse.io by doniaskima - https://uiverse.io/doniaskima/happy-turtle-32
# MIT License, Copyright (c) doniaskima (doniaskima)
def button_css():
    """Uiverse happy-turtle-32 button style, adapted for Streamlit.

    All code lives in this Python module (no .css/.html files and no
    custom HTML buttons): the scoped ``pg-btn`` rules below are emitted
    as a Python string and applied to Streamlit's real button elements,
    so callbacks and session state keep working. Streamlit button
    labels are plain text, so the original per-letter ``<span>`` stagger
    cannot be reproduced literally inside ``st.button``; the pill shape,
    uppercase 900-weight label, and the signature slide-reveal hover
    (white overlay sweeping up with
    ``cubic-bezier(0.87, 0, 0.13, 1)`` over 0.2s while the label lifts
    and recolours) are preserved. Colours are mapped onto the
    PHISHGUARD AI theme: default buttons are near-black with a light
    reveal, primary buttons keep the red-orange identity with a white
    reveal, and the active sidebar item stays unambiguously red.
    These rules are emitted after the older button rules in
    ``global_css()`` so they win the cascade for every button.
    """
    c = COLORS
    return f"""
  /* pg-btn: Uiverse happy-turtle-32, scoped to Streamlit buttons only */
  .stButton > button,
  [data-testid="stDownloadButton"] > button,
  [data-testid="stFormSubmitButton"] > button,
  [data-testid="stLinkButton"] > a,
  [data-testid="stSidebar"] .stButton > button {{
    position: relative; isolation: isolate; overflow: hidden;
    display: inline-flex; align-items: center; justify-content: center;
    gap: .45rem; box-sizing: border-box; max-width: 100%;
    min-height: 2.9rem; padding: .72rem 1.5rem;
    border: 1px solid {c["border"]} !important; border-radius: 999px !important;
    background: #000000 !important; color: {c["text"]} !important;
    font-family: inherit; font-size: .82rem; font-weight: 900;
    line-height: 1.25; letter-spacing: .1em; text-align: center;
    text-transform: uppercase; white-space: normal; overflow-wrap: anywhere;
    cursor: pointer; -webkit-tap-highlight-color: transparent;
    transition: color .2s cubic-bezier(0.87, 0, 0.13, 1),
      letter-spacing .2s cubic-bezier(0.87, 0, 0.13, 1),
      border-color .2s cubic-bezier(0.87, 0, 0.13, 1),
      transform .2s cubic-bezier(0.87, 0, 0.13, 1);
  }}
  .stButton > button::before,
  [data-testid="stDownloadButton"] > button::before,
  [data-testid="stFormSubmitButton"] > button::before,
  [data-testid="stLinkButton"] > a::before,
  [data-testid="stSidebar"] .stButton > button::before {{
    content: ""; position: absolute; inset: 0; z-index: 0;
    background: {c["text"]}; border-radius: inherit;
    transform: translateY(101%);
    transition: transform .2s cubic-bezier(0.87, 0, 0.13, 1);
  }}
  .stButton > button > div, .stButton > button p, .stButton > button svg,
  [data-testid="stDownloadButton"] > button > div,
  [data-testid="stDownloadButton"] > button p,
  [data-testid="stDownloadButton"] > button svg,
  [data-testid="stFormSubmitButton"] > button > div,
  [data-testid="stFormSubmitButton"] > button p,
  [data-testid="stLinkButton"] > a > div, [data-testid="stLinkButton"] > a p {{
    position: relative; z-index: 1; margin: 0;
    transition: transform .2s cubic-bezier(0.87, 0, 0.13, 1),
      color .2s cubic-bezier(0.87, 0, 0.13, 1);
  }}
  .stButton > button:hover:not(:disabled),
  [data-testid="stDownloadButton"] > button:hover:not(:disabled),
  [data-testid="stFormSubmitButton"] > button:hover:not(:disabled),
  [data-testid="stLinkButton"] > a:hover,
  [data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {{
    color: #080808 !important; border-color: {c["text"]} !important;
    letter-spacing: .13em;
  }}
  .stButton > button:hover:not(:disabled)::before,
  [data-testid="stDownloadButton"] > button:hover:not(:disabled)::before,
  [data-testid="stFormSubmitButton"] > button:hover:not(:disabled)::before,
  [data-testid="stLinkButton"] > a:hover::before,
  [data-testid="stSidebar"] .stButton > button:hover:not(:disabled)::before {{
    transform: translateY(0);
  }}
  .stButton > button:hover:not(:disabled) > div,
  [data-testid="stDownloadButton"] > button:hover:not(:disabled) > div,
  [data-testid="stFormSubmitButton"] > button:hover:not(:disabled) > div,
  [data-testid="stLinkButton"] > a:hover > div {{
    transform: translateY(-1px);
  }}
  /* Primary / active: red-orange identity, white reveal, dark-red label */
  .stButton > button[kind="primary"],
  .stButton > button[data-testid="baseButton-primary"],
  [data-testid="stDownloadButton"] > button[kind="primary"],
  [data-testid="stFormSubmitButton"] > button[kind="primary"],
  [data-testid="stSidebar"] .stButton > button[kind="primary"],
  [data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"] {{
    background: {c["accent"]} !important; color: #FFFFFF !important;
    border-color: {c["accent"]} !important;
    box-shadow: 0 0 0 1px {c["accent"]};
  }}
  .stButton > button[kind="primary"]::before,
  .stButton > button[data-testid="baseButton-primary"]::before,
  [data-testid="stDownloadButton"] > button[kind="primary"]::before,
  [data-testid="stFormSubmitButton"] > button[kind="primary"]::before,
  [data-testid="stSidebar"] .stButton > button[kind="primary"]::before,
  [data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"]::before {{
    background: #FFFFFF;
  }}
  .stButton > button[kind="primary"]:hover:not(:disabled),
  .stButton > button[data-testid="baseButton-primary"]:hover:not(:disabled),
  [data-testid="stDownloadButton"] > button[kind="primary"]:hover:not(:disabled),
  [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover:not(:disabled),
  [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover:not(:disabled),
  [data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"]:hover:not(:disabled) {{
    color: #C81E0A !important; border-color: {c["accent"]} !important;
  }}
  /* Sidebar navigation: full-width, compact padding */
  [data-testid="stSidebar"] .stButton > button {{
    width: 100%; min-height: 2.75rem; padding: .68rem 1rem;
    font-size: .78rem; letter-spacing: .09em;
  }}
  .stButton > button:focus-visible,
  [data-testid="stDownloadButton"] > button:focus-visible,
  [data-testid="stFormSubmitButton"] > button:focus-visible,
  [data-testid="stLinkButton"] > a:focus-visible,
  [data-testid="stSidebar"] .stButton > button:focus-visible {{
    outline: 2px solid {c["accent_secondary"]} !important;
    outline-offset: 3px;
  }}
  .stButton > button:active:not(:disabled),
  [data-testid="stDownloadButton"] > button:active:not(:disabled),
  [data-testid="stFormSubmitButton"] > button:active:not(:disabled),
  [data-testid="stLinkButton"] > a:active,
  [data-testid="stSidebar"] .stButton > button:active:not(:disabled) {{
    transform: translateY(1px) scale(.985);
  }}
  .stButton > button:disabled,
  [data-testid="stDownloadButton"] > button:disabled,
  [data-testid="stFormSubmitButton"] > button:disabled,
  [data-testid="stSidebar"] .stButton > button:disabled {{
    opacity: .45; cursor: not-allowed; letter-spacing: .1em;
  }}
  .stButton > button:disabled::before,
  [data-testid="stDownloadButton"] > button:disabled::before,
  [data-testid="stFormSubmitButton"] > button:disabled::before,
  [data-testid="stSidebar"] .stButton > button:disabled::before {{
    transform: translateY(101%);
  }}
  @media (max-width: 760px) {{
    .stButton > button,
    [data-testid="stDownloadButton"] > button,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stLinkButton"] > a {{
      min-height: 2.65rem; padding: .62rem .9rem;
      font-size: .76rem; letter-spacing: .08em;
    }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    .stButton > button, .stButton > button::before, .stButton > button > div,
    [data-testid="stDownloadButton"] > button,
    [data-testid="stDownloadButton"] > button::before,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stFormSubmitButton"] > button::before,
    [data-testid="stLinkButton"] > a, [data-testid="stLinkButton"] > a::before,
    [data-testid="stSidebar"] .stButton > button,
    [data-testid="stSidebar"] .stButton > button::before {{
      transition: none;
    }}
  }}
"""


def global_css():
    c = COLORS
    return f"""
<style>
  .stApp {{ background: {c["background"]}; color: {c["text"]}; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  /* Keep the toolbar itself rendered: in Streamlit 1.68 the sidebar
     reopen control (stExpandSidebarButton; older builds used
     stSidebarCollapsedControl / collapsedControl) lives inside
     stToolbar, so display:none on the toolbar traps the user with a
     closed sidebar and no way back. Hide only the right-hand chrome. */
  [data-testid="stToolbar"] {{ display: flex !important; visibility: visible !important; }}
  [data-testid="stToolbarActions"],
  [data-testid="stStatusWidget"],
  [data-testid="stAppDeployButton"],
  #MainMenu {{ display: none !important; }}
  /* Sidebar reopen control: always visible, high contrast on #080808. */
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"] {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 0.6rem; left: 0.6rem;
    z-index: 1000001 !important;
    width: 2.4rem; height: 2.4rem;
    align-items: center; justify-content: center;
    background: {c["accent"]} !important;
    border: 1px solid {c["accent_secondary"]} !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, .55);
    cursor: pointer;
  }}
  [data-testid="stExpandSidebarButton"]:hover,
  [data-testid="stSidebarCollapsedControl"]:hover,
  [data-testid="collapsedControl"]:hover {{
    background: {c["accent_secondary"]} !important;
    color: #FFFFFF !important;
  }}
  [data-testid="stExpandSidebarButton"] svg,
  [data-testid="stSidebarCollapsedControl"] svg,
  [data-testid="collapsedControl"] svg {{
    color: #FFFFFF !important; fill: #FFFFFF !important;
  }}
  .block-container {{ padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1280px; }}
  h1, h2, h3, h4 {{ color: {c["text"]}; letter-spacing: -0.01em; }}
  p, li, label, .stCaption {{ color: {c["text"]}; }}
  [data-testid="stCaptionContainer"], .stCaption {{ color: {c["text_secondary"]} !important; }}

  /* Sidebar */
  [data-testid="stSidebar"] {{
    background: {c["sidebar"]};
    border-right: 1px solid {c["border"]};
    min-width: 264px; max-width: 264px;
  }}
  [data-testid="stSidebar"] .block-container {{ padding-top: 1.1rem; }}
  [data-testid="stSidebarCollapseButton"] {{
    display: flex !important; visibility: visible !important; opacity: 1 !important;
    color: #FFFFFF !important;
    background: {c["panel"]} !important;
    border: 1px solid {c["border"]} !important;
    border-radius: 8px !important;
  }}
  [data-testid="stSidebarCollapseButton"]:hover {{
    background: {c["accent"]} !important; color: #FFFFFF !important;
    border-color: {c["accent_secondary"]} !important;
  }}
  [data-testid="stSidebarCollapseButton"] svg {{
    color: #FFFFFF !important; fill: #FFFFFF !important;
  }}
  .pg-brand {{ display: flex; gap: 12px; align-items: center; padding: 2px 2px 14px; }}
  .pg-brand-name {{ font-size: 1.12rem; font-weight: 800; letter-spacing: .04em; color: {c["text"]}; line-height: 1.15; }}
  .pg-brand-name span {{ color: {c["accent"]}; }}
  .pg-brand-sub {{ font-size: .74rem; color: {c["text_secondary"]}; margin-top: 2px; }}
  .pg-nav-label {{ font-size: .68rem; font-weight: 700; letter-spacing: .14em;
    color: {c["text_secondary"]}; margin: 6px 2px 8px; text-transform: uppercase; }}
  [data-testid="stSidebar"] .stButton > button {{
    width: 100%; justify-content: flex-start; text-align: left;
    background: transparent; color: {c["text_secondary"]};
    border: 1px solid transparent; border-radius: 10px;
    padding: .55rem .8rem; font-weight: 600; font-size: .92rem;
    transition: background .15s ease, color .15s ease, border-color .15s ease;
  }}
  [data-testid="stSidebar"] .stButton > button:hover {{
    background: {c["panel"]}; color: {c["text"]}; border-color: {c["border"]};
  }}
  [data-testid="stSidebar"] .stButton > button[kind="primary"],
  [data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"] {{
    background: {c["accent"]}; color: #FFFFFF; border-color: {c["accent"]};
  }}
  [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
    background: {c["accent_secondary"]}; border-color: {c["accent_secondary"]};
  }}
  .pg-side-footer {{ margin-top: 18px; padding-top: 14px; border-top: 1px solid {c["border"]};
    font-size: .78rem; color: {c["text_secondary"]}; line-height: 1.7; }}

  /* Top bar */
  .pg-topbar {{ display: flex; justify-content: space-between; align-items: flex-start;
    gap: 16px; flex-wrap: wrap; padding-bottom: 14px; margin-bottom: 18px;
    border-bottom: 1px solid {c["border"]}; }}
  .pg-topbar-title {{ font-size: 1.45rem; font-weight: 800; color: {c["text"]}; line-height: 1.2; }}
  .pg-topbar-sub {{ font-size: .86rem; color: {c["text_secondary"]}; margin-top: 3px; }}
  .pg-topbar-right {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .pg-pill {{ display: inline-flex; align-items: center; gap: 7px;
    border: 1px solid {c["border"]}; background: {c["panel"]};
    color: {c["text_secondary"]}; border-radius: 999px;
    padding: 5px 12px; font-size: .78rem; font-weight: 600; white-space: nowrap; }}
  .pg-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

  /* Cards and panels */
  .pg-card {{ background: {c["card"]}; border: 1px solid {c["border"]};
    border-radius: 14px; padding: 16px 18px; height: 100%;
    transition: border-color .15s ease, transform .15s ease; }}
  .pg-card:hover {{ border-color: #454545; }}
  .pg-stat-icon {{ width: 38px; height: 38px; border-radius: 10px;
    background: {c["panel"]}; border: 1px solid {c["border"]};
    display: flex; align-items: center; justify-content: center; margin-bottom: 12px; }}
  .pg-stat-title {{ font-size: .76rem; font-weight: 700; letter-spacing: .08em;
    text-transform: uppercase; color: {c["text_secondary"]}; }}
  .pg-stat-value {{ font-size: 1.9rem; font-weight: 800; color: {c["text"]};
    line-height: 1.15; margin: 4px 0 2px; }}
  .pg-stat-desc {{ font-size: .8rem; color: {c["text_secondary"]}; line-height: 1.45; }}
  .pg-panel {{ background: {c["panel"]}; border: 1px solid {c["border"]};
    border-radius: 14px; padding: 18px; margin-bottom: 16px; }}
  .pg-section {{ margin: 20px 0 12px; }}
  .pg-section-title {{ font-size: 1.05rem; font-weight: 750; color: {c["text"]}; }}
  .pg-section-sub {{ font-size: .83rem; color: {c["text_secondary"]}; margin-top: 2px; }}
  .pg-empty {{ border: 1px dashed {c["border"]}; border-radius: 14px;
    background: {c["panel"]}; padding: 26px 20px; text-align: center; }}
  .pg-empty-title {{ font-weight: 700; color: {c["text"]}; margin-bottom: 5px; }}
  .pg-empty-msg {{ font-size: .86rem; color: {c["text_secondary"]}; }}
  .pg-recent-row {{ display: flex; justify-content: space-between; gap: 14px;
    padding: 10px 2px; border-bottom: 1px solid {c["border"]}; font-size: .88rem; }}
  .pg-recent-row:last-child {{ border-bottom: none; }}
  .pg-recent-url {{ color: {c["text"]}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .pg-recent-meta {{ color: {c["text_secondary"]}; white-space: nowrap; font-size: .8rem; }}

  /* Streamlit widgets, darkened */
  .stButton > button {{ border-radius: 10px; font-weight: 650; }}
  .stButton > button[kind="primary"],
  .stButton > button[data-testid="baseButton-primary"] {{
    background: {c["accent"]}; border-color: {c["accent"]}; color: #FFFFFF; }}
  .stButton > button[kind="primary"]:hover {{ background: {c["accent_secondary"]}; }}
  .stButton > button[kind="secondary"],
  .stButton > button[data-testid="baseButton-secondary"] {{
    background: {c["panel"]}; border: 1px solid {c["border"]}; color: {c["text"]}; }}
  .stButton > button[kind="secondary"]:hover {{ border-color: {c["accent_secondary"]}; color: {c["text"]}; }}
  [data-testid="stTextInput"] input, [data-testid="stSelectbox"] > div > div {{
    background: {c["panel"]} !important; color: {c["text"]} !important;
    border: 1px solid {c["border"]} !important; border-radius: 10px !important; }}
  [data-testid="stTextInput"] input:focus {{ border-color: {c["accent"]} !important;
    box-shadow: 0 0 0 1px {c["accent"]} !important; }}
  [data-testid="stAlert"] {{ border-radius: 12px; border: 1px solid {c["border"]}; }}
  [data-testid="stDataFrame"], [data-testid="stTable"] {{
    border: 1px solid {c["border"]}; border-radius: 12px; overflow: hidden; }}
  [data-testid="stMetric"] {{ background: {c["card"]}; border: 1px solid {c["border"]};
    border-radius: 12px; padding: 12px 14px; }}
  [data-testid="stCode"] {{ border: 1px solid {c["border"]}; border-radius: 10px; }}
  hr {{ border-color: {c["border"]}; }}
  a {{ color: {c["accent_secondary"]}; }}
  ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
  ::-webkit-scrollbar-thumb {{ background: #333; border-radius: 8px; }}
  ::-webkit-scrollbar-track {{ background: {c["background"]}; }}

  /* Phase 2: URL Threat Scanner */
  .pg-scan-panel {{ background: {c["panel"]}; border: 1px solid {c["border"]};
    border-top: 3px solid {c["accent"]}; border-radius: 16px;
    padding: 20px 22px 8px; margin-bottom: 18px; }}
  .pg-scan-title {{ font-size: 1.08rem; font-weight: 800; color: {c["text"]}; }}
  .pg-scan-sub {{ font-size: .86rem; color: {c["text_secondary"]};
    margin: 4px 0 14px; line-height: 1.55; }}
  .pg-model-card {{ min-height: 100%; }}
  .pg-model-role {{ font-size: .68rem; font-weight: 750; letter-spacing: .12em;
    text-transform: uppercase; color: {c["accent_secondary"]}; }}
  .pg-model-title {{ font-size: 1rem; font-weight: 750; color: {c["text"]};
    margin: 3px 0 8px; }}
  .pg-model-category {{ font-size: 1.45rem; font-weight: 850; line-height: 1.2;
    margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }}
  .pg-model-unavailable {{ font-size: 1.2rem; font-weight: 800;
    color: {c["warning"]}; margin-bottom: 8px; }}
  .pg-prob-row {{ display: flex; justify-content: space-between;
    font-size: .8rem; color: {c["text_secondary"]}; margin-top: 7px; }}
  .pg-prob-value {{ color: {c["text"]}; font-weight: 700; }}
  .pg-prob-track {{ height: 7px; border-radius: 99px; background: #2A2A2A;
    overflow: hidden; margin-top: 3px; }}
  .pg-prob-fill {{ height: 100%; border-radius: 99px; min-width: 0; }}
  .pg-agreement {{ border: 1px solid {c["border"]}; background: {c["panel"]};
    border-radius: 12px; padding: 12px 16px; margin: 12px 0 4px;
    font-size: .9rem; color: {c["text"]}; }}
  .pg-stacked {{ display: flex; height: 14px; border-radius: 99px;
    overflow: hidden; background: #2A2A2A; margin: 14px 0 6px; }}
  .pg-stacked-seg {{ height: 100%; }}
  .pg-stacked-empty {{ background: #2A2A2A; }}
  .pg-hybrid {{ border: 1px solid {c["border"]}; border-left: 5px solid {c["border"]};
    background: {c["panel"]}; border-radius: 14px; padding: 18px 20px; margin: 6px 0 14px; }}
  .pg-hybrid-status {{ font-size: .78rem; font-weight: 850;
    letter-spacing: .13em; text-transform: uppercase; }}
  .pg-hybrid-headline {{ font-size: 1.18rem; font-weight: 800;
    color: {c["text"]}; margin: 5px 0 7px; line-height: 1.3; }}
  .pg-hybrid-explanation {{ font-size: .92rem; color: {c["text_secondary"]};
    line-height: 1.65; }}
  .pg-hybrid-conflict {{ margin-top: 12px; border: 1px solid {c["warning"]};
    border-radius: 10px; padding: 10px 14px; color: {c["text"]}; font-size: .88rem; }}
  .pg-evidence {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px; margin-bottom: 8px; }}
  .pg-evidence-cell {{ background: {c["card"]}; border: 1px solid {c["border"]};
    border-radius: 12px; padding: 13px 15px; }}
  .pg-evidence-label {{ font-size: .7rem; font-weight: 750; letter-spacing: .1em;
    text-transform: uppercase; color: {c["text_secondary"]}; margin-bottom: 5px; }}
  .pg-evidence-value {{ font-size: .94rem; font-weight: 700; color: {c["text"]};
    line-height: 1.5; word-break: break-word; }}
  .pg-feature-grid {{ display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }}
  .pg-feature-cell {{ background: {c["card"]}; border: 1px solid {c["border"]};
    border-radius: 12px; padding: 12px 14px; }}
  .pg-feature-label {{ font-size: .74rem; font-weight: 700; letter-spacing: .06em;
    text-transform: uppercase; color: {c["text_secondary"]}; }}
  .pg-feature-value {{ font-size: 1.25rem; font-weight: 800; color: {c["text"]};
    margin-top: 3px; }}
  [data-testid="stExpander"] {{ border: 1px solid {c["border"]};
    border-radius: 12px; background: {c["panel"]}; margin-bottom: 10px; }}
  [data-testid="stExpander"] summary {{ color: {c["text"]}; font-weight: 700; }}
  /* Phase 3: Model Analytics tables and insights */
  .pg-table-wrap {{ overflow-x: auto; border: 1px solid {c["border"]};
    border-radius: 12px; background: {c["panel"]}; margin-bottom: 14px; }}
  .pg-table {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
  .pg-table th {{ text-align: left; padding: 11px 14px; color: {c["text_secondary"]};
    font-size: .72rem; font-weight: 750; letter-spacing: .08em;
    text-transform: uppercase; border-bottom: 1px solid {c["border"]};
    background: {c["card"]}; white-space: nowrap; }}
  .pg-table td {{ padding: 10px 14px; color: {c["text"]};
    border-bottom: 1px solid {c["border"]}; white-space: nowrap; }}
  .pg-table tbody tr:last-child td {{ border-bottom: none; }}
  .pg-table tbody tr:hover td {{ background: rgba(255,255,255,.02); }}
  .pg-table-label {{ font-weight: 700; }}
  .pg-table-winner {{ color: {c["success"]} !important; font-weight: 800;
    background: rgba(34,197,94,.08); }}
  .pg-cat-dot {{ display: inline-block; width: 9px; height: 9px;
    border-radius: 50%; margin-right: 8px; }}
  .pg-insights ul {{ margin: 0; padding-left: 18px; }}
  .pg-insights li {{ color: {c["text_secondary"]}; font-size: .92rem;
    line-height: 1.65; margin-bottom: 8px; }}
  .pg-insights li:last-child {{ margin-bottom: 0; }}
  .pg-chart-panel {{ background: {c["panel"]}; border: 1px solid {c["border"]};
    border-radius: 14px; padding: 14px 16px 6px; margin-bottom: 14px; }}
  /* Phase 4: Scan History */
  .pg-chip {{ display: inline-block; border: 1px solid {c["border"]};
    border-radius: 999px; padding: 2px 10px; font-size: .76rem;
    font-weight: 750; white-space: nowrap; }}
  .pg-history-list {{ background: {c["panel"]}; border: 1px solid {c["border"]};
    border-radius: 14px; padding: 6px 18px; margin-bottom: 14px; }}
  .pg-history-row {{ display: flex; justify-content: space-between;
    align-items: center; gap: 16px; flex-wrap: wrap;
    padding: 12px 2px; border-bottom: 1px solid {c["border"]}; }}
  .pg-history-row:last-child {{ border-bottom: none; }}
  .pg-history-main {{ min-width: 240px; flex: 1; }}
  .pg-history-url {{ color: {c["text"]}; font-weight: 650; font-size: .92rem;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .pg-history-meta {{ color: {c["text_secondary"]}; font-size: .8rem; margin-top: 3px; }}
  .pg-history-chips {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .pg-history-count {{ color: {c["text_secondary"]}; font-size: .86rem;
    margin: 4px 0 10px; }}
  .pg-privacy {{ border: 1px solid {c["border"]}; background: {c["panel"]};
    border-radius: 12px; padding: 12px 16px; color: {c["text_secondary"]};
    font-size: .86rem; line-height: 1.6; margin-bottom: 14px; }}
  .pg-history-table {{ min-width: 1080px; }}
  .pg-history-table td {{ vertical-align: middle; }}
  .pg-history-table-url {{ max-width: 300px; overflow: hidden;
    text-overflow: ellipsis; font-weight: 650; }}
  .pg-history-action {{ color: {c["accent_secondary"]}; font-weight: 750;
    font-size: .82rem; white-space: nowrap; }}
  .pg-history-na {{ color: {c["text_secondary"]}; font-size: .82rem; }}

  /* Phase 5: About Project */
  .pg-hero {{ background: {c["panel"]}; border: 1px solid {c["border"]};
    border-top: 3px solid {c["accent"]}; border-radius: 16px;
    padding: 22px 24px; margin-bottom: 18px; }}
  .pg-hero-brand {{ display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
  .pg-hero-name {{ font-size: 1.7rem; font-weight: 850; letter-spacing: .03em;
    color: {c["text"]}; line-height: 1.15; }}
  .pg-hero-name span {{ color: {c["accent"]}; }}
  .pg-hero-sub {{ font-size: .92rem; color: {c["text_secondary"]}; margin-top: 3px; }}
  .pg-hero-text {{ font-size: .95rem; color: {c["text_secondary"]};
    line-height: 1.7; margin: 14px 0 0; max-width: 880px; }}
  .pg-hero-strip {{ margin-top: 16px; padding-top: 14px;
    border-top: 1px solid {c["border"]}; font-size: .88rem; font-weight: 700;
    color: {c["text"]}; line-height: 1.6; }}
  .pg-about-grid {{ display: grid; gap: 12px; margin-bottom: 14px;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
  .pg-about-grid-2 {{ grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }}
  .pg-about-grid-tech {{ grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }}
  .pg-about-card-title {{ font-size: 1rem; font-weight: 800; color: {c["text"]};
    margin-bottom: 6px; }}
  .pg-about-card-text {{ font-size: .88rem; color: {c["text_secondary"]};
    line-height: 1.6; }}
  .pg-about-card-meta {{ font-size: .82rem; font-weight: 700; color: {c["text"]};
    margin-top: 12px; padding-top: 10px; border-top: 1px solid {c["border"]};
    line-height: 1.6; }}
  .pg-chip-row {{ display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 14px; }}
  .pg-arch {{ display: flex; gap: 8px; align-items: stretch; flex-wrap: wrap;
    margin-bottom: 14px; }}
  .pg-arch-step {{ flex: 1 1 140px; background: {c["card"]};
    border: 1px solid {c["border"]}; border-radius: 12px; padding: 14px; }}
  .pg-arch-arrow {{ align-self: center; color: {c["accent"]};
    font-size: 1.15rem; font-weight: 800; }}
  .pg-arch-title {{ font-weight: 800; color: {c["text"]}; font-size: .92rem;
    margin-bottom: 5px; }}
  .pg-arch-text {{ font-size: .82rem; color: {c["text_secondary"]}; line-height: 1.55; }}
  .pg-member {{ text-align: left; }}
  .pg-member-avatar {{ width: 44px; height: 44px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: {c["card"]}; border: 1px solid {c["accent"]};
    color: {c["accent"]}; font-weight: 800; margin-bottom: 10px; }}
  @media (max-width: 760px) {{
    .pg-topbar-title {{ font-size: 1.2rem; }}
    .pg-stat-value {{ font-size: 1.55rem; }}
    .pg-scan-panel {{ padding: 16px 14px 4px; }}
  }}

{button_css()}
</style>
"""


def inject_css():
    if st is not None:
        st.markdown(global_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Shell components (Streamlit)
# ---------------------------------------------------------------------------

def _set_page(page_key):
    st.session_state["page"] = page_key


def render_sidebar(active_page, models_ready, vt_configured, model_summary="", gemini_configured=False):
    """Brand + navigation + status footer. Buttons switch session page.

    Navigation uses the animated Uiverse component (imported lazily so
    the pure helpers in this module stay importable without Streamlit);
    the active page uses the red-orange "primary" variant so it remains
    clearly distinguishable from the black/white inactive items.
    """
    from components.uiverse_button import uiverse_button
    with st.sidebar:
        st.markdown(
            '<div class="pg-brand">'
            + shield_logo_svg(44)
            + "<div>"
            + '<div class="pg-brand-name">PHISHGUARD <span>AI</span></div>'
            + f'<div class="pg-brand-sub">{SIDEBAR_SUBTITLE}</div>'
            + "</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="pg-nav-label">Navigation</div>', unsafe_allow_html=True)
        for page_key, label, _icon in NAV_ITEMS:
            if uiverse_button(
                    label.upper(), key=f"nav_{page_key}", height=48,
                    variant="primary" if page_key == active_page
                    else "default"):
                _set_page(page_key)
                st.rerun()
        models_label = model_summary or ("Models loaded" if models_ready else "No models loaded")
        vt_label = "VirusTotal configured" if vt_configured else "VirusTotal not configured"
        gemini_label = ("Gemini AI configured" if gemini_configured
                        else "Gemini AI not configured")
        st.markdown(
            '<div class="pg-side-footer">'
            + status_pill_html(models_label, ok=models_ready)
            + "<br>"
            + status_pill_html(vt_label, ok=vt_configured)
            + "<br>"
            + status_pill_html(gemini_label, ok=gemini_configured)
            + "<br><br>COMSATS University Islamabad<br>Abbottabad Campus · AI Lab"
            + "</div>",
            unsafe_allow_html=True,
        )


def render_top_bar(page_key, operational, vt_configured):
    title, subtitle = PAGE_TITLES.get(page_key, (APP_NAME, APP_SUBTITLE))
    right = (
        status_pill_html("Operational" if operational else "Degraded — models missing",
                         ok=operational)
        + status_pill_html(
            "VirusTotal connected" if vt_configured else "VirusTotal not configured",
            ok=vt_configured,
        )
        + status_pill_html("AI Lab · COMSATS Abbottabad", ok=True)
    )
    st.markdown(
        '<div class="pg-topbar"><div>'
        f'<div class="pg-topbar-title">{html.escape(title)}</div>'
        f'<div class="pg-topbar-sub">{html.escape(subtitle)}</div>'
        f'</div><div class="pg-topbar-right">{right}</div></div>',
        unsafe_allow_html=True,
    )


def render_stat_cards(cards):
    """cards: list of stat_card_html strings, laid out in a row grid."""
    columns = st.columns(len(cards))
    for column, card_html in zip(columns, cards):
        with column:
            st.markdown(card_html, unsafe_allow_html=True)


def style_dark_chart(fig, ax):
    """Apply the PHISHGUARD dark theme to a matplotlib figure/axes."""
    c = COLORS
    fig.patch.set_facecolor(c["panel"])
    ax.set_facecolor(c["panel"])
    ax.tick_params(colors=c["text_secondary"], labelsize=9)
    ax.title.set_color(c["text"])
    ax.xaxis.label.set_color(c["text_secondary"])
    ax.yaxis.label.set_color(c["text_secondary"])
    for spine in ax.spines.values():
        spine.set_color(c["border"])
    ax.grid(axis="x", color=c["border"], linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    return fig, ax



def category_badge_html(category):
    """Small colour-coded category pill (dashboard/history rows)."""
    category = str(category or "").lower()
    color = CATEGORY_COLORS.get(category, COLORS["text_secondary"])
    label = CATEGORY_LABELS.get(category, category or "Unknown")
    return (
        '<span style="display:inline-block;border-radius:999px;padding:2px 10px;'
        f'font-size:.76rem;font-weight:750;border:1px solid {color};color:{color}">'
        f"{html.escape(label)}</span>"
    )
