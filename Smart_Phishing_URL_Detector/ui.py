"""PHISHGUARD AI user-interface components.

Phase 1: branding, global dark theme, sidebar navigation, top bar,
dashboard cards/panels, and empty states. Phase 2 adds the URL Threat
Scanner components (model cards, probability bars, VirusTotal summary,
hybrid assessment banner, feature grid) and their pure helpers.

This module is presentation-only. It contains no detection logic and never
touches models, metrics files, or API keys -- callers pass in plain values
(counts, booleans, metric dictionaries) and get styled components back.

The pure helpers (formatting, aggregation, HTML builders) work without
Streamlit installed so they can be unit-tested anywhere; the ``render_*``
functions use Streamlit and are only called from ``app.py``.
"""

import html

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
    "history": ("Scan History", "URLs analysed in this session"),
    "about": ("About Project", "Methodology, dataset, architecture, and limitations"),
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
    """Count session scans by primary predicted category.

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
    "is_https": "HTTPS",
    "suspicious_word_count": "Suspicious word count",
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
                "message": f"Both models agree: {CATEGORY_LABELS.get(categories[0], categories[0])}."}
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
        if name in ("has_at_symbol", "has_ip_address", "is_https"):
            display = "Yes" if value else "No"
        else:
            display = "—" if value is None else str(value)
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
# Global CSS
# ---------------------------------------------------------------------------

def global_css():
    c = COLORS
    return f"""
<style>
  .stApp {{ background: {c["background"]}; color: {c["text"]}; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  [data-testid="stToolbar"] {{ display: none; }}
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
  [data-testid="stSidebarCollapseButton"] {{ color: {c["text_secondary"]}; }}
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
  @media (max-width: 760px) {{
    .pg-topbar-title {{ font-size: 1.2rem; }}
    .pg-stat-value {{ font-size: 1.55rem; }}
    .pg-scan-panel {{ padding: 16px 14px 4px; }}
  }}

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


def render_sidebar(active_page, models_ready, vt_configured, model_summary=""):
    """Brand + navigation + status footer. Buttons switch session page."""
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
            st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if page_key == active_page else "secondary",
                use_container_width=True,
                on_click=_set_page,
                args=(page_key,),
            )
        models_label = model_summary or ("Models loaded" if models_ready else "No models loaded")
        vt_label = "VirusTotal configured" if vt_configured else "VirusTotal not configured"
        st.markdown(
            '<div class="pg-side-footer">'
            + status_pill_html(models_label, ok=models_ready)
            + "<br>"
            + status_pill_html(vt_label, ok=vt_configured)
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
