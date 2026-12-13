"""PHISHGUARD AI -- Smart Phishing URL Detection & Threat Intelligence.

Phase 1 UI: dark cybersecurity shell (sidebar navigation, top bar,
dashboard). Phase 2: the professional URL Threat Scanner page (ML model
cards, VirusTotal intelligence, hybrid assessment, expandable details).
Analytics and about pages keep their existing content under the shell;
their redesigns are later phases, pending approval.

- Local ML: Random Forest (primary) + Logistic Regression (baseline),
  four categories -- benign, defacement, phishing, malware.
- External intel: VirusTotal API v3 lookup (existing report only).
- Hybrid assessment: both signals shown separately, conflicts flagged.

Presentation and orchestration only. Feature extraction (features.py),
VirusTotal access (threat_intel.py), and hybrid rules (hybrid_detector.py)
are unchanged.
"""

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import ui
from features import FEATURE_NAMES, extract_url_features, validate_url
from hybrid_detector import combine_results
from threat_intel import lookup_url, resolve_api_key


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CATEGORY_NAMES = ["benign", "defacement", "phishing", "malware"]

# Random Forest first: it is the scanner default whenever available.
# Logistic Regression is only a baseline and misses most phishing URLs
# (about 5% phishing recall in models/metrics.json).
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Logistic Regression (baseline - poor phishing recall)": "logistic_regression.joblib",
}
SHORT_MODEL_NAMES = {
    "Random Forest": "Random Forest",
    "Logistic Regression (baseline - poor phishing recall)": "Logistic Regression",
}
TRAIN_COMMAND = "cd Smart_Phishing_URL_Detector && python train_models.py"
CATEGORY_ADVICE = {
    "benign": "No strong malicious signals were found, but stay alert: this is a probabilistic screening result, not a guarantee.",
    "defacement": "This URL pattern resembles defaced sites. Treat unexpected content or download prompts with suspicion.",
    "phishing": "Do not enter credentials or payment details. Reach the service through a trusted bookmark or its official app instead.",
    "malware": "Do not download or run anything from this address. Close the tab if it is open.",
}
VT_STATUS_LABELS = {
    "threat_detected": "Threat detected",
    "suspicious": "Suspicious",
    "no_known_threat": "No known threat found",
    "unknown": "Unknown (no VirusTotal report)",
    "api_unavailable": "API unavailable",
    "not_configured": "Not configured",
    "invalid_url": "Invalid URL",
    "skipped": "Skipped (external check off)",
}


@st.cache_resource
def load_artifacts():
    """Load whichever model artifacts exist; never hard-stop on one missing.

    Model files are gitignored, so a fresh clone only ships the Logistic
    Regression baseline. Returns (models, metrics, problems).
    """
    models, problems = {}, []
    for label, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if not path.exists():
            problems.append(f"{label.split(' (')[0]} model file ({filename}) is not present.")
            continue
        try:
            models[label] = joblib.load(path)
        except Exception:
            problems.append(
                f"The {label.split(' (')[0]} model file ({filename}) could not be loaded. "
                "It may be corrupt or saved with different library versions; retrain to replace it."
            )
    metrics = None
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("The metrics file (metrics.json) could not be read; retrain to regenerate it.")
    else:
        problems.append("The metrics file (metrics.json) is not present.")
    return models, metrics, problems


def set_scanner_url(sample_url):
    st.session_state["scanner_url"] = sample_url
    # A sample replaces the input, so any previous result no longer applies.
    st.session_state["last_scan"] = None
    st.session_state["scan_error"] = None


def get_virustotal_api_key():
    """Key from Streamlit secrets ([VIRUSTOTAL] API_KEY), else environment.

    Missing file/section/key returns None instead of crashing. The key is
    never displayed and secrets.toml must never be committed.
    """
    try:
        key = st.secrets["VIRUSTOTAL"]["API_KEY"]
        if key and str(key).strip():
            return str(key).strip()
    except Exception:
        pass
    return resolve_api_key()


def predict_with_model(model, vector):
    """Return (category, {category: probability}) for one loaded model."""
    prediction = int(model.predict(vector)[0])
    raw = model.predict_proba(vector)[0]
    classes = [int(c) for c in getattr(model, "classes_", range(len(raw)))]
    probs = {
        CATEGORY_NAMES[cls]: float(raw[i])
        for i, cls in enumerate(classes) if 0 <= cls < len(CATEGORY_NAMES)
    }
    return CATEGORY_NAMES[prediction], probs


def record_scan(url, category, vt_status_label):
    st.session_state.setdefault("scan_history", []).append({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "url": url,
        "category": category,
        "virustotal": vt_status_label,
    })


def go_to(page_key):
    st.session_state["page"] = page_key


# ---------------------------------------------------------------------------
# Dashboard (Phase 1)
# ---------------------------------------------------------------------------

def render_dashboard(metrics, vt_configured):
    history = st.session_state.get("scan_history", [])
    counts = ui.aggregate_history(history)
    empty_note = "No scans yet this session" if counts["total"] == 0 else "This session"

    ui.render_stat_cards([
        ui.stat_card_html("link", "Total URLs Analyzed", ui.format_count(counts["total"]),
                          empty_note, accent=ui.COLORS["accent"]),
        ui.stat_card_html("check", "Benign URLs", ui.format_count(counts["benign"]),
                          "Classified benign (primary model)", accent=ui.COLORS["success"]),
        ui.stat_card_html("alert", "Phishing URLs", ui.format_count(counts["phishing"]),
                          "Classified phishing (primary model)", accent=ui.COLORS["danger"]),
    ])
    st.write("")
    ui.render_stat_cards([
        ui.stat_card_html("bug", "Malware URLs", ui.format_count(counts["malware"]),
                          "Classified malware (primary model)",
                          accent=ui.COLORS["accent_secondary"]),
        ui.stat_card_html("deface", "Defacement URLs", ui.format_count(counts["defacement"]),
                          "Classified defacement (primary model)", accent=ui.COLORS["warning"]),
        ui.stat_card_html(
            "radar", "VirusTotal API Status",
            "Configured" if vt_configured else "Not configured",
            "External threat intelligence ready" if vt_configured
            else "Add a key in .streamlit/secrets.toml to enable",
            accent=ui.COLORS["success"] if vt_configured else ui.COLORS["warning"]),
    ])

    distribution = ui.dataset_distribution(metrics)
    performance = ui.model_performance_rows(metrics)
    left, right = st.columns(2)

    with left:
        st.markdown(ui.section_header_html(
            "Classification Distribution",
            "Training dataset composition (metrics.json) — not scan results"),
            unsafe_allow_html=True)
        if distribution:
            labels = [ui.CATEGORY_LABELS[n] for n, _, _ in distribution]
            values = [c for _, c, _ in distribution]
            colors = [ui.CATEGORY_COLORS[n] for n, _, _ in distribution]
            fig, ax = plt.subplots(figsize=(6.2, 3.4))
            bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.58)
            for bar, (_, count, share) in zip(bars, distribution[::-1]):
                ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                        f"  {ui.format_count(count)} ({ui.format_percent(share)})",
                        va="center", fontsize=9, color=ui.COLORS["text"])
            ax.set_xlim(0, max(values) * 1.3)
            ax.set_xlabel("URLs in cleaned dataset")
            ui.style_dark_chart(fig, ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.markdown(ui.empty_state_html(
                "Dataset metrics unavailable",
                "Train the models to generate metrics.json, then reload."),
                unsafe_allow_html=True)

    with right:
        st.markdown(ui.section_header_html(
            "Model Performance", "Held-out test set (metrics.json)"),
            unsafe_allow_html=True)
        if performance:
            fig, ax = plt.subplots(figsize=(6.2, 3.4))
            metric_keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
                           ("phishing_recall", "Phishing recall")]
            width, palette = 0.36, [ui.COLORS["accent"], "#71717A"]
            for index, row in enumerate(performance):
                values = [(row[key] or 0) * 100 for key, _ in metric_keys]
                offset = (index - (len(performance) - 1) / 2) * width
                ax.bar([x + offset for x in range(len(metric_keys))], values,
                       width=width, label=row["model"],
                       color=palette[index % len(palette)])
            ax.set_xticks(range(len(metric_keys)))
            ax.set_xticklabels([label for _, label in metric_keys])
            ax.set_ylim(0, 108)
            ax.set_ylabel("%")
            legend = ax.legend(frameon=False, fontsize=9)
            for text in legend.get_texts():
                text.set_color(ui.COLORS["text_secondary"])
            ui.style_dark_chart(fig, ax)
            ax.grid(axis="y", color=ui.COLORS["border"], linewidth=0.6, alpha=0.6)
            ax.grid(axis="x", visible=False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(pd.DataFrame([{
                "Model": row["model"],
                "Accuracy": ui.format_percent(row["accuracy"]),
                "Macro precision": ui.format_percent(row["macro_precision"]),
                "Macro recall": ui.format_percent(row["macro_recall"]),
                "Macro F1": ui.format_percent(row["macro_f1"]),
                "Phishing recall": ui.format_percent(row["phishing_recall"]),
            } for row in performance]), use_container_width=True, hide_index=True)
        else:
            st.markdown(ui.empty_state_html(
                "Evaluation metrics unavailable",
                "Train the models to generate metrics.json, then reload."),
                unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "Recent Activity", "Latest scans in this session (not stored permanently)"),
        unsafe_allow_html=True)
    if history:
        rows = "".join(
            '<div class="pg-recent-row">'
            f'<span class="pg-recent-url">{html.escape(e["url"])}</span>'
            f'<span class="pg-recent-meta">{ui.category_badge_html(e["category"])}'
            f' &nbsp;{html.escape(e["virustotal"])} · {html.escape(e["timestamp"])}</span>'
            "</div>"
            for e in reversed(history[-5:])
        )
        st.markdown(f'<div class="pg-panel">{rows}</div>', unsafe_allow_html=True)
    else:
        st.markdown(ui.empty_state_html(
            "No scans yet",
            "Run your first URL scan and it will appear here. "
            "History is kept only for this browser session."),
            unsafe_allow_html=True)
        st.write("")
        st.button("Open URL Scanner", type="primary", on_click=go_to, args=("scanner",))


# ---------------------------------------------------------------------------
# URL Threat Scanner (Phase 2 redesign; backend calls unchanged)
# ---------------------------------------------------------------------------

# (short display name, role label) in display order: primary first.
MODEL_DISPLAY = [
    ("Random Forest", "Primary model"),
    ("Logistic Regression", "Baseline — poor phishing recall"),
]
SAMPLE_URLS = {
    "Benign example": "https://www.wikipedia.org/",
    "Defacement example": "http://example.com/deface/update.html",
    "Phishing example": "https://secure-paypal-login.example.com/verify-account",
}


def clear_scanner():
    """Clear button callback: input, stored result, and messages."""
    for key, value in ui.cleared_scan_state().items():
        st.session_state[key] = value


def _available_short_models(models):
    return [short for short, _role in MODEL_DISPLAY
            if any(SHORT_MODEL_NAMES.get(label, label) == short for label in models)]


def _model_for_short(models, short_name):
    for label, model in models.items():
        if SHORT_MODEL_NAMES.get(label, label) == short_name:
            return model
    return None


def run_scan(url, models, primary_short, vt_enabled):
    """Run the existing backend pipeline and return a result dict.

    Validation has already passed. Feature extraction, both ML models,
    the VirusTotal lookup, and the hybrid rules are the existing backend
    functions; this only orchestrates them and records display state.
    The submitted URL is never visited or downloaded.
    """
    with st.status("Scanning URL…", expanded=True) as status:
        st.write("URL validated — it will not be visited or downloaded.")
        features = extract_url_features(url)
        vector = pd.DataFrame([features])[FEATURE_NAMES]
        st.write("Lexical URL features extracted.")

        ml_predictions = {}
        for short_name, _role in MODEL_DISPLAY:
            model = _model_for_short(models, short_name)
            if model is None:
                continue
            category, probs = predict_with_model(model, vector)
            ml_predictions[short_name] = {
                "category": category,
                "probabilities": probs,
            }
        st.write("Machine learning predictions complete "
                 f"({', '.join(ml_predictions) or 'no models'}).")

        vt_result, hybrid = None, None
        if vt_enabled:
            st.write("Checking VirusTotal for an existing report…")
            vt_result = lookup_url(url, api_key=get_virustotal_api_key())
            hybrid = combine_results(ml_predictions, vt_result)
            st.write("VirusTotal lookup and hybrid assessment complete.")
        else:
            st.write("VirusTotal check skipped (toggle off) — ML result only.")
        status.update(label="Scan complete", state="complete", expanded=False)

    primary_category = ml_predictions[primary_short]["category"]
    vt_status = vt_result.status if vt_result is not None else "skipped"
    result = {
        "url": url,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "features": features,
        "ml_predictions": ml_predictions,
        "primary_model": primary_short,
        "primary_category": primary_category,
        "vt_enabled": vt_enabled,
        "vt_result": vt_result,
        "hybrid": hybrid,
        "hybrid_status": ui.hybrid_status(ml_predictions, vt_status),
        "agreement": ui.model_agreement(ml_predictions),
    }
    record_scan(
        url,
        primary_category,
        VT_STATUS_LABELS.get(vt_status, "Skipped (external check off)"),
    )
    return result


def render_ml_section(result):
    st.markdown(ui.section_header_html(
        "Machine Learning Analysis",
        "Local four-class classification — benign, defacement, phishing, malware"),
        unsafe_allow_html=True)
    agreement = result["agreement"]
    st.markdown(
        f'<div class="pg-agreement">{html.escape(agreement["message"])}</div>',
        unsafe_allow_html=True)
    columns = st.columns(2)
    for column, (short_name, role) in zip(columns, MODEL_DISPLAY):
        prediction = result["ml_predictions"].get(short_name)
        with column:
            if prediction is None:
                st.markdown(ui.model_card_html(
                    short_name, role, None, None,
                    unavailable_reason=(
                        "Model file not present in this checkout. Train it with: "
                        + TRAIN_COMMAND)),
                    unsafe_allow_html=True)
            else:
                st.markdown(ui.model_card_html(
                    short_name, role, prediction["category"],
                    prediction["probabilities"]),
                    unsafe_allow_html=True)
    primary = result["primary_category"]
    st.write(CATEGORY_ADVICE[primary])
    st.caption(
        f"Primary verdict model: {result['primary_model']}. Probabilities are "
        "the models' own class probabilities, not a combined threat score.")


def render_virustotal_section(result):
    st.markdown(ui.section_header_html(
        "VirusTotal Intelligence",
        "External vendor detections — separate from the ML categories"),
        unsafe_allow_html=True)

    if not result["vt_enabled"]:
        st.markdown(ui.empty_state_html(
            "External check skipped",
            "The VirusTotal toggle was off for this scan, so the assessment "
            "is based only on the local ML models. Turn it on and scan again "
            "for the external second opinion."),
            unsafe_allow_html=True)
        return

    vt = result["vt_result"]
    label = VT_STATUS_LABELS.get(vt.status, vt.status)
    if vt.status == "threat_detected":
        st.error(f"Lookup status: **{label}** — {vt.message}")
    elif vt.status == "suspicious":
        st.warning(f"Lookup status: **{label}** — {vt.message}")
    elif vt.status == "no_known_threat":
        st.success(f"Lookup status: **{label}** — {vt.message}")
    else:
        # unknown / api_unavailable / not_configured: never shown as safe.
        st.warning(f"Lookup status: **{label}** — {vt.message}")

    if vt.status == "not_configured":
        st.markdown(
            "To enable the external check, create "
            "`Smart_Phishing_URL_Detector/.streamlit/secrets.toml` locally "
            "(it is gitignored — never commit it) with:")
        st.code('[VIRUSTOTAL]\nAPI_KEY = "YOUR_API_KEY"', language="toml")
        st.markdown(
            "Alternatively set the `VIRUSTOTAL_API_KEY` environment variable. "
            "Get a free key from your VirusTotal account's API key page, and "
            "rotate any key that has ever been shared in chat or code.")
        return

    if vt.total_vendors:
        ui.render_stat_cards([
            ui.stat_card_html("alert", "Malicious", ui.format_count(vt.malicious),
                              "Vendors flagging malicious", accent=ui.COLORS["danger"]),
            ui.stat_card_html("alert", "Suspicious", ui.format_count(vt.suspicious),
                              "Vendors flagging suspicious", accent=ui.COLORS["warning"]),
            ui.stat_card_html("check", "Harmless", ui.format_count(vt.harmless),
                              "Vendors reporting harmless", accent=ui.COLORS["success"]),
        ])
        st.write("")
        ui.render_stat_cards([
            ui.stat_card_html("radar", "Undetected", ui.format_count(vt.undetected),
                              "Vendors with no detection", accent="#71717A"),
            ui.stat_card_html("shield", "Total Vendors", ui.format_count(vt.total_vendors),
                              "Security vendors in the report", accent=ui.COLORS["accent"]),
            ui.stat_card_html(
                "history", "Report Availability", "Report found",
                "Existing VirusTotal report reused; URL not submitted",
                accent=ui.COLORS["success"]),
        ])
        st.markdown(ui.vt_proportion_bar_html(vt), unsafe_allow_html=True)
        legend = " · ".join(
            f"{seg_label} {count} ({share:.0%})"
            for _key, seg_label, count, share, _color in ui.vt_proportions(vt)
        )
        st.caption("Vendor result proportions: " + legend)
    elif vt.status == "unknown":
        st.markdown(ui.empty_state_html(
            "No VirusTotal report available",
            "VirusTotal has never analysed this URL. Unknown does not mean "
            "safe — rely on the ML result and your own caution."),
            unsafe_allow_html=True)

    if vt.last_analysis_date:
        analysed = datetime.fromtimestamp(
            vt.last_analysis_date, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        st.caption(f"Last VirusTotal analysis: {analysed}")
    if vt.from_cache:
        st.caption("Result reused from the in-memory cache (1 hour) to respect API rate limits.")
    st.caption(
        "VirusTotal is only queried for an existing report; the URL is not "
        "submitted for scanning and is never visited by this app.")


def render_hybrid_section(result):
    st.markdown(ui.section_header_html(
        "HYBRID THREAT ASSESSMENT",
        "Combined ML + VirusTotal evidence, kept as separate signals"),
        unsafe_allow_html=True)
    status = result["hybrid_status"]
    hybrid = result["hybrid"]
    if hybrid is not None:
        headline, explanation, conflict = (
            hybrid.headline, hybrid.explanation, hybrid.conflict)
    else:
        ml_text = ", ".join(
            f"{name}: {pred['category']}"
            for name, pred in result["ml_predictions"].items())
        headline = "ML-only assessment (external check skipped)"
        explanation = (
            f"Local ML predictions — {ml_text}. No VirusTotal evidence was "
            "requested for this scan, so there is no external verdict to "
            "combine. That absence says nothing about the URL's safety; "
            "enable the VirusTotal toggle and scan again for a second opinion.")
        conflict = result["agreement"]["status"] == "disagree"
    st.markdown(ui.hybrid_banner_html(
        status["label"], status["level"], headline, explanation,
        conflict=conflict), unsafe_allow_html=True)

    vt = result["vt_result"]
    if not result["vt_enabled"]:
        vt_evidence = "Skipped (toggle off)"
    elif vt.total_vendors:
        vt_evidence = (
            f"{VT_STATUS_LABELS.get(vt.status, vt.status)} — "
            f"{vt.malicious} malicious / {vt.suspicious} suspicious / "
            f"{vt.harmless} harmless of {vt.total_vendors} vendors")
    else:
        vt_evidence = VT_STATUS_LABELS.get(vt.status, vt.status)
    cells = [
        ("ML predictions", " · ".join(
            f"{name}: {ui.CATEGORY_LABELS.get(pred['category'], pred['category'])}"
            for name, pred in result["ml_predictions"].items()) or "Unavailable"),
        ("Model agreement", result["agreement"]["message"]),
        ("VirusTotal evidence", vt_evidence),
        ("Scanned URL", result["url"]),
    ]
    st.markdown(
        '<div class="pg-evidence">' + "".join(
            '<div class="pg-evidence-cell">'
            f'<div class="pg-evidence-label">{html.escape(label)}</div>'
            f'<div class="pg-evidence-value">{html.escape(value)}</div></div>'
            for label, value in cells
        ) + "</div>",
        unsafe_allow_html=True)
    st.caption(
        "No numerical threat score is calculated: the four-class ML "
        "prediction and the VirusTotal vendor counts are different kinds of "
        "evidence and are reported side by side.")


def render_scan_details(result, metrics):
    with st.expander("Extracted URL Features"):
        st.markdown(ui.feature_grid_html(result["features"]),
                    unsafe_allow_html=True)
        st.caption(
            "Lexical features counted on the canonicalised URL (scheme "
            "stripped, recorded only as the HTTPS indicator), exactly as in "
            "training. The URL itself was not visited.")

    with st.expander("Detailed Model Results"):
        rows = []
        for short_name, _role in MODEL_DISPLAY:
            prediction = result["ml_predictions"].get(short_name)
            if prediction is None:
                rows.append({"Model": short_name, "Predicted category": "Unavailable",
                             **{ui.CATEGORY_LABELS[c]: "—" for c in CATEGORY_NAMES}})
            else:
                probs = prediction["probabilities"]
                rows.append({
                    "Model": short_name,
                    "Predicted category": ui.CATEGORY_LABELS.get(
                        prediction["category"], prediction["category"]),
                    **{ui.CATEGORY_LABELS[c]: f"{probs.get(c, 0.0):.2%}"
                       for c in CATEGORY_NAMES},
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        performance = ui.model_performance_rows(metrics)
        if performance:
            st.markdown("**Evaluation context (held-out test set, metrics.json)**")
            st.dataframe(pd.DataFrame([{
                "Model": row["model"],
                "Accuracy": ui.format_percent(row["accuracy"]),
                "Macro F1": ui.format_percent(row["macro_f1"]),
                "Phishing recall": ui.format_percent(row["phishing_recall"]),
            } for row in performance]), use_container_width=True, hide_index=True)
            st.caption(
                "Logistic Regression is a baseline with poor phishing recall; "
                "Random Forest is the primary model when available.")

    with st.expander("VirusTotal Details"):
        if not result["vt_enabled"]:
            st.write("External check was skipped for this scan (toggle off).")
        else:
            vt = result["vt_result"]
            analysed = (
                datetime.fromtimestamp(vt.last_analysis_date, tz=timezone.utc)
                .strftime("%Y-%m-%d %H:%M UTC")
                if vt.last_analysis_date else "—")
            st.dataframe(pd.DataFrame([
                {"Field": "Lookup status",
                 "Value": VT_STATUS_LABELS.get(vt.status, vt.status)},
                {"Field": "HTTP status",
                 "Value": str(vt.http_status) if vt.http_status else "—"},
                {"Field": "Report availability",
                 "Value": "Existing report found" if vt.total_vendors
                          else "No report / unavailable"},
                {"Field": "Last analysis", "Value": analysed},
                {"Field": "Reputation",
                 "Value": str(vt.reputation) if vt.reputation is not None else "—"},
                {"Field": "Times submitted",
                 "Value": str(vt.times_submitted)
                          if vt.times_submitted is not None else "—"},
                {"Field": "Served from cache", "Value": "Yes" if vt.from_cache else "No"},
                {"Field": "Message", "Value": vt.message},
            ]), use_container_width=True, hide_index=True)
            st.caption(
                "Lookup only: the URL was not submitted to VirusTotal and "
                "was never visited by this app. No API key or raw response "
                "data is shown.")


def render_scan_result(result, metrics):
    render_ml_section(result)
    render_virustotal_section(result)
    render_hybrid_section(result)
    render_scan_details(result, metrics)
    st.warning(
        "Educational caution: this assessment is probabilistic and may be "
        "wrong. Verify suspicious links through trusted sources and never "
        "enter credentials on a page you do not trust.")


def render_scanner(models, metrics, problems):
    if not models:
        st.error("No trained model could be loaded, so the scanner cannot run yet. "
                 "Train the models first, then restart the app:")
        st.code(TRAIN_COMMAND)
        for problem in problems:
            st.write(f"- {problem}")
        return
    if "Random Forest" not in _available_short_models(models):
        st.warning(
            "The Random Forest model is not available in this checkout (model "
            "files are not committed to git), so only the Logistic Regression "
            "baseline can be used. It misses most phishing URLs, so treat its "
            "results with extra caution. To train the Random Forest, run:")
        st.code(TRAIN_COMMAND)

    st.session_state.setdefault("scanner_url", "")
    st.session_state.setdefault("last_scan", None)
    st.session_state.setdefault("scan_error", None)

    # --- Scanning panel -------------------------------------------------
    st.markdown(
        '<div class="pg-scan-panel">'
        '<div class="pg-scan-title">Scan a URL</div>'
        '<div class="pg-scan-sub">Paste a suspicious link to classify it with '
        "Logistic Regression and Random Forest, then cross-check it against "
        "VirusTotal vendor intelligence. The URL is analysed from its text "
        "only — it is never visited, downloaded, or submitted for scanning."
        "</div></div>",
        unsafe_allow_html=True)

    # The text input owns the "scanner_url" session-state key and the sample
    # buttons set it through on_click callbacks, so typed input always wins.
    url = st.text_input(
        "URL to scan",
        placeholder="https://example.com",
        key="scanner_url",
        label_visibility="collapsed",
    )
    available = _available_short_models(models)
    control_a, control_b, control_c = st.columns([1.2, 1, 2])
    with control_a:
        scan_clicked = st.button("Scan URL", type="primary", use_container_width=True)
    with control_b:
        st.button("Clear", use_container_width=True, on_click=clear_scanner)
    with control_c:
        primary_short = st.selectbox(
            "Primary model",
            available,
            index=0,
            key="primary_model",
            label_visibility="collapsed",
            help="Model whose category is recorded as the primary verdict. "
                 "Both models are always shown in the results.",
        )

    sample_columns = st.columns(3)
    for column, (label, sample_url) in zip(sample_columns, SAMPLE_URLS.items()):
        column.button(label, on_click=set_scanner_url, args=(sample_url,),
                      use_container_width=True)

    vt_enabled = st.toggle(
        "Check VirusTotal (external threat intelligence)",
        value=True,
        key="vt_enabled",
        help="Looks up an existing VirusTotal report for the URL. "
        "Turn off to stay fully offline or save API quota.",
    )

    # --- Scan action ------------------------------------------------------
    if scan_clicked:
        is_valid, error_message = validate_url(url)
        if not is_valid:
            # A failed scan must never leave a previous result on screen.
            st.session_state["last_scan"] = None
            st.session_state["scan_error"] = error_message
        else:
            st.session_state["scan_error"] = None
            st.session_state["last_scan"] = run_scan(
                url.strip(), models, primary_short, vt_enabled)

    if st.session_state.get("scan_error"):
        st.error(st.session_state["scan_error"])

    # --- Results / empty state -------------------------------------------
    result = st.session_state.get("last_scan")
    if result and ui.scan_result_is_current(result, url):
        render_scan_result(result, metrics)
    elif result:
        st.markdown(ui.empty_state_html(
            "Input changed since the last scan",
            "The previous result belonged to a different URL and has been "
            "hidden. Click Scan URL to analyse the current input."),
            unsafe_allow_html=True)
    elif not st.session_state.get("scan_error"):
        st.markdown(ui.empty_state_html(
            "No scan yet",
            "Enter a URL above — or pick a sample — and click Scan URL. "
            "Machine learning results, VirusTotal intelligence, and the "
            "hybrid assessment will appear here."),
            unsafe_allow_html=True)



# ---------------------------------------------------------------------------
# Model Analytics / Scan History / About (existing content, new shell)
# ---------------------------------------------------------------------------

def render_analytics(metrics):
    st.markdown(ui.section_header_html(
        "Model Comparison & Evaluation",
        "Held-out test set metrics from models/metrics.json"), unsafe_allow_html=True)
    if metrics is None:
        st.warning("Evaluation metrics are not available. Train the models to generate them:")
        st.code(TRAIN_COMMAND)
        return
    rows = []
    for model_name, result in metrics["evaluation"].items():
        report = result["classification_report"]
        rows.append({
            "Model": model_name,
            "Accuracy": result["test_accuracy"],
            "Macro Precision": report["macro avg"]["precision"],
            "Macro Recall": report["macro avg"]["recall"],
            "Macro F1": report["macro avg"].get("macro F1", report["macro avg"]["f1-score"]),
            "Phishing Recall": result["phishing_recall"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown(ui.section_header_html("Per-class recall"), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        {"Model": name,
         **{c: result["classification_report"][c]["recall"] for c in CATEGORY_NAMES}}
        for name, result in metrics["evaluation"].items()
    ]), use_container_width=True, hide_index=True)

    plot_col1, plot_col2 = st.columns(2)
    with plot_col1:
        path = MODELS_DIR / "plots" / "confusion_matrices.png"
        if path.exists():
            st.image(str(path), caption="Confusion matrices")
    with plot_col2:
        path = MODELS_DIR / "plots" / "feature_importance.png"
        if path.exists():
            st.image(str(path), caption="Random Forest feature importance")
    path = MODELS_DIR / "plots" / "class_distribution.png"
    if path.exists():
        st.image(str(path), caption="Final dataset class distribution")


def render_history():
    history = st.session_state.get("scan_history", [])
    st.caption("History is stored only in this browser session and is cleared "
               "when the session ends. Submitted URLs are not persisted to disk.")
    if not history:
        st.markdown(ui.empty_state_html(
            "No scans in this session yet",
            "URLs you scan will be listed here with their predicted category "
            "and VirusTotal status."), unsafe_allow_html=True)
        st.write("")
        st.button("Open URL Scanner", type="primary", on_click=go_to, args=("scanner",))
        return
    st.dataframe(pd.DataFrame([
        {"Time": e["timestamp"], "URL": e["url"],
         "Predicted category": e["category"], "VirusTotal": e["virustotal"]}
        for e in reversed(history)
    ]), use_container_width=True, hide_index=True)
    st.button("Clear session history",
              on_click=lambda: st.session_state.__setitem__("scan_history", []))


def render_about():
    st.markdown(f"""
### {ui.APP_NAME}
{ui.APP_SUBTITLE}. A hybrid detection platform built for the AI Lab at
COMSATS University Islamabad, Abbottabad Campus: local machine learning
classifies URLs into **benign**, **defacement**, **phishing**, and
**malware**, and an optional VirusTotal lookup adds external threat
intelligence as a second opinion.

### Dataset preprocessing
Missing URL/category values, unexpected categories, empty URL strings, and duplicate URLs are removed.
The four retained categories are normalized and mapped to labels 0-3.

### Feature engineering
The scanner uses exactly 11 lexical URL features. The feature order is fixed across training and prediction.
URLs are canonicalised before counting: the scheme is stripped and recorded only as the `is_https`
feature, so `https://example.com/login` and `example.com/login` produce the same features apart from
`is_https`. This keeps app input consistent with the scheme-less URLs in the training dataset.
Only http/https URLs and bare domains are accepted; other schemes and malformed input are rejected.

### Model selection
Logistic Regression uses StandardScaler. Random Forest uses 100 trees with random_state=42.
Both use the same stratified 80/20 split. Random Forest is the scanner default when available;
Logistic Regression is a baseline with poor phishing recall. Model files are not committed to git,
so a fresh clone runs with the shipped baseline only until `python train_models.py` is run.

### Evaluation strategy
The held-out test set is evaluated with accuracy, precision, recall, F1, classification reports,
confusion matrices, and phishing recall. Three-fold stratified cross-validation is training-only.

### External threat intelligence (VirusTotal)
Optionally, the scanner looks up an existing VirusTotal report for the URL
(API v3, lookup only: the URL is never submitted for scanning and never
visited). Vendor detections are shown separately from the ML categories --
VirusTotal does not use the benign/defacement/phishing/malware labels -- and
the Hybrid Analysis section explains agreements and conflicts. A missing
report means "unknown", not safe, and an API failure never counts as benign.
The API key is read from `.streamlit/secrets.toml` or the
`VIRUSTOTAL_API_KEY` environment variable and is never committed or shown.

### Technology stack
Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib · Seaborn ·
Joblib · VirusTotal API v3

### Limitations
- Lexical features do not prove malicious intent.
- Dataset label noise and class imbalance may affect performance.
- Shortened or dynamically generated URLs may evade detection.
- Current page content is not evaluated, and VirusTotal only knows URLs
  that vendors have already analysed.

### Responsible use
Use predictions only as an educational screening signal. Do not use them as sole protection
against fraud, malware, credential theft, or other harm.
""")


# ---------------------------------------------------------------------------
# Application shell
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PHISHGUARD AI — Smart Phishing URL Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

models, metrics, problems = load_artifacts()
vt_configured = get_virustotal_api_key() is not None
st.session_state.setdefault("page", "dashboard")
st.session_state.setdefault("scan_history", [])
active_page = st.session_state["page"]

model_summary = (
    " + ".join(SHORT_MODEL_NAMES.get(label, label) for label in models)
    if models else "No models loaded"
)
ui.render_sidebar(active_page, bool(models), vt_configured, model_summary=model_summary)
ui.render_top_bar(active_page, operational=bool(models), vt_configured=vt_configured)

if active_page == "scanner":
    render_scanner(models, metrics, problems)
elif active_page == "analytics":
    render_analytics(metrics)
elif active_page == "history":
    render_history()
elif active_page == "about":
    render_about()
else:
    render_dashboard(metrics, vt_configured)
