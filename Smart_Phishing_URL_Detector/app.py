"""PHISHGUARD AI -- Smart Phishing URL Detection & Threat Intelligence.

Phase 1 UI: dark cybersecurity shell (sidebar navigation, top bar,
dashboard). Phase 2: the professional URL Threat Scanner page (ML model
cards, VirusTotal intelligence, hybrid assessment, expandable details).
Phase 3: the Model Analytics page (headline KPIs, model comparison,
per-class performance, dark confusion matrices, feature importance,
cross-validation, dataset split, and data-derived insights -- all from
the real models/metrics.json). Phase 4: the Scan History page
(persistent local SQLite records via scan_history.py, with search,
category/threat-status/date filters, threat-priority sorting, stored
report detail, confirmed delete/clear, and CSV export). Phase 5 (full spec): the About Project and System Architecture page
(hero, project overview/objectives, categories, ML engine, training
dataset with Kaggle source, VirusTotal, architecture incl. SQLite
storage, tech stack, workflow, real project team/instructor,
limitations and future scope). Phase 6: final integration/QA pass
(model-artifact validation, navigation guard; see QA_REPORT.md).

- Local ML: improved character TF-IDF + lexical pipeline (primary),
  Random Forest (comparison) + Logistic Regression (baseline),
  four categories -- benign, defacement, phishing, malware.
- External intel: VirusTotal API v3 lookup (existing report only).
- Hybrid assessment: both signals shown separately, conflicts flagged.

Presentation and orchestration only. Feature extraction (features.py),
VirusTotal access (threat_intel.py), and hybrid rules (hybrid_detector.py)
are unchanged; persistence lives in scan_history.py.
"""

import html
import json
import os
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import model_artifacts
import scan_history
import ui
from components.uiverse_button import uiverse_button
from features import FEATURE_NAMES, extract_url_features, validate_url
from homograph import assess_homograph
from hybrid_detector import combine_results
import ml_pipeline  # noqa: F401  (imported so the improved pipeline artifact unpickles)
from ml_pipeline import IMPROVED_MODEL_FILE, IMPROVED_MODEL_NAME
from uncertainty import assess_uncertainty
from threat_intel import lookup_url, resolve_api_key
import gemini_service


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CATEGORY_NAMES = ["benign", "defacement", "phishing", "malware"]

# Random Forest first: it is the scanner default whenever available.
# Logistic Regression is only a baseline and misses most phishing URLs
# (about 5% phishing recall in models/metrics.json).
MODEL_FILES = {
    IMPROVED_MODEL_NAME: IMPROVED_MODEL_FILE,
    "Random Forest": "random_forest.joblib",
    "Logistic Regression (baseline - poor phishing recall)": "logistic_regression.joblib",
}
SHORT_MODEL_NAMES = {
    IMPROVED_MODEL_NAME: IMPROVED_MODEL_NAME,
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


# ---------------------------------------------------------------------------
# Project team shown on the About Project page (Phase 5 full spec).
# Names only: no invented roles, biographies, or photographs. Edit this
# list to change the team cards; no other code change is required.
# ---------------------------------------------------------------------------
GROUP_MEMBERS = [
    {"name": "Hasham Khan"},
    {"name": "Noor Ullah"},
    {"name": "Sameer Ali Khan"},
]
PROJECT_INSTRUCTOR = "Areej Bashir Khan"
PROJECT_UNIVERSITY = "COMSATS University Islamabad, Abbottabad Campus"

# Public deployment (Streamlit Community Cloud) history note. Wording is
# deliberately exact: rows are scoped, not deleted at session end.
PUBLIC_HISTORY_NOTE = (
    "Public deployment: scan history shows only your session's scans. "
    "They are not shared with other visitors and become inaccessible "
    "when your session ends; rows may remain in the server's ephemeral "
    "database until it restarts, scoped to a session id nobody else "
    "can use.")


def get_deployment_secrets():
    """[DEPLOYMENT] secrets section as a plain dict ({} when absent)."""
    try:
        section = st.secrets["DEPLOYMENT"]
        return {key: section[key] for key in section}
    except Exception:
        return {}


def is_public_deployment():
    """Public mode via PHISHGUARD_PUBLIC_DEPLOYMENT env or [DEPLOYMENT]
    PUBLIC secret. Local runs (neither set) are unchanged."""
    return model_artifacts.is_public_deployment(
        os.environ, get_deployment_secrets())


def history_session_id():
    """Per-session history scope in public mode; None locally.

    The uuid lives only in this visitor's session state, so dashboard
    counts, history, export, delete and clear can only ever touch this
    session's rows.
    """
    if not is_public_deployment():
        return None
    if "history_session_id" not in st.session_state:
        st.session_state["history_session_id"] = str(uuid.uuid4())
    return st.session_state["history_session_id"]


@st.cache_resource
def load_artifacts():
    """Load whichever model artifacts exist; never hard-stop on one missing.

    Model files are gitignored, so a fresh clone only ships the Logistic
    Regression baseline. Returns (models, metrics, problems).
    """
    models, problems = {}, []
    # Public deployment: artifacts are gitignored, so download any
    # missing ones from the configured base URL (e.g. GitHub Release
    # assets) before loading. No base URL configured = no network call
    # and the usual local "not present" guidance below. Download
    # failures are reported as problems, never faked as loaded models.
    deployment_secrets = get_deployment_secrets()
    # Public mode loads Improved + Logistic Regression only: the
    # primary already contains a Random Forest, and loading the
    # separate comparison forest too OOM-killed the free-tier app.
    # Local runs load all three (model_artifacts.PUBLIC_SKIPPED_*).
    wanted_files = model_artifacts.artifacts_for_mode(
        MODEL_FILES.values(), is_public_deployment())
    download_problems = model_artifacts.ensure_model_artifacts(
        MODELS_DIR, wanted_files,
        base_url=model_artifacts.artifact_base_url(
            os.environ, deployment_secrets),
        checksums=model_artifacts.artifact_checksums(
            os.environ, deployment_secrets))
    problems.extend(download_problems.values())
    for label, filename in MODEL_FILES.items():
        if filename not in wanted_files:
            continue
        path = MODELS_DIR / filename
        if not path.exists():
            if filename not in download_problems:
                problems.append(f"{label.split(' (')[0]} model file ({filename}) is not present.")
            continue
        try:
            model = joblib.load(path)
        except Exception:
            problems.append(
                f"The {label.split(' (')[0]} model file ({filename}) could not be loaded. "
                "It may be corrupt or saved with different library versions; retrain to replace it."
            )
            continue
        # Phase 6 QA: a stale/foreign artifact whose classes are not the
        # four label ids (0=benign, 1=defacement, 2=phishing, 3=malware)
        # would crash or silently mislabel predictions. Reject it with a
        # clear problem instead of trusting it.
        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "named_steps"):
            classes = getattr(
                model.named_steps.get("classifier"), "classes_", None)
        if classes is not None:
            try:
                class_ids = {int(c) for c in classes}
            except (TypeError, ValueError):
                class_ids = set()
            if class_ids != {0, 1, 2, 3}:
                problems.append(
                    f"The {label.split(' (')[0]} model file ({filename}) does not "
                    "match the four PHISHGUARD AI categories; retrain to replace it."
                )
                continue
        # A stale artifact trained on an older feature set (e.g. the
        # 11-feature model with the removed is_https feature) must not be
        # fed 19-feature vectors: reject it with retrain guidance.
        n_features = getattr(model, "n_features_in_", None)
        if (label != IMPROVED_MODEL_NAME and n_features is not None
                and int(n_features) != len(FEATURE_NAMES)):
            problems.append(
                f"The {label.split(' (')[0]} model file ({filename}) was "
                f"trained on {int(n_features)} features but the current "
                f"feature set has {len(FEATURE_NAMES)}; run "
                "python train_models.py to retrain it."
            )
            continue
        models[label] = model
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


def get_gemini_config():
    """(api_key, model) from Streamlit secrets ([GEMINI]), else env.

    Missing file/section/key returns (None, default model) instead of
    crashing. The key is never displayed; secrets.toml is gitignored.
    Presence of a key means "configured", not verified connectivity --
    that is only proven by a successful analysis request.
    """
    key = model = None
    try:
        key = st.secrets["GEMINI"]["API_KEY"]
    except Exception:
        pass
    try:
        model = st.secrets["GEMINI"]["MODEL"]
    except Exception:
        pass
    return (gemini_service.resolve_api_key(key),
            gemini_service.resolve_model(model))


def predict_with_model(model, vector):
    """Return (category, {category: probability}) for one loaded model."""
    prediction = int(model.predict(vector)[0])
    if not 0 <= prediction < len(CATEGORY_NAMES):
        raise ValueError(
            f"Model returned unknown class id {prediction}; retrain the model.")
    raw = model.predict_proba(vector)[0]
    model_classes = getattr(model, "classes_", None)
    if model_classes is None and hasattr(model, "named_steps"):
        model_classes = getattr(
            model.named_steps.get("classifier"), "classes_", None)
    classes = [int(c) for c in (model_classes
                                if model_classes is not None
                                else range(len(raw)))]
    if len(classes) != len(raw):
        raise ValueError(
            "Model probability output does not match its class list; "
            "retrain the model.")
    probs = {
        CATEGORY_NAMES[cls]: float(raw[i])
        for i, cls in enumerate(classes) if 0 <= cls < len(CATEGORY_NAMES)
    }
    return CATEGORY_NAMES[prediction], probs


def record_scan(result):
    """Persist a completed scan to local SQLite history (Phase 4).

    Stores the full report payload already computed by the scanner so the
    history detail view never re-runs models or VirusTotal. No secret or
    raw VirusTotal response is stored. Returns (scan_id, error): a storage
    failure never hides the scan result itself, it is reported alongside.
    """
    try:
        scan_id = scan_history.add_scan(
            ui.history_record_from_result(result),
            session_id=history_session_id())
        return scan_id, None
    except scan_history.ScanHistoryError as exc:
        return None, str(exc)


def load_history_records():
    """All stored scans (newest first) or (None, error) if unavailable."""
    try:
        return scan_history.list_scans(
            sort="Newest First", session_id=history_session_id()), None
    except scan_history.ScanHistoryError as exc:
        return None, str(exc)


def go_to(page_key):
    st.session_state["page"] = page_key


# ---------------------------------------------------------------------------
# Dashboard (Phase 1)
# ---------------------------------------------------------------------------

def render_dashboard(metrics, vt_configured):
    # Dashboard counts and recent activity derive from the same persistent
    # SQLite records as Scan History -- one source of truth, no double count.
    history, history_error = load_history_records()
    history = history or []
    counts = ui.aggregate_history(history)
    public = is_public_deployment()
    if counts["total"] == 0:
        empty_note = "No scans stored yet"
    elif public:
        empty_note = "Only your session's scans"
    else:
        empty_note = "Stored locally in SQLite"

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
            } for row in performance]), width="stretch", hide_index=True)
        else:
            st.markdown(ui.empty_state_html(
                "Evaluation metrics unavailable",
                "Train the models to generate metrics.json, then reload."),
                unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "Recent Activity",
        ("Latest scans from your session only (query parameters masked "
         "in this preview). " + PUBLIC_HISTORY_NOTE if public else
         "Latest stored scans (query parameters masked in this preview)")),
        unsafe_allow_html=True)
    if history_error:
        st.markdown(ui.empty_state_html(
            "Scan history storage unavailable",
            history_error + " Dashboard scan counts are shown as zero "
            "until storage is available again."),
            unsafe_allow_html=True)
    elif history:
        rows = "".join(
            '<div class="pg-recent-row">'
            f'<span class="pg-recent-url">'
            f'{html.escape(ui.truncate_url(ui.mask_url_query(e["url"]), 72))}</span>'
            f'<span class="pg-recent-meta">{ui.category_badge_html(e["category"])}'
            f' &nbsp;{html.escape(ui.vt_status_label(e["vt_status"]))} · '
            f'{html.escape(ui.format_history_timestamp(e["timestamp"]))}</span>'
            "</div>"
            for e in history[:5]
        )
        st.markdown(f'<div class="pg-panel">{rows}</div>', unsafe_allow_html=True)
    else:
        st.markdown(ui.empty_state_html(
            "No scans yet",
            "Run your first URL scan and it will appear here. "
            + (PUBLIC_HISTORY_NOTE if public else
               "Scans are stored locally in SQLite until you delete "
               "them from Scan History.")),
            unsafe_allow_html=True)
        st.write("")
        if uiverse_button("OPEN URL SCANNER", key="dashboard_open_scanner"):
            go_to("scanner")
            st.rerun()


# ---------------------------------------------------------------------------
# URL Threat Scanner (Phase 2 redesign; backend calls unchanged)
# ---------------------------------------------------------------------------

# (short display name, role label) in display order: primary first.
MODEL_DISPLAY = [
    (IMPROVED_MODEL_NAME, "Primary model — TF-IDF + lexical (RF for host-only)"),
    ("Random Forest", "Comparison — 19 lexical features"),
    ("Logistic Regression", "Baseline — poor phishing recall"),
]
SAMPLE_URLS = {
    "Benign example": "https://www.wikipedia.org/",
    "Defacement example": "http://www.example.com/index.php?option=com_content&view=article&id=70",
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


def run_scan(url, models, primary_short, vt_enabled, gemini_enabled=False):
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
        # Transparent rule layer (homograph.py): mixed-script /
        # lookalike hostnames the ML models cannot see. Never changes
        # the ML category; a benign prediction on a flagged hostname
        # must not be presented as confidently safe.
        homograph = assess_homograph(url)
        if homograph["flagged"]:
            st.write("Homograph check: lookalike/internationalised "
                     "hostname flagged (" + homograph["severity"] + ").")

        ml_predictions = {}
        for short_name, _role in MODEL_DISPLAY:
            model = _model_for_short(models, short_name)
            if model is None:
                continue
            model_input = [url] if short_name == IMPROVED_MODEL_NAME else vector
            category, probs = predict_with_model(model, model_input)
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

        # Gemini runs sequentially after VirusTotal (Streamlit rerun
        # model; concurrency would not shorten the perceived wait and
        # would complicate quota/error handling). It only interprets
        # evidence already gathered; failure never affects ML/VT.
        agreement = ui.model_agreement(ml_predictions)
        uncertainty = assess_uncertainty(
            ml_predictions[primary_short]["category"],
            ml_predictions[primary_short]["probabilities"],
            ml_predictions)
        gemini_result = None
        if gemini_enabled:
            st.write("Gemini AI is analyzing the available security "
                     "evidence…")
            g_key, g_model = get_gemini_config()
            gemini_result = gemini_service.analyse(
                url, features=features, ml_predictions=ml_predictions,
                agreement=agreement, uncertainty=uncertainty,
                vt_result=vt_result, homograph=homograph,
                api_key=g_key, model=g_model,
                enabled=True).to_dict()
            st.write("Gemini AI analysis "
                     + ("complete." if gemini_result["status"] == "success"
                        else "unavailable — ML/VirusTotal results stand."))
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
        "agreement": agreement,
        "uncertainty": uncertainty,
        "homograph": homograph,
        "gemini": gemini_result,
        "gemini_enabled": gemini_enabled,
    }
    scan_id, history_error = record_scan(result)
    result["scan_id"] = scan_id
    result["history_error"] = history_error
    return result


def render_ml_section(result):
    st.markdown(ui.section_header_html(
        "Machine Learning Analysis",
        "Local four-class classification — benign, defacement, phishing, malware"),
        unsafe_allow_html=True)
    agreement = result["agreement"]
    # Recomputed from the URL for stored history records that predate
    # this check; pure function, the URL is never visited.
    homograph = result.get("homograph") or assess_homograph(
        result.get("url", ""))
    if homograph.get("flagged"):
        st.markdown(ui.hybrid_banner_html(
            "Homograph warning (" + homograph["severity"] + ") — "
            "lookalike domain check",
            "danger" if homograph["severity"] == "strong" else "warning",
            homograph["headline"],
            homograph["explanation"] + " "
            + " ".join(homograph.get("reasons") or []),
            conflict=True), unsafe_allow_html=True)
    st.markdown(
        f'<div class="pg-agreement">{html.escape(agreement["message"])}</div>',
        unsafe_allow_html=True)
    uncertainty = result.get("uncertainty") or assess_uncertainty(
        result["primary_category"],
        (result["ml_predictions"].get(result["primary_model"]) or {})
        .get("probabilities") or {},
        result["ml_predictions"])
    level = {"clear": "ok" if result["primary_category"] == "benign"
             and not homograph.get("flagged") else
             ("warning" if result["primary_category"] == "benign"
              else "danger"),
             "low_confidence": "warning",
             "disagreement": "warning",
             "insufficient_evidence": "caution"}.get(
                 uncertainty["status"], "info")
    st.markdown(ui.hybrid_banner_html(
        "Prediction confidence: " + uncertainty["status"].replace("_", " "),
        level, uncertainty["headline"], uncertainty["explanation"],
        conflict=uncertainty["disagreement"]), unsafe_allow_html=True)
    columns = st.columns(3)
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
    if homograph.get("flagged") and primary == "benign":
        st.write("The ML models predicted benign from character "
                 "patterns, but the homograph check above overrides "
                 "any 'safe' reading: do not enter credentials or "
                 "download anything from this address. Verify it "
                 "through a trusted source first.")
    elif uncertainty["status"] == "clear":
        st.write(CATEGORY_ADVICE[primary])
    else:
        st.write("Do not treat this as a confirmed verdict. Verify the "
                 "address through a trusted source before entering "
                 "credentials or downloading anything.")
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
    homograph = result.get("homograph") or assess_homograph(
        result.get("url", ""))
    if homograph.get("flagged"):
        headline = homograph["headline"] + " " + headline
        explanation = (homograph["explanation"] + " " + explanation)
        conflict = True
    st.markdown(ui.hybrid_banner_html(
        status["label"],
        "danger" if homograph.get("severity") == "strong"
        else status["level"],
        headline, explanation,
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
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        performance = ui.model_performance_rows(metrics)
        if performance:
            st.markdown("**Evaluation context (held-out test set, metrics.json)**")
            st.dataframe(pd.DataFrame([{
                "Model": row["model"],
                "Accuracy": ui.format_percent(row["accuracy"]),
                "Macro F1": ui.format_percent(row["macro_f1"]),
                "Phishing recall": ui.format_percent(row["phishing_recall"]),
            } for row in performance]), width="stretch", hide_index=True)
            st.caption(
                "Logistic Regression is a baseline with poor phishing recall; "
                "the improved TF-IDF + lexical pipeline is primary when "
                "available, with Random Forest kept for comparison.")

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
            ]), width="stretch", hide_index=True)
            st.caption(
                "Lookup only: the URL was not submitted to VirusTotal and "
                "was never visited by this app. No API key or raw response "
                "data is shown.")


GEMINI_ASSESSMENT_LABELS = {
    "likely_benign": "Likely benign (AI assessment)",
    "potentially_suspicious": "Potentially suspicious (AI assessment)",
    "likely_malicious": "Likely malicious (AI assessment)",
    "uncertain": "Uncertain (AI assessment)",
}


def render_gemini_section(result):
    """Gemini AI interpretation panel, clearly labelled as AI-generated.

    Distinct from ML prediction and VirusTotal intelligence: Gemini only
    explains evidence already gathered and never verifies the website.
    """
    st.markdown(ui.section_header_html(
        "Gemini AI Security Analysis",
        "AI-generated interpretation of the ML + VirusTotal evidence — "
        "not verified threat intelligence"), unsafe_allow_html=True)
    gemini = result.get("gemini")
    if not gemini:
        st.markdown(ui.empty_state_html(
            "Gemini analysis not available for this scan",
            "Enable Gemini AI analysis in the scanner (and configure a "
            "key) to add an AI explanation of the evidence. Its absence "
            "says nothing about whether the URL is safe."),
            unsafe_allow_html=True)
        return
    if gemini.get("status") != "success":
        st.markdown(ui.hybrid_banner_html(
            "Gemini AI unavailable", "caution",
            "AI analysis could not be completed",
            gemini.get("message") or
            "Gemini unavailable does not mean the URL is benign; rely on "
            "the ML and VirusTotal results above.",
            conflict=False), unsafe_allow_html=True)
        return
    level = {"likely_benign": "ok",
             "potentially_suspicious": "warning",
             "likely_malicious": "danger",
             "uncertain": "caution"}.get(gemini.get("ai_assessment"),
                                         "info")
    st.markdown(ui.hybrid_banner_html(
        GEMINI_ASSESSMENT_LABELS.get(gemini.get("ai_assessment"),
                                     "AI assessment"),
        level,
        "Recommended action: " + str(
            gemini.get("recommended_action", "")).replace("_", " "),
        gemini.get("summary", ""), conflict=False),
        unsafe_allow_html=True)
    cols = st.columns(3)
    cols[0].markdown("**Evidence quality:** "
                     + html.escape(str(gemini.get("evidence_quality", ""))))
    cols[1].markdown("**ML model agreement:** "
                     + html.escape(str(gemini.get("model_agreement", ""))))
    cols[2].markdown("**Gemini service:** success"
                     + (" (cached)" if gemini.get("from_cache") else ""))
    for title, key in (("Suspicious indicators", "suspicious_indicators"),
                       ("Benign indicators", "benign_indicators"),
                       ("Limitations", "limitations")):
        items = gemini.get(key) or []
        if items:
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {html.escape(str(item))}")
    st.caption(
        "Gemini did not visit this URL. This is an AI interpretation of "
        "the evidence above, not independent verification.")


def render_scan_result(result, metrics):
    render_ml_section(result)
    render_virustotal_section(result)
    render_gemini_section(result)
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
    if IMPROVED_MODEL_NAME not in _available_short_models(models):
        st.warning(
            "The improved TF-IDF + lexical model is not available in this "
            "checkout (model files are not committed to git), so the "
            "comparison models are being used. To train all models, run:")
        st.code(TRAIN_COMMAND)
    # Surface the exact load/download problem for any missing model, even
    # when other models loaded. Hiding it behind the generic warning above
    # made a deployment misconfiguration (e.g. a malformed configured
    # SHA-256 checksum, which blocks that artifact's download) look like a
    # simply-absent file, with no diagnosable cause on screen or in logs.
    expected_models = len(model_artifacts.artifacts_for_mode(
        MODEL_FILES.values(), is_public_deployment()))
    if problems and len(models) < expected_models:
        st.error("Some model artifacts could not be loaded:")
        for problem in problems:
            st.write(f"- {problem}")
    if is_public_deployment() and "Random Forest" not in (
            _available_short_models(models)):
        st.info(
            "Public deployment runs the Improved primary model and the "
            "Logistic Regression baseline. The Random Forest comparison "
            "model is not loaded here to fit the free hosting memory "
            "limit (the primary model already contains a Random Forest "
            "for host-only URLs); it runs in the local version.")

    st.session_state.setdefault("scanner_url", "")
    st.session_state.setdefault("last_scan", None)
    st.session_state.setdefault("scan_error", None)
    # Animated Clear/sample buttons report clicks during the rerun, after
    # the text input widget exists; apply their pending state change here,
    # before that widget is created, so session state can be set legally
    # (the same pending-flag pattern as history Clear filters).  This
    # preserves the old on_click callback behaviour exactly.
    if st.session_state.pop("scanner_clear_pending", False):
        clear_scanner()
    _pending_sample = st.session_state.pop("scanner_sample_pending", None)
    if _pending_sample is not None:
        set_scanner_url(_pending_sample)

    # --- Scanning panel -------------------------------------------------
    st.markdown(
        '<div class="pg-scan-panel">'
        '<div class="pg-scan-title">Scan a URL</div>'
        '<div class="pg-scan-sub">Paste a suspicious link to classify it with '
        "the improved TF-IDF + lexical model, Random Forest and Logistic "
        "Regression, then cross-check it against "
        "VirusTotal vendor intelligence. The URL is analysed from its text "
        "only — it is never visited, downloaded, or submitted for scanning."
        "</div></div>",
        unsafe_allow_html=True)

    # The text input owns the "scanner_url" session-state key; the animated
    # Clear/sample buttons set it via the pending flags applied above, so
    # typed input always wins.
    url = st.text_input(
        "URL to scan",
        placeholder="https://example.com",
        key="scanner_url",
        label_visibility="collapsed",
    )
    available = _available_short_models(models)
    control_a, control_b, control_c = st.columns([1.2, 1, 2])
    with control_a:
        # Uiverse animated button (components/uiverse_button.py); returns
        # True exactly once per click, driving the identical scan workflow.
        scan_clicked = uiverse_button("SCAN URL", key="scanner_scan_url")
    with control_b:
        if uiverse_button("CLEAR", key="scanner_clear"):
            st.session_state["scanner_clear_pending"] = True
            st.rerun()
    with control_c:
        primary_short = st.selectbox(
            "Primary model",
            available,
            index=0,
            key="primary_model",
            label_visibility="collapsed",
            help="Model whose category is recorded as the primary verdict. "
                 "All models are always shown in the results.",
        )

    sample_columns = st.columns(3)
    for column, (label, sample_url) in zip(sample_columns, SAMPLE_URLS.items()):
        with column:
            sample_key = "scanner_sample_" + label.split()[0].lower()
            if uiverse_button(label.upper(), key=sample_key):
                st.session_state["scanner_sample_pending"] = sample_url
                st.rerun()

    gemini_key, _gemini_model = get_gemini_config()
    gemini_enabled = st.toggle(
        "Gemini AI security analysis (AI explanation of the evidence)",
        value=gemini_key is not None,
        key="gemini_enabled",
        help=("Sends the URL text, extracted features, ML predictions "
              "and VirusTotal status to Google Gemini for an AI "
              "explanation. The URL is never visited. "
              + ("A key is configured." if gemini_key else
                 "No key configured yet — add [GEMINI] API_KEY to "
                 ".streamlit/secrets.toml or set GEMINI_API_KEY.")),
    )
    if not gemini_key:
        st.caption("Gemini AI: not configured (no key found). "
                   "ML and VirusTotal work without it.")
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
            try:
                st.session_state["last_scan"] = run_scan(
                    url.strip(), models, primary_short, vt_enabled, gemini_enabled)
            except ValueError as exc:
                # Phase 6 QA: a broken model artifact surfaces as a clear
                # scan error, never a crash or a stale previous result.
                st.session_state["last_scan"] = None
                st.session_state["scan_error"] = str(exc)

    if st.session_state.get("scan_error"):
        st.error(st.session_state["scan_error"])

    # --- Results / empty state -------------------------------------------
    result = st.session_state.get("last_scan")
    if result and ui.scan_result_is_current(result, url):
        if result.get("history_error"):
            st.warning(
                "This scan could not be saved to Scan History: "
                + result["history_error"])
        elif result.get("scan_id") is not None:
            st.caption(f"Saved to Scan History as scan #{result['scan_id']}.")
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
# Model Analytics (Phase 3) / Scan History / About (existing content, new shell)
# ---------------------------------------------------------------------------

def _analytics_chart_panel(fig):
    """Render a dark matplotlib figure inside a themed panel."""
    plt.tight_layout()
    st.markdown('<div class="pg-chart-panel">', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)
    plt.close(fig)


def _comparison_chart(metrics):
    data = ui.comparison_chart_data(metrics)
    if not data["labels"]:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    palette = [ui.COLORS["accent"], "#71717A", ui.COLORS["accent_secondary"]]
    names = list(data["series"])
    width = 0.72 / max(len(names), 1)
    for index, name in enumerate(names):
        offset = (index - (len(names) - 1) / 2) * width
        bars = ax.bar(
            [x + offset for x in range(len(data["labels"]))],
            data["series"][name], width=width, label=name,
            color=palette[index % len(palette)])
        for bar, value in zip(bars, data["series"][name]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                    f"{value:.0f}%", ha="center", fontsize=8,
                    color=ui.COLORS["text_secondary"])
    ax.set_xticks(range(len(data["labels"])))
    ax.set_xticklabels(data["labels"], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    legend = ax.legend(frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(ui.COLORS["text_secondary"])
    ui.style_dark_chart(fig, ax)
    ax.grid(axis="y", color=ui.COLORS["border"], linewidth=0.6, alpha=0.6)
    ax.grid(axis="x", visible=False)
    _analytics_chart_panel(fig)


def _per_class_recall_chart(metrics):
    rows = ui.per_class_recall_comparison(metrics)
    names = ui.analytics_model_names(metrics)
    if not rows or not names:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    palette = [ui.COLORS["accent"], "#71717A", ui.COLORS["accent_secondary"]]
    width = 0.72 / max(len(names), 1)
    for index, name in enumerate(names):
        offset = (index - (len(names) - 1) / 2) * width
        values = [(row["values"].get(name) or 0) * 100 for row in rows]
        bars = ax.bar([x + offset for x in range(len(rows))], values,
                      width=width, label=name,
                      color=palette[index % len(palette)])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                    f"{value:.0f}%", ha="center", fontsize=8,
                    color=ui.COLORS["text_secondary"])
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([row["label"] for row in rows], fontsize=9)
    for tick, row in zip(ax.get_xticklabels(), rows):
        tick.set_color(row["color"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Recall %")
    legend = ax.legend(frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(ui.COLORS["text_secondary"])
    ui.style_dark_chart(fig, ax)
    ax.grid(axis="y", color=ui.COLORS["border"], linewidth=0.6, alpha=0.6)
    ax.grid(axis="x", visible=False)
    _analytics_chart_panel(fig)


def _confusion_heatmap(metrics, model_name):
    matrix = ui.confusion_matrix_data(metrics, model_name)
    if matrix is None:
        st.markdown(ui.empty_state_html(
            f"{model_name} confusion matrix unavailable",
            "The saved metrics do not contain a valid 4×4 matrix for this model."),
            unsafe_allow_html=True)
        return
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "phishguard", [ui.COLORS["panel"], "#5B1A12", ui.COLORS["accent"]])
    labels = [ui.CATEGORY_LABELS[name] for name in ui.CATEGORY_ORDER]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    image = ax.imshow(matrix, cmap=cmap)
    totals = ui.confusion_row_totals(matrix)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            share = value / totals[i] if totals[i] else 0
            ax.text(j, i, f"{ui.format_count(value)}\n{share:.0%}",
                    ha="center", va="center", fontsize=9,
                    color="#FFFFFF" if share > 0.45 else ui.COLORS["text"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title(model_name, fontsize=11, fontweight="bold")
    ui.style_dark_chart(fig, ax)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.85).ax.tick_params(
        colors=ui.COLORS["text_secondary"], labelsize=8)
    _analytics_chart_panel(fig)


def _feature_importance_chart(metrics):
    rows = ui.feature_importance_rows(metrics)
    if not rows:
        st.markdown(ui.empty_state_html(
            "Feature importance unavailable",
            "The saved metrics do not contain Random Forest feature importance."),
            unsafe_allow_html=True)
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = [row["label"] for row in rows][::-1]
    values = [row["percent"] for row in rows][::-1]
    bars = ax.barh(labels, values, color=ui.COLORS["accent"], height=0.58)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=9,
                color=ui.COLORS["text"])
    ax.set_xlim(0, max(values) * 1.22 if values else 1)
    ax.set_xlabel("Importance (% of total)")
    ui.style_dark_chart(fig, ax)
    _analytics_chart_panel(fig)


def render_analytics(metrics):
    """Phase 3 Model Analytics: real metrics.json, dark presentation."""
    kpis = ui.headline_kpis(metrics)
    if kpis is None:
        st.markdown(ui.empty_state_html(
            "Evaluation metrics unavailable",
            "models/metrics.json is missing or malformed, so there is "
            "nothing truthful to chart yet. Train the models to generate "
            "it, then reload this page."), unsafe_allow_html=True)
        st.write("")
        st.code(TRAIN_COMMAND)
        return

    st.markdown(ui.section_header_html(
        "Held-out evaluation",
        f"Stratified test split: {ui.format_count(kpis['test_size'])} URLs "
        f"held out from {ui.format_count(kpis['training_size'])} training URLs "
        f"({ui.format_count(kpis['dataset_size'])} cleaned dataset). "
        "All values below come from models/metrics.json."),
        unsafe_allow_html=True)

    best = kpis["best_model"]
    ui.render_stat_cards([
        ui.stat_card_html("analytics", f"{best} accuracy",
                          ui.format_percent(kpis["accuracy"]),
                          "Best model, held-out test set",
                          accent=ui.COLORS["accent"]),
        ui.stat_card_html("analytics", f"{best} macro F1",
                          ui.format_percent(kpis["macro_f1"]),
                          "Unweighted mean across four categories",
                          accent=ui.COLORS["accent_secondary"]),
        ui.stat_card_html("alert", "Phishing recall",
                          ui.format_percent(kpis["phishing_recall"]),
                          f"Share of phishing URLs {best} catches",
                          accent=ui.COLORS["danger"]),
    ])
    st.write("")
    ui.render_stat_cards([
        ui.stat_card_html("shield", "Phishing precision",
                          ui.format_percent(kpis["phishing_precision"]),
                          f"Share of {best} phishing calls that are correct",
                          accent=ui.COLORS["warning"]),
        ui.stat_card_html("link", "Dataset URLs",
                          ui.format_count(kpis["dataset_size"]),
                          "After cleaning and de-duplication",
                          accent=ui.COLORS["success"]),
        ui.stat_card_html("check", "Held-out test URLs",
                          ui.format_count(kpis["test_size"]),
                          "Never used in training",
                          accent=ui.COLORS["text_secondary"]),
    ])

    names = ui.analytics_model_names(metrics)
    st.markdown(ui.section_header_html(
        "Model comparison",
        "Logistic Regression is the baseline; the better value in each row "
        "is highlighted. Lower is better for the train–test gap."),
        unsafe_allow_html=True)
    st.markdown(ui.comparison_table_html(ui.comparison_rows(metrics), names),
                unsafe_allow_html=True)
    _comparison_chart(metrics)

    st.markdown(ui.section_header_html(
        "Per-class performance",
        "Precision, recall, F1, and test support for every category."),
        unsafe_allow_html=True)
    _per_class_recall_chart(metrics)
    for name in names:
        role = ui.MODEL_ROLES.get(name, "")
        st.markdown(ui.section_header_html(
            f"{name}" + (f" — {role}" if role else "")),
            unsafe_allow_html=True)
        st.markdown(ui.per_class_table_html(ui.per_class_rows(metrics, name)),
                    unsafe_allow_html=True)
    lr_rows = {row["category"]: row
               for row in ui.per_class_rows(metrics, "Logistic Regression")}
    rf_rows = {row["category"]: row
               for row in ui.per_class_rows(metrics, "Random Forest")}
    if lr_rows.get("phishing") and rf_rows.get("phishing"):
        st.caption(
            "Read the phishing row carefully: Logistic Regression recall is "
            f"{ui.format_percent(lr_rows['phishing']['recall'])} versus "
            f"Random Forest {ui.format_percent(rf_rows['phishing']['recall'])} "
            "— the baseline misses most phishing URLs, which is why it is "
            "never the scanner default.")

    st.markdown(ui.section_header_html(
        "Confusion matrices",
        "Rows are the actual category, columns the predicted category. "
        "The diagonal is correct; off-diagonal cells are specific mistakes. "
        "Cell percentages are shares of the actual-category row."),
        unsafe_allow_html=True)
    columns = st.columns(max(len(names), 1))
    for column, name in zip(columns, names):
        with column:
            _confusion_heatmap(metrics, name)

    st.markdown(ui.section_header_html(
        "Feature importance",
        "Random Forest only. Importance is the share of split improvement "
        "attributed to each lexical URL feature — it shows what the model "
        "leans on, not proof of malicious intent."),
        unsafe_allow_html=True)
    _feature_importance_chart(metrics)

    cv_rows = ui.cross_validation_rows(metrics)
    split_rows = ui.dataset_split_rows(metrics)
    left, right = st.columns(2)
    with left:
        st.markdown(ui.section_header_html(
            "Cross-validation",
            "3-fold stratified CV on the training split only."),
            unsafe_allow_html=True)
        if cv_rows:
            st.markdown(ui.cross_validation_table_html(cv_rows),
                        unsafe_allow_html=True)
        else:
            st.markdown(ui.empty_state_html(
                "Cross-validation unavailable",
                "No cross-validation results in the saved metrics."),
                unsafe_allow_html=True)
    with right:
        st.markdown(ui.section_header_html(
            "Dataset & split",
            "Cleaned dataset composition and stratified 80/20 split."),
            unsafe_allow_html=True)
        if split_rows:
            st.markdown(ui.dataset_split_table_html(split_rows),
                        unsafe_allow_html=True)
            dataset = metrics.get("dataset") or {}
            removed = dataset.get("removed_duplicates")
            if removed:
                st.caption(
                    f"{ui.format_count(removed)} duplicate URLs were removed "
                    f"from {ui.format_count(dataset.get('total_original_records'))} "
                    "original records before splitting.")
        else:
            st.markdown(ui.empty_state_html(
                "Dataset summary unavailable",
                "No dataset section in the saved metrics."),
                unsafe_allow_html=True)

    insights = ui.analytics_insights(metrics)
    if insights:
        st.markdown(ui.section_header_html(
            "Insights & limitations",
            "Computed from the saved metrics — no hand-written numbers."),
            unsafe_allow_html=True)
        st.markdown(ui.insights_html(insights), unsafe_allow_html=True)



# ---------------------------------------------------------------------------
# Scan History (Phase 4, full spec): persistent local SQLite records
# (scan_history.py) with search, category / threat-status / date filters,
# threat-priority sorting, stored-report detail, confirmed delete/clear,
# and CSV export of the filtered records.
# ---------------------------------------------------------------------------

HISTORY_CATEGORY_OPTIONS = ["All"] + [ui.CATEGORY_LABELS[name]
                                      for name in ui.CATEGORY_ORDER]
HISTORY_THREAT_OPTIONS = list(ui.HISTORY_THREAT_STATUS_OPTIONS)
HISTORY_DATE_OPTIONS = list(ui.HISTORY_DATE_RANGE_OPTIONS)


def clear_history_filters():
    st.session_state["history_search"] = ""
    st.session_state["history_category"] = "All"
    st.session_state["history_threat_status"] = "All"
    st.session_state["history_date_range"] = "All Time"
    st.session_state["history_sort"] = ui.HISTORY_SORT_OPTIONS[0]
    st.session_state["history_detail_id"] = None


def rescan_url(url):
    """Send a history URL back to the scanner, prefilled, result cleared."""
    st.session_state["scanner_url"] = url
    st.session_state["last_scan"] = None
    st.session_state["scan_error"] = None
    st.session_state["page"] = "scanner"


def render_history_detail(entry, metrics):
    """Stored report for one scan; never re-runs models or VirusTotal.

    The full (unmasked) URL is shown here -- and only here / in CSV
    export -- because inspecting the exact scanned address is the point
    of the detail view.
    """
    detail = ui.history_detail(entry)
    record = detail["record"]
    scan_label = (f"Scan #{record['scan_id']} · "
                  if record.get("scan_id") is not None else "")
    st.markdown(ui.section_header_html(
        "Scan report",
        f"{scan_label}{record['url']} · "
        f"{ui.format_history_timestamp(record['timestamp'])}"),
        unsafe_allow_html=True)
    if uiverse_button("RE-SCAN THIS URL", key="history_rescan"):
        rescan_url(record["url"])
        st.rerun()
    if detail["missing"]:
        st.caption(
            "Not recorded for this scan: "
            + ", ".join(detail["missing"])
            + ". Only fields stored at scan time are shown; historical "
              "results are never recreated with current models.")
    if not detail["ml_predictions"]:
        st.markdown(
            '<div class="pg-history-list">'
            + ui.history_row_html(record) + "</div>",
            unsafe_allow_html=True)
        return

    vt = detail["vt"]
    vt_result = SimpleNamespace(**vt) if vt else SimpleNamespace(
        status=record["vt_status"],
        message="VirusTotal counts were not recorded for this scan.",
        malicious=0, suspicious=0, harmless=0, undetected=0,
        total_vendors=0, last_analysis_date=None, reputation=None,
        times_submitted=None, http_status=None, from_cache=False)
    hybrid = (SimpleNamespace(**detail["hybrid"])
              if detail["hybrid"] else None)
    hybrid_status = (
        {"label": detail["hybrid_status"], "level": detail["hybrid_level"]}
        if detail["hybrid_status"]
        else ui.hybrid_status(detail["ml_predictions"], record["vt_status"]))
    result = {
        "url": record["url"],
        "timestamp": record["timestamp"],
        "features": detail["features"],
        "ml_predictions": detail["ml_predictions"],
        "primary_model": record["primary_model"]
                         or next(iter(detail["ml_predictions"]), ""),
        "primary_category": record["category"],
        "vt_enabled": record["vt_status"] != "skipped",
        "vt_result": vt_result,
        "hybrid": hybrid,
        "hybrid_status": hybrid_status,
        "agreement": detail["agreement"]
                     or ui.model_agreement(detail["ml_predictions"]),
        "gemini": detail.get("gemini"),
    }
    render_scan_result(result, metrics)


def render_history(metrics):
    public = is_public_deployment()
    if public:
        privacy = PUBLIC_HISTORY_NOTE
    else:
        privacy = (
            "Scans are stored locally in SQLite "
            "(<code>Smart_Phishing_URL_Detector/data/scan_history.db</code>, "
            "gitignored) and remain until you delete them below.")
    st.markdown(
        '<div class="pg-privacy">' + privacy + " Query "
        "parameters are masked in previews; the full URL appears only in "
        "the detail view and in a CSV export you start. The VirusTotal "
        "API key and raw API responses are never stored.</div>",
        unsafe_allow_html=True)

    history, history_error = load_history_records()
    if history_error:
        st.markdown(ui.empty_state_html(
            "Scan history storage unavailable",
            history_error + " Check that the data folder is writable, "
            "then reload. No records have been fabricated to fill this page."),
            unsafe_allow_html=True)
        return

    summary = ui.history_summary(history)
    ui.render_stat_cards([
        ui.stat_card_html("link", "Total Scans",
                          ui.format_count(summary["total"]),
                          "Only your session's scans" if public
                          else "Stored scan records",
                          accent=ui.COLORS["accent"]),
        ui.stat_card_html("check", "Benign URLs",
                          ui.format_count(summary["benign"]),
                          "Primary model: benign", accent=ui.COLORS["success"]),
        ui.stat_card_html("alert", "Threats Detected",
                          ui.format_count(summary["threats_detected"]),
                          "Potential-threat assessment or VirusTotal detection",
                          accent=ui.COLORS["danger"]),
        ui.stat_card_html("radar", "Suspicious or Inconclusive Scans",
                          ui.format_count(summary["suspicious_or_inconclusive"]),
                          "Suspicious-activity or inconclusive assessments",
                          accent=ui.COLORS["warning"]),
    ])

    if not history:
        st.write("")
        st.markdown(ui.empty_state_html(
            "No scans performed yet",
            "URLs you scan will be stored here with their ML predictions, "
            "VirusTotal result, and hybrid assessment for later investigation."
            + (" " + PUBLIC_HISTORY_NOTE if public else "")),
            unsafe_allow_html=True)
        st.write("")
        if uiverse_button("OPEN URL SCANNER", key="history_open_scanner"):
            go_to("scanner")
            st.rerun()
        return

    for key, value in (("history_search", ""), ("history_category", "All"),
                       ("history_threat_status", "All"),
                       ("history_date_range", "All Time"),
                       ("history_sort", ui.HISTORY_SORT_OPTIONS[0]),
                       ("history_detail_id", None),
                       ("history_confirm_delete_id", None),
                       ("history_confirm_clear", False),
                       ("history_notice", None)):
        st.session_state.setdefault(key, value)

    if st.session_state.get("history_notice"):
        st.success(st.session_state.pop("history_notice"))

    # The animated Clear filters button reports its click during the
    # rerun, after the filter widgets exist; apply the reset here, before
    # those widgets are created, so widget state can be changed legally.
    if st.session_state.pop("history_clear_filters_pending", False):
        clear_history_filters()

    st.markdown(ui.section_header_html(
        "Stored scans",
        "Search, filter, and inspect previous URL scans."),
        unsafe_allow_html=True)
    search_col, category_col, threat_col = st.columns([2.2, 1, 1.2])
    with search_col:
        search = st.text_input(
            "Search by URL, Scan ID, or predicted category",
            key="history_search",
            placeholder="Search stored scans…")
    with category_col:
        category = st.selectbox("Classification Category",
                                HISTORY_CATEGORY_OPTIONS,
                                key="history_category")
    with threat_col:
        threat_status = st.selectbox("Threat Status",
                                     HISTORY_THREAT_OPTIONS,
                                     key="history_threat_status")
    date_col, sort_col = st.columns([1.2, 1.2])
    with date_col:
        date_range = st.selectbox("Date Range", HISTORY_DATE_OPTIONS,
                                  key="history_date_range")
    with sort_col:
        sort = st.selectbox("Sort", list(ui.HISTORY_SORT_OPTIONS),
                            key="history_sort")

    custom_start = custom_end = None
    if date_range == "Custom Range":
        start_col, end_col = st.columns(2)
        with start_col:
            custom_start = st.date_input(
                "Start date", value=date.today() - timedelta(days=7),
                key="history_custom_start")
        with end_col:
            custom_end = st.date_input(
                "End date", value=date.today(), key="history_custom_end")
    date_from, date_to, date_error = scan_history.date_range_bounds(
        date_range, custom_start=custom_start, custom_end=custom_end)
    if date_error:
        st.markdown(ui.empty_state_html("Invalid date range", date_error),
                    unsafe_allow_html=True)
        return

    try:
        filtered = scan_history.list_scans(
            search=search, category=category, threat_status=threat_status,
            date_from=date_from, date_to=date_to, sort=sort,
            session_id=history_session_id())
    except (scan_history.ScanHistoryError, ValueError) as exc:
        st.markdown(ui.empty_state_html(
            "Scan history could not be loaded", str(exc)),
            unsafe_allow_html=True)
        return
    filtered = [ui.normalize_history_entry(entry) for entry in filtered]

    filters_active = bool(search.strip()) or category != "All" \
        or threat_status != "All" or date_range != "All Time" \
        or sort != ui.HISTORY_SORT_OPTIONS[0]
    st.markdown(
        f'<div class="pg-history-count">Showing {len(filtered)} of '
        f'{len(history)} stored scans'
        f'{" in your session" if public else ""}.</div>',
        unsafe_allow_html=True)

    action_a, action_b, action_c = st.columns([1, 1, 2])
    with action_a:
        st.download_button(
            "Export CSV", data=ui.history_csv(filtered),
            file_name="phishguard-scan-history.csv", mime="text/csv",
            disabled=not filtered, width="stretch",
            help="Downloads only the records matching the current filters. "
                 "Full URLs are included; no API secrets are exported.")
    with action_b:
        if uiverse_button("CLEAR HISTORY", key="history_clear",
                          variant="danger"):
            st.session_state["history_confirm_clear"] = True
    with action_c:
        if filters_active and uiverse_button(
                "CLEAR FILTERS", key="history_clear_filters"):
            st.session_state["history_clear_filters_pending"] = True
            st.rerun()

    if st.session_state.get("history_confirm_clear"):
        st.warning(
            f"Delete all {len(history)} stored scan record(s)"
            f"{' in your session' if public else ''}? "
            "This cannot be undone.")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if uiverse_button("YES, DELETE ALL HISTORY",
                              key="history_clear_yes", variant="danger"):
                try:
                    removed = scan_history.clear_history(
                        session_id=history_session_id())
                    st.session_state["history_notice"] = (
                        f"Cleared scan history: {removed} record(s) deleted.")
                except scan_history.ScanHistoryError as exc:
                    st.session_state["history_notice"] = (
                        f"Clear history failed: {exc}")
                st.session_state["history_confirm_clear"] = False
                st.session_state["history_detail_id"] = None
                st.rerun()
        with cancel_col:
            if uiverse_button("CANCEL", key="history_clear_cancel"):
                st.session_state["history_confirm_clear"] = False
                st.rerun()

    if not filtered:
        if search.strip():
            title = "No search results"
            message = ("No stored scan matches that search. Try a URL "
                       "fragment, a scan ID, or a category name.")
        else:
            title = "No records match the selected filters"
            message = ("Try widening the category, threat-status, or date "
                       "filters, or clear them to see every stored scan.")
        st.markdown(ui.empty_state_html(title, message),
                    unsafe_allow_html=True)
        return

    st.markdown(ui.history_table_html(filtered), unsafe_allow_html=True)

    ids = [entry["scan_id"] for entry in filtered]
    if st.session_state.get("history_detail_id") not in ids:
        st.session_state["history_detail_id"] = ids[0]
    by_id = {entry["scan_id"]: entry for entry in filtered}
    selected_id = st.selectbox(
        "Action — inspect scan",
        options=ids,
        key="history_detail_id",
        format_func=lambda scan_id: (
            f"#{scan_id} — "
            f"{ui.format_history_timestamp(by_id[scan_id]['timestamp'])} — "
            f"{ui.truncate_url(by_id[scan_id]['masked_url'], 72)} "
            f"({by_id[scan_id]['category_label']})"),
    )
    selected = by_id[selected_id]
    render_history_detail(selected, metrics)

    st.markdown(ui.section_header_html(
        "Manage this record",
        "Deletion is permanent and only affects your session's history."
        if public else
        "Deletion is permanent and only affects the local database."),
        unsafe_allow_html=True)
    if st.session_state.get("history_confirm_delete_id") == selected_id:
        st.warning(f"Delete scan #{selected_id} permanently?")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if uiverse_button("YES, DELETE THIS SCAN",
                              key="history_delete_yes", variant="danger"):
                try:
                    removed = scan_history.delete_scan(
                        selected_id, session_id=history_session_id())
                    st.session_state["history_notice"] = (
                        f"Scan #{selected_id} deleted."
                        if removed else
                        f"Scan #{selected_id} was already gone; "
                        "nothing was deleted.")
                except scan_history.ScanHistoryError as exc:
                    st.session_state["history_notice"] = (
                        f"Delete failed: {exc}")
                st.session_state["history_confirm_delete_id"] = None
                st.session_state["history_detail_id"] = None
                st.rerun()
        with cancel_col:
            if uiverse_button("CANCEL", key="history_delete_cancel"):
                st.session_state["history_confirm_delete_id"] = None
                st.rerun()
    elif uiverse_button(f"DELETE SCAN #{selected_id}",
                        key=f"history_delete_{selected_id}",
                        variant="danger"):
        st.session_state["history_confirm_delete_id"] = selected_id
        st.rerun()


def render_about(metrics):
    """Phase 5 (full spec) About Project and System Architecture page.

    Presentation only; numbers come from the real metrics.json passed
    in (honest fallback when missing). Project facts (team, instructor,
    university, dataset source) are exactly as supplied for the project.
    """
    stats = ui.about_stats(metrics)

    st.markdown(ui.hero_html(stats), unsafe_allow_html=True)
    ui.render_stat_cards([
        ui.stat_card_html(
            "link", "Cleaned URLs",
            ui.format_count(stats["dataset_size"]) if stats["dataset_size"] else "—",
            "After cleaning and de-duplication" if stats["dataset_size"]
            else "Metrics not available — retrain to generate",
            accent=ui.COLORS["accent"]),
        ui.stat_card_html(
            "analytics", f"{stats['best_model'] or 'Best model'} accuracy",
            ui.format_percent(stats["accuracy"]),
            "Held-out test set", accent=ui.COLORS["success"]),
        ui.stat_card_html(
            "alert", "Phishing recall",
            ui.format_percent(stats["phishing_recall"]),
            "Share of phishing URLs caught (held-out)",
            accent=ui.COLORS["danger"]),
        ui.stat_card_html(
            "scanner", "Lexical features",
            str(stats["feature_count"]),
            f"Across {stats['category_count']} categories, no page visit",
            accent=ui.COLORS["accent_secondary"]),
    ])

    st.markdown(ui.section_header_html(
        "ABOUT THE PROJECT",
        "What PHISHGUARD AI does, and what it deliberately does not claim."),
        unsafe_allow_html=True)
    st.markdown(ui.about_overview_html(), unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "Project objectives",
        "Only functionality that actually exists in the project."),
        unsafe_allow_html=True)
    st.markdown(ui.objectives_html(), unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "URL CLASSIFICATION CATEGORIES",
        "Every scanned URL is classified into exactly one of these."),
        unsafe_allow_html=True)
    st.markdown(ui.category_cards_html(ui.category_cards_data(metrics)),
                unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "MACHINE LEARNING ENGINE",
        "The improved primary pipeline combines character TF-IDF "
        "with the 19 lexical features; Random Forest and Logistic "
        "Regression use the lexical features only. All use the same "
        "stratified 80/20 split and identical evaluation (accuracy, "
        "precision, recall, F1, confusion matrices, phishing recall, "
        "benign false-positive rates). Metrics below are held-out "
        "test results from models/metrics.json."),
        unsafe_allow_html=True)
    st.markdown(ui.model_cards_html(ui.model_cards_data(metrics)),
                unsafe_allow_html=True)
    st.markdown(ui.section_header_html(
        "Lexical features",
        "Extracted from the URL string only — the page is never fetched."),
        unsafe_allow_html=True)
    st.markdown(ui.feature_chips_html(), unsafe_allow_html=True)
    st.caption(
        "Model files are not committed to git, so a fresh clone runs "
        "with the shipped Logistic Regression baseline only until "
        "python train_models.py is run.")

    st.markdown(ui.section_header_html(
        "TRAINING DATASET",
        "Kaggle malicious URLs dataset. Original size, processed size, "
        "and the extracted feature count are kept distinct below."),
        unsafe_allow_html=True)
    st.markdown(ui.dataset_facts_html(ui.dataset_facts(metrics)),
                unsafe_allow_html=True)
    st.caption(
        "Cleaning removes missing URL/category values, unexpected "
        "categories, empty URL strings, and duplicate URLs. URLs are "
        "canonicalised before feature counting: the scheme is stripped "
        "and is not a model feature (in the training data https was "
        "rare for benign URLs but common for malware, so an is_https "
        "feature taught the model that https itself is suspicious), "
        "and host-only URLs gain the implied homepage path '/'. So "
        "https://example.com, http://example.com and example.com "
        "produce identical features.")

    st.markdown(ui.section_header_html(
        "VirusTotal integration",
        "External threat intelligence as a second opinion, kept "
        "separate from the ML categories."), unsafe_allow_html=True)
    st.markdown(
        '<div class="pg-panel pg-insights"><ul>'
        "<li>Lookup only: the scanner queries an existing VirusTotal "
        "report (API v3). The URL is never submitted for scanning and "
        "never visited by the app.</li>"
        "<li>Vendor results are reported as malicious / suspicious / "
        "harmless / undetected counts. VirusTotal does not use the "
        "benign/defacement/phishing/malware labels, so its result is "
        "never forced into an ML category.</li>"
        "<li>Hybrid assessment: a VirusTotal threat against a benign "
        "ML prediction is flagged as a conflict; a clean report does "
        "not override an ML warning; no report means unknown, not "
        "safe; an API failure or rate limit never counts as benign.</li>"
        "<li>Results are cached in memory for one hour to respect "
        "free-tier rate limits, and the check can be turned off in "
        "the scanner. ML predictions work fully offline without it.</li>"
        "<li>The API key is read from .streamlit/secrets.toml "
        "([VIRUSTOTAL] API_KEY) or the VIRUSTOTAL_API_KEY environment "
        "variable. secrets.toml is gitignored; the key is never "
        "committed, hardcoded, or shown in the interface.</li>"
        "</ul></div>",
        unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "SYSTEM ARCHITECTURE",
        "The real detection workflow, from pasted URL to stored scan "
        "record. VirusTotal is the only external provider integrated."),
        unsafe_allow_html=True)
    st.markdown(ui.architecture_html(), unsafe_allow_html=True)
    st.markdown(ui.architecture_layers_html(), unsafe_allow_html=True)
    st.markdown(ui.module_map_html(), unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "Technology stack",
        "Only what the project actually uses."), unsafe_allow_html=True)
    st.markdown(ui.tech_stack_html(), unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "HOW PHISHGUARD AI WORKS",
        "Step by step. An unavailable API result is different from a "
        "clean result, and an unlisted URL is not automatically safe."),
        unsafe_allow_html=True)
    st.markdown(ui.workflow_html(), unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "PROJECT TEAM",
        "Artificial Intelligence project — COMSATS University "
        "Islamabad, Abbottabad Campus."), unsafe_allow_html=True)
    st.markdown(ui.project_team_html(
        GROUP_MEMBERS, PROJECT_INSTRUCTOR, PROJECT_UNIVERSITY),
        unsafe_allow_html=True)

    st.markdown(ui.section_header_html(
        "LIMITATIONS AND FUTURE SCOPE",
        "Implemented limits first; proposed improvements are labelled "
        "as future work, not current features."),
        unsafe_allow_html=True)
    st.markdown(ui.limitations_html(), unsafe_allow_html=True)
    st.markdown(ui.future_improvements_html(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Application shell
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PHISHGUARD AI — Smart Phishing URL Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

# Models load lazily on the scanner page only: unpickling the forests
# is the memory peak, and dashboard/analytics/history/about need only
# metrics.json. This keeps public startup light and avoids paying the
# model memory cost for visitors who never scan.
metrics = None
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metrics = None
vt_configured = get_virustotal_api_key() is not None
st.session_state.setdefault("page", "dashboard")
# Phase 6 QA: an unknown/stale page key must fall back to the dashboard
# consistently (sidebar highlight, top bar, and rendered page agree).
if st.session_state["page"] not in {key for key, _label, _icon in ui.NAV_ITEMS}:
    st.session_state["page"] = "dashboard"
active_page = st.session_state["page"]

ui.render_sidebar(active_page)
ui.render_top_bar(active_page)

if active_page == "scanner":
    models, metrics, problems = load_artifacts()
    render_scanner(models, metrics, problems)
elif active_page == "analytics":
    render_analytics(metrics)
elif active_page == "history":
    render_history(metrics)
elif active_page == "about":
    render_about(metrics)
else:
    render_dashboard(metrics, vt_configured)
