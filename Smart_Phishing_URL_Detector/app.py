import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_url_features, validate_url
from hybrid_detector import combine_results
from threat_intel import lookup_url, resolve_api_key


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CATEGORY_NAMES = ["benign", "defacement", "phishing", "malware"]

# Display label -> model file. Random Forest is listed first so it is the
# scanner default whenever it is available: Logistic Regression is only a
# baseline and misses most phishing URLs (about 5% phishing recall in
# models/metrics.json), so it must never be the silent default.
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Logistic Regression (baseline - poor phishing recall)": "logistic_regression.joblib",
}

TRAIN_COMMAND = "cd Smart_Phishing_URL_Detector && python train_models.py"

CATEGORY_ADVICE = {
    "benign": "No strong malicious signals were found, but stay alert: this is a probabilistic screening result, not a guarantee.",
    "defacement": "This URL pattern resembles defaced sites. Treat unexpected content or download prompts with suspicion.",
    "phishing": "Do not enter credentials or payment details. Reach the service through a trusted bookmark or its official app instead.",
    "malware": "Do not download or run anything from this address. Close the tab if it is open.",
}


@st.cache_resource
def load_artifacts():
    """Load whichever model artifacts exist; never hard-stop on one missing file.

    The Random Forest artifact is not committed to git (model files are
    gitignored), so a fresh clone only ships the Logistic Regression
    baseline. The app therefore offers only the models that are present and
    tells the user how to train the rest, instead of refusing to start.
    Returns (models, metrics, problems) where models maps display label to a
    loaded model, metrics is a dict or None, and problems is a list of
    friendly, path-free messages.
    """
    models = {}
    problems = []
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


def get_virustotal_api_key():
    """Read the VirusTotal key from Streamlit secrets, else the environment.

    Expected .streamlit/secrets.toml format (never commit that file):

        [VIRUSTOTAL]
        API_KEY = "YOUR_API_KEY"

    Any missing file/section/key returns None instead of crashing; the
    VIRUSTOTAL_API_KEY environment variable is the fallback. The key is
    never displayed.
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
    category = CATEGORY_NAMES[prediction]
    raw_probabilities = model.predict_proba(vector)[0]
    # Map probabilities through the model's own class order rather than
    # assuming column i is always category i.
    classes = [int(c) for c in getattr(model, "classes_", range(len(raw_probabilities)))]
    probability_by_category = {
        CATEGORY_NAMES[cls]: float(raw_probabilities[i])
        for i, cls in enumerate(classes)
        if 0 <= cls < len(CATEGORY_NAMES)
    }
    return category, probability_by_category


VT_STATUS_LABELS = {
    "threat_detected": "Threat detected",
    "suspicious": "Suspicious",
    "no_known_threat": "No known threat found",
    "unknown": "Unknown (no VirusTotal report)",
    "api_unavailable": "API unavailable",
    "not_configured": "Not configured",
    "invalid_url": "Invalid URL",
}


def render_virustotal_section(result):
    st.subheader("VirusTotal Results")
    label = VT_STATUS_LABELS.get(result.status, result.status)
    if result.status == "threat_detected":
        st.error(f"Threat detection status: **{label}**")
    elif result.status == "suspicious":
        st.warning(f"Threat detection status: **{label}**")
    elif result.status == "no_known_threat":
        st.success(f"Threat detection status: **{label}**")
    else:
        st.info(f"Threat detection status: **{label}**")
    st.write(result.message)

    if result.status == "not_configured":
        st.markdown(
            "To enable the external check, create "
            "`Smart_Phishing_URL_Detector/.streamlit/secrets.toml` locally "
            "(it is gitignored -- never commit it) with:"
        )
        st.code('[VIRUSTOTAL]\nAPI_KEY = "YOUR_API_KEY"', language="toml")
        st.markdown(
            "Alternatively set the `VIRUSTOTAL_API_KEY` environment variable. "
            "Get a free key from your VirusTotal account's API key page."
        )
        return

    if result.total_vendors:
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Malicious", result.malicious)
        col2.metric("Suspicious", result.suspicious)
        col3.metric("Harmless", result.harmless)
        col4.metric("Undetected", result.undetected)
        col5.metric("Total vendors", result.total_vendors)
    if result.last_analysis_date:
        analysed = datetime.fromtimestamp(
            result.last_analysis_date, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
        st.write(f"Last VirusTotal analysis: {analysed}")
    if result.from_cache:
        st.caption("Result reused from the in-memory cache (1 hour) to respect API rate limits.")
    st.caption(
        "VirusTotal is only queried for an existing report; the URL is not "
        "submitted for scanning and is never visited by this app."
    )


def render_hybrid_section(hybrid):
    st.subheader("Hybrid Analysis")
    text = f"**{hybrid.headline}**\n\n{hybrid.explanation}"
    if hybrid.level == "danger":
        st.error(text)
    elif hybrid.level in ("warning", "caution"):
        st.warning(text)
    elif hybrid.level == "ok":
        st.success(text)
    else:
        st.info(text)
    if hybrid.conflict:
        st.warning(
            "The local ML prediction and the VirusTotal evidence disagree. "
            "Both are shown separately above; neither has been relabelled."
        )


st.set_page_config(page_title="Smart Phishing URL Detector", layout="wide")
st.title("Smart Phishing URL Detector")
st.caption("COMSATS University Islamabad - Abbottabad Campus | AI Lab")

models, metrics, problems = load_artifacts()
forest_available = "Random Forest" in models

if not models:
    st.error(
        "No trained model could be loaded, so the scanner cannot run yet. "
        "Train the models first, then restart the app:"
    )
    st.code(TRAIN_COMMAND)
    for problem in problems:
        st.write(f"- {problem}")
    st.stop()

tab1, tab2, tab3 = st.tabs(
    ["Live URL Scanner", "Model Comparison & Evaluation", "Methodology & Limitations"]
)

with tab1:
    st.subheader("Live URL Scanner")
    if not forest_available:
        st.warning(
            "The Random Forest model is not available in this checkout (model "
            "files are not committed to git), so only the Logistic Regression "
            "baseline can be used. It misses most phishing URLs, so treat its "
            "results with extra caution. To train the Random Forest, run:"
        )
        st.code(TRAIN_COMMAND)

    # The text input owns the "scanner_url" session-state key and the sample
    # buttons set it through on_click callbacks. That way a sample fills the
    # box, but anything the user types afterwards always wins.
    st.session_state.setdefault("scanner_url", "")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        url = st.text_input(
            "Enter a URL",
            placeholder="https://example.com/login",
            key="scanner_url",
        )
    with col_b:
        model_name = st.selectbox(
            "Active model",
            list(models.keys()),
            index=0,
            key="active_model",
        )

    sample_col1, sample_col2, sample_col3 = st.columns(3)
    sample_urls = {
        "Benign example": "https://www.wikipedia.org/",
        "Defacement example": "http://example.com/deface/update.html",
        "Phishing example": "https://secure-paypal-login.example.com/verify-account",
    }
    for column, (label, sample_url) in zip(
        (sample_col1, sample_col2, sample_col3),
        sample_urls.items(),
    ):
        column.button(label, on_click=set_scanner_url, args=(sample_url,))

    vt_enabled = st.toggle(
        "Check VirusTotal (external threat intelligence)",
        value=True,
        key="vt_enabled",
        help="Looks up an existing VirusTotal report for the URL. "
        "Turn off to stay fully offline or save API quota.",
    )

    active_model = models[model_name]
    if st.button("Scan URL", type="primary"):
        is_valid, error_message = validate_url(url)
        if not is_valid:
            st.error(error_message)
        else:
            features = extract_url_features(url)
            vector = pd.DataFrame([features])[FEATURE_NAMES]

            # Predict with every available model so Logistic Regression and
            # Random Forest results are shown side by side; the selected
            # model remains the primary verdict and drives the charts below.
            ml_predictions = {}
            for label, model in models.items():
                category, probs = predict_with_model(model, vector)
                ml_predictions[label] = {
                    "category": category,
                    "probabilities": probs,
                }
            predicted_category = ml_predictions[model_name]["category"]
            probability_by_category = ml_predictions[model_name]["probabilities"]
            probabilities = [probability_by_category.get(name, 0.0) for name in CATEGORY_NAMES]

            # Colour by risk: green is reserved for benign verdicts.
            verdict = f"Predicted category: **{predicted_category}**"
            if predicted_category == "benign":
                st.success(verdict)
            elif predicted_category == "defacement":
                st.warning(verdict)
            else:
                st.error(verdict)
            st.write(CATEGORY_ADVICE[predicted_category])
            st.info(f"Phishing probability: **{probability_by_category.get('phishing', 0.0):.2%}**")

            st.subheader("Machine Learning Results")
            ml_rows = []
            for label, prediction_result in ml_predictions.items():
                probs = prediction_result["probabilities"]
                ml_rows.append({
                    "Model": label,
                    "Predicted category": prediction_result["category"],
                    **{name: probs.get(name, 0.0) for name in CATEGORY_NAMES},
                })
            st.dataframe(
                pd.DataFrame(ml_rows).style.format(
                    {name: "{:.2%}" for name in CATEGORY_NAMES}
                ),
                use_container_width=True,
                hide_index=True,
            )
            if len(ml_predictions) < len(MODEL_FILES):
                st.caption(
                    "Only the models present in this checkout are shown. "
                    "Train the missing model with: " + TRAIN_COMMAND
                )

            if vt_enabled:
                with st.spinner("Checking VirusTotal for an existing report..."):
                    vt_result = lookup_url(url, api_key=get_virustotal_api_key())
                render_virustotal_section(vt_result)
                render_hybrid_section(combine_results(ml_predictions, vt_result))
            else:
                st.subheader("VirusTotal Results")
                st.info(
                    "External check disabled, so this verdict is based only "
                    "on the local ML models."
                )

            probability_frame = pd.DataFrame({
                "Category": CATEGORY_NAMES,
                "Probability": probabilities,
            })
            st.subheader("Four-class probability distribution")
            st.bar_chart(probability_frame.set_index("Category"))

            st.subheader("Extracted URL features")
            st.dataframe(
                pd.DataFrame([features])[FEATURE_NAMES],
                use_container_width=True,
                hide_index=True,
            )

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(FEATURE_NAMES, [features[name] for name in FEATURE_NAMES])
            ax.set_title("Extracted URL Feature Values")
            ax.set_xlabel("Value")
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)

            st.warning(
                "Educational caution: this prediction is probabilistic and may be wrong. "
                "Verify suspicious links through trusted sources and never enter credentials "
                "on a page you do not trust."
            )

with tab2:
    st.subheader("Model Comparison & Evaluation")
    if metrics is None:
        st.warning(
            "Evaluation metrics are not available. Train the models to generate them:"
        )
        st.code(TRAIN_COMMAND)
    else:
        rows = []
        for model_name, result in metrics["evaluation"].items():
            report = result["classification_report"]
            rows.append({
                "Model": model_name,
                "Accuracy": result["test_accuracy"],
                "Macro Precision": report["macro avg"]["precision"],
                "Macro Recall": report["macro avg"]["recall"],
                "Macro F1": report["macro avg"]["macro F1"] if "macro F1" in report["macro avg"] else report["macro avg"]["f1-score"],
                "Phishing Recall": result["phishing_recall"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Per-class recall")
        recall_rows = []
        for model_name, result in metrics["evaluation"].items():
            report = result["classification_report"]
            recall_rows.append({
                "Model": model_name,
                **{category: report[category]["recall"] for category in CATEGORY_NAMES},
            })
        st.dataframe(pd.DataFrame(recall_rows), use_container_width=True, hide_index=True)

        plot_col1, plot_col2 = st.columns(2)
        with plot_col1:
            confusion_path = MODELS_DIR / "plots" / "confusion_matrices.png"
            if confusion_path.exists():
                st.image(str(confusion_path), caption="Confusion matrices")
        with plot_col2:
            importance_path = MODELS_DIR / "plots" / "feature_importance.png"
            if importance_path.exists():
                st.image(str(importance_path), caption="Random Forest feature importance")

        distribution_path = MODELS_DIR / "plots" / "class_distribution.png"
        if distribution_path.exists():
            st.image(str(distribution_path), caption="Final dataset class distribution")

with tab3:
    st.subheader("Methodology & Limitations")
    st.markdown(
        """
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

### Limitations
- Lexical features do not prove malicious intent.
- Dataset label noise and class imbalance may affect performance.
- Shortened or dynamically generated URLs may evade detection.
- Current page content is not evaluated, and VirusTotal only knows URLs
  that vendors have already analysed.

### Responsible use
Use predictions only as an educational screening signal. Do not use them as sole protection
against fraud, malware, credential theft, or other harm.
"""
    )
