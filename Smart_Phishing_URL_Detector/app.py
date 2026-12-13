import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_url_features, validate_url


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

    active_model = models[model_name]
    if st.button("Scan URL", type="primary"):
        is_valid, error_message = validate_url(url)
        if not is_valid:
            st.error(error_message)
        else:
            features = extract_url_features(url)
            vector = pd.DataFrame([features])[FEATURE_NAMES]
            prediction = int(active_model.predict(vector)[0])
            predicted_category = CATEGORY_NAMES[prediction]

            # Map probabilities through the model's own class order rather
            # than assuming column i is always category i.
            raw_probabilities = active_model.predict_proba(vector)[0]
            classes = [int(c) for c in getattr(active_model, "classes_", range(len(raw_probabilities)))]
            probability_by_category = {
                CATEGORY_NAMES[cls]: float(raw_probabilities[i])
                for i, cls in enumerate(classes)
                if 0 <= cls < len(CATEGORY_NAMES)
            }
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

### Limitations
- Lexical features do not prove malicious intent.
- Dataset label noise and class imbalance may affect performance.
- Shortened or dynamically generated URLs may evade detection.
- Domain reputation and current page content are not evaluated.

### Responsible use
Use predictions only as an educational screening signal. Do not use them as sole protection
against fraud, malware, credential theft, or other harm.
"""
    )
