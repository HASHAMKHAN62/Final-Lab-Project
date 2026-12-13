import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_url_features


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CATEGORY_NAMES = ["benign", "defacement", "phishing", "malware"]


def load_artifacts():
    logistic_path = MODELS_DIR / "logistic_regression.joblib"
    forest_path = MODELS_DIR / "random_forest.joblib"
    missing = [
        str(path)
        for path in (logistic_path, forest_path, METRICS_PATH)
        if not path.exists()
    ]
    if missing:
        return None, None, None, missing
    logistic = joblib.load(logistic_path)
    forest = joblib.load(forest_path)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return logistic, forest, metrics, []


st.set_page_config(page_title="Smart Phishing URL Detector", layout="wide")
st.title("Smart Phishing URL Detector")
st.caption("COMSATS University Islamabad - Abbottabad Campus | AI Lab")

logistic_model, forest_model, metrics, missing_files = load_artifacts()
if missing_files:
    st.error(
        "Required model or metrics files are missing. Run `python train_models.py` "
        "before starting the application."
    )
    st.code("\n".join(missing_files))
    st.stop()

tab1, tab2, tab3 = st.tabs(
    ["Live URL Scanner", "Model Comparison & Evaluation", "Methodology & Limitations"]
)

with tab1:
    st.subheader("Live URL Scanner")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        url = st.text_input("Enter a URL", placeholder="https://example.com/login")
    with col_b:
        model_name = st.selectbox(
            "Active model",
            ["Logistic Regression", "Random Forest"],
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
        if column.button(label):
            st.session_state["scanner_url"] = sample_url
    if "scanner_url" in st.session_state:
        url = st.session_state["scanner_url"]
        st.text_input("Selected sample URL", value=url, disabled=True)

    active_model = logistic_model if model_name == "Logistic Regression" else forest_model
    if st.button("Scan URL", type="primary"):
        if not url or not str(url).strip():
            st.warning("Please enter a URL or select a sample URL.")
        else:
            features = extract_url_features(url)
            vector = pd.DataFrame([features])[FEATURE_NAMES]
            prediction = int(active_model.predict(vector)[0])
            probabilities = active_model.predict_proba(vector)[0]
            predicted_category = CATEGORY_NAMES[prediction]

            st.success(f"Predicted category: **{predicted_category}**")
            st.info(f"Phishing probability: **{probabilities[2]:.2%}**")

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
No protocol is needed for parsing: URLs without HTTP/HTTPS are analyzed safely.

### Model selection
Logistic Regression uses StandardScaler. Random Forest uses 100 trees with random_state=42.
Both use the same stratified 80/20 split.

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
