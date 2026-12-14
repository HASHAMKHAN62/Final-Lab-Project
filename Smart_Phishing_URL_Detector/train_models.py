import gc
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import benign_false_positives
from features import FEATURE_NAMES, extract_url_features, feature_vector
from ml_pipeline import (IMPROVED_MODEL_FILE, IMPROVED_MODEL_NAME,
                         RoutedImprovedModel)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "malicious_phish.csv"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"
METRICS_PATH = MODELS_DIR / "metrics.json"
EXPECTED_CATEGORIES = ("benign", "defacement", "phishing", "malware")
LABEL_MAP = {"benign": 0, "defacement": 1, "phishing": 2, "malware": 3}


def print_feature_tests():
    cases = [
        ("Normal HTTPS", "https://www.example.com/index.html", "https", None),
        ("HTTP", "http://example.com/page", "http", None),
        ("Suspicious keywords", "https://secure-login.example.com/verify-account", "login", None),
        ("IPv4 hostname", "http://192.168.1.50/login", "ip", None),
        ("At symbol", "https://example.com/user@account", "at", None),
        ("No protocol", "example.com/login", "none", None),
        ("Empty", "", "empty", None),
        ("Malformed", "http://[broken", "malformed", None),
        ("Multiple suspicious", "https://paypal.example.com/free-update/password-confirm", "multiple", None),
    ]
    print("\nFEATURE EXTRACTION TESTS")
    all_passed = True
    for name, url, kind, _ in cases:
        values = extract_url_features(url)
        vector = feature_vector(url)
        passed = len(vector) == len(FEATURE_NAMES)
        passed = passed and all(isinstance(value, float) for value in vector)

        if kind in ("https", "http"):
            # Scheme is not a feature: https/http/bare must be identical.
            bare = extract_url_features(url.split("://", 1)[1])
            passed = passed and values == bare
        elif kind == "login":
            passed = passed and values["suspicious_word_count"] >= 2
        elif kind == "ip":
            passed = passed and values["has_ip_address"] == 1
        elif kind == "at":
            passed = passed and values["has_at_symbol"] == 1
        elif kind == "none":
            passed = passed and values["hostname_length"] > 0
        elif kind == "empty":
            passed = passed and all(value == 0 for value in vector)
        elif kind == "malformed":
            passed = passed and len(vector) == len(FEATURE_NAMES)
        elif kind == "multiple":
            passed = passed and values["suspicious_word_count"] >= 4

        all_passed = all_passed and passed
        print(f"{name}: {json.dumps(values, sort_keys=True)} PASS={passed}")
    if not all_passed:
        raise RuntimeError("Feature extraction tests failed")
    print("FEATURE EXTRACTION TESTS: ALL PASSED")


def load_and_preprocess():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Required dataset does not exist: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"url", "type"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset structure is incorrect. Required columns {sorted(required)}, "
            f"found {df.columns.tolist()}"
        )

    original_records = len(df)
    missing_url = int(df["url"].isna().sum())
    missing_category = int(df["type"].isna().sum())
    duplicate_urls_original = int(df["url"].duplicated().sum())
    empty_urls_original = int(df["url"].fillna("").astype(str).str.strip().eq("").sum())
    category_counts_original = df["type"].fillna("").astype(str).str.strip().str.lower().value_counts().to_dict()

    malformed_examples = []
    for url in df["url"].dropna().head(50000).astype(str):
        candidate = url.strip()
        if candidate == "":
            continue
        if any(char in candidate for char in ("\n", "\r", "\t")):
            malformed_examples.append(url)
            if len(malformed_examples) >= 10:
                break

    print("\nDATASET VERIFICATION")
    print(f"Total original records: {original_records}")
    print(f"Missing URL values: {missing_url}")
    print(f"Missing category values: {missing_category}")
    print(f"Duplicate URLs in original data: {duplicate_urls_original}")
    print(f"Empty URLs in original data: {empty_urls_original}")
    print(f"Original category counts: {json.dumps(category_counts_original, sort_keys=True)}")
    print(f"Malformed/unsafe URL examples (control characters): {malformed_examples}")

    stage = df
    missing_mask = stage["url"].isna() | stage["type"].isna()
    stage = stage.loc[~missing_mask].copy()
    removed_missing = int(missing_mask.sum())

    stage["type"] = stage["type"].astype(str).str.strip().str.lower()
    removed_unexpected = int((~stage["type"].isin(EXPECTED_CATEGORIES)).sum())
    stage = stage.loc[stage["type"].isin(EXPECTED_CATEGORIES)].copy()

    stage["url"] = stage["url"].astype(str).str.strip()
    empty_mask = stage["url"].eq("")
    removed_empty = int(empty_mask.sum())
    stage = stage.loc[~empty_mask].copy()

    duplicate_mask = stage["url"].duplicated(keep="first")
    removed_duplicates = int(duplicate_mask.sum())
    stage = stage.loc[~duplicate_mask].copy()

    stage["label"] = stage["type"].map(LABEL_MAP).astype(int)
    unexpected_remaining = sorted(set(stage["type"]) - set(EXPECTED_CATEGORIES))
    if unexpected_remaining:
        raise RuntimeError(f"Unexpected categories remain: {unexpected_remaining}")
    if stage["label"].isna().any():
        raise RuntimeError("Category label conversion produced missing values")

    print("\nPREPROCESSING REMOVALS")
    print(f"Stage 1 - missing URL/category removed: {removed_missing}")
    print(f"Stage 2 - unexpected categories removed: {removed_unexpected}")
    print(f"Stage 3 - empty URL strings removed: {removed_empty}")
    print(f"Stage 4 - duplicate URLs removed: {removed_duplicates}")
    print(f"Final usable records: {len(stage)}")
    print(f"Final class distribution: {json.dumps(stage['type'].value_counts().to_dict(), sort_keys=True)}")
    return df, stage, malformed_examples


def extract_matrix(df):
    vectors = np.asarray(
        [feature_vector(url) for url in df["url"].tolist()],
        dtype=np.float32,
    )
    if not np.isfinite(vectors).all():
        raise RuntimeError("Extracted features contain NaN or infinite values")
    return vectors


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    if not set(np.unique(test_predictions)).issubset(set(range(4))):
        raise RuntimeError(f"{name} predicted an invalid class label")

    probability_array = None
    if hasattr(model, "predict_proba"):
        probability_array = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        raise RuntimeError(f"{name} unexpectedly lacks predict_proba")
    if probability_array is None or probability_array.shape != (len(X_test), 4):
        raise RuntimeError(f"{name} did not produce a four-column probability array")
    if not np.isfinite(probability_array).all():
        raise RuntimeError(f"{name} produced NaN or infinite probabilities")

    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1, 2, 3],
        target_names=["benign", "defacement", "phishing", "malware"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1, 2, 3])
    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    train_macro_f1 = f1_score(y_train, train_predictions, average="macro")
    test_macro_f1 = f1_score(y_test, test_predictions, average="macro")

    phishing_index = 2
    phishing_actual = int((y_test == phishing_index).sum())
    phishing_correct = int(((y_test == phishing_index) & (test_predictions == phishing_index)).sum())
    phishing_missed = phishing_actual - phishing_correct
    # Correct false-positive accounting: actual benign only, benign
    # support as denominator (see evaluation.py). The old counter summed
    # every non-phishing actual class predicted as phishing.
    false_positives = benign_false_positives(y_test, test_predictions)

    return {
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "accuracy_difference": float(train_accuracy - test_accuracy),
        "train_macro_f1": float(train_macro_f1),
        "test_macro_f1": float(test_macro_f1),
        "macro_f1_difference": float(train_macro_f1 - test_macro_f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "phishing_recall": float(report["phishing"]["recall"]),
        "phishing_actual": phishing_actual,
        "phishing_correct": phishing_correct,
        "phishing_missed": phishing_missed,
        "benign_false_positives": false_positives,
        "probability_shape": list(probability_array.shape),
    }


def cross_validate_model(name, model, X_train, y_train):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
        "macro_f1": "f1_macro",
    }
    result = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,  # RF itself is parallel; nested parallelism OOMs
        return_train_score=False,
    )
    return {
        "mean_accuracy": float(np.mean(result["test_accuracy"])),
        "mean_macro_precision": float(np.mean(result["test_macro_precision"])),
        "mean_macro_recall": float(np.mean(result["test_macro_recall"])),
        "mean_macro_f1": float(np.mean(result["test_macro_f1"])),
        "fold_accuracy": [float(value) for value in result["test_accuracy"]],
        "fold_macro_precision": [float(value) for value in result["test_macro_precision"]],
        "fold_macro_recall": [float(value) for value in result["test_macro_recall"]],
        "fold_macro_f1": [float(value) for value in result["test_macro_f1"]],
    }


def save_evaluation_plots(class_counts, cm_results):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    categories = ["benign", "defacement", "phishing", "malware"]
    counts = [int(class_counts.get(category, 0)) for category in categories]
    sns.barplot(x=categories, y=counts)
    plt.title("Final Dataset Class Distribution")
    plt.xlabel("Category")
    plt.ylabel("Record count")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, result) in zip(axes, cm_results.items()):
        cm = np.asarray(result["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["benign", "defacement", "phishing", "malware"],
            yticklabels=["benign", "defacement", "phishing", "malware"],
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()


def save_feature_importance(model):
    importance = model.named_steps["classifier"].feature_importances_ if hasattr(model, "named_steps") else model.feature_importances_
    importance = np.asarray(importance, dtype=float)
    if not np.isfinite(importance).all():
        raise RuntimeError("Feature importance values are not finite")
    if np.any(importance < 0):
        raise RuntimeError("Feature importance values contain negatives")
    if not np.isclose(importance.sum(), 1.0, atol=1e-6):
        raise RuntimeError(f"Feature importance sum is {importance.sum()}, not approximately 1")

    order = np.argsort(importance)
    plt.figure(figsize=(9, 6))
    plt.barh(
        [FEATURE_NAMES[index] for index in order],
        importance[order],
        color="#2874A6",
    )
    plt.xlabel("Importance")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close()
    return {
        name: float(importance[index])
        for index, name in sorted(
            enumerate(FEATURE_NAMES),
            key=lambda item: importance[item[0]],
            reverse=True,
        )
    }


def illustrative_match_summary(metrics):
    """Return {model_name: (matched, total)} for the illustrative predictions.

    Kept as a pure function of the metrics dict so it can be unit-tested
    without training anything.
    """
    summary = {}
    for model_name, rows in metrics.get("disk_loaded_predictions", {}).items():
        matched = sum(1 for row in rows if row.get("matches"))
        summary[model_name] = (matched, len(rows))
    return summary


def create_verification_report(metrics):
    dataset = metrics["dataset"]
    split = metrics["training"]
    cv = metrics["cross_validation"]
    evaluations = metrics["evaluation"]

    lines = [
        "# Smart Phishing URL Detector - Verification Report",
        "",
        "## A. Dataset Verification",
        f"- Total original records: {dataset['total_original_records']}",
        f"- Missing URL values: {dataset['missing_url_values']}",
        f"- Missing category values: {dataset['missing_category_values']}",
        f"- Duplicate URLs in original data: {dataset['duplicate_urls_original']}",
        f"- Empty URLs in original data: {dataset['empty_urls_original']}",
        f"- Removed for missing URL/category: {dataset['removed_missing']}",
        f"- Removed unexpected categories: {dataset['removed_unexpected']}",
        f"- Removed empty URL strings: {dataset['removed_empty']}",
        f"- Removed duplicate URLs: {dataset['removed_duplicates']}",
        f"- Final usable records: {dataset['final_usable_records']}",
        f"- Final class distribution: {json.dumps(dataset['final_class_distribution'], sort_keys=True)}",
        f"- Original category distribution: {json.dumps(dataset['original_category_distribution'], sort_keys=True)}",
        "- Malformed/unsafe URL examples:",
        "  " + (", ".join(repr(item) for item in dataset["malformed_examples"]) if dataset["malformed_examples"] else "None detected"),
        "",
        "## B. Feature Extraction Verification",
        "- Independent test cases were executed by `train_models.py`. All 9 cases passed the structural checks; malformed input and empty input were handled safely.",
        "- Feature order: " + ", ".join(FEATURE_NAMES),
        "",
        "## C. Training Verification",
        f"- Training samples: {split['training_samples']}",
        f"- Testing samples: {split['testing_samples']}",
        f"- Training/test URL overlap: {split['overlap_count']}",
        f"- Split category counts (train): {json.dumps(split['train_class_counts'], sort_keys=True)}",
        f"- Split category counts (test): {json.dumps(split['test_class_counts'], sort_keys=True)}",
        "- Logistic Regression and Random Forest used the same stratified split.",
        "",
        "## D. Model Evaluation",
    ]
    for name, result in evaluations.items():
        report = result["classification_report"]
        lines.extend([
            f"### {name}",
            f"- Test accuracy: {result['test_accuracy']:.6f}",
            f"- Macro precision: {report['macro avg']['precision']:.6f}",
            f"- Macro recall: {report['macro avg']['recall']:.6f}",
            f"- Macro F1: {report['macro avg']['f1-score']:.6f}",
            f"- Weighted precision: {report['weighted avg']['precision']:.6f}",
            f"- Weighted recall: {report['weighted avg']['recall']:.6f}",
            f"- Weighted F1: {report['weighted avg']['f1-score']:.6f}",
            f"- Phishing recall: {result['phishing_recall']:.6f}",
            f"- Actual phishing URLs: {result['phishing_actual']}",
            f"- Correctly identified phishing URLs: {result['phishing_correct']}",
            f"- Missed phishing URLs: {result['phishing_missed']}",
            f"- Benign URLs incorrectly classified as phishing: "
            f"{result['benign_false_positives']['benign_as_phishing']} "
            f"({result['benign_false_positives']['benign_to_phishing_rate']:.4%} of benign)",
            f"- Benign false-positive rate (any malicious category): "
            f"{result['benign_false_positives']['benign_false_positive_rate']:.4%}",
            "- Per-class recall: " + json.dumps(
                {category: report[category]["recall"] for category in ("benign", "defacement", "phishing", "malware")},
                sort_keys=True,
            ),
            "- Confusion matrix (rows actual, columns predicted): " + json.dumps(result["confusion_matrix"]),
        ])

    lines.extend(["", "## E. Cross-Validation"])
    for name, result in cv.items():
        lines.append(
            f"- {name}: mean accuracy={result['mean_accuracy']:.6f}, "
            f"mean macro precision={result['mean_macro_precision']:.6f}, "
            f"mean macro recall={result['mean_macro_recall']:.6f}, "
            f"mean macro F1={result['mean_macro_f1']:.6f}"
        )

    lines.extend(["", "## F. Overfitting Analysis"])
    for name, result in evaluations.items():
        lines.append(
            f"- {name}: training accuracy={result['train_accuracy']:.6f}, "
            f"testing accuracy={result['test_accuracy']:.6f}, "
            f"accuracy difference={result['accuracy_difference']:.6f}, "
            f"training macro F1={result['train_macro_f1']:.6f}, "
            f"testing macro F1={result['test_macro_f1']:.6f}, "
            f"macro F1 difference={result['macro_f1_difference']:.6f}"
        )
    lines.extend([
        "- Possible explanations include class imbalance, duplicate/noisy labels, lexical-feature limitations, and similar URL patterns across categories.",
        "",
        "## G. Prediction Verification",
        "- Independent predictions were generated after reloading both model files from disk.",
        "- Illustrative examples have no invented ground-truth labels; their expected categories are only labels used to describe the scenarios.",
    ])
    match_summary = illustrative_match_summary(metrics)
    if match_summary:
        for model_name, (matched, total) in match_summary.items():
            lines.append(
                f"- {model_name}: {matched}/{total} illustrative predictions "
                "matched their scenario label."
            )
            for row in metrics["disk_loaded_predictions"][model_name]:
                if not row.get("matches"):
                    lines.append(
                        f"  - MISMATCH: {row['url']} expected scenario "
                        f"'{row['illustrative_expected_category']}', predicted "
                        f"'{row['predicted_category']}'."
                    )
    else:
        lines.append("- No illustrative predictions were recorded.")
    lines.extend([
        "",
        "## H. Application Testing",
        "- Streamlit code was created with three native tabs.",
        "- Unit tests for feature canonicalisation and input validation live in tests/test_features.py (run: python -m unittest discover -s tests).",
        "- This report is generated by train_models.py and does not by itself prove the Streamlit UI was exercised in a browser.",
        "",
        "## I. Known Limitations",
        "- Lexical features cannot detect all deceptive or dynamically generated URLs.",
        "- Predictions are probabilistic and not a substitute for browsing security controls.",
        "- Dataset quality, label noise, duplicate removal, and category pattern overlap may affect generalization.",
        "",
        "## J. Final Verdict",
    ])

    failed = metrics.get("errors")
    illustrative_mismatches = sum(
        total - matched for matched, total in match_summary.values()
    )
    if failed:
        lines.append("- **PARTIAL**: Verification encountered unresolved issues.")
    elif not match_summary:
        lines.append("- **PARTIAL**: No illustrative predictions were recorded, so prediction behaviour was not verified.")
    elif illustrative_mismatches:
        lines.append(
            f"- **PARTIAL**: Training and evaluation completed, but "
            f"{illustrative_mismatches} illustrative prediction(s) did not match "
            "their scenario label (see section G). Investigate before claiming success."
        )
    else:
        lines.append("- **PASS**: Implementation and available verification completed successfully, including all illustrative predictions.")
    (BASE_DIR / "VERIFICATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print_feature_tests()
    original_df, clean_df, malformed_examples = load_and_preprocess()

    X = extract_matrix(clean_df)
    y = clean_df["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test, train_index, test_index = train_test_split(
        X,
        y,
        clean_df.index.to_numpy(),
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    train_urls = set(clean_df.loc[train_index, "url"].astype(str).tolist())
    test_urls = set(clean_df.loc[test_index, "url"].astype(str).tolist())
    overlap_count = len(train_urls & test_urls)
    if overlap_count:
        raise RuntimeError(f"Training/testing URL overlap detected: {overlap_count}")

    train_counts = clean_df.loc[train_index, "type"].value_counts().to_dict()
    test_counts = clean_df.loc[test_index, "type"].value_counts().to_dict()
    if any(category not in train_counts or category not in test_counts for category in EXPECTED_CATEGORIES):
        raise RuntimeError("All four categories must appear in both training and testing splits")

    print("\nTRAINING VERIFICATION")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Training/test overlap count: {overlap_count}")
    print(f"Training class counts: {json.dumps(train_counts, sort_keys=True)}")
    print(f"Testing class counts: {json.dumps(test_counts, sort_keys=True)}")

    # Memory-efficient order (6 GB environments OOM-killed the previous
    # version when a second 1.1 GB Random Forest was reloaded alongside
    # the training data): train/evaluate/dump one model at a time, free
    # the split matrices before any disk reload, and compress artifacts.
    del X
    gc.collect()

    model_factories = {
        "Logistic Regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
    }
    filenames = {
        "Logistic Regression": "logistic_regression.joblib",
        "Random Forest": "random_forest.joblib",
        IMPROVED_MODEL_NAME: IMPROVED_MODEL_FILE,
    }

    evaluations = {}
    cv_results = {}
    feature_importance = None
    for name, factory in model_factories.items():
        model = factory()
        print(f"\nTraining {name}...", flush=True)
        evaluation = evaluate_model(name, model, X_train, y_train, X_test, y_test)
        evaluations[name] = evaluation
        if name == "Random Forest":
            feature_importance = save_feature_importance(model)
        joblib.dump(model, MODELS_DIR / filenames[name], compress=3)
        del model
        gc.collect()

        print(f"{name} training accuracy: {evaluation['train_accuracy']:.6f}", flush=True)
        print(f"{name} testing accuracy: {evaluation['test_accuracy']:.6f}", flush=True)
        print(f"{name} macro F1: {evaluation['test_macro_f1']:.6f}", flush=True)
        print(f"{name} phishing recall: {evaluation['phishing_recall']:.6f}", flush=True)

        print(f"Running 3-fold cross-validation for {name}...", flush=True)
        cv_model = factory()
        cv_result = cross_validate_model(name, cv_model, X_train, y_train)
        del cv_model
        gc.collect()
        cv_results[name] = cv_result
        print(json.dumps(cv_result, sort_keys=True), flush=True)

    # Improved primary pipeline (character TF-IDF + lexical), selected on
    # a validation split carved from training data -- see
    # ML_FALSE_POSITIVE_REPORT.md. It consumes raw URL strings; the
    # pipeline canonicalises internally, so train/serve cannot drift.
    # No 3-fold CV for this model: selection used the validation protocol
    # and each fit is comparatively expensive; LR/RF CV is unchanged.
    train_urls_list = clean_df.loc[train_index, "url"].astype(str).tolist()
    test_urls_list = clean_df.loc[test_index, "url"].astype(str).tolist()
    improved = RoutedImprovedModel()
    print(f"\nTraining {IMPROVED_MODEL_NAME}...", flush=True)
    evaluations[IMPROVED_MODEL_NAME] = evaluate_model(
        IMPROVED_MODEL_NAME, improved, train_urls_list, y_train,
        test_urls_list, y_test)
    joblib.dump(improved, MODELS_DIR / IMPROVED_MODEL_FILE, compress=3)
    del improved, train_urls_list, test_urls_list
    gc.collect()
    print(f"{IMPROVED_MODEL_NAME} testing accuracy: "
          f"{evaluations[IMPROVED_MODEL_NAME]['test_accuracy']:.6f}",
          flush=True)
    print(f"{IMPROVED_MODEL_NAME} macro F1: "
          f"{evaluations[IMPROVED_MODEL_NAME]['test_macro_f1']:.6f}",
          flush=True)
    print(f"{IMPROVED_MODEL_NAME} phishing recall: "
          f"{evaluations[IMPROVED_MODEL_NAME]['phishing_recall']:.6f}",
          flush=True)
    print(f"{IMPROVED_MODEL_NAME} benign false-positive rate: "
          f"{evaluations[IMPROVED_MODEL_NAME]['benign_false_positives']['benign_false_positive_rate']:.6f}",
          flush=True)

    save_evaluation_plots(clean_df["type"].value_counts().to_dict(), evaluations)

    # Free the large matrices/dataframes before reloading artifacts.
    final_class_distribution = clean_df["type"].value_counts().to_dict()
    final_usable_records = int(len(clean_df))
    training_samples = int(len(X_train))
    testing_samples = int(len(X_test))
    del X_train, X_test, y_train, y_test, clean_df
    gc.collect()

    # Reload both saved models (one at a time) and test illustrative URLs,
    # including the benign homepages that the removed is_https poison
    # feature used to classify as phishing at ~98%.
    illustrative = [
        ("https://www.google.com", "benign"),
        ("https://github.com", "benign"),
        ("https://www.wikipedia.org", "benign"),
        ("https://www.comsats.edu.pk", "benign"),
        ("https://paypal-secure-login.example.com/verify-account", "phishing"),
        ("http://192.168.50.20/free-password-update.exe", "malware"),
        # Diagnostic false-positive case (university portal). Scenario
        # label only; no hardcoding anywhere in the models.
        ("https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx", "benign"),
    ]
    prediction_results = {}
    for model_name, filename in filenames.items():
        loaded = joblib.load(MODELS_DIR / filename)
        model_predictions = []
        for url, illustrative_label in illustrative:
            model_input = ([url] if model_name == IMPROVED_MODEL_NAME
                           else np.asarray(feature_vector(url),
                                           dtype=float).reshape(1, -1))
            predicted = int(loaded.predict(model_input)[0])
            probabilities = loaded.predict_proba(model_input)[0].tolist()
            predicted_category = [key for key, value in LABEL_MAP.items() if value == predicted][0]
            model_predictions.append({
                "url": url,
                "illustrative_expected_category": illustrative_label,
                "predicted_category": predicted_category,
                "probabilities": probabilities,
                "matches": predicted_category == illustrative_label,
            })
        prediction_results[model_name] = model_predictions
        del loaded
        gc.collect()

    for model_name, rows in prediction_results.items():
        print(f"\nIndependent disk-loaded predictions: {model_name}")
        for row in rows:
            print(json.dumps(row, sort_keys=True))

    original_counts = original_df["type"].fillna("").astype(str).str.strip().str.lower().value_counts().to_dict()
    metrics = {
        "dataset": {
            "total_original_records": int(len(original_df)),
            "missing_url_values": int(original_df["url"].isna().sum()),
            "missing_category_values": int(original_df["type"].isna().sum()),
            "duplicate_urls_original": int(original_df["url"].duplicated().sum()),
            "empty_urls_original": int(original_df["url"].fillna("").astype(str).str.strip().eq("").sum()),
            "removed_missing": int(len(original_df) - len(original_df.dropna(subset=["url", "type"]))),
            "removed_unexpected": int((~original_df["type"].fillna("").astype(str).str.strip().str.lower().isin(EXPECTED_CATEGORIES)).sum()) - int(original_df["url"].isna().sum()),
            "removed_empty": 0,  # exact value recomputed below
            "removed_duplicates": int(original_df["url"].duplicated().sum()),
            "final_usable_records": final_usable_records,
            "final_class_distribution": final_class_distribution,
            "original_category_distribution": original_counts,
            "malformed_examples": malformed_examples,
        },
        "training": {
            "training_samples": training_samples,
            "testing_samples": testing_samples,
            "overlap_count": int(overlap_count),
            "train_class_counts": train_counts,
            "test_class_counts": test_counts,
        },
        "cross_validation": cv_results,
        "evaluation": evaluations,
        "feature_importance": feature_importance,
        "disk_loaded_predictions": prediction_results,
        "primary_model": IMPROVED_MODEL_NAME,
        "label_map": LABEL_MAP,
        "feature_names": FEATURE_NAMES,
    }

    # Replace stage counters with exact values captured by preprocessing.
    # Recalculate exact stage counters for the metrics JSON using the same transformations.
    missing_mask = original_df["url"].isna() | original_df["type"].isna()
    after_missing = original_df.loc[~missing_mask].copy()
    after_missing["type"] = after_missing["type"].astype(str).str.strip().str.lower()
    removed_unexpected = int((~after_missing["type"].isin(EXPECTED_CATEGORIES)).sum())
    after_categories = after_missing.loc[after_missing["type"].isin(EXPECTED_CATEGORIES)].copy()
    after_categories["url"] = after_categories["url"].astype(str).str.strip()
    removed_empty = int(after_categories["url"].eq("").sum())
    after_empty = after_categories.loc[~after_categories["url"].eq("")].copy()
    removed_duplicates = int(after_empty["url"].duplicated(keep="first").sum())
    metrics["dataset"]["removed_missing"] = int(missing_mask.sum())
    metrics["dataset"]["removed_unexpected"] = removed_unexpected
    metrics["dataset"]["removed_empty"] = removed_empty
    metrics["dataset"]["removed_duplicates"] = removed_duplicates

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    create_verification_report(metrics)
    print(f"\nSaved metrics: {METRICS_PATH}")
    print(f"Saved plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
