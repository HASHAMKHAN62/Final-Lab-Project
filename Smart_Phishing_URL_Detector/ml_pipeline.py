"""Improved model pipeline: character TF-IDF + lexical features.

The pipeline takes raw URL strings so training and inference can never
drift apart: canonicalisation (scheme stripped, homepage slash implied)
and the 19 lexical features are applied inside the pipeline itself.
Transformers live in this importable module so a joblib artifact unpickles
correctly in the Streamlit app (which imports this module before loading).

Selected on a validation split carved from training data; see
ML_FALSE_POSITIVE_REPORT.md for the candidate comparison. The original
Logistic Regression and Random Forest lexical models are preserved as
baselines/comparison models.
"""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

import numpy as np

from features import canonicalise_url, feature_vector


class CanonicalUrlText(BaseEstimator, TransformerMixin):
    """Map raw URLs to canonical lower-case text for TF-IDF.

    Scheme is stripped (it is not evidence; see features.py) so
    https/http/bare forms of the same URL are identical inputs.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = []
        for url in X:
            text = canonicalise_url(str(url))[0].lower()
            # "www." is not evidence either: in the training data the
            # www. host-only form is dominated by phishing rows, which
            # taught the TF-IDF model that www.google.com/ is phishing
            # at 98.7% while google.com/ was benign at 76.3% (measured
            # 2026-12-14). Strip it for the text model only; the lexical
            # features keep their original canonicalisation.
            if text.startswith("www."):
                text = text[4:]
            texts.append(text)
        return texts


class LexicalFeatures(BaseEstimator, TransformerMixin):
    """Map raw URLs to the 19-feature lexical matrix (features.py)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([feature_vector(str(url)) for url in X],
                          dtype=np.float32)


def build_improved_pipeline():
    """Character TF-IDF (3-5 grams) unioned with scaled lexical features,
    classified by multinomial logistic regression."""
    union = FeatureUnion(
        [
            ("tfidf", Pipeline([
                ("canon", CanonicalUrlText()),
                ("tfidf", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5),
                    max_features=60000, sublinear_tf=True, min_df=3)),
            ])),
            ("lexical", Pipeline([
                ("lex", LexicalFeatures()),
                ("scaler", StandardScaler()),
            ])),
        ],
        transformer_weights={"tfidf": 1.0, "lexical": 0.5},
    )
    return Pipeline([
        ("features", union),
        ("classifier", LogisticRegression(max_iter=400, C=4,
                                          random_state=42)),
    ])


IMPROVED_MODEL_NAME = "Improved (TF-IDF + lexical)"
IMPROVED_MODEL_FILE = "improved_pipeline.joblib"


def _is_host_only(url):
    """True when the canonicalised URL has no path beyond '/' and no query."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit("http://" + canonicalise_url(str(url))[0])
    except (TypeError, ValueError, UnicodeError):
        return False
    return parts.path in ("", "/") and not parts.query


class RoutedImprovedModel(BaseEstimator):
    """Primary model: TF-IDF+lexical union, RF for host-only URLs.

    Measured 2026-12-14 on validation: the union is far stronger overall
    (macro F1 0.924 vs RF 0.884, benign FPR 3.1% vs 4.4%) but weak on
    host-only homepages, where it calls www.google.com phishing at 85%
    (host-only benign FPR 8.2%); the lexical Random Forest handles that
    contested region better. Routing is by URL shape only -- never by
    domain identity -- and both sub-models are trained on the same data.
    """

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        urls = [str(u) for u in X]
        self.union_ = build_improved_pipeline()
        self.union_.fit(urls, y)
        self.rf_ = RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1)
        self.rf_.fit(
            np.asarray([feature_vector(u) for u in urls], dtype=np.float32),
            y)
        self.classes_ = np.asarray([0, 1, 2, 3])
        return self

    def predict_proba(self, X):
        urls = [str(u) for u in X]
        proba = self.union_.predict_proba(urls)
        host_only = [i for i, u in enumerate(urls) if _is_host_only(u)]
        if host_only:
            rf_proba = self.rf_.predict_proba(np.asarray(
                [feature_vector(urls[i]) for i in host_only],
                dtype=np.float32))
            # Map RF columns through its classes_ into 0..3 order.
            aligned = np.zeros((len(host_only), 4))
            for j, cls in enumerate(self.rf_.classes_):
                aligned[:, int(cls)] = rf_proba[:, j]
            proba[host_only] = aligned
        return proba

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
