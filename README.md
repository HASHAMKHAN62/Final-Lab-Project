# Final-Lab-Project — Smart Phishing URL Detector

COMSATS University Islamabad, Abbottabad Campus — AI Lab final project.

A Streamlit app that classifies a URL into one of four categories —
**benign**, **defacement**, **phishing**, or **malware** — using 11 lexical
URL features and two scikit-learn models (Random Forest and a Logistic
Regression baseline) trained on the `malicious_phish.csv` dataset
(651,191 URLs; 641,119 after cleaning).

## Quick start

```bash
git clone <this-repo>
cd Final-Lab-Project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r Smart_Phishing_URL_Detector/requirements.txt
cd Smart_Phishing_URL_Detector
streamlit run app.py
```

Then open the URL Streamlit prints (by default http://localhost:8501),
enter a URL (or pick a sample), and click **Scan URL**.

## Model artifacts — please read

Model files (`*.joblib`) are **not committed to git** (see `.gitignore`).
The only model shipped in this repository is the small Logistic Regression
baseline (`Smart_Phishing_URL_Detector/models/logistic_regression.joblib`).

That means a fresh clone **does run**, but only with the baseline model,
which misses most phishing URLs (about 5% phishing recall — see
`Smart_Phishing_URL_Detector/models/metrics.json`). The app shows a warning
in this state. To train both models, including the Random Forest that the
scanner uses by default when present, run:

```bash
cd Smart_Phishing_URL_Detector
python train_models.py
streamlit run app.py
```

Training reads `data/malicious_phish.csv`, evaluates both models on a
stratified 80/20 split with 3-fold cross-validation, and writes
`models/logistic_regression.joblib`, `models/random_forest.joblib`,
`models/metrics.json`, evaluation plots under `models/plots/`, and
`VERIFICATION_REPORT.md`. Retraining is also recommended after any change
to `features.py`, so the saved models and metrics match the feature code.

## How it works

- `Smart_Phishing_URL_Detector/features.py` — the 11 lexical features
  (`url_length`, `hostname_length`, `num_dots`, `num_hyphens`,
  `num_slashes`, `num_digits`, `num_special_chars`, `has_at_symbol`,
  `has_ip_address`, `is_https`, `suspicious_word_count`) plus input
  validation. URLs are canonicalised before counting: the scheme is
  stripped and recorded only as `is_https`, so `https://example.com/login`
  and `example.com/login` produce identical features apart from `is_https`.
  This keeps app input consistent with the scheme-less URLs in the dataset.
  Only http/https URLs and bare domains are accepted; other schemes
  (`javascript:`, `data:`, `ftp:` …) and malformed input are rejected with
  an explanation instead of a prediction.
- `Smart_Phishing_URL_Detector/train_models.py` — data cleaning, training,
  evaluation, plots, metrics, and the verification report.
- `Smart_Phishing_URL_Detector/app.py` — the Streamlit UI: Live URL Scanner
  (Random Forest by default when available), Model Comparison & Evaluation,
  and Methodology & Limitations. If a model file is missing, the app offers
  the models that exist and explains how to train the rest instead of
  refusing to start.

## Results (held-out test set, from `models/metrics.json`)

| Model | Accuracy | Macro F1 | Phishing recall |
| --- | --- | --- | --- |
| Random Forest | 93.9% | 0.915 | 77.9% |
| Logistic Regression (baseline) | 75.3% | 0.583 | 5.0% |

## Tests

```bash
cd Smart_Phishing_URL_Detector
python -m unittest discover -s tests
```

The tests cover feature canonicalisation (including the regression case
where a benign `https://` URL must produce the same features as its bare
form), input validation, and the verification-report match counting. They
use only the standard library.

## Limitations

- Lexical features only: no page content, domain reputation, WHOIS/DNS, or
  TLS checks, so shortened or dynamically generated URLs may evade detection.
- Predictions are probabilistic and educational — never use them as the sole
  protection against fraud, malware, or credential theft. Verify suspicious
  links through trusted sources.
