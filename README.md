# PHISHGUARD AI — Smart Phishing URL Detection & Threat Intelligence

COMSATS University Islamabad, Abbottabad Campus — AI Lab final project.

A Streamlit app that classifies a URL into one of four categories —
**benign**, **defacement**, **phishing**, or **malware** — using 19 lexical
URL features and two scikit-learn models (Random Forest and a Logistic
Regression baseline) trained on the `malicious_phish.csv` dataset
(651,191 URLs; 641,119 after cleaning). Optionally, a VirusTotal lookup
adds an external threat-intelligence second opinion (see below); the app
works fully offline without it.

A transparent homograph rule layer (`homograph.py`) additionally checks
every scanned hostname for mixed-script / lookalike characters (e.g. a
Cyrillic "а" inside an otherwise Latin domain, or its `xn--` punycode
form) that lexical ML features cannot see. It never changes the ML
category and hardcodes no domain; it surfaces a strong warning so a
benign prediction on a lookalike domain is never presented as safe.

## Interface (PHISHGUARD AI)

The Streamlit app uses a dark cybersecurity dashboard shell with sidebar
navigation:

- **Dashboard** — stored scan counts, VirusTotal status, dataset
  classification distribution, and model performance from `metrics.json`.
- **URL Threat Scanner** — prominent scan panel with validation, sample
  URLs, and a VirusTotal toggle; results show per-model ML cards with
  class-probability bars and an agreement indicator, a VirusTotal vendor
  summary with proportion bar, a HYBRID THREAT ASSESSMENT banner, and
  expandable extracted-features / detailed-model / VirusTotal sections.
  Clear resets the input and results; a previous result is never shown
  for a different or failed scan.
- **Model Analytics** — headline KPIs, Logistic Regression vs Random
  Forest comparison (better value highlighted per metric), per-class
  precision/recall/F1, dark confusion-matrix heatmaps and feature
  importance rendered from `metrics.json`, 3-fold cross-validation,
  dataset/split summary, and data-derived insights and limitations.
  If `metrics.json` is missing or malformed the page shows an honest
  unavailable state instead of crashing.
- **Scan History** — persistent local records of previous scans
  (SQLite, see below). Summary cards (Total Scans, Benign URLs, Threats
  Detected, Suspicious or Inconclusive Scans), a table with Scan ID,
  masked/truncated URL, timestamp, ML category, both model results,
  VirusTotal status, overall assessment, and an inspect action; search
  by URL / Scan ID / category; category, threat-status, and date-range
  filters (including custom range); newest/oldest/threat-priority
  sorting; a stored-report detail view (never re-run); confirmed
  individual delete and clear-history; and CSV export of the filtered
  records only.
- **About Project** — "ABOUT PHISHGUARD AI": project overview and
  objectives, the four classification categories, the machine-learning
  engine (both models, real held-out metrics, 19 lexical features),
  training-dataset details, VirusTotal/hybrid explanation, system
  architecture (including local SQLite scan-history storage) and module
  map, technology stack, step-by-step workflow, project team, and
  limitations/future scope (future items labelled as proposed, not
  implemented).

Project team: Hasham Khan, Noor Ullah, and Sameer Ali Khan.
Instructor: Areej Bashir Khan. COMSATS University Islamabad, Abbottabad
Campus. (Edit `GROUP_MEMBERS` at the top of
`Smart_Phishing_URL_Detector/app.py` to change the team cards; names
only — no invented roles or biographies.)

Dataset source: https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
(`malicious_phish.csv`, 651,191 original records; 641,119 after
cleaning — see the About page for the full breakdown).

Every button in the app is the animated Uiverse component
(`Smart_Phishing_URL_Detector/components/uiverse_button.py`, frontend in
`components/uiverse_button_frontend/index.html` — a single static file,
no build step or CDN): sidebar navigation (active page in the
red-orange "primary" variant), **SCAN URL**, **CLEAR** and the sample
examples (URL Scanner), **OPEN URL SCANNER** (Dashboard and Scan
History empty states), **CLEAR FILTERS**, **RE-SCAN THIS URL**, and the
history delete/clear actions in the red "danger" variant with their
confirmations. The design is Uiverse.io by doniaskima
(happy-turtle-32, MIT License) —
https://uiverse.io/doniaskima/happy-turtle-32 — the black/white pill
with the letter-by-letter hover animation. The one exception is CSV
export, which stays a real `st.download_button` (a component click
cannot deliver a file) with the matching pill styling from `ui.py`.
Model Analytics and About Project have no existing primary action
button, so none was invented there. The frontend sends a unique click
identifier through Streamlit's component protocol
(`setComponentValue`); the Python wrapper compares it with the last
value seen for that button's key and returns `True` exactly once per
click, mirroring `st.button` semantics:

```python
from components.uiverse_button import uiverse_button

if uiverse_button("SCAN URL", key="scanner_scan_url"):
    ...  # existing Python workflow
```

Presentation code lives in `Smart_Phishing_URL_Detector/ui.py` and the
dark theme tokens in `Smart_Phishing_URL_Detector/.streamlit/config.toml`;
detection logic (`features.py`, `threat_intel.py`, `hybrid_detector.py`)
is unchanged by the UI; persistence lives in `scan_history.py`.

## Gemini AI security analysis (optional)

Google Gemini is a third, *interpretive* engine alongside the ML models
and VirusTotal. When enabled in the scanner, the app sends Gemini the
evidence already gathered -- the URL text, the 19 extracted lexical
features, all three ML predictions with four-class probabilities,
model agreement/uncertainty state, and the VirusTotal status/counts (or
an explicit "not checked") -- and Gemini returns a structured JSON
explanation: AI assessment, summary, suspicious/benign indicators,
evidence quality, recommended action, and limitations.

What Gemini is **not**: it never visits or downloads the URL, cannot
verify website ownership or registration, and its output is
AI-generated interpretation, not verified threat intelligence. It is
shown in its own clearly labelled panel, separate from the ML
prediction and VirusTotal intelligence. If Gemini is disabled,
unconfigured, rate-limited, or returns an invalid response, the ML and
VirusTotal results are shown normally; "Gemini unavailable" never means
the URL is benign. The submitted URL is treated as untrusted data in
the prompt (prompt-injection guard), responses are schema-validated,
and identical evidence is cached in memory to save quota.

### Configuring Gemini

1. Get a key from Google AI Studio (https://aistudio.google.com/apikey);
   official docs: https://ai.google.dev/gemini-api/docs
2. Add it locally -- never commit it, never paste a real key into chat
   or source code; rotate immediately if exposed:

   ```toml
   # Smart_Phishing_URL_Detector/.streamlit/secrets.toml (gitignored)
   [GEMINI]
   API_KEY = "your-gemini-key-here"
   MODEL = "gemini-2.5-flash"
   ```

   Or set environment variables `GEMINI_API_KEY` and optionally
   `GEMINI_MODEL` (see `.env.example`). The SDK is the official
   `google-genai` package; the model id is configurable without code
   changes. Use the scanner toggle to enable/disable AI analysis per
   scan. A configured key alone does not prove connectivity -- only a
   successful analysis does, and the app says so honestly.

Gemini results (assessment, summary, indicators, limitations,
timestamp -- never the key or prompt) are stored with the scan in
SQLite history; older scans show "Gemini analysis not available for
this scan."

## Scan history storage (SQLite)

Every successful scan is stored locally in
`Smart_Phishing_URL_Detector/data/scan_history.db` (created at runtime,
listed in `.gitignore`, never committed) via
`Smart_Phishing_URL_Detector/scan_history.py` — standard-library
`sqlite3` only, parameterised queries throughout, storage kept separate
from the UI. Dashboard counts/recent activity and the Scan History page
read from this same database, so they always agree. Records persist
across restarts until you delete them (individual delete or confirmed
clear-history on the Scan History page); nothing expires silently and
failed/invalid scans are not stored. A VirusTotal-unavailable result is
stored as unavailable, never as clean.

Schema (table `scans`): `id` (unique scan ID), `url`, `timestamp`
(timezone-aware ISO-8601), `primary_category`, `primary_model`,
`logistic_regression_prediction`, `random_forest_prediction`,
`ml_probabilities_json`, `virustotal_status`, `vt_malicious`,
`vt_suspicious`, `vt_harmless`, `vt_undetected`, `vt_total_vendors`
(plus VirusTotal message/date/reputation/submissions/HTTP/cache fields),
`hybrid_status` (overall assessment), `hybrid_level`,
`hybrid_headline`, `hybrid_explanation`, `hybrid_conflict`,
`agreement_json`, and `features_json`. Vendor counts are `NULL` when no
lookup happened, so "not checked" never looks like a clean report.

Privacy: submitted URLs can be sensitive. Query-parameter values are
masked in the history table and dashboard previews; the full URL appears
only in the detail view and in a CSV export you explicitly start
(filtered records only, formula-injection-safe). The VirusTotal API key
and raw API responses are never stored or logged. To remove all history
outside the app, delete `data/scan_history.db`.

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

**Retraining is required after the feature-set change** (19 features,
`is_https` removed): model artifacts trained on the old 11-feature set —
including the Logistic Regression artifact shipped in the repo — are
rejected by the app with retrain guidance until `python train_models.py`
is run. A fresh clone **does run**, but only with the baseline model,
which misses most phishing URLs (about 13% phishing recall — see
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

## VirusTotal integration (optional)

The scanner can check each URL against VirusTotal as an external second
opinion. This is a *lookup of an existing report only*
(`GET /api/v3/urls/{url_id}`): the URL is never submitted for scanning and
never visited by the app. Results are cached in memory for one hour to
respect free-tier rate limits, and the check can be turned off in the UI.

### Configuring your API key

1. Create a free VirusTotal account and copy your API key from your
   account's API key page.
2. Create `Smart_Phishing_URL_Detector/.streamlit/secrets.toml` locally
   (copy `secrets.toml.example` in the same folder) containing:

   ```toml
   [VIRUSTOTAL]
   API_KEY = "YOUR_API_KEY"
   ```

   Alternatively, set the `VIRUSTOTAL_API_KEY` environment variable.

`secrets.toml` is listed in `.gitignore`. **Never commit it, never hardcode
the key in source code, and never paste a real key into chat or issues.**
If a key is ever exposed, revoke/regenerate it in VirusTotal and update
your local secrets file. Without a key, the app still runs: the
VirusTotal section shows setup instructions and the ML results are
unaffected.

### How the hybrid detection works

- **Logistic Regression / Random Forest** classify the URL locally into
  exactly four categories: benign, defacement, phishing, malware.
- **VirusTotal** reports how many security vendors flag the URL as
  malicious, suspicious, harmless, or undetected. It does not use the
  four ML categories, so its result is shown separately, never forced
  into an ML label.
- **Hybrid Analysis** (`hybrid_detector.py`) explains how the two signals
  relate: a VirusTotal threat against a benign ML prediction is flagged
  as a conflict and the external detection wins; a clean VirusTotal
  report does not override an ML warning; "no VirusTotal record" means
  *unknown*, not safe; and an API failure or rate limit never counts as
  benign. No combined confidence score is invented.

## How it works

- `Smart_Phishing_URL_Detector/features.py` — the 19 lexical features
  (`url_length`, `hostname_length`, `num_dots`, `num_hyphens`,
  `num_slashes`, `num_digits`, `num_special_chars`, `has_at_symbol`,
  `has_ip_address`, `suspicious_word_count`, `subdomain_count`,
  `digit_ratio`, `hostname_entropy`, `tld_length`,
  `hostname_vowel_ratio`, `max_label_length`, `hostname_has_digit`,
  `hostname_has_hyphen`, `hostname_label_count`) plus input validation.
  URLs are canonicalised before counting: the scheme is stripped and is
  **not** a feature, and host-only URLs gain the implied homepage path
  `/`, so `https://example.com`, `http://example.com` and `example.com`
  produce identical features. (An earlier `is_https` feature was removed
  as a poison feature: only 0.46% of benign training URLs use https
  versus 20.8% of malware and 7.4% of phishing, so the model had learned
  "https = suspicious" and classified google.com/github.com as phishing
  at ~98%. Hostname-quality features were added so short homepages are
  distinguished from phishing bare domains by hostname shape.)
  Only http/https URLs and bare domains are accepted; other schemes
  (`javascript:`, `data:`, `ftp:` …) and malformed input are rejected with
  an explanation instead of a prediction.
- `Smart_Phishing_URL_Detector/train_models.py` — data cleaning, training,
  evaluation, plots, metrics, and the verification report.
- `Smart_Phishing_URL_Detector/app.py` — the Streamlit entry point and
  page orchestration (Dashboard, URL Threat Scanner, Model Analytics,
  Scan History, About Project; Random Forest by default when available).
  If a model file is missing or does not match the four categories, the
  app offers the models that exist and explains how to train the rest
  instead of refusing to start.
- `Smart_Phishing_URL_Detector/ui.py` — presentation components, dark
  theme/CSS, and pure formatting/aggregation helpers (unit-testable
  without Streamlit).
- `Smart_Phishing_URL_Detector/threat_intel.py` — VirusTotal API v3 lookup
  (existing reports only), response parsing, error/rate-limit handling, and
  a one-hour in-memory cache. It has no Streamlit dependency and never logs
  or returns the API key.
- `Smart_Phishing_URL_Detector/hybrid_detector.py` — pure logic combining
  the ML predictions with the VirusTotal result into a headline,
  explanation, and conflict flag.
- `Smart_Phishing_URL_Detector/scan_history.py` — persistent local SQLite
  scan-history storage (see "Scan history storage" above).

## Technology stack

Python, Streamlit (UI), scikit-learn (Logistic Regression + Random
Forest), Pandas/NumPy (data), Matplotlib/Seaborn (evaluation plots),
Joblib (model persistence), Requests (VirusTotal API v3 client), and
SQLite via the standard library (scan history). VirusTotal is the only
external threat-intelligence provider integrated.

## Project structure

```text
Final-Lab-Project/
├── README.md
├── .gitignore
├── requirements.txt            # pinned deps (identical copy in app folder)
├── runtime.txt                 # python-3.12 (also select in Cloud UI)
├── .streamlit/config.toml      # dark theme (mirrors app folder copy)
└── Smart_Phishing_URL_Detector/
    ├── app.py                  # Streamlit entry point (5 pages)
    ├── ui.py                   # theme, components, pure helpers
    ├── features.py             # validation + 19 lexical features
    ├── threat_intel.py         # VirusTotal v3 lookup + cache
    ├── hybrid_detector.py      # ML + VirusTotal combination rules
    ├── scan_history.py         # SQLite persistence (parameterised)
    ├── model_artifacts.py      # deployment config + artifact download
    ├── train_models.py         # cleaning, training, evaluation
    ├── QA_REPORT.md            # Phase 6 audit, tests, limitations
    ├── requirements.txt
    ├── .streamlit/
    │   ├── config.toml         # dark theme tokens
    │   └── secrets.toml.example
    ├── data/malicious_phish.csv
    ├── models/                 # metrics.json (+ local *.joblib, gitignored)
    └── tests/                  # unittest suite (mocked HTTP, temp DB)
```

## Results (held-out test set, from `models/metrics.json`)

After the false-positive investigation (see
`Smart_Phishing_URL_Detector/ML_FALSE_POSITIVE_REPORT.md`), the primary
model is a routed pipeline: character TF-IDF + 19 lexical features for
URLs with a path/query, lexical Random Forest for host-only URLs.
Random Forest and Logistic Regression are preserved for comparison.
Benign false-positive rate = benign URLs predicted as any malicious
category, over all benign URLs.

| Model | Accuracy | Macro F1 | Phishing recall | Benign FPR |
| --- | --- | --- | --- | --- |
| Improved (TF-IDF + lexical, primary) | 93.2% | 0.917 | 71.9% | 3.42% |
| Random Forest (comparison) | 91.2% | 0.888 | 66.2% | 4.22% |
| Logistic Regression (baseline) | 76.7% | 0.608 | 13.3% | 4.83% |

Retrain locally after pulling (`python train_models.py` inside
`Smart_Phishing_URL_Detector/`); model artifacts are gitignored.
Borderline or model-disagreement predictions are shown as
low-confidence potential threats requiring verification, never as
confirmed threats.

## Tests

```bash
cd Smart_Phishing_URL_Detector
python -m unittest discover -s tests
```

The tests cover persistent scan-history storage (temporary SQLite
database: recording, restart persistence, search/filters/date ranges/
sorting, delete/clear, summary counts, injection-as-data), feature
canonicalisation (including the regression case
where a benign `https://` URL must produce the same features as its bare
form), input validation, the verification-report match counting, the
VirusTotal lookup layer (URL-id encoding, stats parsing, 404/401/403/429/
5xx/timeout handling, missing key, caching — all with faked HTTP, no live
calls and no real key), the hybrid combination rules (including the
Phase 6 scenarios A–H in `tests/test_phase6_qa.py`), navigation/theme
tokens, requirements↔imports consistency, `.gitignore` coverage, and
metrics/label-map/feature-order consistency. They use only the standard
library plus `requests` exception types. See
`Smart_Phishing_URL_Detector/QA_REPORT.md` for the Phase 6 audit, exact
test counts, which live checks still need a local run, and the demo
runbook.

## Public deployment (Streamlit Community Cloud)

The local run remains the **primary demo path**. A Community Cloud
deployment is a backup/shareable link, prepared as follows. Read the
memory warning first -- it is measured, not theoretical.

> **Memory warning (measured 2026-12-20):** loading all three model
> artifacts in the pinned Python 3.12 environment peaked at
> **~3,800 MB RSS** (`resource.getrusage` peak while loading
> `improved_pipeline.joblib`, `random_forest.joblib`, and
> `logistic_regression.joblib`; the improved pipeline alone peaked at
> ~2,600 MB). Streamlit's reported Community Cloud resource range is
> roughly 690 MB-2.7 GB, so **the app may run out of memory on the free
> tier** and this deployment is not guaranteed to stay up. Nothing was
> shrunk or retrained to fit; that would change the validated models.
> Treat the public link as best-effort and keep the local run primary.

### 1. Host the model artifacts (GitHub Release assets)

Model files are gitignored, so the deployed app downloads missing
artifacts on startup from a configured base URL
(`Smart_Phishing_URL_Detector/model_artifacts.py`: atomic
`.part`-then-rename download, optional SHA-256 verification, clear
error instead of a fake model on failure). Host them as GitHub Release
assets:

1. Retrain locally so the artifacts match the pinned versions
   (`python train_models.py` inside `Smart_Phishing_URL_Detector/`).
2. On GitHub, open `HASHAMKHAN62/Final-Lab-Project` -> **Releases** ->
   **Draft a new release**, pick a tag (e.g. `models-v1`), and upload
   exactly these three files from `Smart_Phishing_URL_Detector/models/`
   with exactly these names:
   - `improved_pipeline.joblib`
   - `random_forest.joblib`
   - `logistic_regression.joblib`
3. Record each file's SHA-256 before uploading:

   ```powershell
   # Windows PowerShell, from Smart_Phishing_URL_Detector\models
   Get-FileHash .\improved_pipeline.joblib -Algorithm SHA256
   Get-FileHash .\random_forest.joblib -Algorithm SHA256
   Get-FileHash .\logistic_regression.joblib -Algorithm SHA256
   ```

   ```bash
   # macOS/Linux
   sha256sum improved_pipeline.joblib random_forest.joblib logistic_regression.joblib
   ```

   The base URL is then
   `https://github.com/HASHAMKHAN62/Final-Lab-Project/releases/download/<tag>`
   and each asset downloads from `<base URL>/<filename>`.

### 2. Create the Community Cloud app

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> **Deploy a public app from GitHub**.
3. Repository: `HASHAMKHAN62/Final-Lab-Project`, branch: `main`,
   main file path: `Smart_Phishing_URL_Detector/app.py`.
4. In **Advanced settings**, select **Python 3.12** (the repo-root
   `runtime.txt` records `python-3.12`, but Community Cloud uses the
   version selected in its UI, so set it there too). Pinned
   dependencies are in `requirements.txt` at both the repo root and
   beside the entrypoint (identical files); the dark-theme
   `.streamlit/config.toml` likewise exists at the root and in the app
   folder, and all app paths are resolved relative to `app.py`, so the
   subdirectory entrypoint works from the repo root.
5. Paste the secrets below into the app's **Secrets** settings, then
   **Deploy**.

### 3. Secrets (placeholders -- fresh, rotated keys only)

```toml
[DEPLOYMENT]
PUBLIC = true
MODEL_ARTIFACT_BASE_URL = "https://github.com/HASHAMKHAN62/Final-Lab-Project/releases/download/<tag>"
MODEL_SHA256_IMPROVED_PIPELINE = "<sha256-of-improved_pipeline.joblib>"
MODEL_SHA256_RANDOM_FOREST = "<sha256-of-random_forest.joblib>"
MODEL_SHA256_LOGISTIC_REGRESSION = "<sha256-of-logistic_regression.joblib>"

[VIRUSTOTAL]
API_KEY = "<fresh-rotated-virustotal-key>"

[GEMINI]
API_KEY = "<fresh-rotated-gemini-key>"
MODEL = "gemini-2.5-flash"
```

Never put real keys in the repo or in chat; any key that has ever been
pasted anywhere must be revoked/rotated and replaced with a fresh one
entered only in the Community Cloud Secrets settings (or the local
gitignored `secrets.toml`). The `[VIRUSTOTAL]`/`[GEMINI]` sections are
optional -- without them those panels show their honest
not-configured state. Equivalent environment variables exist for
non-Streamlit hosting (`PHISHGUARD_PUBLIC_DEPLOYMENT`,
`MODEL_ARTIFACT_BASE_URL`, `MODEL_SHA256_*`; see `.env.example`).

### 4. What public mode changes

- **Per-session history:** with `PUBLIC = true` (or
  `PHISHGUARD_PUBLIC_DEPLOYMENT`), scan history is scoped to each
  visitor's session: dashboard counts, history list/filters, CSV
  export, delete and clear only ever touch that session's rows, and
  the UI says so. Scans are not shared with other visitors and become
  inaccessible when the session ends; rows may remain in the server's
  ephemeral database until it restarts, scoped to a session id nobody
  else can use. Local runs are unchanged (persistent single-user
  SQLite history).
- **Lighter model set:** public mode downloads/loads only the Improved
  primary model and the Logistic Regression baseline. The separate
  Random Forest comparison artifact is skipped (the primary already
  contains a Random Forest for host-only URLs; loading both forests
  OOM-killed the free-tier app on 2026-12-22), and the scanner labels
  this honestly. Models also load lazily when the scanner page opens,
  not at app startup. Local runs load all three models unchanged.
- **Sleep/wake:** Community Cloud apps sleep after about 12 hours
  without traffic; the first visitor waits for the app to wake and, on
  a fresh container, for the model artifacts to download again. Open
  the link yourself before sharing it.
- **Shared quotas:** every visitor spends the same VirusTotal free
  quota (4 requests/minute, 500/day) and Gemini quota. Lookups stay
  opt-in per scan via the existing toggles and are cached; rate-limit
  responses are shown as "API unavailable", never as a clean result.
- **Local stays primary:** for the lab demo, run locally
  (`streamlit run app.py`) where the models are already on disk and
  memory is not capped; use the public link only for sharing/backup.

## Limitations

- The ML models use lexical features only: no page content, WHOIS/DNS, or
  TLS checks, so shortened or dynamically generated URLs may evade them.
  VirusTotal adds vendor reputation, but only for URLs vendors have already
  analysed; a missing report means unknown, not safe.
- Predictions are probabilistic and educational — never use them as the sole
  protection against fraud, malware, or credential theft. Verify suspicious
  links through trusted sources.
- The train/test split is random (stratified), so near-duplicate
  same-domain URLs can appear on both sides and the held-out accuracy may
  be optimistic. Class imbalance is severe (benign dominates; malware is
  the smallest class), and Logistic Regression is a weak baseline
  (about 13% phishing recall) kept only for comparison.
- VirusTotal free-tier quotas apply (rate limits are surfaced as
  "API unavailable", never as a clean result), and scan history is a
  local single-user SQLite database with no authentication or expiry —
  delete records you no longer need.
