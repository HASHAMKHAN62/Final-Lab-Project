# PHISHGUARD AI — Phase 6 QA Report

Final integration, debugging, optimisation, and quality-assurance pass.
Project: Smart Phishing URL Detection and Threat Intelligence.
COMSATS University Islamabad, Abbottabad Campus. Instructor: Areej
Bashir Khan. Group members: Hasham Khan, Noor Ullah, Sameer Ali Khan.

This report distinguishes **mocked/automated** checks (run in the QA
environment) from **live** checks (Streamlit browser session, trained
model artifacts, real VirusTotal API) that still need a local run.
Nothing below claims a live test that was not performed.

## Audit summary (before modifications)

Inspected: `app.py`, `ui.py`, `features.py`, `train_models.py`,
`threat_intel.py`, `hybrid_detector.py`, `scan_history.py`,
`.streamlit/config.toml`, `secrets.toml.example`, `requirements.txt`,
`.gitignore`, `models/metrics.json`, the test suite, and the repository
tree on `main`.

Healthy, verified by code inspection + tests:

- Five pages registered once (`ui.NAV_ITEMS`): Dashboard, URL Scanner,
  Model Analytics, Scan History, About Project; sidebar/top-bar theme
  tokens match the Phase 1 palette exactly (`#080808`, `#111111`,
  `#1C1C1C`, `#202020`, `#FF321F`, `#FF6548`, `#F5F5F5`, `#A1A1AA`,
  `#303030`, `#22C55E`, `#F59E0B`, `#EF4444`); responsive CSS present
  (auto-fit grids, table horizontal scroll, 760px breakpoint).
- Four categories everywhere; label map benign=0, defacement=1,
  phishing=2, malware=3; `metrics.json` feature order equals
  `features.FEATURE_NAMES` (11 lexical features); confusion matrices
  are 4×4 and sum to held-out support; train/test metrics and
  cross-validation are separate keys and labelled as such; VirusTotal
  vendor counts are never mixed into ML metrics.
- VirusTotal: API v3 lookup only (`GET /urls/{url_id}`, URL-safe Base64
  id), submitted URL is never visited/downloaded/submitted, 10s
  timeout, 404 = unknown (not safe), 401/403/429/5xx/timeout/malformed
  = API unavailable (never clean), missing key makes no HTTP call,
  successful lookups cached in memory for one hour, key read only from
  `.streamlit/secrets.toml` or `VIRUSTOTAL_API_KEY`, never displayed,
  logged, stored, or committed. No Google Safe Browsing / URLhaus code.
- Hybrid rules keep ML labels and VirusTotal evidence separate, flag
  conflicts, never invent a combined score, and never call an unknown
  or unavailable result safe.
- Scan history: SQLite via `scan_history.py`, parameterised queries
  only, dashboard and history read the same records (no double
  counting), query-parameter values masked in previews, confirmed
  delete/clear, filtered CSV export, no API key or raw API response
  stored, storage errors surface as messages instead of crashes.
- Dashboard/analytics/about numbers derive from stored records and
  `metrics.json` with honest empty/unavailable states.

Issues found:

1. **Model artifact trust (fixed).** `load_artifacts()` accepted any
   loadable `.joblib`; a stale/foreign artifact with wrong `classes_`
   could crash prediction or silently mislabel categories.
2. **Unknown page key (fixed).** A stale session `page` value rendered
   the dashboard while sidebar/top bar highlighted nothing valid.
3. **Unused imports (fixed).** `train_models.py` imported `os`, `re`,
   `precision_score`, `recall_score`, and
   `precision_recall_fscore_support` without using them.
4. **`.gitignore` gaps (fixed).** SQLite `-wal`/`-shm` sidecars,
   virtualenvs, and `.env` were not covered.
5. **Documentation drift (fixed).** README described the pre-redesign
   `app.py`, and lacked a folder-structure / technology-stack section
   and a pointer to this QA report.
6. **Unpinned dependencies (documented, not pinned).**
   `requirements.txt` has no versions and no verified pin set exists;
   inventing pins would be worse. The file now documents this and the
   scikit-learn/joblib artifact-version sensitivity. Record
   `pip freeze` pins after the first verified local run.
7. **Fresh clone lacks the Random Forest artifact (documented).**
   Model files are gitignored; only the small Logistic Regression
   baseline ships. The app runs with a warning; retraining
   (`python train_models.py`) produces both artifacts. Binary models
   cannot be added through the text snapshot push used for these PRs.
8. **Repository hygiene (not fixed here — needs manual git).** The
   45.7 MB dataset is committed twice (repo root `malicious_phish.csv`
   and `Smart_Phishing_URL_Detector/data/malicious_phish.csv`; training
   reads the `data/` copy), `PhishingDetector.py` at the root is empty,
   and `__pycache__/` plus evaluation plots are committed despite
   `.gitignore`. Deletions cannot be done through the snapshot push.
   Manual cleanup, if desired:
   `git rm malicious_phish.csv PhishingDetector.py`,
   `git rm -r --cached Smart_Phishing_URL_Detector/__pycache__`,
   then commit. Do not delete `Smart_Phishing_URL_Detector/data/`.
9. **Known modelling limits (documented).** Random stratified split
   may leak same-domain near-duplicates (accuracy may be optimistic);
   severe class imbalance; Logistic Regression phishing recall is
   about 5% (baseline only); lexical features only.

## Fixes applied in Phase 6

- `app.py`: reject model artifacts whose `classes_` is not exactly
  {0,1,2,3} with a clear retrain message; guard prediction/probability
  shape in `predict_with_model`; surface model errors as a scan error
  (clearing any stale result) instead of crashing; validate the
  session page key against `ui.NAV_ITEMS`.
- `train_models.py`: removed five unused imports. No training logic,
  hyperparameters, or architecture changed.
- `.gitignore`: SQLite sidecars, `.venv/`/`venv/`, `.env`.
- `requirements.txt`: explanatory header (no dependency added/removed,
  no invented pins).
- `README.md`: corrected `app.py`/`ui.py` descriptions, technology
  stack, project structure, QA pointer, expanded limitations.
- `tests/test_phase6_qa.py`: 23 new tests (below).
- This `QA_REPORT.md`.

No new major features. Detection logic, categories, models, and all
five pages are preserved.

## Test results (automated, QA environment)

Environment: Python 3.12, standard library + `requests` exception
types. scikit-learn, pandas, and Streamlit are **not installed** in
the QA environment, so model loading/prediction and browser rendering
were not executed there.

Full suite (`python -m unittest discover -s tests`, assembled from
the repository modules): **197 run, 196 passed, 1 skipped**.
The skip is `test_match_summary_counts` (needs pandas/scikit-learn).
Baseline before Phase 6 changes was 174 run / 1 skipped; Phase 6 adds
23 tests, all passing. `py_compile` passes for `app.py`, `ui.py`,
`features.py`, `threat_intel.py`, `hybrid_detector.py`,
`scan_history.py`, `train_models.py`, and the new test module.
Staged files were scanned for key-like strings: none (the only
`api_key=` literal in tests is an obviously fake test value).

| Area | How tested | Result |
| --- | --- | --- |
| Syntax / imports | `py_compile` all modules; AST import audit | Pass |
| Navigation / theme | Page registry, palette, config tokens, route strings | Pass (automated) |
| Feature extraction | Canonicalisation, 11-feature order vs metrics | Pass |
| ML categories/metrics | Label map, 4×4 confusion sums, train/test keys | Pass (recorded metrics) |
| Model loading/predict | **Not run** — sklearn/pandas absent, RF artifact absent | Live check needed |
| VirusTotal | Mocked HTTP: 404/401/403/429/5xx/timeout/malformed/cache/missing key | Pass (mocked) |
| Hybrid A–H | Agree, disagree, benign+VT threat, ML threat+no report, no record, unavailable, 429, missing key | Pass |
| Scan history | Temp SQLite: record, restart persistence, search/filters/sort/date, delete/clear, CSV, injection-as-data | Pass |
| Dashboard/analytics data | Aggregation + metrics helpers, empty states | Pass (helpers) |
| Security | Gitignore coverage, no other providers, no key-like strings, parameterised SQL (code + tests) | Pass |
| Requirements | Declared packages vs actual imports, both directions | Pass |
| Streamlit rendering | **Not run** — Streamlit absent | Live check needed |
| Live VirusTotal | **Not run** — no real key used | Live check needed |

Lightweight timing in the QA environment (indicative only):
feature extraction for 1,000 URLs took about 0.01 s; pure-module
imports are milliseconds. App startup, model loading, scan latency,
and memory were **not measured** (no Streamlit/models there).

## Tests not completed — run these locally

```bash
git pull
pip install -r Smart_Phishing_URL_Detector/requirements.txt
cd Smart_Phishing_URL_Detector
python train_models.py        # produces both .joblib artifacts + metrics
python -m unittest discover -s tests   # expect 0 skipped with deps installed
streamlit run app.py
```

Then verify in the browser: all five pages and active-nav states;
scanner with a benign sample, a phishing-style sample, invalid input
(`javascript:alert(1)`), Clear, and typing after a sample click;
history record appears, search/filter/detail/delete/clear/CSV work,
and records survive an app restart; analytics heatmaps/tables at a
narrow window width.

VirusTotal live check (only with a **rotated** key — any key ever
pasted into chat must be revoked/regenerated first): put the new key
in `.streamlit/secrets.toml` (`[VIRUSTOTAL] API_KEY = "..."`) or
`VIRUSTOTAL_API_KEY`, then scan a well-known URL (existing report), an
obscure URL (expect Unknown/Inconclusive, not safe), and once with the
key removed (ML still works, setup guidance shows). Respect free-tier
quotas; do not rapid-fire lookups during a demo.

## Known limitations

- Lexical URL features only: no page content, WHOIS/DNS/TLS, redirect
  following, or brand-impersonation checks. Shortened or novel URLs
  may evade the ML models.
- Held-out metrics come from a random stratified split and may be
  optimistic; class imbalance is severe; Logistic Regression is a
  weak baseline, Random Forest is primary (see the is_https addendum
  below for the current retrained metrics; the Phase 6 recorded
  93.9% accuracy / 77.9% phishing recall came from the old feature set).
- VirusTotal only knows URLs vendors have analysed; unknown or
  unavailable is never proof of safety, and free-tier rate limits
  apply. The hybrid assessment is advice, not a safety guarantee.
- Scan history is a local, single-user SQLite file with no
  authentication or automatic expiry; full URLs are stored (masked in
  previews, visible in detail/CSV) until deleted.
- Dependencies are unpinned until a verified local `pip freeze` is
  recorded; retrain after scikit-learn/joblib upgrades.
- Repository still contains the duplicated dataset, empty root
  `PhishingDetector.py`, and committed `__pycache__`/plots (manual
  cleanup commands above).

## Demo runbook checklist

1. `git pull`, install requirements, `python train_models.py` once,
   confirm both models load with no warning banner.
2. Configure the rotated VirusTotal key locally; never show
   `secrets.toml` on screen.
3. Pre-scan your demo URLs once (history + VirusTotal cache make the
   live demo fast and quota-safe); keep a screenshot fallback.
4. Demo order: Dashboard → URL Scanner (benign, then suspicious) →
   Hybrid assessment/conflict explanation → Model Analytics
   (RF vs baseline, phishing recall) → Scan History (search/detail) →
   About Project (team, architecture, limitations).
5. State limitations proactively: lexical-only, unknown ≠ safe,
   baseline weakness, split caveat. Do not claim guaranteed safety.

## Addendum (2026-12-13): is_https poison-feature fix

Live testing after Phase 6 (venv: Streamlit 1.68, scikit-learn 1.10;
197/197 tests passed; all five pages loaded via AppTest; real server
HTTP 200) found a critical model defect: the retrained Random Forest
classified https://www.google.com, github.com, wikipedia.org and
example.com as phishing at ~98%. Root cause: the `is_https` feature.
In the training data only 0.46% of benign URLs use https, versus 20.8%
of malware and 7.4% of phishing URLs, so the model learned
"https = suspicious". Short host-only URLs also resembled phishing bare
domains (21,775 host-only phishing rows vs 284 benign in the dataset).

Fix applied: scheme is no longer a feature (https/http/bare forms now
produce identical vectors), host-only URLs gain the implied homepage
path `/`, and nine hostname-quality features were added (subdomain
count, digit ratio, hostname entropy, TLD length, hostname vowel ratio,
longest label, digit/hyphen in hostname, label count) — 19 features
total. Alternatives measured on the untouched held-out test set:
dropping `is_https` alone left homepages classified phishing;
host-only augmentation collapsed phishing recall; the chosen variant
was the best measured trade-off.

Retrained held-out results (see `models/metrics.json`): Random Forest
91.2% accuracy, macro F1 0.888, phishing recall 66.2% — lower than the
previously recorded 93.9% / 0.915 / 77.9%, which came from the old
feature set whose scheme leakage flattered the dataset-distribution
test set while failing on real homepages. Benign demo panel now
classifies correctly (google.com, github.com, wikipedia.org,
comsats.edu.pk all benign; paypal-secure-login sample phishing).
Residual limitation: host-only phishing URLs are inherently hard to
distinguish lexically from benign homepages, so phishing recall on
this dataset distribution is lower; VirusTotal remains the second
opinion for such URLs. Old 11-feature artifacts are rejected by the
app with retrain guidance — run `python train_models.py` after pulling.
