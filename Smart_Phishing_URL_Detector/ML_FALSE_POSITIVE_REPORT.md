# PHISHGUARD AI — False-Positive Investigation and ML Improvement Report

Date: 2026-12-14. Diagnostic case:
`https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx` was observed as
Random Forest **phishing 52.2%** vs Logistic Regression **benign 53.3%** —
a coin-flip disagreement displayed as a verdict. No domain is hardcoded
as safe anywhere in this work, HTTPS is not treated as evidence of
benign, and no warning is suppressed cosmetically. The four categories
(benign=0, defacement=1, phishing=2, malware=3) are unchanged.

Current-state note: the model already uses **19 lexical features** with
the `is_https` poison feature removed (PR #9); it was not reverted to
the older 11-feature set.

## 1. Code audit (training vs inference)

Verified consistent, with file evidence:

- Feature names/order: `features.FEATURE_NAMES` (19) is the single
  source; training (`train_models.extract_matrix` → `feature_vector`)
  and serving (`app.run_scan` builds `pd.DataFrame([features])[FEATURE_NAMES]`)
  use the same order and float types.
- Canonicalisation is shared: scheme stripped, host-only URLs gain `/`,
  so https/http/bare forms produce identical vectors (regression-tested).
- Label mapping `LABEL_MAP` in `train_models.py` matches
  `app.CATEGORY_NAMES` order.
- Probability columns are mapped through each model's `classes_`
  (`app.predict_with_model`), never assumed positional. The improved
  pipeline's classifier `classes_` is now also consulted.
- Artifact loading rejects stale feature-count artifacts and artifacts
  whose classes are not exactly {0,1,2,3}, with retrain guidance.
- Frontend displays the backend category/probabilities unchanged;
  disagreement was already shown, but borderline verdicts were worded
  as firmly as confident ones (fixed in §7).
- VirusTotal remains a separate lookup-only signal; unknown/unavailable
  is never labelled safe; no combined numeric threat score exists.

**Bug confirmed:** `train_models.evaluate_model` computed
`legitimate_as_phishing` as *every non-phishing actual class*
(benign + defacement + malware) predicted phishing. Fixed (§4).
A stale About-page module map also still said "11 lexical features";
corrected to 19.

## 2. Dataset quality audit (actual counts)

Original file: 651,191 records, columns `url`, `type`. No missing or
empty values. Raw class distribution: benign 428,103; defacement
96,457; phishing 94,111; malware 32,520. After exact-duplicate removal
(10,072 duplicate rows over 2,207 distinct URLs): 641,119 usable
(benign 428,080; defacement 95,308; phishing 94,086; malware 23,645).

- **Conflicting labels:** 6 exact URLs carry two labels (12 rows), e.g.
  `en.wikipedia.org/wiki/E-book` and `memory.loc.gov/...` appear as both
  benign and phishing. Under normalisation (scheme/`www.`/trailing
  slash/case removed) 4,052 normalised URLs (8,249 rows) have
  conflicting labels, and 16,272 rows are normalised duplicates.
  Labels were **flagged, never silently changed**; preprocessing still
  keeps the first exact occurrence, which is documented behaviour.
- **Domain overlap:** 196,516 distinct hosts, 153,604 registrable
  domains; 4,331 domains appear under more than one class, covering
  163,924 rows (25% of the data). `wikipedia.org` alone has 12,876
  benign and **550 phishing** rows; `blogspot.com` 7,811 benign /
  450 phishing; `yahoo.com` 5,121 benign / 686 phishing. Either some
  pages were compromised or labels are noisy — either way the model is
  taught that famous legitimate domains can be phishing.
- **Scheme skew:** only 1,950 benign URLs use https (0.46%) vs 6,966
  phishing and 6,764 malware; defacement is 100% http. This is why
  `is_https` was a poison feature and why scheme remains excluded.
- **Authentication words are weak evidence:** `login` appears in
  20,696 URLs, 76.0% of them benign (3.67% of benign vs 4.87% of
  phishing). `secure` 73.7% benign, `banking` 77.7% benign,
  `account` 58.7% benign. `verify` (26.5% benign) and `signin`
  (40.4% benign) lean phishing but are far from decisive. `password`
  is rare overall (161 rows). A suspicious-word count alone therefore
  cannot separate legitimate portals from phishing — consistent with
  the diagnostic case, whose path contains "Password".
- **Institutional suffixes are rare/contaminated:** `.edu` hosts are
  31% phishing in this dataset (3,140 of 10,083); `.edu.pk` appears
  only **12 times** (9 benign, 3 phishing) and `.gov.pk` once
  (malware). The model has essentially no evidence about Pakistani
  university domains, and what little exists is mixed.
- `.aspx` paths are 84% benign (9,862 of 11,742) — but the 19 lexical
  features do not encode the extension, so the old model could not use
  that signal. `.php` is 59% defacement; `.exe` 98% malware; IP hosts
  are 97% malware.
- Malformed/odd rows: 18 URLs with no parseable hostname (all
  phishing), 226 containing spaces, 88 with control characters,
  133 longer than 500 characters. Host-only URLs: 52,221 benign vs
  23,894 phishing (the contested homepage region).

**Root causes of false positives, confirmed:**
1. Lexical-only features cannot express domain/path identity
   (`.edu.pk`, `.aspx`, known portal shapes), so legitimate portals
   land in phishing-like feature space.
2. Label noise / multi-class domains teach suspicion of legitimate
   domains; institutional domains are nearly absent.
3. Borderline probabilities and model disagreement were displayed
   with the same firmness as confident verdicts.
4. The false-positive metric itself was miscounted, hiding the true
   benign false-positive rate.

## 3. Evaluation correction

`evaluation.benign_false_positives` now reports, with the actual-benign
support as denominator: benign→phishing, benign→malware,
benign→defacement, benign→any-malicious counts and rates. It is stored
per model in `metrics.json` (`benign_false_positives`), shown in Model
Analytics comparison (lower is better), and unit-tested against a
hand-computed confusion example. On the validation split the old
Random Forest's benign false-positive rate was **4.35%**
(benign→phishing 3.58%, benign→malware 0.05%).

## 4. Generalisation: random vs domain-aware vs duplicate-aware

Same Random Forest (19 features), three split strategies:

| Split | Accuracy | Macro F1 | Benign FPR | Phishing recall | Malware recall |
| --- | --- | --- | --- | --- | --- |
| Random stratified (validation) | 90.8% | 0.884 | 4.35% | 65.2% | 90.3% |
| Normalised-duplicate-aware (GroupShuffleSplit on normalised URL, 0 overlap) | 91.4% | 0.889 | 3.78% | 65.8% | 90.3% |
| Domain-aware (GroupShuffleSplit on registrable domain, 0 overlap) | 80.9% | 0.704 | 6.18% | 52.5% | 48.0% |

Duplicate leakage is minor; **same-domain leakage is the big one**.
Held-out random-split metrics overstate performance on genuinely
unseen domains by roughly 10 accuracy points for the lexical RF.
Domain-aware class distribution (test): benign 78,245; defacement
18,223; phishing 17,541; malware 4,796 — close to stratified, so the
drop is generalisation, not class skew. Registrable-domain extraction
handles multi-part suffixes (edu.pk, gov.pk, co.uk, …), IPs as their
own group, and malformed hosts safely.

The improved pipeline under the same domain-aware split: accuracy
88.3%, macro F1 0.843, benign FPR 4.83%, phishing recall 68.6%,
malware recall 79.3% — still a drop from random-split numbers, but far
more robust on unseen domains than the lexical RF.

## 5. Model experiments (validation protocol)

Protocol: existing stratified 80/20 split; the 20% test set stayed
untouched during selection. A validation set (102,579 rows) was carved
from the training portion (fit on 410,316). Selection criteria stated
up front: balanced macro F1, benign false-positive rate, and
phishing/malware recall — not accuracy alone.

| Candidate (validation) | Acc | Macro F1 | Benign FPR | Phish rec | Malware rec |
| --- | --- | --- | --- | --- | --- |
| RF 19 feat (baseline) | 90.8% | 0.884 | 4.35% | 65.2% | 90.3% |
| RF class_weight=balanced, leaf=2, 200 trees | 88.7% | 0.872 | 10.35% | 77.8% | 90.8% |
| RF +29 extra lexical, balanced | 88.8% | 0.880 | 10.82% | 80.2% | 92.3% |
| RF +29 extra lexical, unweighted | 91.1% | 0.889 | 4.13% | 65.9% | 91.7% |
| RF leaf=2, 200 trees, unweighted | 90.9% | 0.881 | 3.52% | 64.0% | 88.6% |
| LR scaled + balanced | 63.3% | 0.577 | 40.84% | 66.9% | 72.5% |
| Char TF-IDF (3–5g, 60k) + LR | 94.0% | 0.926 | 2.96% | 75.6% | 93.2% |
| Char TF-IDF + lexical union + LR | 94.2% | 0.928 | 2.91% | 76.3% | 93.6% |
| Union, lexical weight 3, C=1 | 92.2% | 0.896 | 3.13% | 69.8% | 87.6% |
| Union + benign-homepage augmentation | 93.8% | 0.923 | 2.24% | 71.1% | 93.6% |
| Union with `www.` stripped (text only) | 93.8% | 0.924 | 3.06% | 74.9% | 93.3% |
| **Routed: union (path URLs) + RF (host-only)** | **92.9%** | **0.913** | **3.47%** | **70.3%** | **93.3%** |

Findings: class weighting trades false positives for recall at a bad
rate here (FPR more than doubles) and was rejected. Extra lexical
features help slightly. Character n-grams are the decisive improvement
because they capture domain/path structure the 19 summary features
discard.

**But the union alone fails the legitimate-homepage panel**: it called
www.google.com phishing at 98.7% (google.com/ benign at 76.3% — the
`www.` host-only form is phishing-dominated in training data, another
poison pattern), github.com 97.7%, www.comsats.edu.pk 99.4%,
www.microsoft.com 99.5%, www.bbc.com 99.8%. Stripping `www.` for the
text model and benign-homepage augmentation each helped only partly.
Host-only URLs are 11.3% of validation, where the union's benign FPR
is 8.2% vs 2.1% on path URLs.

**Selected primary: routed model** (`ml_pipeline.RoutedImprovedModel`)
— union pipeline for URLs with a path/query, lexical Random Forest for
host-only URLs. Routing is by URL shape only, never domain identity.
Validation: accuracy 92.9%, macro F1 0.913, benign FPR 3.47%
(vs RF 90.8% / 0.884 / 4.35%), phishing recall 70.3% (vs 65.2%),
malware recall 93.3% (vs 90.3%), and the homepage panel
(google/github/wikipedia/comsats/microsoft/bbc/example/stackoverflow)
is benign. This deliberately trades a little aggregate validation
score versus the raw union for far fewer false positives on legitimate
homepages, which is the stated priority. The diagnostic COMSATS portal
URL (path URL) is phishing 64.7% under the union — low-confidence /
disagreement wording applies (§6), not a confirmed threat. Random
Forest and Logistic Regression are preserved for comparison.
Inference ~0.16 ms/URL for the union path; artifact size in §8.
The logistic solver hit its 400-iteration cap on the union features
(convergence warning); probabilities are therefore approximate and are
presented with the uncertainty bands of §6 rather than as calibrated
certainties. No probability calibration is claimed.

## 6. Uncertainty handling

`uncertainty.assess_uncertainty` classifies display confidence without
changing the predicted category: **clear** (top probability ≥ 0.70 and
margin ≥ 0.40), **low_confidence**, **disagreement** (models differ and
primary confidence is limited), **insufficient_evidence** (top ≤ 0.50
or margin ≤ 0.15). Wording follows the spec ("Potential phishing —
model-based warning", "Model disagreement — further verification
recommended", "Benign prediction — not a guarantee of safety", …).
Band performance on validation (improved pipeline, 102,579 rows):
clear band covers 93.1% of predictions at 96.7% accuracy and 1.25%
benign FPR; the low/insufficient band covers 2.3% at 53.4% accuracy
and 42.8% benign FPR; the middle band covers 4.6% at 63.0% accuracy.
The bands therefore separate trustworthy verdicts from coin flips. The scanner shows
the confidence banner above all model cards; advice text is firm only
for clear predictions. Uncertainty status is stored in scan history
(additive SQLite columns `improved_prediction`, `uncertainty_status`;
old databases migrate in place, old rows show "not recorded").

## 7. Frontend / VirusTotal

Scanner now shows three model cards (improved primary, RF comparison,
LR baseline), all four class probabilities per model, agreement,
confidence banner, extracted features, VirusTotal section and hybrid
assessment as separate signals. Hybrid semantics unchanged: unknown /
unavailable / not-configured never means safe, a clean VirusTotal
report does not override an ML warning, and an external threat
detection is shown even when ML says benign. Analytics comparison adds
benign false-positive rows. About page model cards/architecture/module
map updated (including the stale "11 features" correction).

## 8. Final held-out test results and verification

Filled from the final `train_models.py` run (models trained on the full
80% training split; test set evaluated once):

Final training (full 512,895 train / 128,224 held-out test, run
2026-12-14, artifacts gitignored — retrain locally with
`python train_models.py` from `Smart_Phishing_URL_Detector/`):

| Model | Accuracy | Macro F1 | Weighted F1 | Benign FPR | Benign→phishing | Benign→malware | Phishing recall | Malware recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (baseline) | 76.7% | 0.608 | 0.728 | 4.83% | 2.05% | 0.07% | 13.3% | 53.6% |
| Random Forest (comparison) | 91.2% | 0.888 | 0.909 | 4.22% | 3.48% | 0.04% | 66.2% | 90.9% |
| **Improved routed (primary)** | **93.2%** | **0.917** | **0.930** | **3.42%** | **3.19%** | **0.03%** | **71.9%** | **94.3%** |

Improved per-class (precision / recall / F1 / support): benign
0.939/0.966/0.952/85,616; defacement 0.982/0.988/0.985/19,062;
phishing 0.823/0.719/0.767/18,817; malware 0.987/0.943/0.964/4,729.
Benign false positives: 2,929 of 85,616 (2,730 phishing, 172
defacement, 27 malware) vs Random Forest 3,613 — 684 fewer, while
phishing recall rose 66.2% → 71.9% and malware recall 90.9% → 94.3%.

Disk-loaded illustrative panel (Improved): google.com benign 66.7%,
github.com benign 78.8%, wikipedia.org benign 98.0%,
comsats.edu.pk benign 74.8%, paypal-secure-login phishing 65.3%,
IP .exe malware 99.0%, diagnostic COMSATS portal phishing 61.1%
(6/7 scenario labels; verification status PARTIAL for that reason,
reported honestly). Diagnostic before/after: RF phishing 52.2% /
LR benign 53.3% before; after — Improved phishing 61.1%, RF phishing
52.3%, LR benign 53.3%, displayed as low-confidence/disagreement
potential phishing requiring verification, never a confirmed threat.
Artifact sizes: improved_pipeline.joblib ~177 MB (includes its
host-only RF), random_forest.joblib ~174 MB, logistic ~2 KB.
Training took ~21 minutes in this 6 GB environment.

## 9. Limitations

- Random-split metrics remain optimistic for unseen domains (§4);
  quote domain-aware numbers when discussing real-world generalisation.
- Dataset label noise (multi-class domains, conflicting labels) caps
  achievable performance; labels were not altered.
- Lexical/text features cannot see page content, WHOIS age, DNS or
  TLS; shortened/dynamic URLs may evade detection.
- Improved-pipeline probabilities are uncalibrated (solver iteration
  cap); uncertainty bands mitigate over-claiming but do not calibrate.
- VirusTotal free-tier quotas; unknown ≠ safe.
- Training the improved pipeline takes several minutes; artifacts are
  gitignored, so retraining after pull is required.
