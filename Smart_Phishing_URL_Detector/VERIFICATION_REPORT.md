# Smart Phishing URL Detector - Verification Report

## A. Dataset Verification
- Total original records: 651191
- Missing URL values: 0
- Missing category values: 0
- Duplicate URLs in original data: 10072
- Empty URLs in original data: 0
- Removed for missing URL/category: 0
- Removed unexpected categories: 0
- Removed empty URL strings: 0
- Removed duplicate URLs: 10072
- Final usable records: 641119
- Final class distribution: {"benign": 428080, "defacement": 95308, "malware": 23645, "phishing": 94086}
- Original category distribution: {"benign": 428103, "defacement": 96457, "malware": 32520, "phishing": 94111}
- Malformed/unsafe URL examples:
  None detected

## B. Feature Extraction Verification
- Independent test cases were executed by `train_models.py`. All 9 cases passed the structural checks; malformed input and empty input were handled safely.
- Feature order: url_length, hostname_length, num_dots, num_hyphens, num_slashes, num_digits, num_special_chars, has_at_symbol, has_ip_address, is_https, suspicious_word_count

## C. Training Verification
- Training samples: 512895
- Testing samples: 128224
- Training/test URL overlap: 0
- Split category counts (train): {"benign": 342464, "defacement": 76246, "malware": 18916, "phishing": 75269}
- Split category counts (test): {"benign": 85616, "defacement": 19062, "malware": 4729, "phishing": 18817}
- Logistic Regression and Random Forest used the same stratified split.

## D. Model Evaluation
### Logistic Regression
- Test accuracy: 0.752730
- Macro precision: 0.705656
- Macro recall: 0.572765
- Macro F1: 0.583241
- Weighted precision: 0.720462
- Weighted recall: 0.752730
- Weighted F1: 0.697918
- Phishing recall: 0.049795
- Actual phishing URLs: 18817
- Correctly identified phishing URLs: 937
- Missed phishing URLs: 17880
- Legitimate URLs incorrectly classified as phishing: 842
- Per-class recall: {"benign": 0.9566085778359186, "defacement": 0.5305844087713776, "malware": 0.7540706280397547, "phishing": 0.04979539777860446}
- Confusion matrix (rows actual, columns predicted): [[81901, 2880, 720, 115], [8947, 10114, 1, 0], [16283, 939, 937, 658], [840, 202, 121, 3566]]
### Random Forest
- Test accuracy: 0.939052
- Macro precision: 0.926380
- Macro recall: 0.904859
- Macro F1: 0.914956
- Weighted precision: 0.937971
- Weighted recall: 0.939052
- Weighted F1: 0.938271
- Phishing recall: 0.779030
- Actual phishing URLs: 18817
- Correctly identified phishing URLs: 14659
- Missed phishing URLs: 4158
- Legitimate URLs incorrectly classified as phishing: 2956
- Per-class recall: {"benign": 0.9682652775182209, "defacement": 0.9766026649879341, "malware": 0.8955381687460351, "phishing": 0.7790296008928097}
- Confusion matrix (rows actual, columns predicted): [[82899, 303, 2388, 26], [133, 18616, 282, 31], [3430, 655, 14659, 73], [89, 119, 286, 4235]]

## E. Cross-Validation
- Logistic Regression: mean accuracy=0.752000, mean macro precision=0.706959, mean macro recall=0.574107, mean macro F1=0.584265
- Random Forest: mean accuracy=0.936546, mean macro precision=0.923921, mean macro recall=0.899555, mean macro F1=0.910929

## F. Overfitting Analysis
- Logistic Regression: training accuracy=0.752029, testing accuracy=0.752730, accuracy difference=-0.000700, training macro F1=0.584494, testing macro F1=0.583241, macro F1 difference=0.001253
- Random Forest: training accuracy=0.972098, testing accuracy=0.939052, accuracy difference=0.033046, training macro F1=0.962590, testing macro F1=0.914956, macro F1 difference=0.047634
- Possible explanations include class imbalance, duplicate/noisy labels, lexical-feature limitations, and similar URL patterns across categories.

## G. Prediction Verification
- Independent predictions were generated after reloading both model files from disk.
- Illustrative examples have no invented ground-truth labels; their expected categories are only labels used to describe the scenarios.

## H. Application Testing
- Streamlit code was created with three native tabs.
- Programmatic checks cover feature generation, model loading, prediction shapes, empty-input handling, and all four probabilities.
- Automated visual browser interaction was not available in this environment.

## I. Known Limitations
- Lexical features cannot detect all deceptive or dynamically generated URLs.
- Predictions are probabilistic and not a substitute for browsing security controls.
- Dataset quality, label noise, duplicate removal, and category pattern overlap may affect generalization.

## J. Final Verdict
- **PASS**: Implementation and available verification completed successfully.