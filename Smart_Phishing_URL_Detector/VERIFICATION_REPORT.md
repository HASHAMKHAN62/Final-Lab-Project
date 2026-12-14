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
- Feature order: url_length, hostname_length, num_dots, num_hyphens, num_slashes, num_digits, num_special_chars, has_at_symbol, has_ip_address, suspicious_word_count, subdomain_count, digit_ratio, hostname_entropy, tld_length, hostname_vowel_ratio, max_label_length, hostname_has_digit, hostname_has_hyphen, hostname_label_count

## C. Training Verification
- Training samples: 512895
- Testing samples: 128224
- Training/test URL overlap: 0
- Split category counts (train): {"benign": 342464, "defacement": 76246, "malware": 18916, "phishing": 75269}
- Split category counts (test): {"benign": 85616, "defacement": 19062, "malware": 4729, "phishing": 18817}
- Logistic Regression and Random Forest used the same stratified split.

## D. Model Evaluation
### Logistic Regression
- Test accuracy: 0.767001
- Macro precision: 0.756115
- Macro recall: 0.560314
- Macro F1: 0.608271
- Weighted precision: 0.744295
- Weighted recall: 0.767001
- Weighted F1: 0.727865
- Phishing recall: 0.133337
- Actual phishing URLs: 18817
- Correctly identified phishing URLs: 2509
- Missed phishing URLs: 16308
- Benign URLs incorrectly classified as phishing: 1754 (2.0487% of benign)
- Benign false-positive rate (any malicious category): 4.8320%
- Per-class recall: {"benign": 0.9516795925995141, "defacement": 0.6203966005665722, "malware": 0.5358426728695285, "phishing": 0.13333687622894191}
- Confusion matrix (rows actual, columns predicted): [[81479, 2325, 1754, 58], [6981, 11826, 253, 2], [15053, 1178, 2509, 77], [1749, 398, 48, 2534]]
### Random Forest
- Test accuracy: 0.911772
- Macro precision: 0.909324
- Macro recall: 0.870285
- Macro F1: 0.888016
- Weighted precision: 0.908732
- Weighted recall: 0.911772
- Weighted F1: 0.909183
- Phishing recall: 0.661955
- Actual phishing URLs: 18817
- Correctly identified phishing URLs: 12456
- Missed phishing URLs: 6361
- Benign URLs incorrectly classified as phishing: 2976 (3.4760% of benign)
- Benign false-positive rate (any malicious category): 4.2200%
- Per-class recall: {"benign": 0.957799943935713, "defacement": 0.9523135033050047, "malware": 0.909071685345739, "phishing": 0.6619546155072541}
- Confusion matrix (rows actual, columns predicted): [[82003, 599, 2976, 38], [636, 18153, 265, 8], [5893, 428, 12456, 40], [308, 11, 111, 4299]]
### Improved (TF-IDF + lexical)
- Test accuracy: 0.931994
- Macro precision: 0.932521
- Macro recall: 0.903821
- Macro F1: 0.917121
- Weighted precision: 0.929881
- Weighted recall: 0.931994
- Weighted F1: 0.930275
- Phishing recall: 0.718606
- Actual phishing URLs: 18817
- Correctly identified phishing URLs: 13522
- Missed phishing URLs: 5295
- Benign URLs incorrectly classified as phishing: 2730 (3.1887% of benign)
- Benign false-positive rate (any malicious category): 3.4211%
- Per-class recall: {"benign": 0.9657891048402167, "defacement": 0.9881964117091596, "malware": 0.9426940156481286, "phishing": 0.7186055162884626}
- Confusion matrix (rows actual, columns predicted): [[82687, 172, 2730, 27], [146, 18837, 73, 6], [5106, 161, 13522, 28], [152, 4, 115, 4458]]

## E. Cross-Validation
- Logistic Regression: mean accuracy=0.767364, mean macro precision=0.753291, mean macro recall=0.563959, mean macro F1=0.610824
- Random Forest: mean accuracy=0.907392, mean macro precision=0.904235, mean macro recall=0.861357, mean macro F1=0.880712

## F. Overfitting Analysis
- Logistic Regression: training accuracy=0.767284, testing accuracy=0.767001, accuracy difference=0.000282, training macro F1=0.610352, testing macro F1=0.608271, macro F1 difference=0.002081
- Random Forest: training accuracy=0.974546, testing accuracy=0.911772, accuracy difference=0.062775, training macro F1=0.969319, testing macro F1=0.888016, macro F1 difference=0.081303
- Improved (TF-IDF + lexical): training accuracy=0.956785, testing accuracy=0.931994, accuracy difference=0.024791, training macro F1=0.948036, testing macro F1=0.917121, macro F1 difference=0.030915
- Possible explanations include class imbalance, duplicate/noisy labels, lexical-feature limitations, and similar URL patterns across categories.

## G. Prediction Verification
- Independent predictions were generated after reloading both model files from disk.
- Illustrative examples have no invented ground-truth labels; their expected categories are only labels used to describe the scenarios.
- Logistic Regression: 4/7 illustrative predictions matched their scenario label.
  - MISMATCH: https://www.comsats.edu.pk expected scenario 'benign', predicted 'phishing'.
  - MISMATCH: https://paypal-secure-login.example.com/verify-account expected scenario 'phishing', predicted 'benign'.
  - MISMATCH: http://192.168.50.20/free-password-update.exe expected scenario 'malware', predicted 'phishing'.
- Random Forest: 5/7 illustrative predictions matched their scenario label.
  - MISMATCH: http://192.168.50.20/free-password-update.exe expected scenario 'malware', predicted 'phishing'.
  - MISMATCH: https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx expected scenario 'benign', predicted 'phishing'.
- Improved (TF-IDF + lexical): 6/7 illustrative predictions matched their scenario label.
  - MISMATCH: https://sis.cuiatd.edu.pk/GenerateAppPassword.aspx expected scenario 'benign', predicted 'phishing'.

## H. Application Testing
- Streamlit code was created with three native tabs.
- Unit tests for feature canonicalisation and input validation live in tests/test_features.py (run: python -m unittest discover -s tests).
- This report is generated by train_models.py and does not by itself prove the Streamlit UI was exercised in a browser.

## I. Known Limitations
- Lexical features cannot detect all deceptive or dynamically generated URLs.
- Predictions are probabilistic and not a substitute for browsing security controls.
- Dataset quality, label noise, duplicate removal, and category pattern overlap may affect generalization.

## J. Final Verdict
- **PARTIAL**: Training and evaluation completed, but 6 illustrative prediction(s) did not match their scenario label (see section G). Investigate before claiming success.