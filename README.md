# Phishing & Malicious URL Detection Engine

A Supervised Machine Learning (SML) project that classifies a URL as **legitimate** or **malicious / phishing**
by analysing only the text of the link. The website is never opened, so it is safe to test dangerous-looking URLs.

* Language: Python 3.9+
* Models compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
* Best model (this run): **Random Forest** - 97.3 % accuracy on the held-out test set
* Interfaces: command line, web page (Flask), JSON API

---

## 1. Quick start (3 steps)

```bash
# 1) open a terminal inside this folder
cd phishing-url-detector

# 2) install the libraries
pip install -r requirements.txt

# 3) run everything (builds dataset if needed, trains if needed, shows demo predictions)
python main.py
```

Windows: double-click `run.bat`. Linux / macOS: `bash run.sh`.

The project ships with a dataset and a trained model, so step 3 gives results immediately.
If the saved model does not load on your computer (different scikit-learn version), it is retrained
automatically in about a minute.

## 2. Commands

| Command | What it does |
|---|---|
| `python main.py` | Full demo: dataset -> train (if needed) -> sample predictions |
| `python main.py predict "http://example.com/login"` | Classify one or more URLs |
| `python main.py predict --file urls.txt` | Classify a list (one URL per line) |
| `python main.py train` | Retrain on `data/urls.csv` |
| `python main.py train --data my_data.csv` | Retrain on your own real dataset |
| `python main.py web` | Start the web page at http://127.0.0.1:5000 |
| `python main.py test` | Run the unit tests |

Example output:

```
[!!] MALICIOUS risk=CRITICAL p(malicious)=0.991  http://paypal.com.secure-verify-account.xyz/login.php
       - Mentions a well-known brand but the real domain is different
       - Uses a top-level domain often abused by attackers
       - Contains several sensitive words (login, verify, secure, ...)
       - Many hyphens in the domain name
       - Does not use HTTPS
[ok] SAFE      risk=LOW      p(malicious)=0.000  https://www.wikipedia.org/wiki/Machine_learning
```

JSON API (while the web app is running):

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d '{"url": "http://192.168.1.5/bank/login.php"}'
```

## 3. Project structure

```
phishing-url-detector/
├── main.py                  # single entry point (train / predict / web / test)
├── app.py                   # Flask web app + JSON API
├── requirements.txt
├── run.bat / run.sh         # one-click launchers
├── data/
│   ├── generate_dataset.py  # builds data/urls.csv (12,000 labelled URLs)
│   └── urls.csv             # dataset (url,label)   0 = legitimate, 1 = malicious
├── src/
│   ├── features.py          # URL -> 31 numeric features  + explanations
│   ├── train.py             # SML pipeline: split, cross-validate, compare, save
│   └── predict.py           # load model, classify, risk level
├── models/model.joblib      # trained model
├── reports/                 # metrics.json, confusion_matrix.png, roc_curve.png, feature_importance.png
├── templates/index.html     # web page
├── static/style.css
└── tests/test_features.py   # 15 unit tests
```

## 4. How it works (for your viva)

**Problem type:** binary classification (supervised learning). Input = URL, output = 0 (legitimate) / 1 (malicious).

**Pipeline**

1. **Dataset** - labelled URLs in `data/urls.csv` (6,000 legitimate + 6,000 malicious, duplicates removed).
2. **Feature extraction** - each URL becomes 31 numbers, for example:
   * length features: URL, host, path, query length
   * character counts: dots, hyphens, digits, `@`, `%xx` encodings, special characters
   * host features: IP address instead of a name, number of subdomains, suspicious TLD (`.xyz`, `.top`, ...), punycode, port, entropy (random-looking names)
   * semantic features: sensitive words (`login`, `verify`, `secure` ...), **brand mismatch** (e.g. `paypal` appears but the real domain is something else), URL shortener, executable file (`.exe`, `.zip`)
3. **Split** - 80 % train / 20 % test, stratified so both classes keep the same ratio.
4. **Model selection** - 4 algorithms are compared with 5-fold cross-validation **on training data only**; the winner (highest F1) is then scored once on the untouched test set. This avoids "peeking" at the test data.
5. **Evaluation** - accuracy, precision, recall, F1, ROC-AUC, confusion matrix.
6. **Explainability** - besides the probability, the engine lists the human-readable red flags found in the URL.

**Results (test set, 2,400 URLs):**

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.951 | 0.951 | 0.942 | 0.961 | 0.951 | 0.993 |
| Decision Tree | 0.963 | 0.962 | 0.964 | 0.959 | 0.962 | 0.986 |
| **Random Forest** | **0.972** | **0.973** | **0.969** | **0.977** | **0.973** | **0.998** |
| Gradient Boosting | 0.969 | 0.967 | 0.961 | 0.973 | 0.967 | 0.998 |

Why Random Forest wins: it combines many decision trees, handles mixed numeric/binary features without scaling,
captures non-linear rules like "suspicious TLD AND brand mismatch", and is less prone to over-fitting than a single tree.

## 5. IMPORTANT: about the dataset (be honest in your report)

The included `data/urls.csv` is **synthetic** - generated by `data/generate_dataset.py` from many realistic
phishing and legitimate URL patterns (typosquatting, IP hosts, `@` tricks, brand-in-subdomain, shorteners,
free-hosting abuse, malware downloads, plus legitimate login pages, tracking links and downloads).
It lets the project run offline, but the accuracy above reflects *this* dataset. On real-world URLs the score
will be lower, so for a stronger report, train on a real dataset too:

1. Download one, for example:
   * Kaggle - "Malicious URLs dataset" (columns `url`, `type`: benign / phishing / malware / defacement)
   * PhishTank / OpenPhish (phishing URLs) combined with a list of popular legitimate sites
2. Make a CSV with a `url` column and a label column (`label` or `type`). Words like `benign`, `phishing`, `malware`, `malicious`, `defacement` and numbers 0/1 are understood.
3. Run `python main.py train --data your_file.csv`.

## 6. Limitations

* Only the URL text is analysed - no page content, no WHOIS domain age, no live blacklist lookup.
* Brand-impersonation detection uses a fixed list of 26 brand names.
* Shortened links (bit.ly, tinyurl ...) are usually flagged as risky, because the real destination is hidden and cannot be checked from the text alone.
* A "SAFE" verdict is not a guarantee. Always stay careful with unknown links.
* New phishing tricks that were not in the training data may be missed - retrain regularly.

## 7. Ideas for extension

* Add live features: domain age (WHOIS), SSL certificate details, Google Safe Browsing API.
* Add character n-gram (TF-IDF) features or a deep-learning model.
* Build a browser extension that calls `/api/predict`.

## 8. Ethical note

This project is for defensive security learning only. It detects malicious links; it does not create them.
