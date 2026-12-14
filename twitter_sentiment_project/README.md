# SentimentLens — Twitter Sentiment Analysis

End-to-end NLP project: train a sentiment classifier on Twitter data (Sentiment140), then explore evaluation results in a Flask web dashboard with a live tweet predictor.

## Project Structure

```text
├── app.py                        # Flask web app (dashboard + /api/predict)
├── train.py                      # Training & evaluation pipeline (3 models compared)
├── preprocess.py                 # Tweet cleaning with negation-safe stopwords
├── templates/index.html
├── static/css/style.css          # Frontend styles, scripts & logo
├── models/                       # vectorizer.pkl, model.pkl, best_model.joblib
├── outputs/                      # results.json, model_comparison.csv & charts
└── standalone/dashboard.html     # Offline dashboard loading outputs/results.json
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download Sentiment140 from Kaggle:
#    https://www.kaggle.com/datasets/kazanova/sentiment140
#    Place training.1600000.processed.noemoticon.csv in this folder.

# 2. Train (200k tweets ≈ 1–2 min; use --sample 0 for all 1.6M)
python train.py --data training.1600000.processed.noemoticon.csv --sample 200000

# 3. Launch the web app
python app.py        # Open http://127.0.0.1:5000
```

No dataset yet? `python train.py --demo` trains on tiny synthetic data so you can preview the workflow.

CLI prediction: `python train.py --predict "I love this phone!"`

## Pipeline

Load → clean (URLs, `@mentions`, emoticons, repeated letters, negation-safe stopwords) → EDA charts → TF-IDF (1–2 grams) → Logistic Regression / Linear SVM / Naive Bayes → select best by F1 → confusion matrix, top words, `results.json` → saved model.

## Notes

- Without `outputs/results.json`, the dashboard displays sample placeholder metrics.
- Typical accuracy on Sentiment140 with linear TF-IDF models is ~77–82% due to noisy emoticon-derived labels.
- Preprocessing preserves negations (`"not"`, `"no"`) because they flip sentence polarity.
