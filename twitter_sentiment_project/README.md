# 📊 SentimentLens – Twitter Sentiment Analysis

End-to-end project: **train** a sentiment classifier on Twitter data (Sentiment140), then explore it in a
**web dashboard with a live tweet predictor**.

## Project structure
```
├── app.py              Flask web app (dashboard + /api/predict)
├── train.py            Training & evaluation pipeline (3 models compared)
├── preprocess.py       Tweet cleaning (your original clean_text, extended)
├── templates/index.html
├── static/css/style.css  static/js/app.js  static/images/logo.svg
├── models/             vectorizer.pkl, model.pkl, best_model.joblib (created by train.py)
├── outputs/            results.json + charts (created by train.py)
└── standalone/dashboard.html   offline dashboard, loads outputs/results.json
```

## Quick start
```bash
pip install -r requirements.txt

# 1. Get the data: https://www.kaggle.com/datasets/kazanova/sentiment140
#    put training.1600000.processed.noemoticon.csv in this folder

# 2. Train (200k tweets ≈ 1–2 min; use --sample 0 for all 1.6M)
python train.py --data training.1600000.processed.noemoticon.csv --sample 200000

# 3. Launch the web app
python app.py        # open http://127.0.0.1:5000
```
No dataset yet? `python train.py --demo` trains on tiny synthetic data so you can try the app
(its numbers are not meaningful).

CLI prediction: `python train.py --predict "I love this phone!"`

## Pipeline
Load → clean (URLs, @mentions, emoticons, repeated letters, negation-safe stopwords) → EDA charts →
TF-IDF (1–2 grams) → Logistic Regression / Linear SVM / Naive Bayes → best by F1 →
confusion matrix, top words, `results.json` → saved model.

## Notes
- Without `outputs/results.json` the dashboard shows clearly labeled **sample numbers**.
- Typical accuracy on Sentiment140 with these models is about 77–82% (labels come from emoticons, so they are noisy).
- Your original preprocessing removed negations ("not"); this version keeps them because they flip sentiment.
- Ideas: transformer model (twitter-roberta), neutral class, sentiment over time, Docker/Render deployment.
