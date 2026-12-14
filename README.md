# SentimentLens — Twitter Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP_TF--IDF-2C7BB6?style=flat-square&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_Dashboard-000000?style=flat-square&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0F766E?style=flat-square)

**SentimentLens** is an end-to-end NLP sentiment classification platform trained on the **Sentiment140** Twitter dataset (**198,977 balanced tweets**), featuring negation-preserving text preprocessing, multi-model TF-IDF benchmarking, an interactive Flask dashboard with live `/api/predict` inference, and an offline standalone HTML dashboard.

**Live Application:** [SentimentLens on Vercel](https://twitter-sentiment.vercel.app)

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Sentiment140 Tweets\n(198,977 Balanced Samples)"] --> B["Negation-Safe Cleaning\n(preprocess.py)"]
    B --> C["TF-IDF Vectorizer\n(1-2 N-grams)"]
    C --> D["Model Benchmark\n(Logistic Regression | Linear SVM | Naive Bayes)"]
    D --> E["Champion Artifact\n(models/best_model.joblib + outputs/results.json)"]
    E --> F["Flask Web App & /api/predict\n(app.py)"]
```

---

## Key Engineering Highlights

- **Negation-Preserving Preprocessing:** Custom tweet cleaner ([`preprocess.py`](twitter_sentiment_project/preprocess.py)) strips URLs and `@mentions`, normalizes repeated characters and emoticons, and retains negation tokens (`"not"`, `"no"`) so sentiment-flipping phrases like *"not bad"* and *"no problem"* are classified accurately.
- **Model Benchmarking (`198,977` tweets: `99,589` positive / `99,388` negative):**

| Model | Accuracy | F1 Score |
| :--- | ---: | ---: |
| **Logistic Regression (Champion)** | **79.05%** | **0.7927** |
| Linear SVM (`LinearSVC`) | 78.40% | 0.7860 |
| Naive Bayes (`MultinomialNB`) | 77.22% | 0.7708 |

- **Interactive Dashboard & API:** Flask server ([`app.py`](twitter_sentiment_project/app.py)) serves evaluation metrics via `/api/results` and real-time tweet sentiment confidence scores via `POST /api/predict`.

---

## Visual Analytics

| Class Balance & Length EDA | Confusion Matrix |
| :---: | :---: |
| ![EDA](twitter_sentiment_project/outputs/eda.png) | ![Confusion Matrix](twitter_sentiment_project/outputs/confusion_matrix.png) |

| Positive & Negative Word Clouds |
| :---: |
| ![Word Clouds](twitter_sentiment_project/outputs/wordclouds.png) |

---

## Repository Structure

```text
twitter-sentiment/
├── twitter_sentiment_project/
│   ├── models/                   # Serialized vectorizer.pkl, model.pkl & best_model.joblib
│   ├── outputs/                  # results.json, model_comparison.csv & PNG plots
│   ├── standalone/
│   │   └── dashboard.html        # Offline results viewer
│   ├── static/                   # CSS, JS & logo assets
│   ├── templates/
│   │   └── index.html            # Flask web UI
│   ├── app.py                    # Flask API & dashboard server
│   ├── preprocess.py             # Negation-aware tweet cleaner
│   ├── train.py                  # Training, evaluation & CLI prediction pipeline
│   ├── requirements.txt
│   └── README.md
└── LICENSE
```

---

## Getting Started

```bash
git clone https://github.com/padmajaghute339-svg/twitter-sentiment.git
cd twitter-sentiment/twitter_sentiment_project

pip install -r requirements.txt
```

### Launch the Web App (Pre-trained Model Included)

```bash
python app.py
# Open http://127.0.0.1:5000
```

### Retrain on Full Sentiment140 Dataset

1. Download `training.1600000.processed.noemoticon.csv` from [Kaggle Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) into `twitter_sentiment_project/`.
2. Run training (e.g., 200k sample or `--sample 0` for all 1.6M tweets):

```bash
python train.py --data training.1600000.processed.noemoticon.csv --sample 200000
```

Or test quickly with synthetic demo data or CLI inference:

```bash
python train.py --demo
python train.py --predict "I love this phone!"
```

---

## License

This project is licensed under the [MIT License](LICENSE).
