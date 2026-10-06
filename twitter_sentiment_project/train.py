"""
Twitter Sentiment Analysis (Sentiment140)
-----------------------------------------
Pipeline: load -> clean -> explore -> TF-IDF -> train/compare models
          -> evaluate -> save best model -> predict on new text.

Usage:
  python train.py --data training.1600000.processed.noemoticon.csv --sample 200000
  python train.py --demo                # tiny synthetic data, to test the pipeline
  python train.py --predict "I love this phone!"
"""
import argparse, re, os, sys, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

OUT = "outputs"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
COLS = ["target", "id", "date", "flag", "user", "text"]

# ---------- 1. Load ----------
def load_data(path, sample=None, seed=42):
    df = pd.read_csv(path, encoding="latin-1", names=COLS)
    df = df[["target", "text"]]
    df["label"] = df["target"].map({0: 0, 4: 1})      # 0 = negative, 1 = positive
    df = df.dropna(subset=["label"]).drop(columns="target")
    df["label"] = df["label"].astype(int)
    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed).reset_index(drop=True)
    return df


def demo_data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos = ["i love this", "so happy today", "great day with friends", "amazing food @bob",
           "best movie ever", "thanks so much :)", "feeling awesome", "this is wonderful"]
    neg = ["i hate this", "so sad today", "terrible day at work", "awful service @bob",
           "worst movie ever", "this sucks :(", "feeling horrible", "this is not good"]
    extra = ["http://t.co/abc", "#monday", "lol", "omg", "today", "again", ""]
    rows = []
    for _ in range(n):
        y = int(rng.integers(0, 2))
        base = rng.choice(pos if y else neg)
        rows.append((y, f"{base} {rng.choice(extra)}".strip()))
    return pd.DataFrame(rows, columns=["label", "text"])


# ---------- 3. Explore ----------
def explore(df):
    os.makedirs(OUT, exist_ok=True)
    print("\n[EDA] Class distribution:\n", df["label"].value_counts().rename({0: "negative", 1: "positive"}))
    df = df.assign(length=df["clean"].str.split().str.len())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab = df["label"].map({0: "negative", 1: "positive"})
    sns.countplot(x=lab, hue=lab, ax=ax[0], palette=["#d9534f", "#5cb85c"], legend=False)
    ax[0].set_title("Class distribution")
    sns.histplot(data=df, x="length", hue=lab,
                 bins=30, ax=ax[1], palette=["#d9534f", "#5cb85c"])
    ax[1].set_title("Cleaned tweet length (words)")
    plt.tight_layout(); plt.savefig(f"{OUT}/eda.png", dpi=150); plt.close()

    try:
        from wordcloud import WordCloud
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        for i, (lab, name) in enumerate([(1, "Positive"), (0, "Negative")]):
            txt = " ".join(df.loc[df.label == lab, "clean"])
            if txt.strip():
                ax[i].imshow(WordCloud(width=700, height=450, background_color="white").generate(txt))
            ax[i].set_title(f"{name} tweets"); ax[i].axis("off")
        plt.tight_layout(); plt.savefig(f"{OUT}/wordclouds.png", dpi=150); plt.close()
    except ImportError:
        print("wordcloud not installed, skipping word clouds")


def top_features(model, k=15):
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return [], []
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_.ravel()
    idx = np.argsort(coef)
    print("\nMost NEGATIVE words:", ", ".join(names[idx[:k]]))
    print("Most POSITIVE words:", ", ".join(names[idx[-k:][::-1]]))
    return ([[names[i], float(coef[i])] for i in idx[-k:][::-1]],
            [[names[i], float(coef[i])] for i in idx[:k]])


# ---------- 4. Train & evaluate ----------
def build(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000, sublinear_tf=True)),
        ("clf", clf)])


def train_and_compare(df):
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.0),
        "Linear SVM": LinearSVC(C=0.5),
        "Naive Bayes": MultinomialNB(alpha=0.5),
    }
    results, fitted = {}, {}
    for name, clf in models.items():
        m = build(clf).fit(X_tr, y_tr)
        pred = m.predict(X_te)
        results[name] = dict(accuracy=accuracy_score(y_te, pred), f1=f1_score(y_te, pred))
        fitted[name] = (m, pred)
        print(f"{name:22s} acc={results[name]['accuracy']:.4f}  f1={results[name]['f1']:.4f}")

    best = max(results, key=lambda k: results[k]["f1"])
    model, pred = fitted[best]
    print(f"\nBest model: {best}\n")
    print(classification_report(y_te, pred, target_names=["negative", "positive"]))

    cm = confusion_matrix(y_te, pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
    plt.title(f"Confusion matrix - {best}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150); plt.close()

    pd.DataFrame(results).T.round(4).to_csv(f"{OUT}/model_comparison.csv")
    top_pos, top_neg = top_features(model)
    rep = classification_report(y_te, pred, target_names=["negative", "positive"], output_dict=True)
    json.dump({
        "n_tweets": int(len(df)),
        "class_counts": {"negative": int((df.label == 0).sum()), "positive": int((df.label == 1).sum())},
        "best_model": best,
        "models": {k: {m: float(v) for m, v in r.items()} for k, r in results.items()},
        "confusion": cm.tolist(),
        "report": {c: {m: float(rep[c][m]) for m in ("precision", "recall", "f1-score", "support")}
                   for c in ("negative", "positive")},
        "top_positive": top_pos, "top_negative": top_neg,
    }, open(f"{OUT}/results.json", "w"), indent=2)
    print(f"Saved dashboard data -> {OUT}/results.json")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(model.named_steps["tfidf"], os.path.join(MODEL_DIR, "vectorizer.pkl"))
    joblib.dump(model.named_steps["clf"], os.path.join(MODEL_DIR, "model.pkl"))
    print(f"\nSaved model -> {MODEL_PATH}")


# ---------- 5. Predict ----------
def predict(texts):
    if not os.path.exists(MODEL_PATH):
        sys.exit("No trained model found. Run training first.")
    model = joblib.load(MODEL_PATH)
    cleaned = [clean_text(t) for t in texts]
    pred = model.predict(cleaned)
    for t, p in zip(texts, pred):
        print(f"[{'POSITIVE' if p == 1 else 'NEGATIVE'}] {t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to Sentiment140 CSV")
    ap.add_argument("--sample", type=int, default=200_000, help="rows to use (0 = all 1.6M)")
    ap.add_argument("--demo", action="store_true", help="use tiny synthetic data")
    ap.add_argument("--predict", nargs="+", help="classify text(s) with the saved model")
    a = ap.parse_args()

    if a.predict:
        return predict(a.predict)

    os.makedirs(OUT, exist_ok=True)
    if a.demo:
        df = demo_data()
    elif a.data:
        df = load_data(a.data, a.sample or None)
    else:
        sys.exit("Provide --data <csv> or --demo")

    print(f"Loaded {len(df):,} tweets. Cleaning...")
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len() > 0].reset_index(drop=True)
    explore(df)
    train_and_compare(df)


if __name__ == "__main__":
    main()
