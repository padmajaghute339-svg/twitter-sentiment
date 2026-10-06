"""Flask web app: live sentiment predictor + results dashboard.
Run:  python app.py   ->  http://127.0.0.1:5000
"""
import json, os
import numpy as np
import joblib
from flask import Flask, jsonify, render_template, request
from preprocess import clean_text

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "outputs", "results.json")
MODEL_PATH = os.path.join(BASE, "models", "best_model.joblib")

app = Flask(__name__)
_model = None


def get_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/results")
def results():
    if not os.path.exists(RESULTS):
        return jsonify(error="results.json not found. Run train.py first."), 404
    with open(RESULTS) as f:
        return jsonify(json.load(f))


@app.post("/api/predict")
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Please enter some text."), 400
    model = get_model()
    if model is None:
        return jsonify(error="No trained model found. Run train.py first."), 503
    cleaned = clean_text(text)
    if not cleaned:
        return jsonify(error="Nothing left to analyze after cleaning the text."), 422
    if hasattr(model, "predict_proba"):
        p_pos = float(model.predict_proba([cleaned])[0][1])
    else:  # LinearSVC: squash the margin into a pseudo-probability
        p_pos = float(1 / (1 + np.exp(-model.decision_function([cleaned])[0])))
    label = "positive" if p_pos >= 0.5 else "negative"
    return jsonify(label=label, confidence=max(p_pos, 1 - p_pos), cleaned=cleaned)


if __name__ == "__main__":
    app.run(debug=True)
