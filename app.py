"""Flask backend for the Spam Email Classifier."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from train_model import transform_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"


def _load_artifact(path: Path) -> Any:
    """Load a pickled artifact from disk."""
    with path.open("rb") as artifact_file:
        return pickle.load(artifact_file)


def _get_top_triggers(vector: Any, feature_names: Any, top_n: int = 3) -> list[str]:
    """Return up to top_n feature words with the highest TF-IDF weights."""
    row = vector.getrow(0)
    if row.nnz == 0:
        return []
    ranked = sorted(
        zip(row.indices, row.data),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [str(feature_names[idx]) for idx, _ in ranked[:top_n]]


model = _load_artifact(MODEL_PATH)
vectorizer = _load_artifact(VECTORIZER_PATH)
feature_names = vectorizer.get_feature_names_out()

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the main web UI."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict() -> tuple[Any, int] | Any:
    """Classify email_text as Spam or Not Spam and return confidence and top triggers."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    email_text = payload.get("email_text")
    if not isinstance(email_text, str) or not email_text.strip():
        return jsonify({"error": "email_text must be a non-empty string."}), 400

    processed_text = transform_text(email_text)
    features = vectorizer.transform([processed_text])

    pred_label = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    prediction = "Spam" if pred_label == 1 else "Not Spam"
    confidence = round(float(probabilities[pred_label]) * 100, 2)
    top_triggers = _get_top_triggers(features, feature_names, top_n=3)

    return jsonify(
        {
            "prediction": prediction,
            "confidence": confidence,
            "top_triggers": top_triggers,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
