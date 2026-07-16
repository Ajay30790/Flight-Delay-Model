"""
Flight Delay Prediction API
----------------------------
Serves the XGBoost model trained in flight_delay_ML_project.ipynb.

Requires these files (produced by the notebook's "Deployment" section)
to be in the same directory as this script:
  - flight_delay_xgb_model.pkl
  - feature_columns.json
  - categorical_columns.json

Run locally:
    pip install -r requirements.txt
    python app.py

Then POST to http://localhost:5000/predict, e.g.:
    curl -X POST http://localhost:5000/predict \
      -H "Content-Type: application/json" \
      -d '{"DayOfWeek": 3, "Date": "15-07-2026", "DepTime": 1830,
           "Airline": "DL", "Origin": "ATL", "Dest": "JFK"}'
"""

import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify

MODEL_PATH = "flight_delay_xgb_model.pkl"
FEATURE_COLUMNS_PATH = "feature_columns.json"
CATEGORICAL_COLUMNS_PATH = "categorical_columns.json"
RAW_INPUT_COLUMNS = ["DayOfWeek", "Date", "DepTime", "Airline", "Origin", "Dest"]

app = Flask(__name__)

# Load model + artifacts once at startup, not per-request
model = joblib.load(MODEL_PATH)
with open(FEATURE_COLUMNS_PATH) as f:
    FEATURE_COLUMNS = json.load(f)
with open(CATEGORICAL_COLUMNS_PATH) as f:
    CATEGORICAL_COLUMNS = json.load(f)


def preprocess_for_inference(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the exact preprocessing pipeline used during training."""
    df = raw_df.copy()

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day
    df = df.drop(columns=["Date"])

    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    df_encoded = df_encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    return df_encoded


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)

    # Accept either a single flight (dict) or a batch (list of dicts)
    records = payload if isinstance(payload, list) else [payload]
    raw_df = pd.DataFrame.from_records(records)

    missing = set(RAW_INPUT_COLUMNS) - set(raw_df.columns)
    if missing:
        return jsonify({"error": f"Missing required fields: {sorted(missing)}"}), 400

    threshold = float(payload.get("threshold", 0.5)) if isinstance(payload, dict) else 0.5

    try:
        X_new = preprocess_for_inference(raw_df[RAW_INPUT_COLUMNS])
        proba = model.predict_proba(X_new)[:, 1]
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    predictions = [
        {
            "delay_probability": round(float(p), 4),
            "is_delayed_60+_predicted": int(p >= threshold),
        }
        for p in proba
    ]

    return jsonify(predictions if isinstance(payload, list) else predictions[0])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
