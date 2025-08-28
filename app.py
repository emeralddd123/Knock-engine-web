from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
from typing import Dict

app = Flask(__name__, template_folder="templates")

# --- Model & scaler paths (place these joblib files next to app.py) ---
MODEL_FILENAME = "knock_regressor_v2.joblib"
SCALER_FILENAME = "knock_input_scaler_v2.joblib"
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)
SCALER_PATH = os.path.join(BASE_DIR, SCALER_FILENAME)

# --- Input feature order used by the model ---
input_features = [
    "equivalence_ratio",
    "air_inlet_mass_flow_rate",
    "fuel_inlet_mass_flow_rate",
]

# --- Default thresholds for classification (you can tweak these) ---
RISK_THRESHOLDS = {
    "no_risk": 0.10,
    "low_risk": 0.40,
    "medium_risk": 0.75,
}

# --- Try loading model & scaler at startup (fall back to lazy load) ---
_model = None
_scaler = None

def load_model_and_scaler():
    global _model, _scaler
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    if _scaler is None:
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
        _scaler = joblib.load(SCALER_PATH)
    return _model, _scaler

# --- Rule-based classifier ---
def classify_knock_risk(probability: float, thresholds: Dict[str, float]) -> str:
    if probability <= thresholds["no_risk"]:
        return "No Risk"
    elif probability <= thresholds["low_risk"]:
        return "Low Risk"
    elif probability <= thresholds["medium_risk"]:
        return "Medium Risk"
    else:
        return "High Risk"

# --- Unified prediction with rule override ---
def get_knock_risk_assessment(input_data: dict, thresholds: dict = RISK_THRESHOLDS) -> dict:
    """
    Returns {'probability': float, 'risk': str, 'source': str}
    Applies rule-based override: equivalence_ratio > 2.0 => guaranteed High Risk
    Otherwise uses scaler + model prediction.
    """
    # Rule-based override
    try:
        eq_ratio = float(input_data.get("equivalence_ratio", 0.0))
    except Exception:
        eq_ratio = 0.0

    if eq_ratio > 2.0:
        return {
            "probability": 1.0,
            "risk": "High Risk",
            "source": "Rule-based Override (Equivalence Ratio > 2.0)",
        }

    # AI model path
    model, scl = load_model_and_scaler()

    # Create DataFrame in correct column order
    df = pd.DataFrame([input_data])[input_features]
    X = scl.transform(df)  # scaler must match model
    pred = model.predict(X)[0]

    # Ensure we have a float between 0 and 1 (if model predicts probability)
    try:
        pred_val = float(pred)
    except Exception:
        pred_val = float(np.asarray(pred).item())

    risk_category = classify_knock_risk(pred_val, thresholds)

    return {
        "probability": pred_val,
        "risk": risk_category,
        "source": "AI Model Prediction",
    }

# ------------------ Flask routes ------------------ #
@app.route("/", methods=["GET"])
def home():
    # Provide default example values
    example = {
        "equivalence_ratio": 1.36,
        "air_inlet_mass_flow_rate": 0.015,
        "fuel_inlet_mass_flow_rate": 0.030,
    }
    return render_template("index.html", example=example)

@app.route("/predict", methods=["POST"])
def predict_page():
    # Read form inputs (individual fields)
    try:
        input_data = {
            "equivalence_ratio": float(request.form.get("equivalence_ratio", "").strip()),
            "air_inlet_mass_flow_rate": float(request.form.get("air_inlet_mass_flow_rate", "").strip()),
            "fuel_inlet_mass_flow_rate": float(request.form.get("fuel_inlet_mass_flow_rate", "").strip()),
        }
    except Exception as e:
        return render_template("index.html", error=f"Invalid input: {e}", prev=request.form)

    try:
        result = get_knock_risk_assessment(input_data, RISK_THRESHOLDS)
        return render_template("result.html", input_data=input_data, result=result)
    except FileNotFoundError as fe:
        return render_template("index.html", error=str(fe), prev=request.form)
    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {e}", prev=request.form)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Accepts JSON of form either:
      {"input": {"equivalence_ratio":..., "air_inlet_mass_flow_rate":..., "fuel_inlet_mass_flow_rate":...}}
    OR
      {"features": [eq_ratio, air_flow, fuel_flow]}  # must follow input_features order
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Missing JSON body"}), 400

    # Option A: dict under "input"
    if isinstance(data.get("input"), dict):
        input_data = data["input"]
    # Option B: list under "features"
    elif isinstance(data.get("features"), list):
        feats = data["features"]
        if len(feats) != len(input_features):
            return jsonify({"error": f"'features' length must be {len(input_features)}"}), 400
        input_data = dict(zip(input_features, feats))
    else:
        return jsonify({"error": "JSON must include 'input' (dict) or 'features' (list)"}), 400

    try:
        # coerce to floats
        for k in list(input_data.keys()):
            input_data[k] = float(input_data[k])
    except Exception as e:
        return jsonify({"error": f"Invalid feature values: {e}"}), 400

    try:
        result = get_knock_risk_assessment(input_data, RISK_THRESHOLDS)
        return jsonify(result)
    except FileNotFoundError as fe:
        return jsonify({"error": str(fe)}), 500
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500

if __name__ == "__main__":
    # For local testing only. Use gunicorn in production.
    app.run(host="0.0.0.0", port=8080, debug=True)
