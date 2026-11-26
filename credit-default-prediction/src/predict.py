
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_xgboost_pipeline.joblib"

THRESHOLD = 0.55

EDUCATION_MAPPING = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 0,
    6: 0,
}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


model = load_model()


def predict_default(customer_data: dict) -> dict:
    """Predict default probability for one customer."""

    input_df = pd.DataFrame([customer_data])

    if "education" not in input_df.columns:
        raise ValueError("Missing required feature: education")

    input_df["education"] = input_df["education"].map(
        EDUCATION_MAPPING
    )

    if input_df["education"].isna().any():
        raise ValueError("Invalid education category. Use values 0–6.")

    probability = float(model.predict_proba(input_df)[0, 1])

    prediction = int(probability >= THRESHOLD)

    return {
        "default_probability": probability,
        "prediction": prediction,
        "result": "Likely to default" if prediction == 1
                  else "Unlikely to default",
        "threshold": THRESHOLD,
    }
