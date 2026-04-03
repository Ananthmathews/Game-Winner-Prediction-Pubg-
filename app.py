from typing import Any, Dict, List

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="PUBG Winner Prediction API")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_pipeline.joblib"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"


class PredictRequest(BaseModel):
    rows: List[Dict[str, Any]]


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Train in the notebook first."
        )
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature columns file not found at {FEATURES_PATH}. Train in the notebook first."
        )

    pipeline = joblib.load(MODEL_PATH)
    feature_columns = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    return pipeline, feature_columns


PIPELINE, FEATURE_COLUMNS = load_artifacts()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame(req.rows)

    # Align incoming columns to what the model was trained with.
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[FEATURE_COLUMNS]

    preds = PIPELINE.predict(df).astype(float).tolist()
    return {"predictions_winPlacePerc": preds}

