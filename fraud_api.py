# fraud_api.py — REST API for the saved Fraud Detection H2O model
# Exposes: GET /health, POST /predict (single), POST /predict/batch

import os
import glob
from contextlib import asynccontextmanager
from typing import Optional

import h2o
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# CONFIG — change MODEL_DIR if your model is stored elsewhere
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "outputs", "model")

# Columns that were dropped before training; must be absent from prediction input
COLUMNS_TO_DROP = ["transaction_id", "account_id", "card_id", "merchant_id", "timestamp", "label"]

# Module-level model handle — populated once at startup
_model = None


# ---------------------------------------------------------------------------
# STARTUP / SHUTDOWN
# ---------------------------------------------------------------------------
def _find_model_path(model_dir: str) -> str:
    """Return the path to the first model binary found in model_dir."""
    # H2O saves models as plain files (no extension) inside the directory
    candidates = [
        p for p in glob.glob(os.path.join(model_dir, "*"))
        if os.path.isfile(p)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No model file found in '{model_dir}'. "
            "Run fraud_detection_simple.py first to train and save the model."
        )
    # If several versions exist, pick the newest by modification time
    return max(candidates, key=os.path.getmtime)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load H2O + model before the first request; shut H2O down on exit."""
    global _model
    h2o.init(verbose=False)
    model_path = _find_model_path(MODEL_DIR)
    _model = h2o.load_model(model_path)
    print(f"[startup] Model loaded: {os.path.basename(model_path)}")
    yield
    h2o.cluster().shutdown()
    print("[shutdown] H2O cluster stopped.")


# ---------------------------------------------------------------------------
# APP
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Predicts whether a financial transaction is fraudulent using a "
        "trained H2O GBM model. Submit one or many transactions and receive "
        "a fraud probability and binary flag in return."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    """All numeric and categorical features that the model was trained on.
    ID columns (transaction_id, account_id, etc.) are intentionally excluded."""

    amount_usd: float = Field(..., description="Transaction amount in USD")
    merchant_category: str = Field(..., description="MCC / merchant category code")
    merchant_country: str = Field(..., description="ISO country code of merchant")
    card_present: int = Field(..., description="1 = physical card used, 0 = card-not-present")
    is_international: int = Field(..., description="1 = cross-border transaction")
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour the transaction occurred (0–23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon … 6=Sun)")
    is_weekend: int = Field(..., description="1 = transaction on Sat/Sun")
    distance_from_home_km: float = Field(..., description="Distance from cardholder's home (km)")
    velocity_last_1h: int = Field(..., description="Number of transactions in the past hour")
    velocity_last_24h: int = Field(..., description="Number of transactions in the past 24 hours")
    avg_transaction_amt: float = Field(..., description="Historical average transaction amount for this card")
    amt_deviation: float = Field(..., description="How far this transaction is from the cardholder's average (zscore / raw)")

    # Optional fields — filled with 0 / 'unknown' if absent, matching training preprocessing
    failed_attempts_last_24h: Optional[int] = Field(0, description="Failed auth attempts in last 24 h")
    is_new_merchant: Optional[int] = Field(0, description="1 = cardholder has never used this merchant before")
    device_type: Optional[str] = Field("unknown", description="Device used (mobile / web / pos / unknown)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "amount_usd": 245.50,
                "merchant_category": "grocery",
                "merchant_country": "US",
                "card_present": 0,
                "is_international": 0,
                "hour_of_day": 2,
                "day_of_week": 6,
                "is_weekend": 1,
                "distance_from_home_km": 1200.0,
                "velocity_last_1h": 5,
                "velocity_last_24h": 12,
                "avg_transaction_amt": 55.0,
                "amt_deviation": 3.8,
                "failed_attempts_last_24h": 2,
                "is_new_merchant": 1,
                "device_type": "mobile",
            }
        }
    }


class PredictionResult(BaseModel):
    fraud_probability: float = Field(..., description="Model confidence that the transaction is fraudulent (0–1)")
    fraud_prediction: int = Field(..., description="1 = predicted FRAUD, 0 = predicted LEGIT")
    risk_label: str = Field(..., description="Human-readable risk tier: LOW / MEDIUM / HIGH")


class BatchPredictionResult(BaseModel):
    results: list[PredictionResult]
    total: int
    flagged_count: int


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _transaction_to_df(tx: Transaction) -> pd.DataFrame:
    """Convert a Transaction Pydantic object to a pandas DataFrame row."""
    row = tx.model_dump()
    # Drop any keys that were training-time columns we don't want to pass in
    for col in COLUMNS_TO_DROP:
        row.pop(col, None)
    return pd.DataFrame([row])


def _risk_label(probability: float) -> str:
    if probability >= 0.75:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def _predict_df(df: pd.DataFrame) -> list[PredictionResult]:
    """Run the H2O model over a DataFrame and return a list of PredictionResult."""
    h2o_frame = h2o.H2OFrame(df)
    preds = _model.predict(h2o_frame).as_data_frame()
    results = []
    for prob in preds["p1"].values:
        prob = float(prob)
        results.append(PredictionResult(
            fraud_probability=round(prob, 6),
            fraud_prediction=int(prob > 0.5),
            risk_label=_risk_label(prob),
        ))
    return results


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------
@app.get("/health", summary="Health check")
def health():
    """Returns 200 OK when the API is up and the model is loaded."""
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_id": _model.model_id if _model else None,
    }


@app.post("/predict", response_model=PredictionResult, summary="Predict single transaction")
def predict_single(transaction: Transaction):
    """
    Submit a single transaction and receive:
    - **fraud_probability** — model confidence score (0 = definitely legit, 1 = definitely fraud)
    - **fraud_prediction** — binary flag (1 = fraud, 0 = legit)
    - **risk_label** — LOW / MEDIUM / HIGH tier based on probability
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Retry in a moment.")
    df = _transaction_to_df(transaction)
    results = _predict_df(df)
    return results[0]


@app.post("/predict/batch", response_model=BatchPredictionResult, summary="Predict a batch of transactions")
def predict_batch(transactions: list[Transaction]):
    """
    Submit up to 1,000 transactions at once. Returns a result for each in the same order.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Retry in a moment.")
    if not transactions:
        raise HTTPException(status_code=422, detail="Provide at least one transaction.")
    if len(transactions) > 1000:
        raise HTTPException(status_code=422, detail="Batch size must be ≤ 1,000 transactions.")

    rows = pd.concat([_transaction_to_df(tx) for tx in transactions], ignore_index=True)
    results = _predict_df(rows)
    flagged = sum(r.fraud_prediction for r in results)
    return BatchPredictionResult(results=results, total=len(results), flagged_count=flagged)


# ---------------------------------------------------------------------------
# LOCAL DEV ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fraud_api:app", host="0.0.0.0", port=8000, reload=False)
