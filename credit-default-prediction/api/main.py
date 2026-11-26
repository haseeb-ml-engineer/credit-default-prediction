"""FastAPI backend for the Credit Card Default Prediction System.

Run from the project root:  uvicorn api.main:app --reload

All prediction logic lives in ``src.predict.predict_default``; this module only
validates input, calls it, and shapes the HTTP response.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import (
    EXAMPLE_CUSTOMER,
    BatchRequest,
    BatchResponse,
    CustomerData,
    HealthResponse,
    PredictionResponse,
    WelcomeResponse,
)

logger = logging.getLogger("credit_api")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "final_xgboost_pipeline.joblib"

Predictor = Callable[[dict[str, Any]], dict[str, Any]]


def load_predictor() -> Predictor:
    """Verify the model artifact exists, import the predictor, and warm it up.

    Running one sample prediction at startup surfaces a broken or incompatible
    model immediately instead of on the first client request.

    Raises:
        FileNotFoundError: if the saved model file is missing.
        Exception: anything raised while importing or running the predictor.
    """
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Model artifact not found.")
    from src.predict import predict_default  # imported lazily so failures are catchable

    predict_default(dict(EXAMPLE_CUSTOMER))
    return predict_default


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; keep serving /health if loading fails."""
    app.state.predictor = None
    try:
        app.state.predictor = load_predictor()
        logger.info("Model loaded successfully.")
    except Exception:
        logger.exception("Model failed to load; /predict will return 503.")
    yield


app = FastAPI(
    title="Credit Card Default Prediction API",
    description=(
        "Predicts the probability that a credit card customer defaults next month. "
        "For educational and portfolio purposes only; not for real-world credit decisions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return concise 422 errors (field + message only).

    The default handler echoes the rejected input, which breaks JSON encoding
    for NaN/Infinity values and needlessly reflects client data.
    """
    errors = [
        {"loc": [str(part) for part in err["loc"]], "msg": err["msg"], "type": err["type"]}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


def get_predictor(request: Request) -> Predictor:
    """Dependency: return the loaded predictor or respond 503."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not available.")
    return predictor


def _predict_one(predictor: Predictor, customer: CustomerData) -> PredictionResponse:
    """Run one prediction, hiding internal errors from the client."""
    try:
        return PredictionResponse(**predictor(customer.model_dump()))
    except Exception:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")


@app.get("/", response_model=WelcomeResponse, tags=["General"])
def root() -> WelcomeResponse:
    """Welcome message."""
    return WelcomeResponse(
        message="Welcome to the Credit Card Default Prediction API.",
        docs="/docs",
        disclaimer="Educational/portfolio project; not for automated credit approval.",
    )


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health(request: Request, response: Response) -> HealthResponse:
    """Health check. Returns 503 when the model is not loaded."""
    loaded = getattr(request.app.state, "predictor", None) is not None
    if not loaded:
        response.status_code = 503
    return HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerData, predictor: Predictor = Depends(get_predictor)) -> PredictionResponse:
    """Predict default probability for a single customer."""
    return _predict_one(predictor, customer)


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
def predict_batch(batch: BatchRequest, predictor: Predictor = Depends(get_predictor)) -> BatchResponse:
    """Predict for 1-1000 customers; results keep the request order."""
    predictions = [_predict_one(predictor, c) for c in batch.customers]
    return BatchResponse(count=len(predictions), predictions=predictions)