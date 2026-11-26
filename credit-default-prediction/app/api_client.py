"""HTTP client and payload helpers for the Credit Default Prediction API.

This module contains no Streamlit code so it can be unit-tested on its own.
All predictions are made by the FastAPI backend; nothing here loads a model.
"""

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_TIMEOUT = (3.0, 3.0)  # (connect, read) seconds
PREDICT_TIMEOUT = (3.0, 20.0)

# (key suffix, display name), most recent month first.
MONTHS: tuple[tuple[str, str], ...] = (
    ("sep", "September"),
    ("aug", "August"),
    ("jul", "July"),
    ("jun", "June"),
    ("may", "May"),
    ("apr", "April"),
)

CUSTOMER_FIELDS = ("credit_limit", "gender", "education", "marital_status", "age")
REPAYMENT_FIELDS = tuple(f"repayment_status_{m}" for m, _ in MONTHS)
BILL_FIELDS = tuple(f"bill_amount_{m}" for m, _ in MONTHS)
PAYMENT_FIELDS = tuple(f"payment_amount_{m}" for m, _ in MONTHS)
FEATURE_NAMES = CUSTOMER_FIELDS + REPAYMENT_FIELDS + BILL_FIELDS + PAYMENT_FIELDS  # 23 fields

_INT_FIELDS = {"gender", "education", "marital_status", "age", *REPAYMENT_FIELDS}


class ApiError(Exception):
    """A failure talking to the backend, with a message safe to show to users."""


@dataclass(frozen=True)
class HealthStatus:
    reachable: bool
    model_loaded: bool


@dataclass(frozen=True)
class PredictionResult:
    default_probability: float
    prediction: int
    result: str
    threshold: float


def build_payload(values: Mapping[str, Any]) -> dict[str, Any]:
    """Build the JSON body for POST /predict with correctly typed values."""
    payload: dict[str, Any] = {}
    for name in FEATURE_NAMES:
        if name not in values or values[name] is None:
            continue
        payload[name] = int(values[name]) if name in _INT_FIELDS else float(values[name])
    return payload


def validate_payload(payload: Mapping[str, Any]) -> list[str]:
    """Client-side checks mirroring the backend rules. Returns readable errors."""
    errors = [f"Missing value: {n.replace('_', ' ')}" for n in FEATURE_NAMES if n not in payload]
    if errors:
        return errors

    for name in FEATURE_NAMES:
        if not math.isfinite(payload[name]):
            errors.append(f"{name.replace('_', ' ').capitalize()} must be a finite number.")
    ranges = {"gender": (1, 2), "education": (0, 6), "marital_status": (1, 3)}
    ranges.update({f: (-2, 8) for f in REPAYMENT_FIELDS})
    for name, (low, high) in ranges.items():
        if not low <= payload[name] <= high:
            errors.append(f"{name.replace('_', ' ').capitalize()} must be between {low} and {high}.")
    if payload["credit_limit"] <= 0:
        errors.append("Credit limit must be greater than 0.")
    if payload["age"] <= 0:
        errors.append("Age must be greater than 0.")
    return errors


def fetch_health(base_url: str = API_BASE_URL) -> HealthStatus:
    """Check the backend. Never raises: failures map to an 'unreachable' status."""
    try:
        resp = requests.get(f"{base_url}/health", timeout=HEALTH_TIMEOUT)
    except requests.RequestException:
        return HealthStatus(reachable=False, model_loaded=False)
    try:
        loaded = bool(resp.json().get("model_loaded", False))
    except ValueError:
        loaded = False
    return HealthStatus(reachable=True, model_loaded=loaded and resp.status_code == 200)


def _format_validation_errors(detail: Any) -> str:
    """Turn the backend's 422 detail list into a short readable message."""
    if not isinstance(detail, list):
        return "The backend rejected the input."
    parts = []
    for err in detail[:5]:
        loc = [p for p in err.get("loc", []) if p != "body"]
        field = " ".join(str(p).replace("_", " ") for p in loc) or "input"
        parts.append(f"{field}: {err.get('msg', 'invalid value')}")
    return "The backend rejected the input — " + "; ".join(parts)


def predict(payload: Mapping[str, Any], base_url: str = API_BASE_URL) -> PredictionResult:
    """POST the payload to /predict and return the parsed result.

    Raises:
        ApiError: with a user-friendly message for any failure.
    """
    try:
        resp = requests.post(f"{base_url}/predict", json=dict(payload), timeout=PREDICT_TIMEOUT)
    except requests.ConnectionError:
        raise ApiError(
            f"Cannot reach the prediction backend at {base_url}. "
            "Make sure it is running: `uvicorn api.main:app --reload`."
        )
    except requests.Timeout:
        raise ApiError("The backend took too long to respond. Please try again.")
    except requests.RequestException:
        raise ApiError("Unexpected network error while contacting the backend.")

    if resp.status_code == 422:
        try:
            detail = resp.json().get("detail")
        except ValueError:
            detail = None
        raise ApiError(_format_validation_errors(detail))
    if resp.status_code == 503:
        raise ApiError("The backend is running but the model is not available. Check the backend logs.")
    if resp.status_code != 200:
        raise ApiError(f"The backend returned an unexpected error (HTTP {resp.status_code}).")

    try:
        data = resp.json()
        return PredictionResult(
            default_probability=float(data["default_probability"]),
            prediction=int(data["prediction"]),
            result=str(data["result"]),
            threshold=float(data["threshold"]),
        )
    except (ValueError, KeyError, TypeError):
        raise ApiError("The backend returned a response in an unexpected format.")