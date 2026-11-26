"""Pydantic request/response schemas for the Credit Default Prediction API."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# Dollar-like amounts: any finite float (negative bills/credits are legitimate in the dataset).
Amount = Annotated[float, Field(allow_inf_nan=False)]
# Repayment status codes: -2 (no consumption) ... 8 (eight months delay).
RepaymentStatus = Annotated[int, Field(ge=-2, le=8, strict=True)]

EXAMPLE_CUSTOMER: dict = {
    "credit_limit": 20000,
    "gender": 2,
    "education": 2,
    "marital_status": 1,
    "age": 24,
    "repayment_status_sep": 2,
    "repayment_status_aug": 2,
    "repayment_status_jul": -1,
    "repayment_status_jun": -1,
    "repayment_status_may": -2,
    "repayment_status_apr": -2,
    "bill_amount_sep": 3913,
    "bill_amount_aug": 3102,
    "bill_amount_jul": 689,
    "bill_amount_jun": 0,
    "bill_amount_may": 0,
    "bill_amount_apr": 0,
    "payment_amount_sep": 0,
    "payment_amount_aug": 689,
    "payment_amount_jul": 0,
    "payment_amount_jun": 0,
    "payment_amount_may": 0,
    "payment_amount_apr": 0,
}


class CustomerData(BaseModel):
    """The 23 original customer features. Unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_CUSTOMER})

    # Customer information
    credit_limit: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    gender: Annotated[int, Field(ge=1, le=2, strict=True, description="1 or 2")]
    education: Annotated[int, Field(ge=0, le=6, strict=True, description="0-6")]
    marital_status: Annotated[int, Field(ge=1, le=3, strict=True, description="1-3")]
    age: Annotated[int, Field(gt=0, strict=True)]

    # Repayment history
    repayment_status_sep: RepaymentStatus
    repayment_status_aug: RepaymentStatus
    repayment_status_jul: RepaymentStatus
    repayment_status_jun: RepaymentStatus
    repayment_status_may: RepaymentStatus
    repayment_status_apr: RepaymentStatus

    # Bill amounts
    bill_amount_sep: Amount
    bill_amount_aug: Amount
    bill_amount_jul: Amount
    bill_amount_jun: Amount
    bill_amount_may: Amount
    bill_amount_apr: Amount

    # Payment amounts
    payment_amount_sep: Amount
    payment_amount_aug: Amount
    payment_amount_jul: Amount
    payment_amount_jun: Amount
    payment_amount_may: Amount
    payment_amount_apr: Amount


class PredictionResponse(BaseModel):
    """Prediction for one customer."""

    default_probability: float = Field(description="Full-precision probability of default.")
    prediction: Literal[0, 1] = Field(description="1 = predicted to default, 0 = not.")
    result: str = Field(description="Human-readable prediction.")
    threshold: float = Field(description="Decision threshold applied to the probability.")


class BatchRequest(BaseModel):
    """Multiple customers for one call (1-1000)."""

    customers: Annotated[list[CustomerData], Field(min_length=1, max_length=1000)]


class BatchResponse(BaseModel):
    """Predictions in the same order as the request."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool


class WelcomeResponse(BaseModel):
    message: str
    docs: str
    disclaimer: str