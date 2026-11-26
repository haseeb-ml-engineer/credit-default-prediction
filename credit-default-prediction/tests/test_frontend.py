"""Frontend tests: API client logic and a headless run of the Streamlit app.

The backend is replaced by fakes, so no server or model is needed.
"""

from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import api_client as api
from api.schemas import EXAMPLE_CUSTOMER, CustomerData

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
GOOD = {"default_probability": 0.3468803763, "prediction": 0, "result": "Unlikely to default", "threshold": 0.55}


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def full_values():
    return dict(EXAMPLE_CUSTOMER)


# ---------------------------- payload + validation ---------------------------- #
def test_feature_names_match_backend_schema():
    assert set(api.FEATURE_NAMES) == set(CustomerData.model_fields)
    assert len(api.FEATURE_NAMES) == 23


def test_build_payload_is_accepted_by_backend_schema():
    payload = api.build_payload(full_values())
    CustomerData(**payload)  # raises if types/names/ranges mismatch
    assert isinstance(payload["age"], int) and isinstance(payload["credit_limit"], float)


def test_validate_payload_ok_and_failures():
    assert api.validate_payload(api.build_payload(full_values())) == []
    bad = api.build_payload({**full_values(), "gender": 5, "credit_limit": 0})
    errors = api.validate_payload(bad)
    assert any("Gender" in e for e in errors) and any("Credit limit" in e for e in errors)
    assert api.validate_payload({}) != []


# ------------------------------ HTTP behaviour -------------------------------- #
def test_predict_success(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, GOOD))
    res = api.predict(api.build_payload(full_values()))
    assert res.default_probability == 0.3468803763 and res.prediction == 0 and res.threshold == 0.55


@pytest.mark.parametrize(
    "response, fragment",
    [
        (FakeResponse(422, {"detail": [{"loc": ["body", "age"], "msg": "bad"}]}), "age: bad"),
        (FakeResponse(503, {"detail": "x"}), "model is not available"),
        (FakeResponse(500, {"detail": "x"}), "HTTP 500"),
        (FakeResponse(200, {"oops": 1}), "unexpected format"),
    ],
)
def test_predict_error_statuses(monkeypatch, response, fragment):
    monkeypatch.setattr(requests, "post", lambda *a, **k: response)
    with pytest.raises(api.ApiError, match=fragment):
        api.predict(api.build_payload(full_values()))


@pytest.mark.parametrize("exc, fragment", [(requests.ConnectionError(), "Cannot reach"), (requests.Timeout(), "too long")])
def test_predict_network_errors(monkeypatch, exc, fragment):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(api.ApiError, match=fragment):
        api.predict(api.build_payload(full_values()))


def test_health_states(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(200, {"model_loaded": True}))
    assert api.fetch_health() == api.HealthStatus(True, True)
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(503, {"model_loaded": False}))
    assert api.fetch_health() == api.HealthStatus(True, False)

    def boom(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "get", boom)
    assert api.fetch_health() == api.HealthStatus(False, False)


# --------------------------- headless Streamlit run --------------------------- #
@pytest.fixture
def app(monkeypatch):
    st.cache_data.clear()
    sent = []

    def fake_post(url, json=None, timeout=None):
        sent.append((url, json))
        return FakeResponse(200, GOOD)

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(200, {"model_loaded": True}))
    monkeypatch.setattr(requests, "post", fake_post)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sent = sent
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def test_app_renders_without_error(app):
    assert not app.exception
    assert len(app.number_input) == 2 + 12 and len(app.selectbox) == 3 + 6  # 23 inputs total


def test_predict_flow_sends_all_23_features(app):
    app = click(app, "Predict Default Risk")
    assert not app.exception and not app.error
    (url, body), = app.sent
    assert url.endswith("/predict") and set(body) == set(api.FEATURE_NAMES)
    CustomerData(**body)
    assert any("34.7%" in m.value for m in app.markdown)


def test_backend_down_shows_error(app, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "post", boom)
    app = click(app, "Predict Default Risk")
    assert any("Cannot reach" in e.value for e in app.error)


def test_reset_restores_defaults_and_clears_result(app):
    app.number_input(key="age").set_value(61)
    app = click(app, "Predict Default Risk")
    app = click(app, "Reset form")
    assert app.number_input(key="age").value == 35
    assert app.session_state["result"] is None