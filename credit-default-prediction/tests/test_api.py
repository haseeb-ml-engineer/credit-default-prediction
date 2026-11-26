"""Backend tests. The predictor is faked, so they run without the real model."""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from api import main
from api.schemas import EXAMPLE_CUSTOMER

FAKE_RESULT = {
    "default_probability": 0.3468803763,
    "prediction": 0,
    "result": "Unlikely to default",
    "threshold": 0.55,
}


@pytest.fixture
def client(monkeypatch):
    calls = []

    def fake_predictor(data):
        calls.append(data)
        return dict(FAKE_RESULT)

    monkeypatch.setattr(main, "load_predictor", lambda: fake_predictor)
    with TestClient(main.app) as c:
        c.calls = calls
        yield c


@pytest.fixture
def broken_client(monkeypatch):
    def boom():
        raise FileNotFoundError("model missing")

    monkeypatch.setattr(main, "load_predictor", boom)
    with TestClient(main.app) as c:
        yield c


def customer(**overrides):
    data = copy.deepcopy(EXAMPLE_CUSTOMER)
    data.update(overrides)
    return data


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Welcome" in r.json()["message"]


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_health_unavailable(broken_client):
    r = broken_client.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable", "model_loaded": False}


def test_predict_success_keeps_full_precision(client):
    r = client.post("/predict", json=customer())
    assert r.status_code == 200
    assert r.json() == FAKE_RESULT
    assert client.calls[0] == customer()


def test_predict_503_when_model_missing(broken_client):
    r = broken_client.post("/predict", json=customer())
    assert r.status_code == 503


@pytest.mark.parametrize(
    "overrides",
    [
        {"gender": 0}, {"gender": 3},
        {"education": -1}, {"education": 7},
        {"marital_status": 0}, {"marital_status": 4},
        {"repayment_status_sep": -3}, {"repayment_status_apr": 9},
        {"age": 0}, {"credit_limit": 0},
        {"bill_amount_sep": "abc"}, {"payment_amount_jun": None},
        {"gender": 1.5}, {"unexpected_field": 1},
    ],
)
def test_predict_rejects_invalid_input(client, overrides):
    r = client.post("/predict", json=customer(**overrides))
    assert r.status_code == 422
    assert client.calls == []


def test_predict_rejects_missing_field(client):
    data = customer()
    del data["age"]
    r = client.post("/predict", json=data)
    assert r.status_code == 422
    assert any("age" in e["loc"] for e in r.json()["detail"])


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_nan_and_inf(client, bad):
    body = json.dumps(customer()).replace('"bill_amount_sep": 3913', f'"bill_amount_sep": {bad}')
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_negative_bill_amounts_allowed(client):
    r = client.post("/predict", json=customer(bill_amount_sep=-500.25, payment_amount_sep=1e9))
    assert r.status_code == 200


def test_predictor_error_is_hidden(monkeypatch):
    def failing(data):
        raise RuntimeError("secret /etc/internal path")

    monkeypatch.setattr(main, "load_predictor", lambda: failing)
    with TestClient(main.app) as c:
        r = c.post("/predict", json=customer())
    assert r.status_code == 500
    assert "secret" not in r.text


def test_batch_success(client):
    r = client.post("/predict/batch", json={"customers": [customer(), customer(age=40)]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert body["predictions"] == [FAKE_RESULT, FAKE_RESULT]
    assert [c["age"] for c in client.calls] == [24, 40]


def test_batch_rejects_empty_and_invalid(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
    bad = {"customers": [customer(), customer(gender=9)]}
    assert client.post("/predict/batch", json=bad).status_code == 422


# --- Integration test against the real model (skipped if artifact is absent) ---
@pytest.mark.skipif(not main.MODEL_PATH.is_file(), reason="real model not present")
def test_real_model_end_to_end():
    with TestClient(main.app) as c:
        assert c.get("/health").json()["model_loaded"] is True
        body = c.post("/predict", json=EXAMPLE_CUSTOMER).json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["threshold"] == 0.55