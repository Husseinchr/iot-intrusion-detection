from unittest.mock import MagicMock, PropertyMock

import pytest
from fastapi.testclient import TestClient

from src.serving.app import app
from src.serving.predictor import Predictor
from src.serving.schemas import ExplainResponse, PredictResponse

CLASSES = ["BenignTraffic", "DDoS-ICMP_Flood", "DDoS-UDP_Flood"]

SAMPLE_FEATURES = {
    "Header_Length": 20.0,
    "Protocol Type": 6.0,
    "Time_To_Live": 64.0,
    "Rate": 100.0,
    "fin_flag_number": 0.0,
    "syn_flag_number": 0.1,
    "rst_flag_number": 0.0,
    "psh_flag_number": 0.0,
    "ack_flag_number": 1.0,
    "ece_flag_number": 0.0,
    "cwr_flag_number": 0.0,
    "ack_count": 10.0,
    "syn_count": 1.0,
    "fin_count": 0.0,
    "rst_count": 0.0,
    "HTTP": 0.0,
    "HTTPS": 0.1,
    "DNS": 0.0,
    "Telnet": 0.0,
    "SMTP": 0.0,
    "SSH": 0.0,
    "IRC": 0.0,
    "TCP": 1.0,
    "UDP": 0.0,
    "DHCP": 0.0,
    "ARP": 0.01,
    "ICMP": 0.0,
    "IGMP": 0.0,
    "IPv": 1.0,
    "LLC": 1.0,
    "Tot sum": 5004.0,
    "Min": 66.0,
    "Max": 2962.0,
    "AVG": 500.4,
    "Std": 977.3,
    "Tot size": 500.4,
    "IAT": 0.0023,
    "Number": 10.0,
    "Variance": 955165.2,
}

_PROBA = {cls: 1.0 / len(CLASSES) for cls in CLASSES}
_PREDICT_RESPONSE = PredictResponse(
    label=CLASSES[0],
    confidence=1.0 / len(CLASSES),
    probabilities=_PROBA,
)
_EXPLAIN_RESPONSE = ExplainResponse(
    label=CLASSES[0],
    confidence=1.0 / len(CLASSES),
    feature_attributions={f: 0.0 for f in SAMPLE_FEATURES},
    top_features=sorted(SAMPLE_FEATURES.keys())[:10],
)


@pytest.fixture()
def mock_predictor() -> MagicMock:
    predictor = MagicMock(spec=Predictor)
    type(predictor).is_loaded = PropertyMock(return_value=True)
    type(predictor).model_type = PropertyMock(return_value="RandomForestModel")
    predictor.predict.return_value = _PREDICT_RESPONSE
    predictor.batch_predict.return_value = [_PREDICT_RESPONSE]
    predictor.explain.return_value = _EXPLAIN_RESPONSE
    predictor.get_metrics.return_value = {"total_predictions": 0, "predictions_per_class": {}}
    predictor.get_model_info.return_value = {
        "model_type": "RandomForestModel",
        "model_version": "rf-20260101000000",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "val_macro_f1": 0.95,
        "feature_count": 46,
        "class_count": len(CLASSES),
        "classes": CLASSES,
    }
    return predictor


@pytest.fixture()
def client(mock_predictor: MagicMock) -> TestClient:
    app.state.predictor = mock_predictor
    app.state.api_key = None
    return TestClient(app, raise_server_exceptions=True)


@pytest.fixture()
def auth_client(mock_predictor: MagicMock) -> TestClient:
    app.state.predictor = mock_predictor
    app.state.api_key = "test-secret-key"
    return TestClient(app, raise_server_exceptions=True)


def test_predict_returns_200(client: TestClient) -> None:
    response = client.post("/v1/predict", json={"features": SAMPLE_FEATURES})
    assert response.status_code == 200
    body = response.json()
    assert "label" in body
    assert "confidence" in body
    assert "probabilities" in body
    assert isinstance(body["label"], str)
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_missing_features_returns_422(client: TestClient) -> None:
    response = client.post("/v1/predict", json={"features": {"Header_Length": 20.0}})
    assert response.status_code == 422


def test_predict_extra_features_returns_422(client: TestClient) -> None:
    bad = dict(SAMPLE_FEATURES)
    bad["extra_feature"] = 9.9
    response = client.post("/v1/predict", json={"features": bad})
    assert response.status_code == 422


def test_batch_predict_returns_200(client: TestClient) -> None:
    payload = {"records": [{"features": SAMPLE_FEATURES}]}
    response = client.post("/v1/batch-predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert len(body["predictions"]) == 1
    assert "latency_ms" in body


def test_batch_predict_empty_returns_422(client: TestClient) -> None:
    response = client.post("/v1/batch-predict", json={"records": []})
    assert response.status_code == 422


def test_explain_returns_200(client: TestClient) -> None:
    response = client.post("/v1/explain", json={"features": SAMPLE_FEATURES})
    assert response.status_code == 200
    body = response.json()
    assert "label" in body
    assert "feature_attributions" in body
    assert "top_features" in body
    assert len(body["top_features"]) == 10


def test_health_live_always_200(client: TestClient) -> None:
    response = client.get("/v1/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_ready_returns_200_when_model_loaded(client: TestClient) -> None:
    response = client.get("/v1/health/ready")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_info_returns_model_metadata(client: TestClient) -> None:
    response = client.get("/v1/info")
    assert response.status_code == 200
    body = response.json()
    assert "model_type" in body
    assert "val_macro_f1" in body
    assert "classes" in body


def test_metrics_returns_counts(client: TestClient) -> None:
    response = client.get("/v1/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "total_predictions" in body
    assert "predictions_per_class" in body


def test_auth_rejects_missing_key(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/predict", json={"features": SAMPLE_FEATURES})
    assert response.status_code == 401


def test_auth_rejects_wrong_key(auth_client: TestClient) -> None:
    response = auth_client.post(
        "/v1/predict",
        json={"features": SAMPLE_FEATURES},
        headers={"X-API-Key": "wrong-key"},
    )
    assert response.status_code == 401


def test_auth_accepts_correct_key(auth_client: TestClient) -> None:
    response = auth_client.post(
        "/v1/predict",
        json={"features": SAMPLE_FEATURES},
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 200


def test_request_id_header_present(client: TestClient) -> None:
    response = client.post("/v1/predict", json={"features": SAMPLE_FEATURES})
    assert "x-request-id" in response.headers
