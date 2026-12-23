import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from monitoring import ModelMonitor
from save_model import load_model, save_model


@pytest.fixture
def client(monkeypatch):
    main._rate_store.clear()
    monkeypatch.setattr(main, "monitor", ModelMonitor(log_file=None))
    with TestClient(main.app) as c:
        yield c


def png(size=(80, 80)):
    out = io.BytesIO()
    Image.new("RGB", size, "orange").save(out, "PNG")
    return out.getvalue()


def post(client, data, **kwargs):
    return client.post("/predict", files={"file": ("private name.png", data, "image/png")}, **kwargs)


def test_prediction_never_records_the_file_name(client):
    body = post(client, png()).json()
    assert body["prediction"] in ("cat", "non-cat") and 0.5 <= body["confidence"] <= 1
    report = client.get("/api/monitor/report")
    assert report.json()["summary"]["total_predictions"] == 1
    assert "private name" not in report.text


@pytest.mark.parametrize("data,status", [
    (b"", 400),
    (b"not an image", 400),
    (b"\x89PNG\r\n\x1a\n" + b"0" * 50, 500),
    (b"\xff\xd8\xff" + b"0" * main.MAX_FILE_SIZE, 413),
])
def test_bad_uploads(client, data, status):
    assert post(client, data).status_code == status


def test_huge_dimensions_are_rejected_before_decoding(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_PIXELS", 100)
    assert post(client, png()).status_code == 413


def test_rate_limit_is_per_real_client(client, monkeypatch):
    monkeypatch.setattr(main, "RATE_MAX", 1)
    monkeypatch.setattr(main, "TRUSTED_PROXY_HOPS", 1)
    def status(xff):
        return post(client, b"x", headers={"X-Forwarded-For": xff}).status_code
    assert status("1.1.1.1") == 400
    assert status("9.9.9.9, 1.1.1.1") == 429   # a forged first entry does not help
    assert status("2.2.2.2") == 400


def test_rate_store_is_bounded(monkeypatch):
    main._rate_store.clear()
    monkeypatch.setattr(main, "RATE_MAX_CLIENTS", 3)
    for i in range(10):
        main._check_rate(str(i))
    assert list(main._rate_store) == ["7", "8", "9"]


def test_monitoring_token(client, monkeypatch):
    monkeypatch.setattr(main, "MONITORING_TOKEN", "s3cret")
    assert client.get("/api/monitor/recent").status_code == 403
    assert client.get("/api/monitor/recent", headers={"X-Monitoring-Token": "s3cret"}).status_code == 200


def test_drift_alert_fires_on_a_real_shift_only():
    rng = np.random.default_rng(0)
    m = ModelMonitor(log_file=None)
    def feed(center):
        for mean in rng.normal(center, 0.1, 50):
            m.log_prediction(prediction="cat", confidence=0.9, latency_ms=1,
                             input_data=np.clip(rng.normal(mean, 0.25, 200), 0, 1))
    feed(0.5)
    feed(0.5)
    assert not m.get_drift_metrics()["drift_alert"]
    feed(0.8)
    assert m.get_drift_metrics()["drift_alert"]


def test_model_round_trip_and_pickle_refusal(tmp_path):
    path = tmp_path / "m.npz"
    save_model({"a_W": np.eye(2)}, [{"type": "dense", "name": "a"}], path)
    params, arch = load_model(path)
    assert np.array_equal(params["a_W"], np.eye(2)) and arch[0]["name"] == "a"
    np.savez(path, __architecture__=np.array("[]"), a_W=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        load_model(path)
