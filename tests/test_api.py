"""Tests de l'API. Un faux prédicteur remplace le modèle : TensorFlow n'est pas requis.

Lancement : pytest tests/ -v
"""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import preprocessing
from app import create_app

CLASSES = ["critique", "normal", "superficiel"]


class FakePredictor:
    """Se comporte comme model_service.Predictor, sans modèle réel."""

    class_names = CLASSES
    is_loaded = True

    def __init__(self, probs=(0.10, 0.80, 0.10)):
        self.probs = np.array(probs)

    def predict(self, arr):
        assert arr.shape == (224, 224, 3)        # le prétraitement doit fournir cette forme
        return self.probs

    def gradcam(self, arr, class_index):
        return np.random.rand(7, 7)


def make_image(fmt="PNG", size=(120, 90)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 120, 120)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def client(tmp_path):
    app = create_app(predictor=FakePredictor(), db_path=tmp_path / "test.db")
    with TestClient(app) as c:
        yield c


def post_image(client, data, name="test.png", ctype="image/png", **params):
    return client.post("/predict", files={"file": (name, data, ctype)}, params=params)


# ------------------------------------------------------------------ endpoints de base
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model-info").json()
    for key in ("framework", "architecture", "classes", "input_size", "limitations", "disclaimer"):
        assert key in body
    assert body["input_size"] == [224, 224, 3]


def test_predict_ok(client):
    r = post_image(client, make_image())
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "normal"
    assert body["confidence"] == pytest.approx(0.80)
    assert len(body["top3"]) == 3
    assert body["top3"][0]["class"] == "normal"
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["processing_time_ms"] >= 0
    assert body["low_confidence"] is False
    assert body["gradcam"] is None
    assert "intelligence artificielle" in body["disclaimer"]


def test_predict_jpeg_and_gradcam(client):
    r = post_image(client, make_image("JPEG"), "t.jpg", "image/jpeg", gradcam=True)
    assert r.status_code == 200
    assert r.json()["gradcam"].startswith("data:image/png;base64,")


def test_predict_low_confidence(tmp_path):
    app = create_app(predictor=FakePredictor((0.40, 0.35, 0.25)), db_path=tmp_path / "t.db")
    with TestClient(app) as c:
        body = post_image(c, make_image()).json()
    assert body["low_confidence"] is True
    assert "incertain" in body["message"]


# ------------------------------------------------------------------ gestion des erreurs
def test_predict_missing_file(client):
    r = client.post("/predict")
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_predict_empty_file(client):
    r = post_image(client, b"")
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_image"


def test_predict_not_an_image(client):
    r = post_image(client, b"ceci n'est pas une image", "a.txt", "text/plain")
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_image"


def test_predict_unsupported_format(client):
    r = post_image(client, make_image("GIF"), "a.gif", "image/gif")
    assert r.status_code == 400
    assert "non pris en charge" in r.json()["message"]


def test_predict_image_too_small(client):
    r = post_image(client, make_image(size=(10, 10)))
    assert r.status_code == 400


def test_predict_file_too_large(client, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "MAX_BYTES", 100)
    r = post_image(client, make_image(size=(200, 200)))
    assert r.status_code == 413
    assert r.json()["error"] == "file_too_large"


def test_model_not_loaded(tmp_path, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "absent.keras")
    with TestClient(create_app(db_path=tmp_path / "t.db")) as c:
        assert c.get("/health").json()["model_loaded"] is False
        r = post_image(c, make_image())
    assert r.status_code == 503
    assert r.json()["error"] == "model_not_loaded"


def test_unknown_route_is_json(client):
    r = client.get("/nimporte-quoi")
    assert r.status_code == 404
    assert r.json()["error"] == "http_error"


# ------------------------------------------------------------------ fonctions complémentaires
def test_batch_with_one_bad_file(client):
    files = [
        ("files", ("a.png", make_image(), "image/png")),
        ("files", ("b.txt", b"pas une image", "text/plain")),
        ("files", ("c.png", make_image(), "image/png")),
    ]
    body = client.post("/predict-batch", files=files).json()
    assert body["count"] == 3 and body["succeeded"] == 2 and body["failed"] == 1
    assert body["results"][1]["error"] == "invalid_image"


def test_history_feedback_stats_and_export(client):
    pid = post_image(client, make_image()).json()["id"]
    hist = client.get("/history").json()["items"]
    assert len(hist) == 1 and hist[0]["id"] == pid

    assert client.post(f"/predictions/{pid}/feedback", json={"correct": True}).status_code == 200
    assert client.post("/predictions/9999/feedback", json={"correct": True}).status_code == 404
    bad = client.post(f"/predictions/{pid}/feedback", json={"correct": False, "true_class": "xyz"})
    assert bad.status_code == 400

    s = client.get("/stats").json()
    assert s["total_predictions"] == 1
    assert s["by_class"] == {"normal": 1}
    assert s["feedback"]["correct"] == 1

    csv_resp = client.get("/history/export.csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    text = csv_resp.content.decode("utf-8-sig")
    assert text.splitlines()[0].startswith("id,date_utc,fichier")
    assert len(text.strip().splitlines()) == 2


def test_save_false_does_not_store(client):
    r = post_image(client, make_image(), save=False)
    assert r.json()["id"] is None
    assert client.get("/history").json()["items"] == []


# ------------------------------------------------------------------ prétraitement
def test_preprocess_shape_and_range():
    arr = preprocessing.preprocess_bytes(make_image(size=(300, 200)))
    assert arr.shape == (224, 224, 3)
    assert arr.dtype == np.float32
    assert 0 <= arr.min() and arr.max() <= 255
