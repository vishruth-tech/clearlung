import io
import os

# Use a separate test database so tests never clutter your real xray.db
os.environ["DATABASE_URL"] = "sqlite:///./test_xray.db"

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "model_loaded": True}

def test_predict_and_feedback_flow():
    # Create a tiny fake JPEG image in memory
    img_buffer = io.BytesIO()
    Image.new("RGB", (100, 100), color=(120, 120, 120)).save(img_buffer, format="JPEG")
    img_buffer.seek(0)  # rewind to start of bytes

    with TestClient(app) as client:
        # 1. Upload image to /predict
        pred_res = client.post(
            "/predict",
            files={"file": ("sample.jpg", img_buffer, "image/jpeg")},
        )
        assert pred_res.status_code == 200
        pred_data = pred_res.json()
        assert pred_data["label"] in ("NORMAL", "PNEUMONIA")
        assert pred_data["correct_label"] is None

        # 2. Submit feedback for that exact prediction id
        pred_id = pred_data["id"]
        fb_res = client.post(
            "/feedback",
            json={"prediction_id": pred_id, "correct_label": "NORMAL"},
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["correct_label"] == "NORMAL"

        # 3. Verify GET /predictions shows it
        list_res = client.get("/predictions")
        assert list_res.status_code == 200
        saved_ids = [row["id"] for row in list_res.json()]
        assert pred_id in saved_ids

def test_predict_rejects_non_image():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
        )
        assert response.status_code == 400

def test_feedback_missing_id_returns_404():
    with TestClient(app) as client:
        response = client.post(
            "/feedback",
            json={"prediction_id": 999999, "correct_label": "NORMAL"},
        )
        assert response.status_code == 404

def test_predict_rejects_color_photo():
    img_buffer = io.BytesIO()
    Image.new("RGB", (100, 100), color=(255, 0, 0)).save(img_buffer, format="JPEG")
    img_buffer.seek(0)

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("red_photo.jpg", img_buffer, "image/jpeg")},
        )
        assert response.status_code == 422