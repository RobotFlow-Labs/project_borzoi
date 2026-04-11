import base64

import numpy as np
import pytest

try:
    import cv2
    from fastapi.testclient import TestClient

    from anima_borzoi.api import create_app
except ImportError:
    cv2 = None  # type: ignore


def _png_b64(shape: tuple[int, int, int]) -> str:
    assert cv2 is not None
    img = (np.random.rand(*shape) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


@pytest.mark.skipif(cv2 is None, reason="fastapi + opencv required")
def test_health_endpoint_returns_ok():
    app = create_app()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dry_run"] is True


@pytest.mark.skipif(cv2 is None, reason="fastapi + opencv required")
def test_predict_endpoint_accepts_tri_modal_payload():
    app = create_app()
    client = TestClient(app)
    payload = {
        "rgb_png_base64": _png_b64((32, 32, 3)),
        "ir_png_base64": _png_b64((32, 32, 3)),
        "frame_index": 7,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["frame_index"] == 7
    assert body["rgb_detections"] == []
    assert body["tracks"] == []


@pytest.mark.skipif(cv2 is None, reason="fastapi + opencv required")
def test_predict_endpoint_rejects_malformed_base64():
    app = create_app()
    client = TestClient(app)
    payload = {
        "rgb_png_base64": "%%%not-base64%%%",
        "ir_png_base64": _png_b64((16, 16, 3)),
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "invalid base64" in resp.json()["detail"]


@pytest.mark.skipif(cv2 is None, reason="fastapi + opencv required")
def test_ready_endpoint_returns_503_when_dry_run():
    app = create_app()
    client = TestClient(app)
    resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["dry_run"] is True
    assert body["status"] == "degraded:dry-run"
