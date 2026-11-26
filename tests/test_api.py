"""HTTP 契约测试：/health、/predict 的正常路径与各类异常输入。"""
import io

from PIL import Image


def _png_bytes(size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_index_serves_frontend(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "路面病害" in resp.text


def test_predict_accepts_valid_image(client):
    resp = client.post(
        "/predict?conf=0.25",
        files={"file": ("road.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "road.png"
    assert isinstance(body["detections"], list)
    assert body["elapsed_ms"] > 0


def test_predict_rejects_non_image(client):
    resp = client.post(
        "/predict", files={"file": ("a.txt", b"not an image", "text/plain")}
    )
    assert resp.status_code == 400


def test_predict_rejects_empty_file(client):
    resp = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400


def test_predict_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.01")   # 10KB
    resp = client.post(
        "/predict", files={"file": ("big.png", b"x" * 20_000, "image/png")}
    )
    assert resp.status_code == 413


def test_predict_rejects_too_many_pixels(client, monkeypatch):
    monkeypatch.setenv("MAX_PIXELS", "100")
    resp = client.post(
        "/predict", files={"file": ("big.png", _png_bytes((400, 400)), "image/png")}
    )
    assert resp.status_code == 413


def test_predict_conf_out_of_range(client):
    resp = client.post(
        "/predict?conf=2",
        files={"file": ("road.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 422
