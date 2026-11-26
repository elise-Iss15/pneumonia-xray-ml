import time

import pytest
from fastapi.testclient import TestClient

from conftest import make_image_bytes


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def wait_for_retrain(client, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get("/retrain/status").json()
        if not s["running"] and s.get("state") in ("done", "failed"):
            return s
        time.sleep(1)
    raise TimeoutError("retraining did not finish")


def upload(client, label, n, start=0, headers=None):
    files = [("files", (f"x{i}.jpg", make_image_bytes(label, 1000 + start + i), "image/jpeg")) for i in range(n)]
    return client.post("/upload", data={"label": label}, files=files, headers=headers or {})


def test_health_and_status(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_loaded"] is True and health["host"]
    s = client.get("/status").json()
    assert s["status"] == "up" and s["model"]["version"] == 1 and s["uploads"]["pending"] == 0


def test_predict_ok_and_rejects_bad_input(client):
    r = client.post("/predict", files={"file": ("a.jpg", make_image_bytes("NORMAL", 1), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("NORMAL", "PNEUMONIA") and 0 <= body["probability_pneumonia"] <= 1
    assert body["model_version"] == 1
    assert client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/predict", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 400


def test_upload_validation(client):
    files = [("files", ("good.jpg", make_image_bytes("PNEUMONIA", 5), "image/jpeg")),
             ("files", ("bad.jpg", b"garbage", "image/jpeg")),
             ("files", ("doc.pdf", b"%PDF", "application/pdf"))]
    r = client.post("/upload", data={"label": "pneumonia"}, files=files)      # label is case-insensitive
    assert r.status_code == 200
    body = r.json()
    assert body["saved"] == 1 and len(body["rejected"]) == 2 and body["pending_uploads"] == 1
    assert client.post("/upload", data={"label": "cat"}, files=files[:1]).status_code == 400


def test_retrain_requires_new_data_then_runs_and_hot_reloads(client):
    # 1 pending upload exists from the previous test; add more of both classes
    upload(client, "NORMAL", 4)
    upload(client, "PNEUMONIA", 4, start=50)
    assert client.get("/status").json()["uploads"]["pending"] == 9

    assert client.post("/retrain").status_code == 202
    assert client.post("/retrain").status_code == 409                         # already running
    s = wait_for_retrain(client)
    assert s["state"] == "done", s.get("error")
    res = s["result"]
    assert res["version"] == 2 and res["promoted"] is True and res["n_new"] == 9
    assert res["before_val"]["pr_auc"] is not None and res["after_val"]["pr_auc"] is not None
    assert res["test"] is not None

    st = client.get("/status").json()
    assert st["uploads"]["pending"] == 0                                      # uploads marked as used
    assert st["model"]["version"] == 2                                        # new model is live (hot reload)
    pred = client.post("/predict", files={"file": ("a.jpg", make_image_bytes("PNEUMONIA", 9), "image/jpeg")}).json()
    assert pred["model_version"] == 2
    hist = client.get("/models/history").json()
    assert hist[0]["version"] == 2 and hist[0]["promoted"] == 1 and hist[0]["n_new"] == 9


def test_retrain_without_new_uploads_is_rejected_unless_forced(client):
    assert client.post("/retrain").status_code == 400
    assert client.post("/retrain?force=true").status_code == 202
    assert wait_for_retrain(client)["state"] == "done"


def test_auto_retrain_trigger(client, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "AUTO_RETRAIN_THRESHOLD", 3)
    body = upload(client, "NORMAL", 3, start=200).json()
    assert body["auto_retrain_triggered"] is True
    assert wait_for_retrain(client)["state"] == "done"


def test_admin_token_protects_write_endpoints(client, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret")
    assert upload(client, "NORMAL", 1, start=300).status_code == 401
    assert upload(client, "NORMAL", 1, start=300, headers={"X-Admin-Token": "secret"}).status_code == 200
    assert client.post("/retrain?force=true").status_code == 401
    assert client.post("/predict", files={"file": ("a.jpg", make_image_bytes("NORMAL", 2), "image/jpeg")}).status_code == 200


def test_insights(client):
    counts = client.get("/insights/counts").json()
    assert {c["split"] for c in counts} == {"train", "val", "test"}
    feats = client.get("/insights/features?per_class=10").json()
    assert feats and {"label", "width", "height", "brightness"} <= set(feats[0])
    samples = client.get("/insights/samples?label=NORMAL&n=3").json()
    assert len(samples) == 3 and samples[0]["image_b64"]


def test_worse_model_is_archived_but_not_promoted(client, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "PROMOTE_TOLERANCE", -1.0)        # impossible to satisfy -> never promote
    live_before = client.get("/status").json()["model"]["version"]
    assert client.post("/retrain?force=true").status_code == 202
    res = wait_for_retrain(client)["result"]
    assert res["promoted"] is False
    assert client.get("/status").json()["model"]["version"] == live_before   # live model untouched
    assert client.get("/models/history").json()[0]["promoted"] == 0
    assert (config.ARCHIVE_DIR / f"{config.MODEL_NAME}_v{res['version']}.h5").exists()
