"""FastAPI service. Interactive docs (Swagger UI) at /docs.

Endpoints
  GET  /health              liveness probe (used by Docker / the cloud host / load balancer)
  GET  /status              uptime, live model version + metrics, request counters, retrain state
  POST /predict             one image -> NORMAL / PNEUMONIA
  POST /upload              many images + a label -> saved to data/train/<label>/ and logged in SQLite
  POST /retrain             start retraining in the background (also triggered automatically, see below)
  GET  /retrain/status      progress and result of the current / last retraining run
  GET  /models/history      every trained version with before/after metrics
  GET  /uploads/recent      latest uploads
  GET  /insights/*          dataset counts, image features, sample images for the dashboard
"""
import re
import secrets
import socket
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src import config, database as db, insights, retrain
from src.prediction import predictor
from src.preprocessing import decode_image_bytes

STARTED_AT = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    for sub in config.CLASSES:
        (config.DATA_DIR / "train" / sub).mkdir(parents=True, exist_ok=True)
    try:
        predictor.ensure_loaded()
    except Exception as exc:                       # stay up so /health and /status can explain the problem
        print(f"[startup] model not loaded: {exc}")
    yield


app = FastAPI(title="Chest X-Ray Pneumonia Screening API", version="1.0.0", lifespan=lifespan,
              description="Screening-support demo, not a diagnostic tool.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def require_admin(x_admin_token: str = Header(default="")):
    if config.ADMIN_TOKEN and not secrets.compare_digest(x_admin_token, config.ADMIN_TOKEN):
        raise HTTPException(401, "Missing or invalid X-Admin-Token")


def _read_limited(upload: UploadFile) -> bytes:
    data = upload.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{upload.filename}: larger than {config.MAX_UPLOAD_MB} MB")
    return data


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor.loaded, "host": socket.gethostname()}


@app.get("/status")
def status():
    try:
        predictor.ensure_loaded()
    except Exception:
        pass
    meta = predictor.meta
    counts = db.upload_counts()
    return {
        "status": "up", "host": socket.gethostname(), "started_at": STARTED_AT, "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "model": {"loaded": predictor.loaded, "version": meta.get("version"), "threshold": meta.get("threshold"),
                  "trained_at": meta.get("trained_at"), "target_recall": meta.get("target_recall"),
                  "test_metrics": meta.get("test_metrics")},
        "traffic": predictor.stats(),
        "uploads": {**counts, "auto_retrain_threshold": config.AUTO_RETRAIN_THRESHOLD},
        "retrain": {"running": retrain.is_running(), **retrain.read_status()},
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() not in config.ALLOWED_EXT:
        raise HTTPException(400, "Only .jpg, .jpeg and .png images are supported")
    data = _read_limited(file)
    try:
        return predictor.predict_bytes(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Model not available: {exc}")


@app.post("/upload", dependencies=[Depends(require_admin)])
def upload(label: str = Form(...), files: list[UploadFile] = File(...)):
    label = label.strip().upper()
    if label not in config.CLASSES:
        raise HTTPException(400, f"label must be one of {config.CLASSES}")
    folder = config.DATA_DIR / "train" / label
    folder.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], []
    for f in files:
        name = Path(f.filename or "image").name
        ext = Path(name).suffix.lower()
        if ext not in config.ALLOWED_EXT:
            rejected.append({"filename": name, "reason": "unsupported file type"})
            continue
        try:
            data = _read_limited(f)
            decode_image_bytes(data)                                  # reject corrupt / non-image files
        except HTTPException as exc:
            rejected.append({"filename": name, "reason": exc.detail})
            continue
        except ValueError as exc:
            rejected.append({"filename": name, "reason": str(exc)})
            continue
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).stem)[:60]
        dest = folder / f"upload_{uuid.uuid4().hex[:8]}_{safe}{ext}"
        dest.write_bytes(data)
        db.add_upload(dest.name, str(dest), label)
        saved.append(dest.name)

    counts = db.upload_counts()
    auto = False
    if (config.AUTO_RETRAIN_THRESHOLD > 0 and counts["pending"] >= config.AUTO_RETRAIN_THRESHOLD
            and not retrain.is_running()):
        auto = retrain.start("auto")                                  # automatic retraining trigger
    return {"saved": len(saved), "rejected": rejected, "pending_uploads": counts["pending"],
            "auto_retrain_threshold": config.AUTO_RETRAIN_THRESHOLD, "auto_retrain_triggered": auto}


@app.post("/retrain", status_code=202, dependencies=[Depends(require_admin)])
def trigger_retrain(force: bool = Query(False, description="retrain even if there are no new uploads")):
    pending = db.upload_counts()["pending"]
    if pending == 0 and not force:
        raise HTTPException(400, "No new uploads to train on. Upload data first, or call with force=true.")
    if not retrain.start("manual"):
        raise HTTPException(409, "A retraining run is already in progress")
    return {"started": True, "pending_uploads": pending}


@app.get("/retrain/status")
def retrain_status():
    return {"running": retrain.is_running(), **retrain.read_status()}


@app.get("/models/history")
def models_history():
    return db.list_model_versions()


@app.get("/uploads/recent")
def uploads_recent(limit: int = 20):
    return db.recent_uploads(limit)


@app.get("/insights/counts")
def insights_counts():
    return insights.dataset_counts()


@app.get("/insights/features")
def insights_features(per_class: int = Query(150, ge=10, le=500)):
    return insights.image_features(per_class)


@app.get("/insights/samples")
def insights_samples(label: str = "NORMAL", n: int = Query(5, ge=1, le=12)):
    if label.upper() not in config.CLASSES:
        raise HTTPException(400, f"label must be one of {config.CLASSES}")
    return insights.sample_images(label.upper(), n)
