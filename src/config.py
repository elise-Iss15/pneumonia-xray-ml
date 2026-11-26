"""Central configuration. Every path and tunable can be overridden with an environment variable,
so the same code runs locally, in Docker and in the cloud."""
import os
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "db" / "app.db"))

MODEL_NAME = os.getenv("MODEL_NAME", "pneumonia_mobilenetv2")
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.h5"          # the live model (also the pretrained start for retraining)
META_PATH = MODELS_DIR / "model_meta.json"            # threshold, version, metrics of the live model
ARCHIVE_DIR = MODELS_DIR / "archive"                  # every trained version is kept here for rollback
STATE_DIR = MODELS_DIR / ".state"                     # retrain lock + status (shared between containers)

CLASSES = ["NORMAL", "PNEUMONIA"]                     # label 0 / label 1 (PNEUMONIA is the positive class)
IMG_SIZE = (160, 160)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
SEED = 42

# Threshold selection (same idea as the notebook): highest specificity while keeping recall >= target
TARGET_RECALL = float(os.getenv("TARGET_RECALL", 0.95))

# Retraining
RETRAIN_EPOCHS = int(os.getenv("RETRAIN_EPOCHS", 5))
RETRAIN_LR = float(os.getenv("RETRAIN_LR", 1e-5))
FINE_TUNE_LAYERS = int(os.getenv("FINE_TUNE_LAYERS", 30))
AUTO_RETRAIN_THRESHOLD = int(os.getenv("AUTO_RETRAIN_THRESHOLD", 50))   # pending uploads that trigger retraining; 0 = off
PROMOTE_TOLERANCE = float(os.getenv("PROMOTE_TOLERANCE", 0.01))         # new model may be this much worse on val PR-AUC and still be promoted
LOCK_STALE_SECONDS = 2 * 60 * 60

# Uploads
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 10))
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")            # if set, /upload and /retrain require header X-Admin-Token
