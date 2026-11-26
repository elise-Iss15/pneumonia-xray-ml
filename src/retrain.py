"""Runs retraining in a background thread, with a file lock and a status file in models/.state/."""
import json
import os
import threading
import time
import traceback

from . import config, database as db
from .model import retrain as run_retrain

LOCK = config.STATE_DIR / "retrain.lock"
STATUS = config.STATE_DIR / "retrain_status.json"


def _write_status(**fields):
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    current = read_status()
    current.update(fields)
    current["updated_at"] = db.now()
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(current))
    os.replace(tmp, STATUS)


def read_status() -> dict:
    try:
        return json.loads(STATUS.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"state": "idle"}


def is_running() -> bool:
    try:
        return time.time() - LOCK.stat().st_mtime < config.LOCK_STALE_SECONDS
    except FileNotFoundError:
        return False


def _acquire() -> bool:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and not is_running():          
        LOCK.unlink(missing_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _job(trigger: str):
    try:
        result = run_retrain(trigger, report=lambda **kw: _write_status(state="running", **kw))
        _write_status(state="done", stage="done", message=result["note"], result=result, error=None)
    except Exception as exc:                         
        traceback.print_exc()
        _write_status(state="failed", stage="failed", message="Retraining failed", error=str(exc))
    finally:
        LOCK.unlink(missing_ok=True)


def start(trigger: str = "manual") -> bool:
    if not _acquire():
        return False
    _write_status(state="running", stage="queued", message="Retraining queued", trigger=trigger,
                  started_at=db.now(), result=None, error=None, epoch=0, metrics=None)
    threading.Thread(target=_job, args=(trigger,), daemon=True).start()
    return True
