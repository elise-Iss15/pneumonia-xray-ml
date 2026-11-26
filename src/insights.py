"""Dataset info for the UI: class counts per split plus per-image features."""
import base64
import io
import random
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .preprocessing import IMAGE_SUFFIXES, list_images

_cache = {"key": None, "rows": None}
_lock = threading.Lock()


def dataset_counts() -> list:
    rows = []
    for split in ("train", "val", "test"):
        df = list_images(config.DATA_DIR / split)
        for cls in config.CLASSES:
            rows.append({"split": split, "label": cls, "count": int((df.label == cls).sum()) if len(df) else 0})
    return rows


def _features(path: str) -> dict:
    with Image.open(path) as img:
        w, h = img.size
        try:
            img.draft("L", (256, 256))              
        except Exception:
            pass
        gray = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32)
    return {"width": w, "height": h, "brightness": float(gray.mean()), "contrast": float(gray.std())}


def image_features(per_class: int = 150) -> list:
    
    df = list_images(config.DATA_DIR / "train")
    key = (len(df), per_class)
    with _lock:
        if _cache["key"] == key:
            return _cache["rows"]
        rng = random.Random(config.SEED)
        rows = []
        for cls in config.CLASSES:
            paths = df[df.label == cls].path.tolist()
            for p in rng.sample(paths, min(per_class, len(paths))):
                try:
                    rows.append({"label": cls, **_features(p)})
                except Exception:
                    continue
        _cache.update(key=key, rows=rows)
        return rows


def sample_images(label: str, n: int = 5, thumb: int = 220) -> list:
    folder = Path(config.DATA_DIR) / "train" / label
    files = sorted(f for f in folder.glob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
    out = []
    for f in random.Random(config.SEED).sample(files, min(n, len(files))):
        with Image.open(f) as img:
            img = img.convert("L")
            img.thumbnail((thumb, thumb))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
        out.append({"name": f.name, "image_b64": base64.b64encode(buf.getvalue()).decode()})
    return out
