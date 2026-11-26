"""Test setup: point the app at a throw-away folder with synthetic images and a tiny stand-in model,
so the full upload -> retrain -> promote -> hot-reload flow can be tested in seconds (no real data needed)."""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TMP = Path(tempfile.mkdtemp(prefix="xray_test_"))
os.environ.update(PROJECT_ROOT=str(TMP), DATA_DIR=str(TMP / "data"), MODELS_DIR=str(TMP / "models"),
                  DB_PATH=str(TMP / "db" / "app.db"), RETRAIN_EPOCHS="2", BATCH_SIZE="8",
                  PROMOTE_TOLERANCE="1.0", AUTO_RETRAIN_THRESHOLD="0", TF_CPP_MIN_LOG_LEVEL="2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_image_bytes(label: str, seed: int, fmt="JPEG") -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.normal(110 if label == "NORMAL" else 150, 20, (200, 200)).clip(0, 255)
    if label == "PNEUMONIA":
        arr[60:140, 60:140] += 40                      # a bright "opacity"
    buf = io.BytesIO()
    Image.fromarray(arr.clip(0, 255).astype("uint8")).convert("RGB").save(buf, format=fmt)
    return buf.getvalue()


def build_fake_project():
    from tensorflow import keras
    from tensorflow.keras import layers
    for split, n in (("train", 24), ("val", 10), ("test", 10)):
        for cls in ("NORMAL", "PNEUMONIA"):
            d = TMP / "data" / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                (d / f"{cls}_{i}.jpeg").write_bytes(make_image_bytes(cls, hash((split, cls, i)) % 10_000))
    # tiny model with the same contract as the real one: raw 0-255 input, nested backbone, sigmoid output
    bi = keras.Input((160, 160, 3))
    b = layers.Conv2D(4, 3, strides=4, activation="relu")(bi)
    b = layers.BatchNormalization()(b)
    b = layers.Conv2D(4, 3, strides=4)(b)
    base = keras.Model(bi, b, name="tiny_backbone")
    inp = keras.Input((160, 160, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(8, activation="relu")(x)
    model = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x), name="pneumonia_mobilenetv2")
    (TMP / "models").mkdir(parents=True, exist_ok=True)
    model.save(TMP / "models" / "pneumonia_mobilenetv2.h5")
    (TMP / "models" / "model_meta.json").write_text(json.dumps({"version": 1, "threshold": 0.5}))


@pytest.fixture(scope="session", autouse=True)
def fake_project():
    build_fake_project()
    yield
