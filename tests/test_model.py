"""Checks on the REAL architecture (MobileNetV2 without downloading ImageNet weights)."""
import numpy as np
from tensorflow import keras

from src import config
from src.model import build_mobilenet, compute_metrics, pick_threshold, set_fine_tune


def test_h5_roundtrip_and_fine_tune_freezing(tmp_path):
    model, _ = build_mobilenet(weights=None)
    path = tmp_path / "m.h5"
    model.save(path)
    loaded = keras.models.load_model(path, compile=False)
    x = np.random.default_rng(0).uniform(0, 255, (2, *config.IMG_SIZE, 3)).astype("float32")
    assert np.allclose(model.predict(x, verbose=0), loaded.predict(x, verbose=0), atol=1e-5)

    set_fine_tune(loaded, config.FINE_TUNE_LAYERS)
    base = [l for l in loaded.layers if isinstance(l, keras.Model)][0]
    trainable = [l for l in base.layers if l.trainable]
    assert 0 < len(trainable) <= config.FINE_TUNE_LAYERS
    assert not any(isinstance(l, keras.layers.BatchNormalization) for l in trainable)
    assert loaded.layers[-1].trainable                                # head is trainable


def test_threshold_reaches_target_recall_on_validation():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    p = np.r_[rng.beta(2, 5, 200), rng.beta(5, 2, 200)]
    thr = pick_threshold(y, p, target_recall=0.95)
    assert compute_metrics(y, p, thr)["recall"] >= 0.95
