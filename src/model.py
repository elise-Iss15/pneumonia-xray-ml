"""Model creation, evaluation and retraining.

Retraining always starts from the custom model the notebook produced (models/<name>.h5), never from
fresh ImageNet weights. A retrained model is saved as a new version, evaluated on the fixed
validation/test folders, and only promoted to "live" if it is not meaningfully worse than the old one.
"""
import gc
import json
import os
import shutil
import time

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from . import config, database as db
from .preprocessing import class_weights, list_images, make_dataset


def build_mobilenet(dropout: float = 0.4, l2: float = 1e-4, weights="imagenet"):
    inp = keras.Input(shape=config.IMG_SIZE + (3,))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)                     
    base = keras.applications.MobileNetV2(include_top=False, weights=weights, input_shape=config.IMG_SIZE + (3,))
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name=config.MODEL_NAME), base


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.Precision(name="precision"),
                           keras.metrics.Recall(name="recall"), keras.metrics.AUC(name="auc"),
                           keras.metrics.AUC(name="pr_auc", curve="PR")])


def _atomic_write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def read_meta() -> dict:
    if config.META_PATH.exists():
        return json.loads(config.META_PATH.read_text())
    return {"version": 1, "threshold": 0.5, "classes": config.CLASSES}


def load_model():
    """Load the live model from disk (compile=False: we only need it for inference or to re-compile ourselves)."""
    return keras.models.load_model(config.MODEL_PATH, compile=False)



def predict_probs(model, ds) -> np.ndarray:
    return model.predict(ds, verbose=0).ravel()


def pick_threshold(y, p, target_recall=None) -> float:
    """Lowest false-positive rate that still reaches the target recall (chosen on VALIDATION data only)."""
    target_recall = config.TARGET_RECALL if target_recall is None else target_recall
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target_recall)[0]
    i = ok[0] if len(ok) else len(thr) - 1
    return float(min(thr[i], 1.0))


def compute_metrics(y, p, threshold) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    def safe(fn_, *a):
        try:
            return float(fn_(*a))
        except ValueError:      
            return None

    return {"threshold": float(threshold), "n": int(len(y)),
            "accuracy": float(accuracy_score(y, pred)),
            "loss": safe(lambda a, b: log_loss(a, b, labels=[0, 1]), y, np.clip(p, 1e-7, 1 - 1e-7)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": safe(roc_auc_score, y, p), "pr_auc": safe(average_precision_score, y, p),
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)}


def set_fine_tune(model, n_layers: int):
    """Train the new head plus the top `n_layers` of the backbone; BatchNorm stays frozen."""
    model.trainable = True
    backbones = [l for l in model.layers if isinstance(l, keras.Model)]
    if not backbones:
        return
    base = backbones[0]
    base.trainable = True
    for l in base.layers[:-n_layers]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False


class _Progress(keras.callbacks.Callback):
    def __init__(self, report, total):
        super().__init__()
        self.report, self.total = report, total

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.report(stage="training", epoch=epoch + 1, total_epochs=self.total,
                    message=f"Epoch {epoch + 1}/{self.total}",
                    metrics={k: round(float(v), 4) for k, v in logs.items()})


def _round(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def retrain(trigger: str = "manual", report=None) -> dict:
    """Fine-tune the current live model on data/train (original images + everything uploaded so far).

    Returns a summary dict. `report(**kwargs)` is called with progress updates (used by the status endpoint)."""
    report = report or (lambda **kw: None)
    t0 = time.time()
    db.init_db()
    config.ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    new_ids = db.pending_upload_ids()                       
    train_df = list_images(config.DATA_DIR / "train")
    val_df = list_images(config.DATA_DIR / "val")
    test_df = list_images(config.DATA_DIR / "test")
    if train_df.empty or val_df.empty:
        raise RuntimeError("data/train and data/val must contain images (see README: sample data).")
    if train_df.y.nunique() < 2:
        raise RuntimeError("Training data contains only one class.")

    
    report(stage="loading", message="Loading current model and measuring baseline")
    meta = read_meta()
    old_version = int(meta.get("version", 1))
    model = load_model()
    val_ds = make_dataset(val_df)
    before = compute_metrics(val_df.y.values, predict_probs(model, val_ds), meta.get("threshold", 0.5))

    cw = class_weights(train_df)
    train_ds = make_dataset(train_df, training=True)


    set_fine_tune(model, config.FINE_TUNE_LAYERS)
    compile_model(model, config.RETRAIN_LR)
    report(stage="training", epoch=0, total_epochs=config.RETRAIN_EPOCHS, message="Training started",
           n_train=len(train_df), n_new=len(new_ids), class_weight=cw)
    model.fit(train_ds, validation_data=val_ds, epochs=config.RETRAIN_EPOCHS, class_weight=cw, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=2,
                                                       restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1, min_lr=1e-7),
                         _Progress(report, config.RETRAIN_EPOCHS)])

   
    report(stage="evaluating", message="Evaluating new model")
    p_val = predict_probs(model, val_ds)
    threshold = pick_threshold(val_df.y.values, p_val)
    after = compute_metrics(val_df.y.values, p_val, threshold)
    test_metrics = None
    if not test_df.empty:
        test_metrics = compute_metrics(test_df.y.values, predict_probs(model, make_dataset(test_df)), threshold)


    version = max(db.next_version(), old_version + 1)
    archived = config.ARCHIVE_DIR / f"{config.MODEL_NAME}_v{version}.h5"
    model.save(archived)
    old_pr, new_pr = before.get("pr_auc"), after.get("pr_auc")
    promoted = bool(old_pr is None or new_pr is None or new_pr >= old_pr - config.PROMOTE_TOLERANCE)
    if promoted:
        prev_copy = config.ARCHIVE_DIR / f"{config.MODEL_NAME}_v{old_version}.h5"
        if config.MODEL_PATH.exists() and not prev_copy.exists():
            shutil.copy2(config.MODEL_PATH, prev_copy)          
        tmp = config.MODELS_DIR / f".tmp_{config.MODEL_NAME}.h5"
        shutil.copy2(archived, tmp)
        os.replace(tmp, config.MODEL_PATH)                      
        meta.update({"version": version, "threshold": threshold, "target_recall": config.TARGET_RECALL,
                     "trained_at": db.now(), "trigger": trigger, "val_metrics": _round(after),
                     "test_metrics": _round(test_metrics) if test_metrics else None})
        _atomic_write_json(config.META_PATH, meta)              
    note = "promoted to live model" if promoted else "kept as archive only: validation PR-AUC dropped too much"

    db.add_model_version(version, trigger, len(train_df), len(new_ids), threshold, promoted, old_pr, new_pr,
                         {"before_val": _round(before), "after_val": _round(after),
                         "test": _round(test_metrics) if test_metrics else None}, note)
    db.mark_uploads_used(new_ids, version)

    result = {"version": version, "promoted": promoted, "note": note, "trigger": trigger,
              "n_train": len(train_df), "n_new": len(new_ids), "threshold": round(threshold, 4),
              "before_val": _round(before), "after_val": _round(after),
              "test": _round(test_metrics) if test_metrics else None,
              "duration_seconds": round(time.time() - t0, 1)}
    del model
    gc.collect()
    return result
