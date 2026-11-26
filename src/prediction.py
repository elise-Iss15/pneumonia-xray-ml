"""Prediction"""
import threading
import time

from . import config
from .model import load_model, read_meta
from .preprocessing import preprocess_bytes


class Predictor:
    def __init__(self):
        self._lock = threading.RLock()
        self._model = None
        self._meta = {}
        self._signature = None
        self.started_at = time.time()
        self._served = 0
        self._latency_sum = 0.0

    
    def _current_signature(self):
        try:
            return config.META_PATH.stat().st_mtime_ns
        except FileNotFoundError:
            try:
                return config.MODEL_PATH.stat().st_mtime_ns
            except FileNotFoundError:
                return None

    def ensure_loaded(self):
        sig = self._current_signature()
        if sig is None:
            raise FileNotFoundError(f"No model found at {config.MODEL_PATH}")
        if self._model is not None and sig == self._signature:
            return
        with self._lock:
            if self._model is None or sig != self._signature:
                self._model = load_model()
                self._meta = read_meta()
                self._signature = sig

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def meta(self) -> dict:
        return self._meta

    def predict_bytes(self, data: bytes) -> dict:
        t0 = time.perf_counter()
        self.ensure_loaded()
        x = preprocess_bytes(data)                                  
        prob = float(self._model(x, training=False).numpy()[0, 0])  
        threshold = float(self._meta.get("threshold", 0.5))
        label = config.CLASSES[int(prob >= threshold)]
        latency = (time.perf_counter() - t0) * 1000
        with self._lock:
            self._served += 1
            self._latency_sum += latency
        return {"label": label, "probability_pneumonia": round(prob, 4),
                "probabilities": {"NORMAL": round(1 - prob, 4), "PNEUMONIA": round(prob, 4)},
                "threshold": round(threshold, 4), "model_version": int(self._meta.get("version", 1)),
                "latency_ms": round(latency, 1)}

    def stats(self) -> dict:
        with self._lock:
            avg = self._latency_sum / self._served if self._served else 0.0
            return {"requests_served": self._served, "avg_latency_ms": round(avg, 1)}


predictor = Predictor()
