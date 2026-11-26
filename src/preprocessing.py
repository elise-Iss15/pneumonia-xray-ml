"""Preprocessing shared by training, retraining and prediction so uploaded images get exactly
the same treatment as the images the model was trained on."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from . import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def decode_image_bytes(data: bytes) -> np.ndarray:
    
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return np.asarray(img.convert("RGB"), dtype=np.float32)
    except Exception as exc:  
        raise ValueError("File is not a valid image") from exc


def to_model_input(arr: np.ndarray) -> np.ndarray:
    resized = tf.image.resize(arr, config.IMG_SIZE).numpy()
    return resized[None, ...].astype(np.float32)


def preprocess_bytes(data: bytes) -> np.ndarray:
    return to_model_input(decode_image_bytes(data))


def list_images(split_dir) -> pd.DataFrame:
    rows = []
    for y, cls in enumerate(config.CLASSES):
        for f in sorted((Path(split_dir) / cls).glob("*")):
            if f.suffix.lower() in IMAGE_SUFFIXES:
                rows.append({"path": str(f), "label": cls, "y": y})
    return pd.DataFrame(rows, columns=["path", "label", "y"])


def _load_image(path, y):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, config.IMG_SIZE)
    return tf.cast(img, tf.float32), tf.cast(y, tf.float32)


def build_augmentation() -> keras.Sequential:
    return keras.Sequential([layers.RandomRotation(0.05), layers.RandomTranslation(0.05, 0.05),
                             layers.RandomZoom(0.1), layers.RandomContrast(0.1)], name="augmentation")


def make_dataset(df: pd.DataFrame, training: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.y.values))
    if training:
        ds = ds.shuffle(len(df), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(config.BATCH_SIZE)
    if training:
        aug = build_augmentation()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_weights(df: pd.DataFrame) -> dict:
    present = np.unique(df.y.values)
    if len(present) < 2:
        return {0: 1.0, 1: 1.0}
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=df.y.values)
    return {0: float(w[0]), 1: float(w[1])}
