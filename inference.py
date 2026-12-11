"""Shared inference module for Rice Leaf Disease Classification.

Model contract:
- Inputs are RGB float32 images of shape (1, 224, 224, 3) in [0, 255].
- DenseNet121's preprocess_input is folded into the model's first layer.
"""
from __future__ import annotations

import io
import os
import pathlib
import threading
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image, ImageOps

CLASS_NAMES = ["BrownSpot", "Healthy", "Hispa", "LeafBlast"]
IMG_SIZE = (224, 224)
DEFAULT_MODEL_PATH = pathlib.Path(__file__).resolve().parent / "tflite_models" / "model_quant.tflite"


def _create_tflite_interpreter(model_path: str, num_threads: int) -> Any:
    """Create a TFLite interpreter, preferring ai_edge_litert when available."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)


class RiceLeafClassifier:
    """Thread-safe classifier supporting .tflite and .keras models."""

    def __init__(
        self,
        model_path: str | pathlib.Path = DEFAULT_MODEL_PATH,
        num_threads: int = 2,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self._lock = threading.Lock()
        self._is_keras = self.model_path.suffix == ".keras"

        if self._is_keras:
            import tensorflow as tf
            self._keras_model = tf.keras.models.load_model(self.model_path)
            self._interpreter = None
            self._input_index = None
            self._output_index = None
        else:
            self._keras_model = None
            self._interpreter = _create_tflite_interpreter(str(self.model_path), num_threads)
            self._interpreter.allocate_tensors()
            self._input_index = self._interpreter.get_input_details()[0]["index"]
            self._output_index = self._interpreter.get_output_details()[0]["index"]

    @staticmethod
    def preprocess_bytes(image_bytes: bytes) -> np.ndarray:
        """Decode image bytes into a (1, 224, 224, 3) float32 array in [0, 255]."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict_array(self, batch: np.ndarray) -> dict[str, Any]:
        """Run inference on a preprocessed (1, 224, 224, 3) float32 batch."""
        t0 = time.perf_counter()
        with self._lock:
            if self._is_keras:
                probs = self._keras_model.predict(batch, verbose=0)[0]
            else:
                self._interpreter.set_tensor(self._input_index, batch)
                self._interpreter.invoke()
                probs = self._interpreter.get_tensor(self._output_index)[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs = np.asarray(probs, dtype=np.float64)
        pred_idx = int(np.argmax(probs))
        probabilities = {name: round(float(probs[i]), 6) for i, name in enumerate(CLASS_NAMES)}
        return {
            "predicted_class": CLASS_NAMES[pred_idx],
            "confidence": round(float(probs[pred_idx]), 6),
            "probabilities": probabilities,
            "inference_ms": elapsed_ms,
        }

    def predict_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Preprocess raw image bytes and return prediction results."""
        batch = self.preprocess_bytes(image_bytes)
        return self.predict_array(batch)

    def predict_file(self, image_path: str | pathlib.Path) -> dict[str, Any]:
        """Read an image file from disk and return prediction results."""
        data = pathlib.Path(image_path).read_bytes()
        return self.predict_bytes(data)
