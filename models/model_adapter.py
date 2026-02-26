"""
models/model_adapter.py
-----------------------
Model adapter for Trendex Paper Universe.

Responsibilities
----------------
* Auto-detect and load a trained model from disk:
    - scikit-learn  → .pkl or .joblib
    - PyTorch       → .pt
    - Keras         → .h5
* Expose a unified ``predict(feature_row)`` method that returns an integer
  trading signal: -1 (sell), 0 (hold), +1 (buy).
* If no model path is configured, fall back to a built-in rule-based signal
  derived from simple MA crossover + RSI.

Usage
-----
    adapter = ModelAdapter(config)
    signal = adapter.predict(feature_series)   # -1 | 0 | +1
"""

import os
from typing import Any

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


class ModelAdapter:
    """
    Unified wrapper around sklearn, PyTorch, and Keras models.

    Parameters
    ----------
    config : dict
        The ``model`` sub-section from ``config.yaml``:
            path           : str   – path to model file (empty → rule-based)
            buy_threshold  : float – probability cutoff to emit BUY  (default 0.6)
            sell_threshold : float – probability cutoff to emit SELL (default 0.4)
    """

    def __init__(self, config: dict) -> None:
        self._buy_threshold: float = float(config.get("buy_threshold", 0.6))
        self._sell_threshold: float = float(config.get("sell_threshold", 0.4))
        self._model: Any = None
        self._model_type: str = "rule_based"

        model_path: str = config.get("path", "")
        if model_path:
            self._load_model(model_path)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def predict(self, feature_row: pd.Series) -> int:
        """
        Generate a trading signal from the latest feature row.

        Parameters
        ----------
        feature_row : pd.Series
            A single row produced by ``utils.features.latest_feature_row``.

        Returns
        -------
        int
            +1  → BUY
             0  → HOLD
            -1  → SELL
        """
        if self._model_type == "rule_based":
            return self._rule_based_signal(feature_row)

        x = feature_row.values.reshape(1, -1).astype(np.float32)

        if self._model_type == "sklearn":
            return self._sklearn_predict(x)
        if self._model_type == "torch":
            return self._torch_predict(x)
        if self._model_type == "keras":
            return self._keras_predict(x)

        return 0  # Fallback: hold

    # ------------------------------------------------------------------
    # Private loaders
    # ------------------------------------------------------------------

    def _load_model(self, path: str) -> None:
        """Detect file type and load the model."""
        if not os.path.exists(path):
            logger.warning("Model file not found at '%s'. Falling back to rule-based.", path)
            return

        ext = os.path.splitext(path)[-1].lower()

        if ext in (".pkl", ".joblib"):
            self._load_sklearn(path)
        elif ext == ".pt":
            self._load_torch(path)
        elif ext == ".h5":
            self._load_keras(path)
        else:
            logger.warning(
                "Unrecognised model extension '%s'. Falling back to rule-based.", ext
            )

    def _load_sklearn(self, path: str) -> None:
        import joblib

        self._model = joblib.load(path)
        self._model_type = "sklearn"
        logger.info("Loaded sklearn model from '%s'.", path)

    def _load_torch(self, path: str) -> None:
        import torch

        self._model = torch.load(path, map_location="cpu")
        self._model.eval()
        self._model_type = "torch"
        logger.info("Loaded PyTorch model from '%s'.", path)

    def _load_keras(self, path: str) -> None:
        import tensorflow as tf  # noqa: F401 – imported for side effects

        from tensorflow import keras

        self._model = keras.models.load_model(path)
        self._model_type = "keras"
        logger.info("Loaded Keras model from '%s'.", path)

    # ------------------------------------------------------------------
    # Private predictors
    # ------------------------------------------------------------------

    def _sklearn_predict(self, x: np.ndarray) -> int:
        """Use predict_proba when available, else predict."""
        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(x)[0]
            # Assume binary classification: class 0 = sell/hold, class 1 = buy
            buy_prob = proba[1] if len(proba) > 1 else proba[0]
            return self._threshold_to_signal(float(buy_prob))
        # Hard prediction (e.g. SVM without probability)
        raw = int(self._model.predict(x)[0])
        # Expect model to return -1/0/1 directly
        return max(-1, min(1, raw))

    def _torch_predict(self, x: np.ndarray) -> int:
        import torch

        tensor = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            output = self._model(tensor)
        # Assume output is a single probability (sigmoid) or softmax over 3 classes
        arr = output.numpy().flatten()
        if len(arr) == 1:
            return self._threshold_to_signal(float(arr[0]))
        # Softmax output: [sell_prob, hold_prob, buy_prob]
        return int(np.argmax(arr)) - 1  # maps 0→-1, 1→0, 2→+1

    def _keras_predict(self, x: np.ndarray) -> int:
        output = self._model.predict(x, verbose=0).flatten()
        if len(output) == 1:
            return self._threshold_to_signal(float(output[0]))
        return int(np.argmax(output)) - 1

    # ------------------------------------------------------------------
    # Rule-based fallback (MA crossover + RSI)
    # ------------------------------------------------------------------

    @staticmethod
    def _rule_based_signal(row: pd.Series) -> int:
        """
        Simple momentum signal when no ML model is configured.

        Rules
        -----
        BUY  (+1): sma_10 > sma_30 AND rsi_14 < 70
        SELL (-1): sma_10 < sma_30 AND rsi_14 > 30
        HOLD  (0): otherwise
        """
        try:
            sma10 = float(row["sma_10"])
            sma30 = float(row["sma_30"])
            rsi = float(row["rsi_14"])
        except (KeyError, TypeError, ValueError):
            return 0

        if np.isnan(sma10) or np.isnan(sma30) or np.isnan(rsi):
            return 0

        if sma10 > sma30 and rsi < 70:
            return 1
        if sma10 < sma30 and rsi > 30:
            return -1
        return 0

    # ------------------------------------------------------------------
    # Threshold helper
    # ------------------------------------------------------------------

    def _threshold_to_signal(self, buy_probability: float) -> int:
        """Convert a continuous probability into a discrete signal."""
        if buy_probability >= self._buy_threshold:
            return 1
        if buy_probability <= self._sell_threshold:
            return -1
        return 0
