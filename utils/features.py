"""
utils/features.py
-----------------
Technical-indicator feature engineering for Trendex Paper Universe.

Given a DataFrame of OHLCV bars (one symbol), this module computes a
fixed set of features used by the model adapter.  The function is
intentionally stateless so the engine can call it in parallel for
hundreds of symbols without shared state.

Returned feature columns (always in this order so models trained on them
remain compatible):
    open, high, low, close, volume,
    sma_10, sma_30,
    rsi_14,
    macd, macd_signal, macd_diff,
    bb_upper, bb_mid, bb_lower,
    atr_14,
    returns_1, returns_5,
    volume_zscore
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = [
    "open", "high", "low", "close", "volume",
    "sma_10", "sma_30",
    "rsi_14",
    "macd", "macd_signal", "macd_diff",
    "bb_upper", "bb_mid", "bb_lower",
    "atr_14",
    "returns_1", "returns_5",
    "volume_zscore",
]


def compute_features(bars: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicators from a raw OHLCV DataFrame.

    Parameters
    ----------
    bars : pd.DataFrame
        Must contain columns: open, high, low, close, volume.
        Index should be a DatetimeIndex sorted ascending.

    Returns
    -------
    pd.DataFrame
        Same length as *bars* with ``FEATURE_COLUMNS`` as columns.
        Rows that cannot be computed (insufficient history) are NaN.
    """
    df = bars.copy()

    # ---- Moving averages ------------------------------------------------
    df["sma_10"] = df["close"].rolling(10).mean()
    df["sma_30"] = df["close"].rolling(30).mean()

    # ---- RSI (14) --------------------------------------------------------
    df["rsi_14"] = _rsi(df["close"], period=14)

    # ---- MACD (12, 26, 9) -----------------------------------------------
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_diff"] = df["macd"] - df["macd_signal"]

    # ---- Bollinger Bands (20, 2) -----------------------------------------
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std(ddof=0)
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_mid"] = bb_mid
    df["bb_lower"] = bb_mid - 2 * bb_std

    # ---- ATR (14) --------------------------------------------------------
    df["atr_14"] = _atr(df, period=14)

    # ---- Returns ---------------------------------------------------------
    df["returns_1"] = df["close"].pct_change(1)
    df["returns_5"] = df["close"].pct_change(5)

    # ---- Volume Z-Score (30-bar rolling) ---------------------------------
    vol_mean = df["volume"].rolling(30).mean()
    vol_std = df["volume"].rolling(30).std(ddof=0)
    df["volume_zscore"] = (df["volume"] - vol_mean) / (vol_std + 1e-9)

    return df[FEATURE_COLUMNS]


def latest_feature_row(bars: pd.DataFrame) -> pd.Series | None:
    """
    Return the most recent fully-computed feature row.

    Returns ``None`` if there are not enough bars to compute any features.
    """
    features = compute_features(bars)
    # Drop rows with any NaN and return the last valid row
    valid = features.dropna()
    if valid.empty:
        return None
    return valid.iloc[-1]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI using exponential smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()
