from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame, forward_days: int = 5) -> pd.DataFrame:
    out = df.copy()
    out["return_1d"] = out["Close"].pct_change()
    out["return_5d"] = out["Close"].pct_change(5)
    out["ma_10"] = out["Close"].rolling(10).mean()
    out["ma_20"] = out["Close"].rolling(20).mean()
    out["ma_ratio_10"] = out["Close"] / out["ma_10"]
    out["ma_ratio_20"] = out["Close"] / out["ma_20"]
    out["vol_20"] = out["return_1d"].rolling(20).std()
    out["rsi_14"] = compute_rsi(out["Close"], 14)
    out["high_low_spread"] = (out["High"] - out["Low"]) / out["Close"]
    out["volume_change"] = out["Volume"].pct_change()
    out["target_forward_return"] = out["Close"].shift(-forward_days) / out["Close"] - 1
    out = out.dropna().copy()
    return out


def feature_columns() -> list[str]:
    return [
        "return_1d",
        "return_5d",
        "ma_ratio_10",
        "ma_ratio_20",
        "vol_20",
        "rsi_14",
        "high_low_spread",
        "volume_change",
    ]
