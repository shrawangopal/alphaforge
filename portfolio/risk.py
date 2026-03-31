from __future__ import annotations

import numpy as np
import pandas as pd


def compute_portfolio_returns(returns_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    aligned = returns_df[weights.index].dropna().copy()
    return aligned.mul(weights, axis=1).sum(axis=1)


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    return float(np.percentile(returns.dropna(), (1 - confidence) * 100))


def expected_shortfall(returns: pd.Series, confidence: float = 0.95) -> float:
    var_cutoff = value_at_risk(returns, confidence)
    tail = returns[returns <= var_cutoff]
    return float(tail.mean()) if len(tail) > 0 else 0.0


def max_drawdown(cumulative_returns: pd.Series) -> float:
    peak = cumulative_returns.cummax()
    drawdown = cumulative_returns / peak - 1
    return float(drawdown.min())


def summarize_risk(returns: pd.Series, risk_free_rate: float = 0.02) -> dict[str, float]:
    ann_return = float((1 + returns.mean()) ** 252 - 1)
    ann_vol = float(returns.std() * np.sqrt(252))
    sharpe = float((ann_return - risk_free_rate) / ann_vol) if ann_vol > 0 else 0.0
    cumulative = (1 + returns).cumprod()
    return {
        "annual_return": ann_return,
        "annual_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "var_95": value_at_risk(returns, 0.95),
        "expected_shortfall_95": expected_shortfall(returns, 0.95),
        "max_drawdown": max_drawdown(cumulative),
    }
