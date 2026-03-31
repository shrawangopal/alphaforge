from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def portfolio_stats(weights: np.ndarray, expected_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float = 0.02):
    port_return = np.sum(expected_returns * weights) * 252
    port_vol = np.sqrt(weights.T @ cov_matrix @ weights) * np.sqrt(252)
    sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else 0.0
    return port_return, port_vol, sharpe


def optimize_portfolio(
    expected_returns: pd.Series,
    returns_df: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 0.25,
    risk_free_rate: float = 0.02,
) -> pd.Series:
    tickers = expected_returns.index.tolist()
    mu = expected_returns.values
    cov = returns_df[tickers].cov().values
    n = len(tickers)

    def negative_sharpe(weights: np.ndarray) -> float:
        _, _, sharpe = portfolio_stats(weights, mu, cov, risk_free_rate)
        return -sharpe

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((min_weight, max_weight) for _ in range(n))
    init = np.ones(n) / n

    result = minimize(negative_sharpe, init, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return pd.Series(init, index=tickers)
    return pd.Series(result.x, index=tickers)
