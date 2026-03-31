from __future__ import annotations

import pandas as pd


def backtest_static_portfolio(price_df: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    returns = price_df[weights.index].pct_change().dropna().copy()
    portfolio_returns = returns.mul(weights, axis=1).sum(axis=1)
    cumulative = (1 + portfolio_returns).cumprod()
    out = pd.DataFrame({
        "portfolio_return": portfolio_returns,
        "portfolio_cumulative": cumulative,
    })
    return out


def benchmark_series(price_df: pd.DataFrame, benchmark: str = "SPY") -> pd.DataFrame:
    bench = price_df[[benchmark]].dropna().copy()
    bench["benchmark_return"] = bench[benchmark].pct_change()
    bench["benchmark_cumulative"] = (1 + bench["benchmark_return"].fillna(0)).cumprod()
    return bench[["benchmark_return", "benchmark_cumulative"]]
