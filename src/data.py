"""Data loaders and portfolio aggregation.

Two sources: a fully offline synthetic multi-asset generator, and Yahoo Finance.
Everything downstream works on a single portfolio return series (and, where the
method needs it, the underlying asset-return matrix for Monte Carlo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_prices(tickers: list[str] | None = None, n: int = 1000,
                          seed: int = 7, start: str = "2019-01-01") -> pd.DataFrame:
    """Correlated multi-asset price panel for fully offline use.

    Returns are drawn from a multivariate normal with a shared market factor, then
    a few deliberate volatility bursts are injected so the tails are fat and the
    variance clusters - exactly the conditions that separate a well-calibrated VaR
    model from a naive one.
    """
    tickers = tickers or ["AAA", "BBB", "CCC", "DDD"]
    k = len(tickers)
    rng = np.random.default_rng(seed)

    # Single-factor correlation: each asset loads on a common market shock.
    beta = rng.uniform(0.6, 1.3, k)
    idio_vol = rng.uniform(0.008, 0.016, k)
    mkt_vol = 0.010

    mkt = rng.standard_normal(n) * mkt_vol
    # Volatility clustering: scale the whole cross-section during stress windows.
    regime = np.ones(n)
    for _ in range(3):
        s = rng.integers(0, n - 40)
        regime[s:s + rng.integers(15, 40)] *= rng.uniform(2.5, 4.0)
    mkt = mkt * regime

    rets = np.empty((n, k))
    for j in range(k):
        idio = rng.standard_normal(n) * idio_vol[j] * regime
        rets[:, j] = 0.0003 + beta[j] * mkt + idio

    prices = 100.0 * np.cumprod(1.0 + rets, axis=0)
    dates = pd.bdate_range(start=start, periods=n)
    df = pd.DataFrame(prices, index=dates, columns=tickers)
    df.index.name = "date"
    return df


def load_yfinance(tickers: list[str], period: str = "5y",
                  interval: str = "1d") -> pd.DataFrame:
    """Download adjusted close prices for one or more tickers."""
    import yfinance as yf

    raw = yf.download(tickers, period=period, interval=interval,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {tickers!r}.")

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else: # single ticker
        close = raw[["Close"]].copy()
        close.columns = tickers[:1]

    close = close.dropna(how="all").ffill().dropna()
    close.index.name = "date"
    return close


def asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple (arithmetic) daily returns - the right convention for aggregating a
    weighted portfolio, since portfolio simple return == weighted asset returns."""
    return prices.pct_change().dropna(how="any")


def portfolio_returns(prices: pd.DataFrame,
                      weights: np.ndarray | None = None) -> pd.Series:
    """Weighted portfolio return series. Weights default to equal-weight."""
    rets = asset_returns(prices)
    k = rets.shape[1]
    if weights is None:
        weights = np.ones(k) / k
    weights = np.asarray(weights, dtype=float)
    if weights.shape[0] != k:
        raise ValueError(f"Expected {k} weights, got {weights.shape[0]}.")
    weights = weights / weights.sum()
    port = rets.to_numpy() @ weights
    return pd.Series(port, index=rets.index, name="portfolio")
