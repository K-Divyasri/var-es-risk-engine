"""Value-at-Risk estimators.

Five families, each returning a ``{"var": ..., "es": ...}`` dict in positive
return units at confidence ``c`` (tail probability ``alpha = 1 - c``):

  historical - empirical quantile of past returns (no distribution assumed)
  parametric - Normal or Student-t variance-covariance VaR
  monte_carlo - simulate correlated asset returns, aggregate, then read the tail
  ewma - parametric VaR on a RiskMetrics EWMA volatility forecast
  fhs - filtered historical simulation: empirical tail of EWMA-standardized
                 returns, re-scaled by tomorrow's forecast volatility

The EWMA / FHS volatility recursion is a genuine one-step-ahead forecast
(sigma_t uses only information through t-1), which is what makes the rolling
backtest in ``coverage.py`` lookahead-free and updateable as new bars arrive.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .es import (es_from_sample, parametric_es_normal, parametric_es_t)


# --------------------------------------------------------------------------- #
# Point estimators (operate on a 1-D portfolio return array)
# --------------------------------------------------------------------------- #
def historical_var(returns: np.ndarray, c: float = 0.99) -> dict:
    r = np.asarray(returns, dtype=float)
    alpha = 1.0 - c
    q = np.quantile(r, alpha)
    return {"var": float(-q), "es": es_from_sample(r, c)}


def parametric_var(returns: np.ndarray, c: float = 0.99,
                   dist: str = "normal") -> dict:
    r = np.asarray(returns, dtype=float)
    alpha = 1.0 - c
    mu = float(r.mean())
    sd = float(r.std(ddof=1))

    if dist == "normal":
        z = stats.norm.ppf(alpha)
        var = -(mu + sd * z)
        es = parametric_es_normal(mu, sd, c)
        return {"var": float(var), "es": float(es)}

    if dist == "t":
        nu = _student_t_dof(r)
        scale = sd * np.sqrt((nu - 2.0) / nu) # match the sample std
        t_a = stats.t.ppf(alpha, nu)
        var = -(mu + scale * t_a)
        es = parametric_es_t(mu, scale, nu, c)
        return {"var": float(var), "es": float(es)}

    raise ValueError("dist must be 'normal' or 't'.")


def monte_carlo_var(asset_returns: np.ndarray, weights: np.ndarray,
                    c: float = 0.99, n_sims: int = 50_000,
                    dist: str = "normal", seed: int = 0) -> dict:
    """Monte Carlo VaR at the *portfolio* level from the asset covariance.

    Fits a mean vector and covariance to the asset-return matrix, draws ``n_sims``
    correlated scenarios (Normal or multivariate Student-t), aggregates each to a
    portfolio P&L with ``weights``, then reads the tail empirically. This is the
    method that actually uses the cross-asset correlation structure.
    """
    R = np.asarray(asset_returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    mu = R.mean(axis=0)
    cov = np.cov(R, rowvar=False)
    rng = np.random.default_rng(seed)

    if dist == "normal":
        sims = rng.multivariate_normal(mu, cov, size=n_sims)
    elif dist == "t":
        nu = _student_t_dof(R @ w)
        # Scale cov so the multivariate-t covariance matches the sample cov.
        chol = np.linalg.cholesky(cov * (nu - 2.0) / nu + 1e-12 * np.eye(len(mu)))
        z = rng.standard_normal((n_sims, len(mu))) @ chol.T
        g = rng.chisquare(nu, n_sims) / nu
        sims = mu + z / np.sqrt(g)[:, None]
    else:
        raise ValueError("dist must be 'normal' or 't'.")

    port = sims @ w
    return historical_var(port, c) # empirical tail of the simulated P&L


def ewma_var(returns: np.ndarray, c: float = 0.99, lam: float = 0.94) -> dict:
    """Parametric-Normal VaR scaled by the EWMA one-step-ahead volatility."""
    r = np.asarray(returns, dtype=float)
    sigma = ewma_vol(r, lam)[-1]
    alpha = 1.0 - c
    z = stats.norm.ppf(alpha)
    mu = float(r.mean())
    var = -(mu + sigma * z)
    es = parametric_es_normal(mu, sigma, c)
    return {"var": float(var), "es": float(es)}


def fhs_var(returns: np.ndarray, c: float = 0.99, lam: float = 0.94) -> dict:
    """Filtered Historical Simulation.

    Standardize past returns by their EWMA vol, take the empirical tail of those
    standardized shocks, then re-inflate by tomorrow's forecast vol. Keeps the fat
    tails of history while reacting to current volatility - usually the best
    calibrated of the lot.
    """
    r = np.asarray(returns, dtype=float)
    sig = ewma_vol(r, lam)
    z = r / np.where(sig > 0, sig, np.nan)
    z = z[np.isfinite(z)]
    sigma_next = sig[-1]
    alpha = 1.0 - c
    zq = np.quantile(z, alpha)
    var = -(sigma_next * zq)
    # ES from the scaled standardized tail.
    tail = z[z <= zq]
    es = float(-sigma_next * tail.mean()) if tail.size else float(var)
    return {"var": float(var), "es": es}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ewma_vol(returns: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics EWMA conditional volatility, as a one-step-ahead forecast.

    sigma^2_t = lam * sigma^2_{t-1} + (1 - lam) * r^2_{t-1}, so ``sigma[t]`` depends
    only on returns strictly before ``t`` and is a legitimate forecast of bar ``t``.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    var = np.empty(n)
    var[0] = np.var(r[:20]) if n >= 20 else np.var(r) if n > 1 else r[0] ** 2
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return np.sqrt(var)


def _student_t_dof(returns: np.ndarray) -> float:
    """Degrees of freedom implied by the sample excess kurtosis (fast and stable).

    For a Student-t, excess kurtosis = 6 / (nu - 4), nu > 4. Clamped to a sensible
    range so heavy/near-normal samples both behave.
    """
    k = stats.kurtosis(returns, fisher=True, bias=False)
    if k <= 0.1:
        return 30.0
    nu = 6.0 / k + 4.0
    return float(np.clip(nu, 4.5, 30.0))


# Registry used by the UI and the rolling backtest. MC is excluded from the rolling
# loop (it is a variance-covariance method, so it tracks parametric there) but is
# available for the point-in-time panel.
POINT_METHODS = {
    "Historical": lambda r, c: historical_var(r, c),
    "Parametric-Normal": lambda r, c: parametric_var(r, c, dist="normal"),
    "Parametric-t": lambda r, c: parametric_var(r, c, dist="t"),
    "EWMA-Normal": lambda r, c: ewma_var(r, c),
    "FHS": lambda r, c: fhs_var(r, c),
}


def rolling_var_forecast(returns: np.ndarray, c: float, method: str,
                         window: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Walk forward: for each day t >= window, forecast VaR from the trailing
    ``window`` returns [t-window, t), then return it alongside the realized return.

    Returns ``(var_forecast, realized)`` arrays aligned to the original index, with
    NaN in the var forecast for the warm-up period. No lookahead: day t's VaR never
    sees day t's return.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    fn = POINT_METHODS[method]
    var_fc = np.full(n, np.nan)
    for t in range(window, n):
        var_fc[t] = fn(r[t - window:t], c)["var"]
    return var_fc, r
