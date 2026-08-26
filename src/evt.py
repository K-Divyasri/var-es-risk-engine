"""Extreme Value Theory - peaks-over-threshold (POT) tail model.

The historical/parametric methods describe the *whole* distribution and read its
tail. EVT does the opposite: it ignores the body and fits a Generalized Pareto
Distribution (GPD) to the exceedances over a high threshold, which is the
distribution those exceedances provably converge to (Pickands-Balkema-de Haan).
For deep tails (99%+) this is the principled choice.

Losses are positive numbers (a 4% loss is 0.04).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def fit_pot(returns: np.ndarray, threshold_q: float = 0.95) -> dict:
    """Fit a GPD to losses exceeding the ``threshold_q`` quantile of losses.

    Returns the threshold ``u``, GPD shape ``xi`` and scale ``beta``, the exceedance
    count and the total sample size - everything the VaR/ES formulas below need.
    """
    losses = -np.asarray(returns, dtype=float)
    u = np.quantile(losses, threshold_q)
    exceed = losses[losses > u] - u
    if exceed.size < 10:
        raise ValueError("Too few tail exceedances to fit a GPD; lower the threshold.")
    # genpareto.fit with loc fixed at 0 (exceedances start at 0 by construction).
    xi, _, beta = stats.genpareto.fit(exceed, floc=0.0)
    return {"u": float(u), "xi": float(xi), "beta": float(beta),
            "n_exceed": int(exceed.size), "n": int(losses.size)}


def evt_var(fit: dict, c: float = 0.99) -> float:
    """POT VaR at confidence ``c`` from a fitted GPD (McNeil-Frey tail estimator)."""
    alpha = 1.0 - c
    u, xi, beta = fit["u"], fit["xi"], fit["beta"]
    ratio = fit["n"] / fit["n_exceed"]
    arg = ratio * alpha
    if abs(xi) < 1e-8: # Gumbel limit
        return float(u - beta * np.log(arg))
    return float(u + (beta / xi) * (arg ** (-xi) - 1.0))


def evt_es(fit: dict, c: float = 0.99) -> float:
    """POT Expected Shortfall (only finite when the GPD shape xi < 1)."""
    xi, beta, u = fit["xi"], fit["beta"], fit["u"]
    var = evt_var(fit, c)
    if xi >= 1.0:
        return float("inf")
    return float((var + beta - xi * u) / (1.0 - xi))
