"""Coverage backtests - the part most VaR demos skip.

A VaR model is only useful if its breaches happen at the *rate* it promises and
*don't cluster*. Two classical likelihood-ratio tests check exactly that:

  Kupiec POF (unconditional coverage) - is the breach rate ~ alpha?
  Christoffersen independence - are breaches serially independent, or do
                                       they bunch in volatile periods?

Their sum is Christoffersen's conditional-coverage test. A model that passes both
is calibrated; one that fails independence is dangerous even at the right average
rate, because it under-reserves exactly when stress arrives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .var import POINT_METHODS, rolling_var_forecast


def breaches(var_forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """1 where the realized loss exceeded the forecast VaR, else 0; NaN warm-up
    rows are dropped. A breach is ``realized_return < -VaR``."""
    vf = np.asarray(var_forecast, dtype=float)
    r = np.asarray(realized, dtype=float)
    mask = ~np.isnan(vf)
    return (r[mask] < -vf[mask]).astype(int)


def kupiec_pof(breach: np.ndarray, alpha: float) -> dict:
    """Kupiec proportion-of-failures test. H0: true breach prob == alpha."""
    x = int(breach.sum())
    n = int(breach.size)
    pi_hat = x / n if n else 0.0
    if x == 0 or x == n: # degenerate; nudge off the boundary to keep logs finite
        pi_hat = min(max(pi_hat, 1e-6), 1 - 1e-6)
    ll_null = (n - x) * np.log(1 - alpha) + x * np.log(alpha)
    ll_alt = (n - x) * np.log(1 - pi_hat) + x * np.log(pi_hat)
    lr = -2.0 * (ll_null - ll_alt)
    p = 1.0 - stats.chi2.cdf(lr, df=1)
    return {"breaches": x, "n": n, "breach_rate": x / n if n else float("nan"),
            "expected_rate": alpha, "LR": float(lr), "p_value": float(p),
            "pass": bool(p > 0.05)}


def christoffersen_independence(breach: np.ndarray) -> dict:
    """Christoffersen test that breaches are serially independent (no clustering)."""
    b = np.asarray(breach, dtype=int)
    n00 = n01 = n10 = n11 = 0
    for prev, cur in zip(b[:-1], b[1:]):
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if b.size > 1 else 0.0

    def _ll(p, a, b_):
        if p <= 0 or p >= 1:
            return 0.0
        return a * np.log(1 - p) + b_ * np.log(p)

    ll_null = _ll(pi, n00 + n10, n01 + n11)
    ll_alt = _ll(pi01, n00, n01) + _ll(pi11, n10, n11)
    lr = -2.0 * (ll_null - ll_alt)
    p_value = 1.0 - stats.chi2.cdf(lr, df=1)
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11,
            "LR": float(lr), "p_value": float(p_value), "pass": bool(p_value > 0.05)}


def conditional_coverage(breach: np.ndarray, alpha: float) -> dict:
    """Christoffersen joint test = Kupiec POF + independence (chi-square, df=2)."""
    pof = kupiec_pof(breach, alpha)
    ind = christoffersen_independence(breach)
    lr = pof["LR"] + ind["LR"]
    p = 1.0 - stats.chi2.cdf(lr, df=2)
    return {"LR": float(lr), "p_value": float(p), "pass": bool(p > 0.05)}


def backtest_all(returns: np.ndarray, c: float = 0.99, window: int = 250,
                 methods: list[str] | None = None) -> dict:
    """Roll every method forward and run all three coverage tests on each.

    Returns a dict with a tidy summary table plus the raw VaR-forecast and breach
    series for the plot in the UI.
    """
    alpha = 1.0 - c
    methods = methods or list(POINT_METHODS.keys())
    rows = {}
    var_series: dict[str, np.ndarray] = {}
    breach_series: dict[str, np.ndarray] = {}

    for m in methods:
        vf, realized = rolling_var_forecast(returns, c, m, window=window)
        b = breaches(vf, realized)
        pof = kupiec_pof(b, alpha)
        ind = christoffersen_independence(b)
        cc = conditional_coverage(b, alpha)
        rows[m] = {
            "Breaches": pof["breaches"],
            "Obs": pof["n"],
            "Breach rate": round(pof["breach_rate"], 4),
            "Expected": round(alpha, 4),
            "Kupiec p": round(pof["p_value"], 3),
            "Independence p": round(ind["p_value"], 3),
            "Cond.cov p": round(cc["p_value"], 3),
            "Calibrated?": "yes" if cc["pass"] else "no",
        }
        var_series[m] = vf
        breach_series[m] = b

    summary = pd.DataFrame(rows).T
    # Best-calibrated = breach rate closest to nominal among models that pass.
    summary["_dist"] = (summary["Breach rate"] - alpha).abs()
    summary = summary.sort_values(["Calibrated?", "_dist"],
                                  ascending=[False, True]).drop(columns="_dist")
    return {"summary": summary, "var_series": var_series,
            "breach_series": breach_series, "alpha": alpha, "window": window}
