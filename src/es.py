"""Expected Shortfall (a.k.a. CVaR) - the average loss *given* a VaR breach.

ES is the coherent risk measure VaR is not (it's sub-additive), and regulators
moved to it for exactly that reason. Sign convention everywhere in this package:
VaR and ES are reported as **positive numbers in return units** (a 0.03 VaR means
a 3% loss). ``alpha = 1 - confidence`` is the tail probability.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def es_from_sample(returns: np.ndarray, c: float) -> float:
    """ES estimated directly from a return sample (used by historical / MC / FHS).

    The mean of all losses at or beyond the VaR quantile.
    """
    r = np.asarray(returns, dtype=float)
    alpha = 1.0 - c
    q = np.quantile(r, alpha)
    tail = r[r <= q]
    if tail.size == 0:
        return float(-q)
    return float(-tail.mean())


def parametric_es_normal(mu: float, sigma: float, c: float) -> float:
    """Closed-form ES for a Normal(mu, sigma) loss distribution."""
    alpha = 1.0 - c
    z = stats.norm.ppf(alpha)
    return float(-mu + sigma * stats.norm.pdf(z) / alpha)


def parametric_es_t(mu: float, scale: float, nu: float, c: float) -> float:
    """Closed-form ES for a location-scale Student-t with ``nu`` degrees of freedom.

    ``scale`` is the t scale parameter (not the standard deviation). The standard
    deviation is ``scale * sqrt(nu / (nu - 2))`` for nu > 2.
    """
    alpha = 1.0 - c
    t_a = stats.t.ppf(alpha, nu)
    pdf = stats.t.pdf(t_a, nu)
    factor = (nu + t_a ** 2) / (nu - 1.0)
    return float(-mu + scale * factor * pdf / alpha)
