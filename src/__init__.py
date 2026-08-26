"""
VaR / Expected Shortfall Risk Engine.

A small, honest risk engine that computes Value-at-Risk and Expected Shortfall
five different ways - and then *backtests its own accuracy* with the Kupiec and
Christoffersen coverage tests. The coverage backtest is the point: a VaR number
nobody has checked for calibration is decoration.

Public API
----------
    from src.data import make_synthetic_prices, load_yfinance, portfolio_returns
    from src.var import (historical_var, parametric_var, monte_carlo_var,
                         ewma_var, fhs_var, POINT_METHODS)
    from src.evt import fit_pot, evt_var, evt_es
    from src.coverage import backtest_all, kupiec_pof, christoffersen_independence
"""

__all__ = ["data", "var", "es", "evt", "coverage", "commentary"]
__version__ = "0.1.0"
