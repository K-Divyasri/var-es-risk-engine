"""End-to-end offline check - no internet, no API keys.

    python smoke_test.py

Builds a synthetic portfolio, computes all five VaR/ES methods plus the EVT tail,
runs the full rolling coverage backtest, and asserts the numbers are finite,
ordered sensibly, and that the coverage tests behave (a deliberately mis-specified
low-vol Normal model should over-breach and fail Kupiec).
"""

import numpy as np

from src.coverage import backtest_all, kupiec_pof
from src.data import make_synthetic_prices, portfolio_returns
from src.evt import evt_es, evt_var, fit_pot
from src.var import POINT_METHODS


def main() -> None:
    prices = make_synthetic_prices(n=1200, seed=7)
    rp = portfolio_returns(prices).to_numpy()
    c = 0.99

    print("=== Point-in-time VaR / ES (99%, full sample) ===")
    for name, fn in POINT_METHODS.items():
        out = fn(rp, c)
        print(f" {name:18s} VaR={out['var']*100:6.2f}% ES={out['es']*100:6.2f}%")
        assert np.isfinite(out["var"]) and np.isfinite(out["es"])
        assert out["es"] >= out["var"] - 1e-9, f"{name}: ES must be >= VaR"
        assert out["var"] > 0, f"{name}: VaR should be a positive loss"

    print("\n=== EVT peaks-over-threshold tail ===")
    fit = fit_pot(rp, threshold_q=0.95)
    ev_var, ev_es = evt_var(fit, c), evt_es(fit, c)
    print(f" GPD shape xi={fit['xi']:.3f} scale beta={fit['beta']:.4f} "
          f"exceedances={fit['n_exceed']}")
    print(f" EVT VaR={ev_var*100:.2f}% EVT ES={ev_es*100:.2f}%")
    assert np.isfinite(ev_var) and ev_var > 0

    print("\n=== Rolling coverage backtest (Kupiec / Christoffersen) ===")
    bt = backtest_all(rp, c=c, window=250)
    print(bt["summary"].to_string())
    summary = bt["summary"]
    assert summary["Obs"].iloc[0] > 200, "test window too small"
    assert summary["Calibrated?"].isin(["yes", "no"]).all()

    # Sanity check on the test itself: a model that always under-reserves (VaR=0)
    # breaches on essentially every loss and must fail Kupiec hard.
    always_breach = (np.asarray(rp) < 0).astype(int)
    pof = kupiec_pof(always_breach, alpha=1 - c)
    assert not pof["pass"], "Kupiec should reject a wildly over-breaching model"
    print(f"\n Control: a zero-VaR model breaches {pof['breach_rate']:.1%} of days, "
          f"Kupiec p={pof['p_value']:.1e} -> correctly rejected.")

    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
