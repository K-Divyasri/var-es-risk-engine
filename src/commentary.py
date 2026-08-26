"""Plain-English risk commentary generated from the computed figures.

This is deliberately rule-based and dependency-free so the app stays free to host
and works offline. The figures, not prose, are the product - but a one-paragraph
summary is what a risk desk actually circulates each morning. Swap ``write_commentary``
for an LLM call (feed it the same dict) if you want generative phrasing; the rest
of the app doesn't change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def write_commentary(point_table: pd.DataFrame, coverage_summary: pd.DataFrame,
                     c: float, notional: float | None = None) -> str:
    """Compose a short risk note from the VaR/ES table and the coverage backtest."""
    alpha = 1.0 - c
    conf_pct = f"{c * 100:.0f}%"

    # Headline VaR/ES: prefer FHS if present (usually best calibrated), else median.
    pref = "FHS" if "FHS" in point_table.index else point_table.index[0]
    var = float(point_table.loc[pref, "VaR"])
    es = float(point_table.loc[pref, "ES"])

    lines: list[str] = []
    money = ""
    if notional:
        money = f" (~${var * notional:,.0f} VaR / ${es * notional:,.0f} ES on ${notional:,.0f})"
    lines.append(
        f"At {conf_pct} confidence, the **{pref}** model puts 1-day VaR at "
        f"**{var * 100:.2f}%** and Expected Shortfall at **{es * 100:.2f}%**{money}. "
        f"In plain terms: on a typical bad day (worst {alpha * 100:.0f}% of days) the "
        f"portfolio is expected to lose about {var * 100:.2f}%, and when it does breach, "
        f"the average loss is around {es * 100:.2f}%."
    )

    # Dispersion across methods - disagreement is itself a risk signal.
    spread = point_table["VaR"].max() - point_table["VaR"].min()
    if spread > 0.5 * point_table["VaR"].median():
        lines.append(
            f"Methods disagree materially (VaR spans "
            f"{point_table['VaR'].min() * 100:.2f}%-{point_table['VaR'].max() * 100:.2f}%), "
            "which usually means the tail is being driven by a few extreme days - treat "
            "the heavier-tailed estimates (Student-t / FHS / EVT) as the prudent floor."
        )

    # Calibration verdict from the backtest.
    passed = coverage_summary.index[coverage_summary["Calibrated?"] == "yes"].tolist()
    failed = coverage_summary.index[coverage_summary["Calibrated?"] == "no"].tolist()
    if passed:
        lines.append(
            f"Coverage backtest: {', '.join(passed)} pass conditional coverage "
            "(breach rate near nominal, no clustering) and can be trusted; "
            + (f"{', '.join(failed)} fail and should not be relied on as-is."
               if failed else "all selected models are calibrated.")
        )
    else:
        lines.append(
            "Coverage backtest: no model passes conditional coverage on this window - "
            "breaches are either too frequent or clustered. Widen the estimation window "
            "or prefer the volatility-reactive models (EWMA / FHS) before acting on these numbers."
        )

    return "\n\n".join(lines)
