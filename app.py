"""Streamlit UI for the VaR / Expected Shortfall Risk Engine.

    streamlit run app.py

Build a portfolio, read today's VaR/ES five ways plus an EVT tail estimate, then -
the part that matters - see each method's rolling coverage backtest (Kupiec /
Christoffersen) and the breach plot that proves whether the model is calibrated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.commentary import write_commentary
from src.coverage import backtest_all
from src.data import (asset_returns, load_yfinance, make_synthetic_prices,
                      portfolio_returns)
from src.evt import evt_es, evt_var, fit_pot
from src.var import POINT_METHODS, monte_carlo_var

st.set_page_config(page_title="VaR / ES Risk Engine", page_icon="", layout="wide")
st.title(" VaR / Expected Shortfall Risk Engine")
st.caption(
    "Five VaR methods, Expected Shortfall, an EVT tail - and a coverage backtest "
    "that checks whether the numbers are actually calibrated. Educational, not advice."
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Portfolio")
    source = st.radio("Data source", ["Demo (synthetic)", "Yahoo Finance"], index=0)

    if source == "Yahoo Finance":
        tickers_raw = st.text_input("Tickers (comma-separated)", "SPY, TLT, GLD")
        tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
        period = st.selectbox("History", ["2y", "5y", "10y", "max"], index=1)
    else:
        n_days = st.slider("Days", 500, 2500, 1200, step=100)
        seed = st.number_input("Random seed", 0, 9999, 7)
        tickers = ["AAA", "BBB", "CCC", "DDD"]

    weights_raw = st.text_input(
        "Weights (comma-separated, optional)", "",
        help="Blank = equal weight. Auto-normalized to sum to 1.")

    st.header("Risk parameters")
    conf_pct = st.select_slider("Confidence", options=[90, 95, 97.5, 99, 99.5],
                                value=99)
    c = conf_pct / 100.0
    window = st.slider("Backtest estimation window (days)", 100, 500, 250, step=25,
                       help="Trailing window each method uses to forecast tomorrow's VaR.")
    notional = st.number_input("Portfolio notional ($, optional)", 0, 1_000_000_000,
                               1_000_000, step=100_000)

    st.header("Methods")
    methods = st.multiselect("Compare", list(POINT_METHODS.keys()),
                             default=list(POINT_METHODS.keys()))
    use_mc = st.checkbox("Add Monte Carlo (point estimate)", value=True)

    run = st.button("▶ Run risk engine", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _load(source, tickers, **kw):
    if source == "Yahoo Finance":
        return load_yfinance(tickers, period=kw["period"])
    return make_synthetic_prices(tickers=tickers, n=kw["n_days"], seed=kw["seed"])


if not run:
    st.info("Set up the portfolio in the sidebar, then click **Run risk engine**.")
    st.stop()

if not methods:
    st.error("Select at least one method.")
    st.stop()

# --------------------------------------------------------------------------- #
# Load + build portfolio
# --------------------------------------------------------------------------- #
try:
    if source == "Yahoo Finance":
        prices = _load(source, tuple(tickers), period=period)
    else:
        prices = _load(source, tuple(tickers), n_days=n_days, seed=seed)
except Exception as exc: # noqa: BLE001
    st.error(f"Could not load data: {exc}")
    st.stop()

cols = list(prices.columns)
if weights_raw.strip():
    try:
        w = np.array([float(x) for x in weights_raw.split(",")])
        if len(w) != len(cols):
            raise ValueError(f"need {len(cols)} weights for {cols}")
    except Exception as exc: # noqa: BLE001
        st.error(f"Bad weights: {exc}")
        st.stop()
else:
    w = np.ones(len(cols)) / len(cols)
w = w / w.sum()

rp = portfolio_returns(prices, w)
rp_arr = rp.to_numpy()
R = asset_returns(prices).to_numpy()

c1, c2, c3 = st.columns(3)
c1.metric("Assets", len(cols))
c2.metric("Return observations", f"{len(rp):,}")
c3.metric("Confidence / tail", f"{conf_pct}% (α={1 - c:.3f})")
st.caption("Weights: " + ", ".join(f"{t} {wi:.0%}" for t, wi in zip(cols, w)))

# --------------------------------------------------------------------------- #
# Point-in-time VaR / ES
# --------------------------------------------------------------------------- #
st.subheader(f" Today's 1-day VaR / ES at {conf_pct}%")

rows = {}
for m in methods:
    out = POINT_METHODS[m](rp_arr, c)
    rows[m] = {"VaR": out["var"], "ES": out["es"]}
if use_mc:
    mc = monte_carlo_var(R, w, c=c, dist="t")
    rows["MonteCarlo-t"] = {"VaR": mc["var"], "ES": mc["es"]}

point = pd.DataFrame(rows).T

# EVT tail (its own panel below, but include in the table for comparison)
try:
    fit = fit_pot(rp_arr, threshold_q=0.95)
    point.loc["EVT (POT)"] = {"VaR": evt_var(fit, c), "ES": evt_es(fit, c)}
except ValueError:
    fit = None

disp = point.copy()
disp["VaR"] = (disp["VaR"] * 100).round(2).astype(str) + "%"
disp["ES"] = (disp["ES"] * 100).round(2).astype(str) + "%"
if notional:
    disp["VaR ($)"] = (point["VaR"] * notional).round(0).map("${:,.0f}".format)
    disp["ES ($)"] = (point["ES"] * notional).round(0).map("${:,.0f}".format)

left, right = st.columns([1.1, 1])
with left:
    st.dataframe(disp, use_container_width=True)
    st.caption(
        "ES ≥ VaR always (it's the average of the losses *beyond* VaR). Heavier-tailed "
        "methods (Student-t, FHS, EVT) sit above the Normal - that gap is the fat tail "
        "the Normal pretends isn't there.")
with right:
    bar = go.Figure()
    bar.add_trace(go.Bar(x=point.index, y=point["VaR"] * 100, name="VaR"))
    bar.add_trace(go.Bar(x=point.index, y=point["ES"] * 100, name="ES"))
    bar.update_layout(height=320, barmode="group", yaxis_title="loss (%)",
                      legend=dict(orientation="h"), margin=dict(t=10))
    st.plotly_chart(bar, use_container_width=True)

# --------------------------------------------------------------------------- #
# EVT panel
# --------------------------------------------------------------------------- #
if fit is not None:
    st.subheader(" Extreme Value Theory - peaks-over-threshold tail")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("GPD shape ξ", f"{fit['xi']:.3f}",
              help="ξ>0 ⇒ heavy (power-law) tail. ξ≥1 ⇒ ES is infinite.")
    e2.metric("GPD scale β", f"{fit['beta']:.4f}")
    e3.metric("Threshold (95%)", f"{fit['u'] * 100:.2f}%")
    e4.metric("Exceedances", f"{fit['n_exceed']}")
    st.caption(
        "EVT fits only the exceedances over a high threshold - the distribution they "
        "*provably* converge to - instead of forcing one curve through the whole sample. "
        "It's the principled choice for deep tails (99%+).")

# --------------------------------------------------------------------------- #
# Coverage backtest - the differentiator
# --------------------------------------------------------------------------- #
st.subheader(" Coverage backtest - is the model actually calibrated?")
st.caption(
    "Each method is rolled forward over history, forecasting tomorrow's VaR from a "
    f"trailing {window}-day window. We then count breaches and run the **Kupiec** "
    "(right breach rate?) and **Christoffersen** (breaches independent, not clustered?) "
    "tests. p > 0.05 = can't reject calibration. This is what separates a real risk "
    "model from a plausible-looking number.")

with st.spinner("Rolling every method forward and running coverage tests…"):
    bt = backtest_all(rp_arr, c=c, window=window, methods=methods)

summary = bt["summary"]


def _style(row):
    color = "background-color: #e8f5e9" if row["Calibrated?"] == "yes" else "background-color: #fdecea"
    return [color] * len(row)


st.dataframe(summary.style.apply(_style, axis=1), use_container_width=True)
st.caption(
    "Breach rate should hover near the expected α. A model failing **independence** is "
    "the dangerous case: right on average, but its breaches bunch in volatile spells - "
    "exactly when you need the buffer. The volatility-reactive models (EWMA, FHS) "
    "usually win here.")

# --------------------------------------------------------------------------- #
# Breach plot
# --------------------------------------------------------------------------- #
st.subheader(" Breach plot")
pick = st.selectbox("Method", list(bt["var_series"].keys()),
                    index=list(bt["var_series"].keys()).index(summary.index[0]))
vf = bt["var_series"][pick]
mask = ~np.isnan(vf)
idx = rp.index[mask]
realized = rp_arr[mask]
varline = -vf[mask]
breach_pts = realized < varline

fig = go.Figure()
fig.add_trace(go.Scatter(x=idx, y=realized * 100, name="daily return",
                         line=dict(color="#9aa0a6", width=1)))
fig.add_trace(go.Scatter(x=idx, y=varline * 100, name=f"−VaR ({conf_pct}%)",
                         line=dict(color="#2E86DE", width=1.5)))
fig.add_trace(go.Scatter(x=idx[breach_pts], y=realized[breach_pts] * 100,
                         name="breach", mode="markers",
                         marker=dict(color="#d93025", size=7, symbol="x")))
fig.update_layout(height=420, yaxis_title="return (%)", legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)
st.caption(f"{int(breach_pts.sum())} breaches in {int(mask.sum())} days "
           f"({breach_pts.mean():.2%}); nominal α = {1 - c:.2%}.")

# --------------------------------------------------------------------------- #
# Auto commentary
# --------------------------------------------------------------------------- #
st.subheader(" Daily risk note")
st.markdown(write_commentary(point.loc[[m for m in methods if m in point.index]],
                             summary, c, notional or None))

st.divider()
st.caption(
    "Methods: historical, parametric (Normal & Student-t), Monte Carlo on the asset "
    "covariance, EWMA, and filtered historical simulation; EVT for the deep tail; "
    "Kupiec + Christoffersen for coverage. See ../project-specs/07-var-es-risk-engine.md.")
