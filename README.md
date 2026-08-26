# VaR / Expected Shortfall Risk Engine

Most Value-at-Risk demos print a number and stop. They never check whether that
number is **calibrated** - whether losses actually breach it at the promised rate,
and whether the breaches cluster. This engine computes VaR and Expected Shortfall
**five ways**, adds an Extreme-Value-Theory tail, and then **backtests its own
accuracy** with the Kupiec and Christoffersen coverage tests.

> **Educational project, not financial advice.**

---

## Why this is the differentiator

A VaR figure nobody has validated is decoration. The hireable skill is proving
calibration:

- **Kupiec POF** - does the breach rate match the nominal α? (unconditional coverage)
- **Christoffersen independence** - are breaches serially independent, or do they
  bunch in volatile periods? A model that's right *on average* but clusters its
  breaches under-reserves exactly when stress hits - the dangerous failure mode.
- **Conditional coverage** - the joint test (Kupiec + independence).

On real (and realistic synthetic) data you'll typically see the **Normal**
variance-covariance model fail - it ignores fat tails and volatility clustering -
while **filtered historical simulation** and **Student-t** stay calibrated. Showing
*which* method is best calibrated and *why* is the point.

---

## What it computes

**VaR / ES methods**
- **Historical simulation** - empirical quantile, no distribution assumed
- **Parametric (variance-covariance)** - Normal and **Student-t** (fat-tailed)
- **Monte Carlo** - simulates correlated asset returns from the covariance matrix
  (Normal or multivariate-t), aggregates to portfolio P&L, reads the tail
- **EWMA** - RiskMetrics exponentially-weighted volatility, a one-step-ahead forecast
- **Filtered Historical Simulation (FHS)** - empirical tail of EWMA-standardized
  shocks, re-scaled by tomorrow's forecast vol (captures volatility clustering)

**Tail model**
- **Extreme Value Theory** - peaks-over-threshold, fitting a Generalized Pareto
  Distribution to the exceedances. The principled choice for deep tails.

**Expected Shortfall (CVaR)** for every method - the coherent, sub-additive risk
measure regulators moved to.

---

## How it stays honest

- **No lookahead.** The rolling backtest forecasts day *t*'s VaR using only the
  trailing window strictly before *t*. The EWMA/FHS volatility recursion
  (`σ²_t = λσ²_{t-1} + (1-λ)r²_{t-1}`) is a genuine one-step-ahead forecast.
- **The model grades itself.** Every run reports Kupiec / Christoffersen p-values,
  not just a VaR number.
- **A built-in control.** The smoke test confirms a deliberately broken (zero-VaR)
  model breaches ~50% of days and is *correctly rejected* by Kupiec - proof the
  test has teeth.

---

## Project structure

```
var-es-risk-engine/
├── app.py # Streamlit UI: VaR/ES table, EVT, coverage backtest, breach plot
├── requirements.txt
├── smoke_test.py # offline end-to-end check (synthetic data)
└── src/
    ├── data.py # synthetic + yfinance loaders, portfolio aggregation
    ├── var.py # historical, parametric, Monte Carlo, EWMA, FHS + rolling engine
    ├── es.py # Expected Shortfall (sample + closed-form Normal/Student-t)
    ├── evt.py # peaks-over-threshold GPD tail (VaR & ES)
    ├── coverage.py # Kupiec + Christoffersen tests, rolling backtest driver
    └── commentary.py # plain-English risk note from the figures
```

---

## Run it locally

```bash
cd var-es-risk-engine

python -m venv .venv
.venv\Scripts\activate # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt

python smoke_test.py # offline sanity check
streamlit run app.py # UI at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed first run, then switch to
**Yahoo Finance** with a few tickers (`SPY, TLT, GLD`) and optional weights.

---

## Use it from code

```python
from src.data import make_synthetic_prices, portfolio_returns
from src.var import historical_var, fhs_var, parametric_var
from src.coverage import backtest_all

prices = make_synthetic_prices(n=1200)
rp = portfolio_returns(prices).to_numpy() # equal-weight portfolio returns

historical_var(rp, c=0.99) # {'var': ..., 'es': ...}
fhs_var(rp, c=0.99)

bt = backtest_all(rp, c=0.99, window=250) # rolling coverage backtest
print(bt["summary"]) # Kupiec / Christoffersen per method
```

---

## Deploy free

- **Streamlit Community Cloud** (free, no card) - point it at `app.py`.
- **Hugging Face Spaces** (Streamlit SDK, free).
- **Docker** (`Dockerfile` included) on Render/Railway/Fly - reads `$PORT`.

No API keys, no paid services - synthetic data plus Yahoo Finance.

---

## Extending it (v2 ideas)

- Swap the EWMA filter in FHS for a proper **GARCH(1,1)** via the `arch` package
  (already an optional dependency) for a sharper volatility forecast.
- Wire `commentary.write_commentary` to an LLM for generative phrasing - it already
  receives the full figure set; nothing else changes.
- Add **incremental** covariance/vol updates so the live VaR refreshes per tick.

## Honest limitations

- Single-period (1-day) VaR; multi-day scaling (square-root-of-time) is a known
  approximation that breaks under fat tails - left out deliberately.
- The rolling backtest uses EWMA-filtered FHS, not refit-every-day GARCH, for speed.
- Coverage tests are asymptotic χ²; with very few breaches their power is limited.
- Past tail behavior doesn't guarantee future tail behavior.

## License
MIT - do whatever you like, no warranty.
