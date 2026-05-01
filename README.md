# KalmanPairs

**KalmanPairs** is a statistical arbitrage research engine that tests for cointegration between GLD and GDX using the Johansen procedure, estimates a time-varying hedge ratio via Kalman filter, detects market regimes using a Hidden Markov Model, and backtests a mean-reversion trading strategy on real ETF data pulled from yfinance.

---

## The Core Insight

Most pairs trading implementations use a **static OLS hedge ratio** -- estimated once on the full sample and never updated. This is wrong in practice.

The relationship between GLD and GDX shifts continuously:
- Mining cost inflation causes GDX to underperform gold
- Leverage in miner balance sheets amplifies moves asymmetrically during vol spikes
- Macro regimes (risk-on vs. risk-off) change the GLD/GDX correlation structure
- The 2020 COVID crash and 2022 rate hike cycle both structurally shifted the pair

**KalmanPairs uses a Kalman filter to estimate a dynamic, time-varying hedge ratio beta(t)** that adapts in real time. The spread is computed using this evolving coefficient rather than a fixed OLS estimate, making the signal significantly more robust to structural drift.

---

## Architecture

```
┌-----------------------------------------------------------------┐
|                        KalmanPairs Pipeline                     |
|                                                                 |
|  Layer 1: Data          Layer 2: Cointegration                  |
|  --------------         ---------------------                   |
|  yfinance download  ->   ADF (I(1) check)                        |
|  CSV caching        ->   Engle-Granger (baseline)                |
|  Log transform      ->   Johansen (primary, ML-based)            |
|  Train/test split                                               |
|                                                                 |
|  Layer 3a: Kalman       Layer 3b: Regime                        |
|  ---------------        -----------------                       |
|  State: beta(t) ~ RW   ->   2-state HMM on spread returns          |
|  Obs: GLD = beta·GDX   ->   Label: mean-rev vs. trending           |
|  P/U recursion      ->   Decode on test set                      |
|                                                                 |
|  Layer 4: Backtest (out-of-sample only)                         |
|  --------------------------------------                         |
|  Entry: |z| > 2.0 ∧ HMM = mean-reverting                       |
|  Exit:  |z| < 0.5                                               |
|  PnL attribution: filtered vs. unfiltered                       |
└-----------------------------------------------------------------┘
```

---

## Mathematical Formulation

### State Space Model (Kalman Filter)

The hedge ratio beta(t) is modelled as a latent state that evolves as a random walk:

**Transition equation** (state evolution):
```
beta_t = beta_{t-1} + eta_t,    eta_t ~ N(0, Q)
```

**Observation equation** (measurement):
```
y_t = x_t · beta_t + eps_t,  eps_t ~ N(0, R)
```

where `y_t = log(GLD_t)` and `x_t = log(GDX_t)`.

**Kalman Recursion:**

*Predict step:*
```
beta_{t|t-1} = beta_{t-1|t-1}
P_{t|t-1} = P_{t-1|t-1} + Q
```

*Update step:*
```
nu_t       = y_t - x_t · beta_{t|t-1}            (innovation)
S_t       = x_t² · P_{t|t-1} + R             (innovation variance)
K_t       = P_{t|t-1} · x_t / S_t            (Kalman gain)
beta_{t|t}   = beta_{t|t-1} + K_t · nu_t           (filtered state)
P_{t|t}   = (1 - K_t · x_t) · P_{t|t-1}     (filtered covariance)
```

**Hyperparameters:** R = Var(OLS residuals), Q = R / 1000. A high Q allows beta to track faster; a low Q smooths the estimate.

### Spread and Z-Score

```
s(t) = log(GLD_t) − beta(t) · log(GDX_t)        (dynamic spread)

z(t) = (s(t) − mu_hat_t) / sigma_hat_t                  (rolling z-score, window=63 days)
```

### Johansen Cointegration Test

*Trace statistic:*
```
lambda__trace(r) = −T sum_{i=r+1}^{k} ln(1 − lambda_̂_i)
```

*Maximum eigenvalue statistic:*
```
lambda__max(r) = −T ln(1 − lambda_̂_{r+1})
```

H₀: at most r cointegrating vectors. Critical values at 90/95/99% from Osterwald-Lenum (1992).

---

## Project Structure

```
kalmanpairs/
├-- README.md
├-- requirements.txt
├-- cli.py                          ← pipeline orchestrator
├-- data/
|   └-- gld_gdx_prices.csv         ← cached after first download
├-- outputs/
|   ├-- cointegration_report.md    ← ADF + EG + Johansen results
|   ├-- backtest_report.md         ← trade log + metrics table
|   ├-- dashboard_screenshot.png   ← 6-panel research dashboard
|   └-- hedge_ratio_series.csv     ← Kalman beta(t) time series
├-- src/kalmanpairs/
|   ├-- data/
|   |   ├-- loader.py              ← yfinance downloader + CSV cache
|   |   ├-- preprocess.py          ← log transform, train/test split
|   |   └-- synthetic.py           ← realistic synthetic data (offline dev)
|   ├-- cointegration/
|   |   ├-- adf.py                 ← ADF unit-root test
|   |   ├-- engle_granger.py       ← Engle-Granger (baseline)
|   |   └-- johansen.py            ← Johansen test (primary)
|   ├-- kalman/
|   |   ├-- filter.py              ← Kalman filter recursion
|   |   └-- spread.py              ← dynamic spread + z-score
|   ├-- regime/
|   |   └-- hmm.py                 ← 2-state Gaussian HMM
|   ├-- backtest/
|   |   ├-- engine.py              ← event-driven backtest loop
|   |   ├-- metrics.py             ← Sharpe, drawdown, win rate
|   |   └-- attribution.py         ← filtered vs. unfiltered PnL
|   └-- visualization/
|       ├-- plots.py               ← individual chart functions
|       └-- dashboard.py           ← 6-panel dashboard
└-- tests/
    ├-- test_kalman.py             ← Kalman filter math
    ├-- test_cointegration.py      ← ADF, EG, Johansen
    ├-- test_spread.py             ← spread + z-score
    └-- test_backtest.py           ← engine, PnL, metrics
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/kalmanpairs.git
cd kalmanpairs
pip install -r requirements.txt

# 2. Download data (requires internet -- saves to data/gld_gdx_prices.csv)
python cli.py --download

# 3. Run the full pipeline
python cli.py --run

# 4. (Re-download if needed)
python cli.py --download --force --run
```

After `--run`, check `outputs/`:
- `dashboard_screenshot.png` -- the 6-panel dashboard
- `cointegration_report.md` -- statistical test results
- `backtest_report.md` -- trade log and performance metrics

---

## Dashboard

The dashboard shows six panels:

| Panel | Content |
|-------|---------|
| 1 | GLD vs GDX log prices with train/test split line |
| 2 | Dynamic Kalman beta(t) vs static OLS hedge ratio |
| 3 | Spread z-score with ±2.0 entry and ±0.5 exit thresholds |
| 4 | HMM regime overlay (mean-reverting = green, trending = orange) |
| 5 | Cumulative PnL: regime-filtered vs. unfiltered |
| 6 | Drawdown curve |

---

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

53 tests covering:
- Kalman gain bounds, variance reduction, convergence to OLS, beta tracking
- ADF correctly identifies I(1) series and stationary series
- Johansen detects cointegration, extracts normalised cointegrating vectors
- Spread computation is mathematically correct vs. hand-calculated baseline
- Backtest PnL is symmetric for long/short, decreases with slippage, zero on zero move
- Regime blocking reduces trade count; position series stays in {−1, 0, +1}

---

## Key Design Decisions

**Why Johansen over Engle-Granger?** The Johansen test is ML-based (not two-step OLS), handles multiple cointegrating vectors, and provides critical values for the full system. EG is included as a baseline but is less reliable.

**Why a Kalman filter over rolling OLS?** Rolling OLS has a hard window boundary -- it weights old and new data equally within the window and ignores data outside it. The Kalman filter is optimal (minimum variance) under the random-walk state model, and its posterior variance P(t) gives a natural measure of uncertainty in beta.

**Why HMM over threshold-based regime detection?** Threshold rules (e.g., "high vol = trending") require manual calibration and break across different pairs. The HMM learns the regime structure from data, produces probabilistic state assignments, and provides transition dynamics.

**Why out-of-sample only?** Cointegration, Q/R noise calibration, OLS beta, and HMM are all fitted on the training set (80%). Regime decoding and all trades are strictly on the test set. In-sample backtest results are not reported -- they're irrelevant to real-world performance.

---

## Known Limitations and When the Strategy Fails

**Structural breaks:** If the cointegrating relationship permanently breaks -- for example, if a major miner starts a large hedging program that de-links GDX from gold -- the spread will trend rather than mean-revert and the strategy will lose money continuously until stopped.

**Regime misclassification:** The HMM labels regimes by variance alone (low var = mean-reverting). During a volatility regime shift with low but one-directional spread moves, the HMM may incorrectly label a trending period as mean-reverting.

**No dollar neutrality:** The backtest uses 1 unit of GLD and beta units of GDX. This is not dollar-neutral -- a decline in GLD price affects absolute exposure. A production system would size trades in dollar terms.

**Transaction cost underestimation:** The $0.001 slippage model ignores: market impact (relevant at scale), ETF creation/redemption tracking error, and stock borrow costs for the short GDX leg.

**Overfitting through z-score window selection:** The 63-day rolling window is a common choice but is not optimized. Selecting the window in-sample and evaluating out-of-sample would be a subtle form of overfitting.

---

## Dependencies

```
yfinance>=0.2.36     # real market data
numpy>=1.26.0        # linear algebra, Kalman recursion
scipy>=1.12.0        # statistical utilities
pandas>=2.2.0        # time series handling
statsmodels>=0.14.0  # ADF, Engle-Granger, Johansen
hmmlearn>=0.3.2      # Gaussian HMM for regime detection
matplotlib>=3.8.0    # research dashboard
```

---

## Portfolio Context

KalmanPairs is the third project in a three-part quant research portfolio:

| Project | Focus | Signal |
|---------|-------|--------|
| [VibeCheck](../vibecheck) | Audio signal processing + FFT pipeline | Frequency-domain features |
| [PulseTrader](../pulsetrader) | Event-driven LOB replay + options market maker | Microstructure signals |
| **KalmanPairs** | Statistical arbitrage research engine | Cointegration + state-space |

The Kalman filter links KalmanPairs to VibeCheck (state-space / signal processing framing). The PnL infrastructure and market microstructure awareness link it to PulseTrader. Together: signal processing -> market microstructure -> statistical arbitrage.

---

*Cornell University, Mechanical Engineering -- Summa Cum Laude, 4.0 GPA*
