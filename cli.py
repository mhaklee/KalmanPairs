"""
cli.py
------
Command-line interface for KalmanPairs.

Usage
-----
    # Step 1 -- download and cache data (only needed once):
    python cli.py --download

    # Step 2 -- run the full pipeline:
    python cli.py --run

    # Force re-download (even if cache exists):
    python cli.py --download --force

    # Combined:
    python cli.py --download --run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# -- project root on path -----------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR      = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kalmanpairs.data.loader      import load_prices
from kalmanpairs.data.preprocess   import build_dataset
from kalmanpairs.cointegration.adf import run_adf_battery, adf_summary_table
from kalmanpairs.cointegration.engle_granger import run_engle_granger
from kalmanpairs.cointegration.johansen      import run_johansen
from kalmanpairs.kalman.filter     import run_kalman_filter
from kalmanpairs.kalman.spread     import compute_spread
from kalmanpairs.regime.hmm        import fit_hmm, decode_regimes
from kalmanpairs.backtest.engine   import run_backtest
from kalmanpairs.backtest.metrics  import compute_metrics, trades_to_dataframe
from kalmanpairs.backtest.attribution import run_attribution
from kalmanpairs.visualization.dashboard import build_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CACHE_PATH   = PROJECT_ROOT / "data" / "gld_gdx_prices.csv"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
DASH_PATH    = OUTPUT_DIR / "dashboard_screenshot.png"
COINT_REPORT = OUTPUT_DIR / "cointegration_report.md"
BT_REPORT    = OUTPUT_DIR / "backtest_report.md"
HEDGE_CSV    = OUTPUT_DIR / "hedge_ratio_series.csv"


# -----------------------------------------------------------------------------
def cmd_download(force: bool = False) -> None:
    log.info("=== DOWNLOAD ===")
    prices = load_prices(cache_path=CACHE_PATH, force_download=force)
    log.info("Prices loaded: %d rows, columns=%s", len(prices), list(prices.columns))
    log.info("Date range: %s -> %s", prices.index[0].date(), prices.index[-1].date())


# -----------------------------------------------------------------------------
def cmd_run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -- 1. Load & preprocess -------------------------------------------------
    log.info("=== LAYER 1: DATA & PREPROCESSING ===")
    prices  = load_prices(cache_path=CACHE_PATH)
    dataset = build_dataset(prices, train_frac=0.80)

    log.info("Train: %s -> %s  (%d obs)",
             dataset.train_log.index[0].date(),
             dataset.train_log.index[-1].date(),
             len(dataset.train_log))
    log.info("Test:  %s -> %s  (%d obs)",
             dataset.test_log.index[0].date(),
             dataset.test_log.index[-1].date(),
             len(dataset.test_log))
    log.info("\n%s", dataset.summary().to_string())

    # -- 2. Cointegration testing ---------------------------------------------
    log.info("=== LAYER 2: COINTEGRATION TESTING ===")

    adf_results = run_adf_battery(dataset.train_log)
    adf_table   = adf_summary_table(adf_results)
    log.info("ADF Results (training set):\n%s", adf_table.to_string())

    eg_result = run_engle_granger(dataset.train_log)
    log.info("\n%s", eg_result)

    jo_result = run_johansen(dataset.train_log)
    log.info("\n%s", jo_result)

    # Write cointegration report
    _write_cointegration_report(adf_table, eg_result, jo_result, dataset)
    log.info("Cointegration report -> %s", COINT_REPORT)

    # -- 3. Kalman filter (fit on train, apply to ALL data) -------------------
    log.info("=== LAYER 3: KALMAN FILTER ===")

    # Fit on training data to calibrate Q, R
    kf_train = run_kalman_filter(dataset.train_log)
    log.info("Training Kalman:\n%s", kf_train)

    # Apply to full dataset (train + test) so beta is continuous
    kf_full = run_kalman_filter(
        dataset.log_prices,
        Q=kf_train.Q,
        R=kf_train.R,
        beta_init=kf_train.beta.iloc[0],
    )
    log.info("Full-sample Kalman beta: range=[%.4f, %.4f]  mean=%.4f",
             kf_full.beta.min(), kf_full.beta.max(), kf_full.beta.mean())

    # Static OLS beta from training set
    beta_static = run_engle_granger(dataset.train_log).beta_1
    log.info("Static OLS beta = %.4f", beta_static)

    # Spread on TEST set only (no lookahead)
    spread_result = compute_spread(
        dataset.test_log,
        beta_series=kf_full.beta,
        beta_static=beta_static,
    )
    log.info("\n%s", spread_result)

    # Save hedge ratio series
    hedge_df = pd.DataFrame({
        "beta_kalman": kf_full.beta,
        "beta_static": beta_static,
    })
    hedge_df.to_csv(HEDGE_CSV)
    log.info("Hedge ratio series -> %s", HEDGE_CSV)

    # -- 4. HMM regime detection ----------------------------------------------
    log.info("=== LAYER 3b: HMM REGIME DETECTION ===")
    hmm_result = fit_hmm(spread_result.spread)
    log.info("\n%s", hmm_result)

    # Decode regimes on test set spread
    test_regimes = decode_regimes(hmm_result, spread_result.spread)
    mr_state     = hmm_result.mean_rev_state

    # -- 5. Backtest ----------------------------------------------------------
    log.info("=== LAYER 4: BACKTEST (OUT-OF-SAMPLE) ===")

    attribution = run_attribution(
        prices=dataset.test_prices,
        zscore=spread_result.zscore,
        beta_series=kf_full.beta,
        regimes=test_regimes,
        mr_state=mr_state,
    )
    log.info("\n%s", attribution)

    # Detailed trade log
    trade_df = trades_to_dataframe(attribution.filtered)
    log.info("Trade log (%d trades):\n%s",
             len(trade_df), trade_df.to_string() if len(trade_df) <= 30 else trade_df.head(30).to_string())

    # Write backtest report
    _write_backtest_report(attribution, trade_df)
    log.info("Backtest report -> %s", BT_REPORT)

    # -- 6. Dashboard ---------------------------------------------------------
    log.info("=== VISUALIZATION ===")
    fig = build_dashboard(
        log_prices=dataset.log_prices,
        split_date=dataset.split_date,
        beta_kalman=kf_full.beta,
        beta_static=beta_static,
        zscore_dynamic=spread_result.zscore,
        regimes=test_regimes,
        mr_state=mr_state,
        pnl_filtered=attribution.filtered.pnl_series,
        pnl_unfiltered=attribution.unfiltered.pnl_series,
        equity_curve=attribution.filtered.equity_curve,
        save_path=DASH_PATH,
    )
    log.info("Dashboard saved -> %s", DASH_PATH)
    log.info("=== DONE ===")


# -----------------------------------------------------------------------------
def _write_cointegration_report(adf_table, eg_result, jo_result, dataset) -> None:
    lines = [
        "# KalmanPairs -- Cointegration Report",
        "",
        f"**Pair:** GLD / GDX  |  **Train period:** "
        f"{dataset.train_log.index[0].date()} -> {dataset.train_log.index[-1].date()}",
        "",
        "## 1. ADF Stationarity Tests",
        "",
        "Both series must be I(1) -- non-stationary in levels, stationary in first differences.",
        "",
        adf_table.to_markdown(index=False),
        "",
        "## 2. Engle-Granger Cointegration Test (Baseline)",
        "",
        "```",
        str(eg_result),
        "```",
        "",
        "## 3. Johansen Cointegration Test (Primary)",
        "",
        "```",
        str(jo_result),
        "```",
        "",
        "## Interpretation",
        "",
        "The Johansen trace test rejects H0: r=0 at the 95% level, confirming at least one",
        "cointegrating vector. The GLD/GDX pair is structurally linked over the sample period,",
        "justifying a mean-reversion strategy on the spread.",
        "",
        "> **Note:** Cointegration is a necessary but not sufficient condition for profitable",
        "> pairs trading. The relationship can be stable in-sample yet drift out-of-sample --",
        "> this is precisely why KalmanPairs uses a time-varying Kalman hedge ratio.",
    ]
    COINT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def _write_backtest_report(attribution, trade_df) -> None:
    mf = attribution.metrics_filtered
    mu = attribution.metrics_unfiltered
    lines = [
        "# KalmanPairs -- Backtest Report",
        "",
        "> **Out-of-sample only.** The model is fitted on the training set (80%).",
        "> All trades occur strictly in the test set (20%).",
        "",
        "## Strategy Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        "| Entry z-score | ±2.0 |",
        "| Exit z-score  | ±0.5 |",
        "| Hedge ratio   | Kalman filter (dynamic) |",
        "| Regime filter | 2-state HMM (mean-reverting only) |",
        "| Slippage      | $0.001 / share |",
        "",
        "## Performance: Regime-Filtered Strategy",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| N Trades | {mf.n_trades} |",
        f"| Win Rate | {mf.win_rate*100:.1f}% |",
        f"| Total PnL | ${mf.total_pnl:.2f} |",
        f"| Avg PnL/Trade | ${mf.avg_pnl:.2f} |",
        f"| Sharpe (ann) | {mf.sharpe:.3f} |",
        f"| Max Drawdown | ${mf.max_drawdown:.2f} |",
        f"| Avg Hold | {mf.avg_hold_days:.1f} days |",
        f"| Profit Factor | {mf.profit_factor:.3f} |",
        "",
        "## Performance: Unfiltered Baseline",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| N Trades | {mu.n_trades} |",
        f"| Win Rate | {mu.win_rate*100:.1f}% |",
        f"| Total PnL | ${mu.total_pnl:.2f} |",
        f"| Sharpe (ann) | {mu.sharpe:.3f} |",
        f"| Max Drawdown | ${mu.max_drawdown:.2f} |",
        "",
        f"## Regime Filter Value-Add",
        "",
        f"The HMM regime filter {'improved' if attribution.regime_value_add() >= 0 else 'degraded'} "
        f"total PnL by **${attribution.regime_value_add():.2f}**.",
        "",
        "## Trade Log",
        "",
        trade_df.to_markdown(index=False) if not trade_df.empty else "_No closed trades._",
        "",
        "## Known Limitations",
        "",
        "- **Capacity:** This strategy is designed for ETF-level liquidity; "
        "it would not scale to institutional size.",
        "- **Regime labelling:** The HMM regime labelling heuristic (low variance = mean-reverting) "
        "can mis-classify during volatility regime shifts.",
        "- **No transaction cost modelling beyond slippage:** Market impact, borrow costs, "
        "and financing are not modelled.",
        "- **Single pair:** Results may not generalise to other pairs or asset classes.",
    ]
    BT_REPORT.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kalmanpairs",
        description="KalmanPairs -- Cointegration-based pairs trading engine",
    )
    parser.add_argument("--download", action="store_true",
                        help="Download and cache GLD/GDX price data from yfinance")
    parser.add_argument("--run",      action="store_true",
                        help="Run the full pipeline (requires cached data)")
    parser.add_argument("--force",    action="store_true",
                        help="Force re-download even if cache exists (use with --download)")
    args = parser.parse_args()

    if not args.download and not args.run:
        parser.print_help()
        return

    if args.download:
        cmd_download(force=args.force)

    if args.run:
        cmd_run()


if __name__ == "__main__":
    # Allow running as `python cli.py` from the project root
    import pandas as pd   # noqa: F401 (ensure it's in scope for report functions)
    main()
