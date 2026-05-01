"""
attribution.py
--------------
PnL attribution: compares regime-filtered strategy vs unfiltered baseline.

The unfiltered backtest runs the same entry/exit signal logic but ignores
the HMM regime label -- it trades in ALL regimes. The difference in
cumulative PnL shows the value-add of the regime filter.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from kalmanpairs.backtest.engine import BacktestResult, run_backtest
from kalmanpairs.backtest.metrics import PerformanceMetrics, compute_metrics


@dataclass
class AttributionResult:
    filtered:   BacktestResult
    unfiltered: BacktestResult
    metrics_filtered:   PerformanceMetrics
    metrics_unfiltered: PerformanceMetrics
    pnl_diff:   pd.Series    # filtered PnL − unfiltered PnL (cumulative)

    def regime_value_add(self) -> float:
        """Total dollar PnL improvement from regime filtering."""
        return self.metrics_filtered.total_pnl - self.metrics_unfiltered.total_pnl

    def __str__(self) -> str:
        lines = [
            "PnL Attribution: Regime-Filtered vs Unfiltered",
            "",
            "  --- FILTERED (HMM mean-reverting regime only) ---",
            str(self.metrics_filtered),
            "  --- UNFILTERED (no regime constraint) ---",
            str(self.metrics_unfiltered),
            f"  Regime filter value-add: ${self.regime_value_add():.2f}",
        ]
        return "\n".join(lines)


def _make_all_mr_regimes(regimes: pd.Series, mr_state: int) -> pd.Series:
    """Return a regime series where every day is labelled mean-reverting."""
    return pd.Series(mr_state, index=regimes.index, name="regime_unfiltered")


def run_attribution(
    prices: pd.DataFrame,
    zscore: pd.Series,
    beta_series: pd.Series,
    regimes: pd.Series,
    mr_state: int,
    filtered_result: BacktestResult | None = None,
    **backtest_kwargs,
) -> AttributionResult:
    """
    Run (or reuse) the filtered backtest and run an unfiltered comparison.

    Parameters
    ----------
    prices         : raw prices on test set
    zscore         : z-score series
    beta_series    : Kalman beta series
    regimes        : HMM regime labels
    mr_state       : integer label for mean-reverting state
    filtered_result: if already computed, pass it in to avoid re-running
    **backtest_kwargs: passed through to run_backtest (entry_z, exit_z, etc.)
    """
    if filtered_result is None:
        filtered_result = run_backtest(
            prices=prices,
            zscore=zscore,
            beta_series=beta_series,
            regimes=regimes,
            mr_state=mr_state,
            **backtest_kwargs,
        )

    # Unfiltered: force all days to be mean-reverting state
    unfiltered_regimes = _make_all_mr_regimes(regimes, mr_state)
    unfiltered_result = run_backtest(
        prices=prices,
        zscore=zscore,
        beta_series=beta_series,
        regimes=unfiltered_regimes,
        mr_state=mr_state,
        **backtest_kwargs,
    )

    metrics_f = compute_metrics(filtered_result)
    metrics_u = compute_metrics(unfiltered_result)

    # Align and diff the cumulative PnL curves
    pnl_f = filtered_result.pnl_series.reindex(
        filtered_result.pnl_series.index.union(unfiltered_result.pnl_series.index)
    ).ffill().fillna(0)
    pnl_u = unfiltered_result.pnl_series.reindex(pnl_f.index).ffill().fillna(0)
    pnl_diff = pnl_f - pnl_u

    return AttributionResult(
        filtered=filtered_result,
        unfiltered=unfiltered_result,
        metrics_filtered=metrics_f,
        metrics_unfiltered=metrics_u,
        pnl_diff=pnl_diff,
    )
