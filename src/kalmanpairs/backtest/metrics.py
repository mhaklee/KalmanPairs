"""
metrics.py
----------
Performance metrics for the backtest.

All metrics are computed from the closed-trade list and/or daily PnL series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kalmanpairs.backtest.engine import BacktestResult


@dataclass
class PerformanceMetrics:
    n_trades:       int
    win_rate:       float    # fraction of closed trades with pnl > 0
    total_pnl:      float
    avg_pnl:        float    # per trade
    pnl_std:        float    # per trade std dev
    sharpe:         float    # annualised, using daily PnL
    max_drawdown:   float
    avg_hold_days:  float
    profit_factor:  float    # gross profit / gross loss

    def __str__(self) -> str:
        return (
            f"Performance Metrics\n"
            f"  Trades:        {self.n_trades}\n"
            f"  Win rate:      {self.win_rate*100:.1f}%\n"
            f"  Total PnL:     ${self.total_pnl:.2f}\n"
            f"  Avg PnL/trade: ${self.avg_pnl:.2f}\n"
            f"  PnL Std:       ${self.pnl_std:.2f}\n"
            f"  Sharpe (ann):  {self.sharpe:.3f}\n"
            f"  Max drawdown:  ${self.max_drawdown:.2f}\n"
            f"  Avg hold:      {self.avg_hold_days:.1f} days\n"
            f"  Profit factor: {self.profit_factor:.3f}\n"
        )


def _annualised_sharpe(daily_pnl: pd.Series, risk_free_daily: float = 0.0) -> float:
    """Sharpe ratio from a daily PnL series."""
    excess = daily_pnl - risk_free_daily
    mean   = excess.mean()
    std    = excess.std()
    if std is None or np.isnan(std) or std < 1e-12:
        # Degenerate case: zero variance. Return +inf if mean > 0, else 0.
        return float("inf") if mean > 1e-12 else 0.0
    return float((mean / std) * np.sqrt(252))


def _max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (in $ terms)."""
    running_max = equity_curve.cummax()
    drawdown    = equity_curve - running_max
    return float(drawdown.min())


def _profit_factor(pnls: list[float]) -> float:
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss   = abs(sum(p for p in pnls if p < 0))
    return gross_profit / gross_loss if gross_loss > 0 else float("inf")


def compute_metrics(result: BacktestResult) -> PerformanceMetrics:
    """Compute all performance metrics from a BacktestResult."""
    closed = result.closed_trades
    if not closed:
        return PerformanceMetrics(
            n_trades=0, win_rate=0.0, total_pnl=0.0, avg_pnl=0.0,
            pnl_std=0.0, sharpe=0.0, max_drawdown=0.0,
            avg_hold_days=0.0, profit_factor=0.0,
        )

    pnls = [t.pnl for t in closed]
    wins = sum(1 for p in pnls if p > 0)

    hold_days = [
        (t.exit_date - t.entry_date).days for t in closed if t.exit_date
    ]

    return PerformanceMetrics(
        n_trades=len(closed),
        win_rate=wins / len(closed),
        total_pnl=sum(pnls),
        avg_pnl=float(np.mean(pnls)),
        pnl_std=float(np.std(pnls)),
        sharpe=_annualised_sharpe(result.daily_pnl),
        max_drawdown=_max_drawdown(result.equity_curve),
        avg_hold_days=float(np.mean(hold_days)) if hold_days else 0.0,
        profit_factor=_profit_factor(pnls),
    )


def trades_to_dataframe(result: BacktestResult) -> pd.DataFrame:
    """Return closed trades as a tidy DataFrame."""
    rows = []
    for t in result.closed_trades:
        rows.append({
            "Entry Date":  t.entry_date,
            "Exit Date":   t.exit_date,
            "Direction":   "Long" if t.direction == 1 else "Short",
            "Entry Z":     round(t.entry_z, 3),
            "Exit Z":      round(t.exit_z, 3) if t.exit_z else None,
            "Beta":        round(t.entry_beta, 4),
            "GLD Entry":   round(t.entry_gld, 2),
            "GLD Exit":    round(t.exit_gld, 2) if t.exit_gld else None,
            "PnL ($)":     round(t.pnl, 4) if t.pnl else None,
            "Hold (days)": (t.exit_date - t.entry_date).days if t.exit_date else None,
        })
    return pd.DataFrame(rows)
