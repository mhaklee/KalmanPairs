"""
plots.py
--------
Individual chart functions for the KalmanPairs dashboard.
Each function accepts matplotlib Axes and returns it for composability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes

# -- Shared style constants --------------------------------------------------
TRAIN_COLOR = "#2196F3"
TEST_COLOR  = "#FF9800"
GLD_COLOR   = "#FFD700"
GDX_COLOR   = "#78909C"
ENTRY_COLOR = "#E53935"
EXIT_COLOR  = "#43A047"
MR_COLOR    = "#A5D6A7"     # mean-reverting regime background
TR_COLOR    = "#FFCCBC"     # trending regime background


def plot_log_prices(
    ax: Axes,
    log_prices: pd.DataFrame,
    split_date: pd.Timestamp,
    y_col: str = "GLD",
    x_col: str = "GDX",
) -> Axes:
    """Panel 1: Log prices of GLD and GDX with train/test split line."""
    ax.plot(log_prices.index, log_prices[y_col], color=GLD_COLOR, lw=1.5, label=y_col)
    ax.plot(log_prices.index, log_prices[x_col], color=GDX_COLOR, lw=1.5, label=x_col)
    ax.axvline(split_date, color="white", ls="--", lw=1.2, alpha=0.7, label="Train/Test split")
    ax.set_title("Log Prices: GLD vs GDX", color="white")
    ax.set_ylabel("log(price)", color="white")
    ax.legend(framealpha=0.3, labelcolor="white")
    return ax


def plot_hedge_ratio(
    ax: Axes,
    beta_kalman: pd.Series,
    beta_static: float,
    split_date: pd.Timestamp | None = None,
) -> Axes:
    """Panel 2: Dynamic (Kalman) vs static (OLS) hedge ratio."""
    ax.plot(beta_kalman.index, beta_kalman.values, color="#64B5F6", lw=1.5, label="Kalman beta(t)")
    ax.axhline(beta_static, color="#EF9A9A", ls="--", lw=1.2, label=f"OLS beta = {beta_static:.4f}")
    if split_date:
        ax.axvline(split_date, color="white", ls="--", lw=1.0, alpha=0.5)
    ax.fill_between(beta_kalman.index, beta_kalman.values, beta_static,
                    alpha=0.12, color="#64B5F6")
    ax.set_title("Dynamic Hedge Ratio beta(t): Kalman vs Static OLS", color="white")
    ax.set_ylabel("beta", color="white")
    ax.legend(framealpha=0.3, labelcolor="white")
    return ax


def plot_zscore(
    ax: Axes,
    zscore: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> Axes:
    """Panel 3: Spread z-score with entry/exit thresholds."""
    ax.plot(zscore.index, zscore.values, color="#CE93D8", lw=1.0, label="Z-score")
    ax.axhline(0,        color="white",      ls="-",  lw=0.5, alpha=0.4)
    ax.axhline( entry_z, color=ENTRY_COLOR,  ls="--", lw=1.2, label=f"+{entry_z} entry")
    ax.axhline(-entry_z, color=ENTRY_COLOR,  ls="--", lw=1.2, label=f"−{entry_z} entry")
    ax.axhline( exit_z,  color=EXIT_COLOR,   ls=":",  lw=1.0, label=f"+{exit_z} exit")
    ax.axhline(-exit_z,  color=EXIT_COLOR,   ls=":",  lw=1.0, label=f"−{exit_z} exit")
    ax.fill_between(zscore.index, entry_z,  3.5, alpha=0.08, color=ENTRY_COLOR)
    ax.fill_between(zscore.index, -3.5, -entry_z, alpha=0.08, color=ENTRY_COLOR)
    ax.set_title("Spread Z-Score", color="white")
    ax.set_ylabel("z-score sigma", color="white")
    ax.legend(framealpha=0.3, labelcolor="white", fontsize=7, ncol=2)
    return ax


def plot_regimes(
    ax: Axes,
    zscore: pd.Series,
    regimes: pd.Series,
    mr_state: int,
    entry_z: float = 2.0,
) -> Axes:
    """Panel 4: Z-score with HMM regime color overlay."""
    # Plot z-score
    ax.plot(zscore.index, zscore.values, color="#CE93D8", lw=1.0, zorder=3)

    # Shade regimes
    common = zscore.index.intersection(regimes.index)
    reg_aligned = regimes.reindex(common)
    z_aligned   = zscore.reindex(common)

    is_mr = (reg_aligned == mr_state)
    # Draw colored spans
    _shade_regions(ax, common, is_mr, MR_COLOR, TR_COLOR)

    ax.axhline( entry_z, color=ENTRY_COLOR, ls="--", lw=1.0)
    ax.axhline(-entry_z, color=ENTRY_COLOR, ls="--", lw=1.0)
    ax.axhline(0, color="white", ls="-", lw=0.5, alpha=0.4)

    mr_patch = mpatches.Patch(color=MR_COLOR, alpha=0.5, label="Mean-reverting")
    tr_patch = mpatches.Patch(color=TR_COLOR, alpha=0.5, label="Trending")
    ax.legend(handles=[mr_patch, tr_patch], framealpha=0.3, labelcolor="white", fontsize=8)
    ax.set_title("HMM Regime Overlay", color="white")
    ax.set_ylabel("z-score sigma", color="white")
    return ax


def _shade_regions(ax: Axes, dates: pd.DatetimeIndex,
                   mask: pd.Series, color_true: str, color_false: str) -> None:
    """Efficiently shade contiguous regions of a boolean mask."""
    if len(dates) == 0:
        return
    current = mask.iloc[0]
    start   = dates[0]
    for i in range(1, len(dates)):
        if mask.iloc[i] != current:
            color = color_true if current else color_false
            ax.axvspan(start, dates[i], alpha=0.25, color=color, linewidth=0)
            start   = dates[i]
            current = mask.iloc[i]
    # Final segment
    color = color_true if current else color_false
    ax.axvspan(start, dates[-1], alpha=0.25, color=color, linewidth=0)


def plot_pnl(
    ax: Axes,
    pnl_filtered: pd.Series,
    pnl_unfiltered: pd.Series,
) -> Axes:
    """Panel 5: Cumulative PnL comparison."""
    ax.plot(pnl_filtered.index,   pnl_filtered.values,
            color="#66BB6A", lw=1.8, label="Regime-filtered")
    ax.plot(pnl_unfiltered.index, pnl_unfiltered.values,
            color="#EF9A9A", lw=1.2, ls="--", label="Unfiltered")
    ax.axhline(0, color="white", ls="-", lw=0.5, alpha=0.4)
    ax.fill_between(pnl_filtered.index, pnl_filtered.values, 0,
                    where=(pnl_filtered.values >= 0), alpha=0.15, color="#66BB6A")
    ax.fill_between(pnl_filtered.index, pnl_filtered.values, 0,
                    where=(pnl_filtered.values < 0),  alpha=0.15, color="#EF5350")
    ax.set_title("Cumulative PnL: Regime-Filtered vs Unfiltered", color="white")
    ax.set_ylabel("Cumulative PnL ($)", color="white")
    ax.legend(framealpha=0.3, labelcolor="white")
    return ax


def plot_drawdown(ax: Axes, equity_curve: pd.Series) -> Axes:
    """Panel 6: Drawdown curve."""
    running_max = equity_curve.cummax()
    drawdown    = equity_curve - running_max
    ax.fill_between(drawdown.index, drawdown.values, 0, color="#EF5350", alpha=0.6)
    ax.plot(drawdown.index, drawdown.values, color="#EF5350", lw=0.8)
    ax.axhline(0, color="white", lw=0.5, alpha=0.4)
    ax.set_title("Drawdown", color="white")
    ax.set_ylabel("Drawdown ($)", color="white")
    return ax
