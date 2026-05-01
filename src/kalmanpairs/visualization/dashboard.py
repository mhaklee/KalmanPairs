"""
dashboard.py
------------
Assembles all six panels into a single publication-quality dashboard figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend -- safe for headless environments

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

from kalmanpairs.visualization.plots import (
    plot_log_prices,
    plot_hedge_ratio,
    plot_zscore,
    plot_regimes,
    plot_pnl,
    plot_drawdown,
)

BG_COLOR   = "#0D1117"      # GitHub dark background
GRID_COLOR = "#21262D"
TEXT_COLOR = "#C9D1D9"


def _style_ax(ax: plt.Axes) -> None:
    """Apply dark-theme styling to a single Axes."""
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, lw=0.5, alpha=0.6)
    # Format date ticks
    ax.tick_params(axis="x", rotation=20)


def build_dashboard(
    log_prices: pd.DataFrame,
    split_date: pd.Timestamp,
    beta_kalman: pd.Series,
    beta_static: float,
    zscore_dynamic: pd.Series,
    regimes: pd.Series,
    mr_state: int,
    pnl_filtered: pd.Series,
    pnl_unfiltered: pd.Series,
    equity_curve: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    save_path: Path | None = None,
) -> plt.Figure:
    """
    Build and return the 6-panel KalmanPairs research dashboard.

    Parameters
    ----------
    save_path : if provided, save the figure to this path (PNG)
    """
    fig = plt.figure(figsize=(20, 18), facecolor=BG_COLOR)
    fig.suptitle(
        "KalmanPairs -- Statistical Arbitrage Research Dashboard\n"
        "GLD / GDX | Kalman Filter Hedge Ratio + HMM Regime Detection",
        color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(
        3, 2,
        figure=fig,
        hspace=0.42,
        wspace=0.28,
        left=0.06, right=0.97,
        top=0.93,  bottom=0.05,
    )

    axes = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(2)]
    for ax in axes:
        _style_ax(ax)

    # Panel 1 -- Log prices
    plot_log_prices(axes[0], log_prices, split_date)

    # Panel 2 -- Hedge ratio
    plot_hedge_ratio(axes[1], beta_kalman, beta_static, split_date)

    # Panel 3 -- Z-score (test set only for clarity)
    test_mask = zscore_dynamic.index >= split_date
    plot_zscore(axes[2], zscore_dynamic[test_mask], entry_z, exit_z)

    # Panel 4 -- Regime overlay
    plot_regimes(axes[3], zscore_dynamic[test_mask], regimes, mr_state, entry_z)

    # Panel 5 -- Cumulative PnL
    plot_pnl(axes[4], pnl_filtered, pnl_unfiltered)

    # Panel 6 -- Drawdown
    plot_drawdown(axes[5], equity_curve)

    # Watermark
    fig.text(
        0.99, 0.01,
        "KalmanPairs (c) github.com/kalmanpairs",
        ha="right", va="bottom", color="#444C56", fontsize=8,
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)

    return fig
