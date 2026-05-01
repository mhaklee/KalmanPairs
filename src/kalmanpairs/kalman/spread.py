"""
spread.py
---------
Compute the dynamic spread using the Kalman-filtered hedge ratio beta(t),
and derive the rolling z-score used for trade signal generation.

Spread definition:
    s(t) = log(GLD_t) − beta(t) · log(GDX_t)

Z-score (rolling, window=63 trading days ~= 1 quarter):
    z(t) = (s(t) − mu_hat(t)) / sigma_hat(t)

where mu_hat and sigma_hat are the rolling mean and standard deviation of the spread
computed on an expanding (or rolling) window.

A static OLS spread is also computed for comparison / PnL attribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SpreadResult:
    spread: pd.Series           # dynamic spread s(t)
    zscore: pd.Series           # rolling z-score of spread
    roll_mean: pd.Series        # rolling mean of spread
    roll_std: pd.Series         # rolling std of spread
    spread_static: pd.Series    # OLS static spread (for comparison)
    zscore_static: pd.Series    # z-score of static spread
    beta_static: float          # OLS hedge ratio (single number)
    window: int

    def __str__(self) -> str:
        return (
            f"SpreadResult\n"
            f"  Dynamic spread -- mean={self.spread.mean():.4f}  std={self.spread.std():.4f}\n"
            f"  Z-score        -- mean={self.zscore.dropna().mean():.4f}  "
            f"std={self.zscore.dropna().std():.4f}\n"
            f"  Static beta (OLS) = {self.beta_static:.4f}\n"
            f"  Z-score window = {self.window} days\n"
        )


def _rolling_zscore(series: pd.Series, window: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (zscore, rolling_mean, rolling_std) for *series*."""
    roll_mean = series.rolling(window=window, min_periods=window // 2).mean()
    roll_std  = series.rolling(window=window, min_periods=window // 2).std()
    zscore    = (series - roll_mean) / roll_std
    return zscore, roll_mean, roll_std


def compute_spread(
    log_prices: pd.DataFrame,
    beta_series: pd.Series,
    beta_static: float,
    y_col: str = "GLD",
    x_col: str = "GDX",
    window: int = 63,
) -> SpreadResult:
    """
    Compute dynamic and static spreads and their z-scores.

    Parameters
    ----------
    log_prices   : DataFrame of log prices (test set recommended)
    beta_series  : time-varying hedge ratio from Kalman filter
    beta_static  : fixed OLS hedge ratio (from training set)
    window       : rolling window in trading days for z-score normalisation

    Returns
    -------
    SpreadResult
    """
    y = log_prices[y_col]
    x = log_prices[x_col]

    # Align index (Kalman beta and prices should share same index)
    beta_aligned = beta_series.reindex(log_prices.index)

    # Dynamic spread (primary signal)
    spread = y - beta_aligned * x
    spread.name = "spread_dynamic"

    # Static spread (baseline comparison)
    spread_static = y - beta_static * x
    spread_static.name = "spread_static"

    # Rolling z-scores
    zscore,        roll_mean, roll_std  = _rolling_zscore(spread,        window)
    zscore_static, _,         _         = _rolling_zscore(spread_static, window)

    zscore.name        = "zscore_dynamic"
    zscore_static.name = "zscore_static"

    return SpreadResult(
        spread=spread,
        zscore=zscore,
        roll_mean=roll_mean,
        roll_std=roll_std,
        spread_static=spread_static,
        zscore_static=zscore_static,
        beta_static=beta_static,
        window=window,
    )
