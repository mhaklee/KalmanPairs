"""
preprocess.py
-------------
Log-price transformation, chronological train/test split, and summary statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PriceDataset:
    """Container for the processed price data used throughout the pipeline."""

    prices: pd.DataFrame          # raw adjusted closes
    log_prices: pd.DataFrame      # natural log of adjusted closes
    train_prices: pd.DataFrame
    test_prices: pd.DataFrame
    train_log: pd.DataFrame
    test_log: pd.DataFrame
    split_date: pd.Timestamp
    train_frac: float

    def summary(self) -> pd.DataFrame:
        """Return a DataFrame of descriptive statistics for both series."""
        rows = []
        for col in self.log_prices.columns:
            s = self.log_prices[col]
            ret = s.diff().dropna()
            rows.append({
                "Ticker":        col,
                "Start":         s.index[0].date(),
                "End":           s.index[-1].date(),
                "N (total)":     len(s),
                "N (train)":     len(self.train_log),
                "N (test)":      len(self.test_log),
                "Log Mean":      round(s.mean(), 4),
                "Log Std":       round(s.std(), 4),
                "Daily Ret Mean":round(ret.mean(), 6),
                "Daily Ret Std": round(ret.std(), 4),
                "Annualised Vol":round(ret.std() * np.sqrt(252), 4),
            })
        return pd.DataFrame(rows).set_index("Ticker")


def compute_log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return natural-log of all price columns."""
    return np.log(prices)


def train_test_split(
    log_prices: pd.DataFrame,
    train_frac: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Chronological split -- no shuffling.

    Returns
    -------
    train, test, split_date
    """
    n = len(log_prices)
    split_idx = int(n * train_frac)
    split_date = log_prices.index[split_idx]
    return (
        log_prices.iloc[:split_idx],
        log_prices.iloc[split_idx:],
        split_date,
    )


def build_dataset(prices: pd.DataFrame, train_frac: float = 0.80) -> PriceDataset:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    prices     : raw adjusted close DataFrame (DatetimeIndex, columns=[GLD, GDX])
    train_frac : fraction of data reserved for training

    Returns
    -------
    PriceDataset with all splits populated
    """
    log_prices = compute_log_prices(prices)
    train_log, test_log, split_date = train_test_split(log_prices, train_frac)

    split_idx = log_prices.index.get_loc(split_date)
    train_prices = prices.iloc[:split_idx]
    test_prices  = prices.iloc[split_idx:]

    return PriceDataset(
        prices=prices,
        log_prices=log_prices,
        train_prices=train_prices,
        test_prices=test_prices,
        train_log=train_log,
        test_log=test_log,
        split_date=split_date,
        train_frac=train_frac,
    )
