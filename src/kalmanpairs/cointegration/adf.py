"""
adf.py
------
Augmented Dickey-Fuller unit-root test.
Confirms that GLD and GDX log-prices are I(1) -- integrated of order 1 --
which is a prerequisite for cointegration analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass
class ADFResult:
    ticker: str
    series_type: str          # "level" or "first_difference"
    adf_stat: float
    p_value: float
    n_lags: int
    n_obs: int
    critical_values: dict[str, float]
    reject_null: bool         # True -> stationary at 5 %

    def __str__(self) -> str:
        decision = "STATIONARY (reject H0)" if self.reject_null else "NON-STATIONARY (fail to reject H0)"
        cv = {k: round(v, 4) for k, v in self.critical_values.items()}
        return (
            f"ADF | {self.ticker} [{self.series_type}]\n"
            f"  Stat={self.adf_stat:.4f}  p={self.p_value:.4f}  lags={self.n_lags}  obs={self.n_obs}\n"
            f"  Critical values: {cv}\n"
            f"  -> {decision}\n"
        )


def run_adf(series: pd.Series, ticker: str, series_type: str = "level") -> ADFResult:
    """
    Run ADF test with automatic lag selection (AIC criterion).

    H0: unit root present (non-stationary)
    H1: no unit root (stationary)
    """
    result = adfuller(series.dropna(), autolag="AIC")
    adf_stat, p_value, n_lags, n_obs, cv_dict = (
        result[0], result[1], result[2], result[3], result[4]
    )
    return ADFResult(
        ticker=ticker,
        series_type=series_type,
        adf_stat=adf_stat,
        p_value=p_value,
        n_lags=n_lags,
        n_obs=n_obs,
        critical_values=cv_dict,
        reject_null=(p_value < 0.05),
    )


def run_adf_battery(log_prices: pd.DataFrame) -> list[ADFResult]:
    """
    Run ADF on levels and first differences for each series.
    A well-behaved I(1) series should be:
      - Non-stationary at the level
      - Stationary at the first difference
    """
    results: list[ADFResult] = []
    for col in log_prices.columns:
        results.append(run_adf(log_prices[col], ticker=col, series_type="level"))
        results.append(run_adf(log_prices[col].diff().dropna(), ticker=col, series_type="first_difference"))
    return results


def adf_summary_table(results: list[ADFResult]) -> pd.DataFrame:
    """Return a tidy summary DataFrame suitable for display / export."""
    rows = []
    for r in results:
        rows.append({
            "Ticker":       r.ticker,
            "Series":       r.series_type,
            "ADF Stat":     round(r.adf_stat, 4),
            "p-value":      round(r.p_value, 4),
            "Lags":         r.n_lags,
            "Crit 1%":      round(r.critical_values["1%"], 4),
            "Crit 5%":      round(r.critical_values["5%"], 4),
            "Crit 10%":     round(r.critical_values["10%"], 4),
            "Stationary?":  r.reject_null,
        })
    return pd.DataFrame(rows)
