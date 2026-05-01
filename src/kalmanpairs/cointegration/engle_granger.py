"""
engle_granger.py
----------------
Engle-Granger two-step cointegration test (baseline).

Step 1: Regress log(GLD) on log(GDX) via OLS -> obtain residuals epŝ
Step 2: Run ADF on epŝ -- if stationary, the pair is cointegrated

Limitation: the static OLS hedge ratio is estimated once over the full
training window. This is what KalmanPairs explicitly improves upon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller


@dataclass
class EngleGrangerResult:
    beta_0: float             # OLS intercept
    beta_1: float             # OLS slope (static hedge ratio)
    residuals: pd.Series      # OLS residuals = spread proxy
    adf_stat: float           # ADF statistic on residuals
    p_value: float
    critical_values: dict[str, float]
    cointegrated: bool        # True if ADF rejects at 5 %

    def __str__(self) -> str:
        decision = "COINTEGRATED" if self.cointegrated else "NOT cointegrated"
        return (
            f"Engle-Granger Cointegration Test\n"
            f"  OLS hedge ratio beta = {self.beta_1:.6f}  intercept = {self.beta_0:.6f}\n"
            f"  ADF on residuals: stat={self.adf_stat:.4f}  p={self.p_value:.4f}\n"
            f"  Critical values: { {k: round(v,4) for k, v in self.critical_values.items()} }\n"
            f"  -> {decision}\n"
        )


def run_engle_granger(
    log_prices: pd.DataFrame,
    y_col: str = "GLD",
    x_col: str = "GDX",
) -> EngleGrangerResult:
    """
    Engle-Granger test using training data only.

    Parameters
    ----------
    log_prices : DataFrame with columns [y_col, x_col]
    y_col      : dependent variable (GLD by convention)
    x_col      : independent variable (GDX)
    """
    y = log_prices[y_col].values
    x = log_prices[x_col].values

    # Step 1 -- OLS regression
    X_const = add_constant(x)
    ols = OLS(y, X_const).fit()
    beta_0, beta_1 = ols.params[0], ols.params[1]
    residuals = pd.Series(ols.resid, index=log_prices.index, name="EG_residuals")

    # Step 2 -- ADF on residuals
    adf_result = adfuller(residuals, autolag="AIC")
    adf_stat, p_value, _, _, cv_dict = (
        adf_result[0], adf_result[1], adf_result[2], adf_result[3], adf_result[4]
    )

    return EngleGrangerResult(
        beta_0=beta_0,
        beta_1=beta_1,
        residuals=residuals,
        adf_stat=adf_stat,
        p_value=p_value,
        critical_values=cv_dict,
        cointegrated=(p_value < 0.05),
    )
