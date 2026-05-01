"""
filter.py
---------
Kalman filter for estimating a time-varying hedge ratio beta(t).

State space formulation
-----------------------
Observation equation:
    y_t = x_t · beta_t + eps_t        eps_t ~ N(0, R)

Transition equation (random walk on beta):
    beta_t = beta_{t-1} + eta_t           eta_t ~ N(0, Q)

where:
    y_t  = log(GLD_t)
    x_t  = log(GDX_t)       [observation regressor / measurement matrix]
    beta_t  = latent hedge ratio at time t
    R    = observation noise variance  (measurement error)
    Q    = state noise variance        (how fast beta is allowed to drift)

Kalman Recursion
----------------
Predict:
    beta_{t|t-1}  = beta_{t-1|t-1}
    P_{t|t-1}  = P_{t-1|t-1} + Q

Update:
    y_hat_t        = x_t · beta_{t|t-1}                         (predicted observation)
    nu_t        = y_t - y_hat_t                               (innovation)
    S_t        = x_t² · P_{t|t-1} + R                   (innovation variance)
    K_t        = P_{t|t-1} · x_t / S_t                  (Kalman gain)
    beta_{t|t}    = beta_{t|t-1} + K_t · nu_t                  (filtered state)
    P_{t|t}    = (1 - K_t · x_t) · P_{t|t-1}            (filtered covariance)

Hyperparameter selection
------------------------
R and Q are calibrated from the training data:
    - R  ~= variance of (y - x · beta_OLS), the OLS residual variance
    - Q  ~= R / Var_ratio, where Var_ratio ~= 1000 (beta changes slowly vs. noise)

A higher Q allows beta to track faster; a lower Q produces smoother paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class KalmanFilterResult:
    beta: pd.Series          # filtered hedge ratio beta(t)
    beta_var: pd.Series      # posterior variance P(t)
    innovations: pd.Series   # nu(t) = y(t) - x(t)·beta(t|t-1)
    innov_var: pd.Series     # S(t) = innovation variance
    kalman_gain: pd.Series   # K(t)
    Q: float                 # state noise variance used
    R: float                 # observation noise variance used

    def __str__(self) -> str:
        return (
            f"KalmanFilterResult\n"
            f"  Q (state noise):  {self.Q:.6e}\n"
            f"  R (obs noise):    {self.R:.6e}\n"
            f"  beta range:          [{self.beta.min():.4f}, {self.beta.max():.4f}]\n"
            f"  beta mean:           {self.beta.mean():.4f}\n"
            f"  beta std:            {self.beta.std():.4f}\n"
            f"  N observations:   {len(self.beta)}\n"
        )


def _calibrate_noise(
    y: np.ndarray,
    x: np.ndarray,
    var_ratio: float = 1_000.0,
) -> tuple[float, float]:
    """
    Estimate R and Q from training data.

    R = variance of OLS residuals
    Q = R / var_ratio   (beta drifts much more slowly than observation noise)
    """
    # OLS slope without intercept (log prices already de-meaned implicitly)
    beta_ols = np.dot(x, y) / np.dot(x, x)
    resid = y - x * beta_ols
    R = float(np.var(resid))
    Q = R / var_ratio
    return Q, R


def run_kalman_filter(
    log_prices: pd.DataFrame,
    y_col: str = "GLD",
    x_col: str = "GDX",
    Q: float | None = None,
    R: float | None = None,
    var_ratio: float = 1_000.0,
    beta_init: float | None = None,
    P_init: float = 1.0,
) -> KalmanFilterResult:
    """
    Run the scalar Kalman filter over the full price DataFrame.

    Parameters
    ----------
    log_prices : DataFrame with log-price columns (train OR test -- caller's choice)
    y_col      : name of the dependent series (GLD)
    x_col      : name of the regressor series (GDX)
    Q          : state noise variance (calibrated from data if None)
    R          : observation noise variance (calibrated from data if None)
    var_ratio  : Q = R / var_ratio -- controls how fast beta tracks (lower -> slower)
    beta_init  : initial state (OLS estimate used if None)
    P_init     : initial state variance (uninformative prior by default)

    Returns
    -------
    KalmanFilterResult with time series of beta(t) and diagnostics.
    """
    y = log_prices[y_col].values.astype(float)
    x = log_prices[x_col].values.astype(float)
    dates = log_prices.index
    T = len(y)

    # Calibrate noise parameters
    if Q is None or R is None:
        Q_cal, R_cal = _calibrate_noise(y, x, var_ratio=var_ratio)
        Q = Q if Q is not None else Q_cal
        R = R if R is not None else R_cal

    # Initialise state
    if beta_init is None:
        beta_init = np.dot(x, y) / np.dot(x, x)   # OLS initialisation

    beta_filt   = np.empty(T)
    P_filt      = np.empty(T)
    innovations = np.empty(T)
    innov_var   = np.empty(T)
    kg          = np.empty(T)

    # State at t=0 (prior)
    beta_pred = beta_init
    P_pred    = P_init

    for t in range(T):
        x_t = x[t]
        y_t = y[t]

        # ------ Update step ------
        y_pred    = x_t * beta_pred
        nu        = y_t - y_pred                     # innovation
        S         = x_t ** 2 * P_pred + R            # innovation variance
        K         = P_pred * x_t / S                 # Kalman gain
        beta_upd  = beta_pred + K * nu
        P_upd     = (1.0 - K * x_t) * P_pred        # Joseph form (scalar)

        beta_filt[t]   = beta_upd
        P_filt[t]      = P_upd
        innovations[t] = nu
        innov_var[t]   = S
        kg[t]          = K

        # ------ Predict step (for t+1) ------
        beta_pred = beta_upd
        P_pred    = P_upd + Q

    return KalmanFilterResult(
        beta=pd.Series(beta_filt,   index=dates, name="beta_kalman"),
        beta_var=pd.Series(P_filt,  index=dates, name="beta_var"),
        innovations=pd.Series(innovations, index=dates, name="innovation"),
        innov_var=pd.Series(innov_var,     index=dates, name="innov_var"),
        kalman_gain=pd.Series(kg,          index=dates, name="kalman_gain"),
        Q=Q,
        R=R,
    )
