"""
johansen.py
-----------
Johansen cointegration test -- the primary cointegration test in KalmanPairs.

Advantages over Engle-Granger:
  - Handles systems with more than two series
  - Can detect multiple cointegrating vectors
  - Directly estimates the number of cointegrating relationships (rank r)
  - Maximum-likelihood framework -- more efficient estimates

Two test statistics reported:
  - Trace statistic:          lambda__trace(r) = -T sum ln(1 - lambda_̂_i)   for i = r+1..k
  - Maximum eigenvalue stat:  lambda__max(r)   = -T ln(1 - lambda_̂_{r+1})

H0: at most r cointegrating vectors
H1: more than r cointegrating vectors (trace) / exactly r+1 (max-eigen)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen


# Critical values from Johansen (1995) / Osterwald-Lenum (1992)
# Shape: (n_vars, 3) for confidence levels [90%, 95%, 99%]
_TRACE_CRIT = {
    1: [6.50,  8.18, 11.65],
    2: [15.20, 17.95, 23.52],
}
_MAX_CRIT = {
    1: [6.50,  8.18, 11.65],
    2: [8.77, 11.22, 15.67],
}


@dataclass
class JohansenResult:
    n_vars: int
    n_lags: int
    det_order: int                        # -1=no const/trend, 0=const, 1=trend
    eigenvalues: np.ndarray
    trace_stats: np.ndarray
    max_eigen_stats: np.ndarray
    trace_crit: np.ndarray                # shape (n_hypotheses, 3)
    max_eigen_crit: np.ndarray
    coint_vectors: np.ndarray             # columns are cointegrating vectors
    loading_matrix: np.ndarray
    rank_trace: int                       # estimated rank from trace test
    rank_max_eigen: int                   # estimated rank from max-eigen test
    cointegrated: bool = field(init=False)

    def __post_init__(self) -> None:
        self.cointegrated = (self.rank_trace >= 1)

    def coint_vector(self, idx: int = 0) -> np.ndarray:
        """Return normalised cointegrating vector (first by default)."""
        v = self.coint_vectors[:, idx]
        return v / v[0]          # normalise so first element = 1

    def _fmt_crit(self, arr: np.ndarray) -> str:
        if arr.ndim == 1:
            return f"[90%={arr[0]:.2f}, 95%={arr[1]:.2f}, 99%={arr[2]:.2f}]"
        rows = []
        for i, row in enumerate(arr):
            rows.append(f"  H0: r<={i} -> [90%={row[0]:.2f}, 95%={row[1]:.2f}, 99%={row[2]:.2f}]")
        return "\n".join(rows)

    def __str__(self) -> str:
        lines = [
            "Johansen Cointegration Test",
            f"  Variables: {self.n_vars}  Lags: {self.n_lags}  Det order: {self.det_order}",
            "",
            "  Trace test:",
        ]
        for i, (stat, cv) in enumerate(zip(self.trace_stats, self.trace_crit)):
            sig = "***" if stat > cv[2] else ("**" if stat > cv[1] else ("*" if stat > cv[0] else ""))
            lines.append(
                f"    H0: r<={i}  stat={stat:.4f}  "
                f"[90%={cv[0]:.2f}, 95%={cv[1]:.2f}, 99%={cv[2]:.2f}]  {sig}"
            )
        lines += ["", "  Max-eigenvalue test:"]
        for i, (stat, cv) in enumerate(zip(self.max_eigen_stats, self.max_eigen_crit)):
            sig = "***" if stat > cv[2] else ("**" if stat > cv[1] else ("*" if stat > cv[0] else ""))
            lines.append(
                f"    H0: r={i}  stat={stat:.4f}  "
                f"[90%={cv[0]:.2f}, 95%={cv[1]:.2f}, 99%={cv[2]:.2f}]  {sig}"
            )
        lines += [
            "",
            f"  Estimated rank (trace):     r = {self.rank_trace}",
            f"  Estimated rank (max-eigen): r = {self.rank_max_eigen}",
            f"  -> {'COINTEGRATED' if self.cointegrated else 'NOT cointegrated'}",
        ]
        return "\n".join(lines)


def run_johansen(
    log_prices: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> JohansenResult:
    """
    Run the Johansen cointegration test.

    Parameters
    ----------
    log_prices : DataFrame with log prices (training set recommended)
    det_order  : -1 (no const), 0 (const in CE), 1 (const + trend)
    k_ar_diff  : number of lagged differences in the VECM

    Returns
    -------
    JohansenResult with all test statistics and estimated rank.
    """
    data = log_prices.values
    jres = coint_johansen(data, det_order=det_order, k_ar_diff=k_ar_diff)

    # statsmodels returns critical values shaped (n_hypotheses, 3)
    trace_stats    = jres.lr1          # trace statistics
    max_eigen_stats = jres.lr2         # max-eigenvalue statistics
    trace_crit     = jres.cvt          # critical values for trace (90/95/99%)
    max_eigen_crit = jres.cvm          # critical values for max-eigen

    # Determine rank: reject H0 until we can't
    rank_trace = 0
    for i, (stat, cv) in enumerate(zip(trace_stats, trace_crit)):
        if stat > cv[1]:    # 95% threshold
            rank_trace = i + 1
        else:
            break

    rank_max_eigen = 0
    for i, (stat, cv) in enumerate(zip(max_eigen_stats, max_eigen_crit)):
        if stat > cv[1]:
            rank_max_eigen = i + 1
        else:
            break

    return JohansenResult(
        n_vars=data.shape[1],
        n_lags=k_ar_diff,
        det_order=det_order,
        eigenvalues=jres.eig,
        trace_stats=trace_stats,
        max_eigen_stats=max_eigen_stats,
        trace_crit=trace_crit,
        max_eigen_crit=max_eigen_crit,
        coint_vectors=jres.evec,
        loading_matrix=jres.evec,
        rank_trace=rank_trace,
        rank_max_eigen=rank_max_eigen,
    )
