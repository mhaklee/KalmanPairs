"""
hmm.py
------
Hidden Markov Model (HMM) for market regime detection.

A 2-state Gaussian HMM is fitted to the daily spread returns.
The two latent states are then labelled:
    - Mean-reverting regime: low volatility, high autocorrelation ~= negative
    - Trending regime:       high volatility, spread drifts rather than reverts

Labelling heuristic:
    The regime with LOWER variance is labelled mean-reverting (State 0).
    This is consistent with the intuition that during trending regimes,
    GLD/GDX relationship is breaking down (higher dispersion in spread changes).

Only the mean-reverting regime generates trade signals in the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


@dataclass
class HMMResult:
    model: GaussianHMM
    regimes: pd.Series             # integer state labels (0 or 1)
    regime_labels: dict[int, str]  # {state_int: "mean-reverting" | "trending"}
    means: np.ndarray              # per-state emission means
    variances: np.ndarray          # per-state emission variances
    trans_matrix: np.ndarray       # transition probability matrix
    n_states: int = 2

    @property
    def mean_rev_state(self) -> int:
        """The integer label of the mean-reverting state."""
        for k, v in self.regime_labels.items():
            if v == "mean-reverting":
                return k
        raise ValueError("No mean-reverting state found.")

    @property
    def is_mean_reverting(self) -> pd.Series:
        """Boolean mask: True on days the model says mean-reverting."""
        return self.regimes == self.mean_rev_state

    def __str__(self) -> str:
        lines = [
            "HMM Regime Detection (2-state Gaussian HMM on spread returns)",
            f"  Converged: {self.model.monitor_.converged}",
            f"  Log-likelihood: {self.model.score(self._obs):.2f}" if hasattr(self, "_obs") else "",
            "",
        ]
        for state in range(self.n_states):
            label  = self.regime_labels[state]
            n_days = (self.regimes == state).sum()
            pct    = n_days / len(self.regimes) * 100
            lines.append(
                f"  State {state} [{label}]: "
                f"mean={self.means[state, 0]:.6f}  "
                f"var={self.variances[state]:.6f}  "
                f"n={n_days} ({pct:.1f}%)"
            )
        lines += ["", "  Transition matrix:"]
        for row in self.trans_matrix:
            lines.append("    " + "  ".join(f"{p:.4f}" for p in row))
        return "\n".join(lines)


def fit_hmm(
    spread: pd.Series,
    n_states: int = 2,
    n_iter: int = 200,
    random_state: int = 42,
) -> HMMResult:
    """
    Fit a Gaussian HMM to spread first differences (returns).

    The HMM is trained on the training-set spread. The fitted model is then
    used to decode regimes on both train and test sets.

    Parameters
    ----------
    spread       : full-sample dynamic spread (train only -- used for fitting)
    n_states     : number of latent states
    n_iter       : EM algorithm iterations
    random_state : for reproducibility

    Returns
    -------
    HMMResult -- call .decode(spread) to get regimes on unseen data.
    """
    returns = spread.diff().dropna().values.reshape(-1, 1)

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
        tol=1e-5,
    )
    model.fit(returns)

    # Decode states on training data
    state_seq = model.predict(returns)
    regime_index = spread.index[1:]   # one shorter due to diff

    # Label states: lower variance -> mean-reverting
    vars_ = np.array([model.covars_[s, 0, 0] for s in range(n_states)])
    means_ = model.means_[:, 0]
    mr_state = int(np.argmin(vars_))
    labels = {s: ("mean-reverting" if s == mr_state else "trending") for s in range(n_states)}

    regimes = pd.Series(state_seq, index=regime_index, name="regime")

    result = HMMResult(
        model=model,
        regimes=regimes,
        regime_labels=labels,
        means=model.means_,
        variances=vars_,
        trans_matrix=model.transmat_,
    )
    result._obs = returns   # cache for log-likelihood display
    return result


def decode_regimes(hmm_result: HMMResult, spread: pd.Series) -> pd.Series:
    """
    Apply a fitted HMM to decode regimes on *any* spread segment (e.g. test set).

    Parameters
    ----------
    hmm_result : fitted HMMResult (from training data)
    spread     : spread series to decode (train or test)

    Returns
    -------
    pd.Series of integer state labels aligned to spread.index[1:]
    """
    returns = spread.diff().dropna().values.reshape(-1, 1)
    state_seq = hmm_result.model.predict(returns)
    regime_index = spread.index[1:]
    return pd.Series(state_seq, index=regime_index, name="regime")
