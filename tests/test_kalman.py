"""
test_kalman.py
--------------
Unit tests for the Kalman filter recursion.

Tests verify:
1. Output shapes and index alignment
2. Kalman gain is bounded in [0, 1]
3. Posterior variance is strictly less than prior variance after update
4. Filter converges to OLS on a static dataset (no process noise)
5. beta estimates track a known linear relationship
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from kalmanpairs.kalman.filter import run_kalman_filter, _calibrate_noise


# --- Fixtures -----------------------------------------------------------------

@pytest.fixture
def synthetic_static():
    """GDX and GLD with a truly constant hedge ratio (beta=1.5)."""
    rng   = np.random.default_rng(0)
    n     = 300
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    gdx   = pd.Series(4.5 + rng.standard_normal(n).cumsum() * 0.02, index=dates)
    noise = rng.standard_normal(n) * 0.005
    gld   = 1.5 * gdx + noise
    return pd.DataFrame({"GLD": gld, "GDX": gdx})


@pytest.fixture
def synthetic_drifting():
    """GDX and GLD with a slowly drifting hedge ratio."""
    rng   = np.random.default_rng(42)
    n     = 500
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    beta  = 1.2 + np.linspace(0, 0.4, n)   # drifts from 1.2 to 1.6
    gdx   = pd.Series(4.0 + rng.standard_normal(n).cumsum() * 0.01, index=dates)
    gld   = beta * gdx.values + rng.standard_normal(n) * 0.005
    return pd.DataFrame({"GLD": gld, "GDX": gdx.values}, index=dates)


# --- Tests --------------------------------------------------------------------

class TestOutputShape:
    def test_beta_length_matches_input(self, synthetic_static):
        result = run_kalman_filter(synthetic_static)
        assert len(result.beta) == len(synthetic_static)

    def test_beta_index_matches_input(self, synthetic_static):
        result = run_kalman_filter(synthetic_static)
        pd.testing.assert_index_equal(result.beta.index, synthetic_static.index)

    def test_all_outputs_same_length(self, synthetic_static):
        r = run_kalman_filter(synthetic_static)
        assert len(r.beta) == len(r.beta_var) == len(r.innovations) == len(r.innov_var)


class TestKalmanGain:
    def test_gain_in_unit_interval(self, synthetic_static):
        r = run_kalman_filter(synthetic_static)
        assert (r.kalman_gain >= 0).all(), "Kalman gain should be non-negative"
        assert (r.kalman_gain <= 1).all(), "Kalman gain should be <= 1"


class TestVarianceReduction:
    def test_posterior_var_less_than_prior(self, synthetic_static):
        """
        After a measurement update, the posterior variance P(t|t)
        should be <= the predicted variance P(t|t-1) = P(t-1|t-1) + Q.
        """
        r = run_kalman_filter(synthetic_static)
        # P_filt[t] <= P_filt[t-1] + Q
        Q = r.Q
        P = r.beta_var.values
        # For each t, P[t] <= P[t-1] + Q (with a small tolerance)
        for t in range(1, len(P)):
            prior = P[t - 1] + Q
            assert P[t] <= prior + 1e-12, f"Posterior variance exceeded prior at t={t}"


class TestConvergence:
    def test_converges_to_ols_static(self, synthetic_static):
        """
        On a dataset with a constant true beta, the Kalman filter should
        converge close to the OLS estimate after a burn-in period.
        """
        r   = run_kalman_filter(synthetic_static, var_ratio=1e6)   # very slow drift
        ols = np.dot(synthetic_static["GDX"], synthetic_static["GLD"]) / \
              np.dot(synthetic_static["GDX"], synthetic_static["GDX"])
        # Use last quarter of estimates (post burn-in)
        beta_late = r.beta.iloc[-75:].mean()
        assert abs(beta_late - ols) < 0.1, (
            f"Kalman beta ({beta_late:.4f}) deviated too far from OLS ({ols:.4f})"
        )

    def test_tracks_drifting_beta(self, synthetic_drifting):
        """
        Kalman filter with moderate var_ratio should track a slowly
        drifting hedge ratio better than a static OLS estimate.
        """
        r        = run_kalman_filter(synthetic_drifting, var_ratio=500)
        true_end = 1.6    # beta at the end of the sample
        kalman_end = r.beta.iloc[-20:].mean()

        # Static OLS is anchored at mid-sample beta ~= 1.4
        ols_estimate = 1.4
        kalman_error = abs(kalman_end - true_end)
        static_error = abs(ols_estimate - true_end)
        assert kalman_error < static_error, (
            f"Kalman ({kalman_end:.3f}) should track true beta ({true_end}) "
            f"better than static OLS ({ols_estimate})"
        )


class TestNoiseCalibration:
    def test_calibration_returns_positive(self, synthetic_static):
        y = synthetic_static["GLD"].values
        x = synthetic_static["GDX"].values
        Q, R = _calibrate_noise(y, x)
        assert Q > 0, "Q should be positive"
        assert R > 0, "R should be positive"

    def test_higher_var_ratio_gives_lower_Q(self, synthetic_static):
        y = synthetic_static["GLD"].values
        x = synthetic_static["GDX"].values
        _, R = _calibrate_noise(y, x, var_ratio=100)
        Q_slow, _ = _calibrate_noise(y, x, var_ratio=10_000)
        Q_fast, _ = _calibrate_noise(y, x, var_ratio=100)
        assert Q_slow < Q_fast, "Higher var_ratio should give lower Q (slower tracking)"


class TestNoNaN:
    def test_no_nan_in_beta(self, synthetic_static):
        r = run_kalman_filter(synthetic_static)
        assert not r.beta.isna().any(), "beta series should not contain NaN"

    def test_no_nan_in_variance(self, synthetic_static):
        r = run_kalman_filter(synthetic_static)
        assert not r.beta_var.isna().any()
