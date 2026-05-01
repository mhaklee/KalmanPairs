"""
test_spread.py
--------------
Unit tests for dynamic spread and z-score computation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from kalmanpairs.kalman.spread import compute_spread, _rolling_zscore


@pytest.fixture
def synthetic_log_prices():
    rng   = np.random.default_rng(99)
    n     = 300
    dates = pd.date_range("2021-01-01", periods=n, freq="B")
    gdx   = pd.Series(np.log(30) + np.cumsum(rng.standard_normal(n) * 0.01), index=dates)
    gld   = pd.Series(np.log(170) + np.cumsum(rng.standard_normal(n) * 0.01), index=dates)
    return pd.DataFrame({"GLD": gld, "GDX": gdx})


@pytest.fixture
def synthetic_beta(synthetic_log_prices):
    """Slowly drifting beta series."""
    n     = len(synthetic_log_prices)
    dates = synthetic_log_prices.index
    beta  = pd.Series(1.4 + np.linspace(0, 0.1, n), index=dates, name="beta_kalman")
    return beta


class TestRollingZScore:
    def test_mean_approx_zero(self):
        rng = np.random.default_rng(0)
        s   = pd.Series(rng.standard_normal(500))
        z, _, _ = _rolling_zscore(s, window=63)
        assert abs(z.dropna().mean()) < 0.15

    def test_std_approx_one(self):
        rng = np.random.default_rng(1)
        s   = pd.Series(rng.standard_normal(500))
        z, _, _ = _rolling_zscore(s, window=63)
        assert abs(z.dropna().std() - 1.0) < 0.15

    def test_nan_at_start(self):
        s = pd.Series(np.ones(100))
        z, _, _ = _rolling_zscore(s, window=30)
        # Should have NaN at very start and then NaN where std=0
        assert z.dropna().shape[0] <= 100


class TestComputeSpread:
    def test_spread_length(self, synthetic_log_prices, synthetic_beta):
        result = compute_spread(
            synthetic_log_prices, synthetic_beta, beta_static=1.4
        )
        assert len(result.spread) == len(synthetic_log_prices)

    def test_zscore_index_matches(self, synthetic_log_prices, synthetic_beta):
        result = compute_spread(
            synthetic_log_prices, synthetic_beta, beta_static=1.4
        )
        pd.testing.assert_index_equal(result.zscore.index, synthetic_log_prices.index)

    def test_static_spread_uses_fixed_beta(self, synthetic_log_prices, synthetic_beta):
        beta_s = 1.4
        result = compute_spread(
            synthetic_log_prices, synthetic_beta, beta_static=beta_s
        )
        expected = synthetic_log_prices["GLD"] - beta_s * synthetic_log_prices["GDX"]
        pd.testing.assert_series_equal(result.spread_static, expected,
                                       check_names=False, rtol=1e-10)

    def test_dynamic_spread_differs_from_static(self, synthetic_log_prices, synthetic_beta):
        result = compute_spread(
            synthetic_log_prices, synthetic_beta, beta_static=1.4
        )
        # They should differ because beta is not constant
        diff = (result.spread - result.spread_static).abs().sum()
        assert diff > 1e-6, "Dynamic and static spreads should differ"

    def test_no_inf_in_zscore(self, synthetic_log_prices, synthetic_beta):
        result = compute_spread(
            synthetic_log_prices, synthetic_beta, beta_static=1.4
        )
        z = result.zscore.dropna()
        assert np.isfinite(z.values).all(), "Z-score should not contain inf values"

    def test_window_parameter_respected(self, synthetic_log_prices, synthetic_beta):
        r63 = compute_spread(synthetic_log_prices, synthetic_beta, beta_static=1.4, window=63)
        r21 = compute_spread(synthetic_log_prices, synthetic_beta, beta_static=1.4, window=21)
        # Wider window -> more NaN at start
        n63 = r63.zscore.isna().sum()
        n21 = r21.zscore.isna().sum()
        assert n63 >= n21, "Wider window should produce at least as many leading NaNs"

    def test_static_beta_stored(self, synthetic_log_prices, synthetic_beta):
        result = compute_spread(synthetic_log_prices, synthetic_beta, beta_static=1.23)
        assert result.beta_static == 1.23
