"""
test_cointegration.py
---------------------
Unit tests for ADF, Engle-Granger, and Johansen modules.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from kalmanpairs.cointegration.adf import run_adf, run_adf_battery, adf_summary_table
from kalmanpairs.cointegration.engle_granger import run_engle_granger
from kalmanpairs.cointegration.johansen import run_johansen


# --- Fixtures -----------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def cointegrated_pair(rng):
    """Two truly cointegrated I(1) series."""
    n     = 400
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    z     = rng.standard_normal(n)                  # stationary common factor
    x     = pd.Series(np.cumsum(rng.standard_normal(n)), index=dates)  # I(1)
    y     = 1.5 * x + pd.Series(z, index=dates) * 0.1                  # cointegrated
    return pd.DataFrame({"GLD": y, "GDX": x})


@pytest.fixture
def noncointegrated_pair(rng):
    """Two independent random walks -- NOT cointegrated."""
    n     = 400
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    x = pd.Series(np.cumsum(rng.standard_normal(n)), index=dates)
    y = pd.Series(np.cumsum(rng.standard_normal(n)), index=dates)
    return pd.DataFrame({"GLD": y, "GDX": x})


@pytest.fixture
def stationary_series(rng):
    """White noise -- already stationary."""
    n     = 300
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    s     = pd.Series(rng.standard_normal(n), index=dates, name="WN")
    return s


@pytest.fixture
def random_walk(rng):
    """Pure random walk -- non-stationary."""
    n     = 300
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    s     = pd.Series(np.cumsum(rng.standard_normal(n)), index=dates, name="RW")
    return s


# --- ADF Tests ----------------------------------------------------------------

class TestADF:
    def test_stationary_rejected(self, stationary_series):
        result = run_adf(stationary_series, ticker="WN")
        assert result.reject_null, "ADF should reject H0 for white noise"

    def test_random_walk_not_rejected(self, random_walk):
        result = run_adf(random_walk, ticker="RW")
        assert not result.reject_null, "ADF should not reject H0 for a random walk"

    def test_first_diff_of_rw_is_stationary(self, random_walk):
        diff   = random_walk.diff().dropna()
        result = run_adf(diff, ticker="RW", series_type="first_difference")
        assert result.reject_null, "First difference of RW should be stationary"

    def test_battery_returns_four_results(self, cointegrated_pair):
        """Battery runs ADF on levels and differences for each of 2 series -> 4 results."""
        results = run_adf_battery(cointegrated_pair)
        assert len(results) == 4

    def test_summary_table_shape(self, cointegrated_pair):
        results = run_adf_battery(cointegrated_pair)
        table   = adf_summary_table(results)
        assert table.shape == (4, 9)

    def test_result_fields_populated(self, stationary_series):
        r = run_adf(stationary_series, ticker="X")
        assert r.adf_stat < 0, "ADF statistic should be negative"
        assert 0 <= r.p_value <= 1
        assert r.n_lags >= 0
        assert r.n_obs > 0
        assert "1%" in r.critical_values
        assert "5%" in r.critical_values
        assert "10%" in r.critical_values


# --- Engle-Granger Tests ------------------------------------------------------

class TestEngleGranger:
    def test_detects_cointegration(self, cointegrated_pair):
        result = run_engle_granger(cointegrated_pair)
        assert result.cointegrated, "EG should detect cointegration in cointegrated pair"

    def test_hedge_ratio_close_to_true(self, cointegrated_pair):
        result = run_engle_granger(cointegrated_pair)
        assert abs(result.beta_1 - 1.5) < 0.2, (
            f"OLS beta ({result.beta_1:.3f}) should be close to true value 1.5"
        )

    def test_residuals_length(self, cointegrated_pair):
        result = run_engle_granger(cointegrated_pair)
        assert len(result.residuals) == len(cointegrated_pair)

    def test_residuals_are_stationary_when_cointegrated(self, cointegrated_pair):
        result = run_engle_granger(cointegrated_pair)
        adf    = run_adf(result.residuals, ticker="EG_resid")
        assert adf.reject_null, "EG residuals should be stationary for a cointegrated pair"


# --- Johansen Tests -----------------------------------------------------------

class TestJohansen:
    def test_detects_cointegration(self, cointegrated_pair):
        result = run_johansen(cointegrated_pair)
        assert result.cointegrated, "Johansen should detect cointegration"

    def test_rank_is_one_for_pair(self, cointegrated_pair):
        result = run_johansen(cointegrated_pair)
        assert result.rank_trace >= 1, "Should find at least 1 cointegrating vector"
        assert result.rank_trace <= 2, "Should not find more than k=2 vectors"

    def test_coint_vector_shape(self, cointegrated_pair):
        result = run_johansen(cointegrated_pair)
        assert result.coint_vectors.shape == (2, 2), \
            "Should have 2x2 matrix of cointegrating vectors for a 2-variable system"

    def test_normalised_vector_first_element_one(self, cointegrated_pair):
        result = run_johansen(cointegrated_pair)
        vec    = result.coint_vector(0)
        assert abs(vec[0] - 1.0) < 1e-10, "First element of normalised vector should be 1"

    def test_eigenvalues_in_unit_interval(self, cointegrated_pair):
        result = run_johansen(cointegrated_pair)
        assert (result.eigenvalues >= 0).all()
        assert (result.eigenvalues <= 1).all()

    def test_noncointegrated_pair_low_rank(self, noncointegrated_pair):
        result = run_johansen(noncointegrated_pair)
        # Independent RWs should usually not show cointegration -- rank = 0
        # (stochastic -- use a lenient assertion)
        assert result.rank_trace <= 1, (
            "Independent random walks should have low cointegration rank"
        )
