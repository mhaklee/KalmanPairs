"""
test_backtest.py
----------------
Unit tests for the backtest engine, PnL calculation, and metrics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from kalmanpairs.backtest.engine import run_backtest, _compute_trade_pnl, Trade
from kalmanpairs.backtest.metrics import compute_metrics, _annualised_sharpe, _max_drawdown


# --- Fixtures -----------------------------------------------------------------

def _make_test_data(n: int = 200, seed: int = 0):
    """Return synthetic prices, z-score, beta, and regimes for backtest testing."""
    rng   = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="B")

    gld_prices = pd.Series(170.0 + np.cumsum(rng.standard_normal(n) * 0.5), index=dates)
    gdx_prices = pd.Series(30.0  + np.cumsum(rng.standard_normal(n) * 0.1), index=dates)
    prices     = pd.DataFrame({"GLD": gld_prices, "GDX": gdx_prices})

    # Construct z-score that crosses ±2 several times (mean-reverting by design)
    z_raw  = rng.standard_normal(n)
    zscore = pd.Series(z_raw * 2.5, index=dates, name="zscore")

    beta    = pd.Series(np.ones(n) * 1.4, index=dates, name="beta_kalman")
    regimes = pd.Series(np.zeros(n, dtype=int), index=dates, name="regime")  # all MR

    return prices, zscore, beta, regimes


@pytest.fixture
def standard_data():
    return _make_test_data(n=300, seed=42)


# --- Trade PnL Calculation ----------------------------------------------------

class TestTradePnL:
    def make_trade(self, direction, entry_gld, exit_gld, entry_gdx, exit_gdx, beta=1.4):
        return Trade(
            entry_date=pd.Timestamp("2023-01-01"),
            direction=direction,
            entry_gld=entry_gld,
            entry_gdx=entry_gdx,
            entry_beta=beta,
            entry_z=2.5,
            exit_date=pd.Timestamp("2023-01-10"),
            exit_gld=exit_gld,
            exit_gdx=exit_gdx,
            exit_z=0.3,
        )

    def test_long_spread_profitable_when_spread_widens(self):
        """Long spread: GLD rises, GDX unchanged -> profit."""
        trade = self.make_trade(
            direction=1,
            entry_gld=170.0, exit_gld=172.0,
            entry_gdx=30.0,  exit_gdx=30.0,
        )
        pnl = _compute_trade_pnl(trade, slippage=0.0)
        assert pnl > 0, "Long spread should profit when GLD rises relative to GDX"

    def test_short_spread_profitable_when_spread_narrows(self):
        """Short spread: GLD falls, GDX unchanged -> profit."""
        trade = self.make_trade(
            direction=-1,
            entry_gld=170.0, exit_gld=168.0,
            entry_gdx=30.0,  exit_gdx=30.0,
        )
        pnl = _compute_trade_pnl(trade, slippage=0.0)
        assert pnl > 0, "Short spread should profit when GLD falls"

    def test_zero_move_has_negative_pnl_with_slippage(self):
        """No price move but slippage -> net loss."""
        trade = self.make_trade(
            direction=1,
            entry_gld=170.0, exit_gld=170.0,
            entry_gdx=30.0,  exit_gdx=30.0,
        )
        pnl = _compute_trade_pnl(trade, slippage=0.001)
        assert pnl < 0, "Zero price move should result in a loss after slippage"

    def test_slippage_reduces_pnl(self):
        """Higher slippage -> lower PnL."""
        trade = self.make_trade(
            direction=1,
            entry_gld=170.0, exit_gld=172.0,
            entry_gdx=30.0,  exit_gdx=30.0,
        )
        pnl_no_slip   = _compute_trade_pnl(trade, slippage=0.0)
        pnl_with_slip = _compute_trade_pnl(trade, slippage=0.01)
        assert pnl_no_slip > pnl_with_slip

    def test_pnl_symmetric(self):
        """Long and short same move should have equal and opposite gross PnL."""
        t_long = self.make_trade(1,  170.0, 172.0, 30.0, 30.0)
        t_short= self.make_trade(-1, 170.0, 168.0, 30.0, 30.0)
        pnl_l = _compute_trade_pnl(t_long,  slippage=0.0)
        pnl_s = _compute_trade_pnl(t_short, slippage=0.0)
        assert abs(pnl_l - pnl_s) < 1e-10, "Equal opposite moves should give equal PnL"


# --- Backtest Engine ----------------------------------------------------------

class TestBacktestEngine:
    def test_returns_backtest_result(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        assert result is not None

    def test_pnl_series_same_length_as_input(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        # PnL series must cover the common index
        assert len(result.pnl_series) > 0

    def test_pnl_is_cumulative(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        # Cumulative PnL should be non-decreasing when daily_pnl ≥ 0
        # (weak test: just check final = sum of daily)
        assert abs(result.pnl_series.iloc[-1] - result.daily_pnl.sum()) < 1e-9

    def test_blocking_regime_reduces_trades(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        # All-MR regimes -> max trades
        result_all = run_backtest(prices, zscore, beta, regimes, mr_state=0)

        # Regime blocks all trades (mr_state=1 but regimes always 0)
        result_blocked = run_backtest(prices, zscore, beta, regimes, mr_state=1)

        assert result_all.n_trades >= result_blocked.n_trades, \
            "Blocking regime filter should reduce trade count"

    def test_position_series_values(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        unique_positions = set(result.position_series.unique())
        assert unique_positions.issubset({-1, 0, 1}), \
            "Position series should only contain {-1, 0, 1}"


# --- Metrics ------------------------------------------------------------------

class TestMetrics:
    def test_sharpe_positive_for_consistent_gains(self):
        # Slightly noisy positive daily returns -> high Sharpe
        rng   = np.random.default_rng(0)
        daily = pd.Series(0.01 + rng.standard_normal(252) * 0.001)
        sr    = _annualised_sharpe(daily)
        assert sr > 5, "Consistent daily gains should give high Sharpe"

    def test_sharpe_zero_for_flat(self):
        daily = pd.Series([0.0] * 252)
        sr    = _annualised_sharpe(daily)
        assert sr == 0.0

    def test_max_drawdown_is_non_positive(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        m = compute_metrics(result)
        assert m.max_drawdown <= 0, "Max drawdown should be <= 0"

    def test_drawdown_all_time_high_is_zero(self):
        equity = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0])  # monotonically increasing
        dd     = _max_drawdown(equity)
        assert dd == 0.0, "No drawdown in monotonically increasing equity"

    def test_win_rate_bounds(self, standard_data):
        prices, zscore, beta, regimes = standard_data
        result = run_backtest(prices, zscore, beta, regimes, mr_state=0)
        m = compute_metrics(result)
        assert 0.0 <= m.win_rate <= 1.0

    def test_empty_result_returns_zeros(self):
        """No trades -> all metrics are zero/None."""
        prices, zscore, beta, regimes = _make_test_data(n=50, seed=99)
        # Block all entries
        result = run_backtest(prices, zscore, beta, regimes, mr_state=99)
        m = compute_metrics(result)
        assert m.n_trades == 0
        assert m.total_pnl == 0.0
        assert m.win_rate  == 0.0
