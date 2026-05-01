"""
engine.py
---------
Event-driven backtest loop for the pairs trading strategy.

Signal logic
------------
  Entry long  spread: z-score crosses BELOW -entry_z  (spread is cheap)
  Entry short spread: z-score crosses ABOVE +entry_z  (spread is expensive)
  Exit long:          z-score reverts ABOVE -exit_z
  Exit short:         z-score reverts BELOW +exit_z

"Long the spread" means:
  - BUY  1 unit GLD
  - SELL beta units GDX
  (positive payoff when spread widens back to mean)

Regime filter
-------------
A trade is only opened when the HMM labels today as mean-reverting.
Open positions are always exited regardless of regime.

Transaction costs
-----------------
Flat slippage of $0.001 per share on each leg.

Position sizing
---------------
Fixed notional: the trade is sized so that 1 unit of GLD is bought/sold
(not dollar-neutral -- a simple, transparent baseline).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


ENTRY_Z   = 2.0
EXIT_Z    = 0.5
SLIPPAGE  = 0.001   # $ per share per side


@dataclass
class Trade:
    entry_date:  pd.Timestamp
    direction:   int            # +1 = long spread, -1 = short spread
    entry_gld:   float          # GLD price at entry
    entry_gdx:   float          # GDX price at entry
    entry_beta:  float          # hedge ratio at entry
    entry_z:     float          # z-score at entry
    exit_date:   pd.Timestamp | None = None
    exit_gld:    float | None = None
    exit_gdx:    float | None = None
    exit_z:      float | None = None
    pnl:         float | None = None
    regime_filtered: bool = False   # True = this trade was blocked by regime filter


@dataclass
class BacktestResult:
    trades: list[Trade]
    pnl_series: pd.Series             # cumulative PnL (regime-filtered)
    daily_pnl: pd.Series              # per-day PnL
    position_series: pd.Series        # current position: +1, -1, 0
    equity_curve: pd.Series           # portfolio value over time (starts at 0)
    entry_z: float
    exit_z: float
    slippage: float

    @property
    def closed_trades(self) -> list[Trade]:
        return [t for t in self.trades if t.exit_date is not None]

    @property
    def n_trades(self) -> int:
        return len(self.closed_trades)


def _compute_trade_pnl(trade: Trade, slippage: float) -> float:
    """
    PnL for one round-trip.

    Long spread: +1 GLD, -beta GDX
        P&L = (exit_GLD - entry_GLD) - beta * (exit_GDX - entry_GDX) - costs

    Short spread: -1 GLD, +beta GDX
        P&L = -(exit_GLD - entry_GLD) + beta * (exit_GDX - entry_GDX) - costs
    """
    beta = trade.entry_beta
    gld_pnl = (trade.exit_gld - trade.entry_gld) * trade.direction
    gdx_pnl = (trade.exit_gdx - trade.entry_gdx) * (-trade.direction * beta)

    # Costs: slippage on entry and exit, both legs (4 fills per round trip)
    cost = slippage * (1 + beta) * 2

    return gld_pnl + gdx_pnl - cost


def run_backtest(
    prices: pd.DataFrame,
    zscore: pd.Series,
    beta_series: pd.Series,
    regimes: pd.Series,
    mr_state: int,
    y_col: str = "GLD",
    x_col: str = "GDX",
    entry_z: float = ENTRY_Z,
    exit_z: float = EXIT_Z,
    slippage: float = SLIPPAGE,
) -> BacktestResult:
    """
    Event-driven backtest.

    Parameters
    ----------
    prices      : raw (non-log) adjusted close prices on test set
    zscore      : rolling z-score of the dynamic spread (test set)
    beta_series : Kalman hedge ratio on test set
    regimes     : HMM regime labels (test set)
    mr_state    : which integer state is mean-reverting
    """
    # Align all series to a common index
    common_idx = prices.index.intersection(zscore.dropna().index)
    common_idx = common_idx.intersection(regimes.index)
    prices_  = prices.loc[common_idx]
    z_       = zscore.loc[common_idx]
    beta_    = beta_series.reindex(common_idx).ffill()
    regime_  = regimes.reindex(common_idx).ffill()

    n = len(common_idx)
    daily_pnl  = pd.Series(0.0, index=common_idx)
    position   = pd.Series(0,   index=common_idx)

    trades: list[Trade] = []
    current_trade: Trade | None = None

    for i in range(1, n):
        date  = common_idx[i]
        z     = z_.iloc[i]
        beta  = beta_.iloc[i]
        gld_p = prices_[y_col].iloc[i]
        gdx_p = prices_[x_col].iloc[i]
        reg   = regime_.iloc[i]

        prev_pos = position.iloc[i - 1]

        # ---- Exit logic (always, regardless of regime) ----
        if current_trade is not None:
            should_exit = False
            if current_trade.direction == 1 and z >= -exit_z:
                should_exit = True
            elif current_trade.direction == -1 and z <= exit_z:
                should_exit = True

            if should_exit:
                current_trade.exit_date = date
                current_trade.exit_gld  = gld_p
                current_trade.exit_gdx  = gdx_p
                current_trade.exit_z    = z
                current_trade.pnl       = _compute_trade_pnl(current_trade, slippage)
                daily_pnl.iloc[i]      += current_trade.pnl
                trades.append(current_trade)
                current_trade = None
                position.iloc[i] = 0
                continue

            # Carry position
            position.iloc[i] = prev_pos

        # ---- Entry logic (only in mean-reverting regime) ----
        if current_trade is None and reg == mr_state:
            direction = None
            if z < -entry_z:
                direction = 1    # long spread
            elif z > entry_z:
                direction = -1   # short spread

            if direction is not None:
                current_trade = Trade(
                    entry_date=date,
                    direction=direction,
                    entry_gld=gld_p,
                    entry_gdx=gdx_p,
                    entry_beta=beta,
                    entry_z=z,
                )
                position.iloc[i] = direction

    # Force-close any open trade at end of test period
    if current_trade is not None:
        last_date = common_idx[-1]
        current_trade.exit_date = last_date
        current_trade.exit_gld  = prices_[y_col].iloc[-1]
        current_trade.exit_gdx  = prices_[x_col].iloc[-1]
        current_trade.exit_z    = z_.iloc[-1]
        current_trade.pnl       = _compute_trade_pnl(current_trade, slippage)
        daily_pnl.iloc[-1]     += current_trade.pnl
        trades.append(current_trade)

    pnl_cum = daily_pnl.cumsum()

    return BacktestResult(
        trades=trades,
        pnl_series=pnl_cum,
        daily_pnl=daily_pnl,
        position_series=position,
        equity_curve=pnl_cum,
        entry_z=entry_z,
        exit_z=exit_z,
        slippage=slippage,
    )
