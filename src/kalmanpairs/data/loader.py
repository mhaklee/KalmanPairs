"""
loader.py
---------
Downloads GLD and GDX daily OHLCV data from yfinance and caches locally.
On subsequent runs, loads from CSV to work fully offline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

TICKERS = ["GLD", "GDX"]
START_DATE = "2018-01-01"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[4] / "data" / "gld_gdx_prices.csv"


def download_prices(
    tickers: list[str] = TICKERS,
    start: str = START_DATE,
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Return a DataFrame of adjusted close prices for *tickers*.

    Parameters
    ----------
    tickers       : list of Yahoo Finance ticker symbols
    start         : ISO-8601 start date string
    cache_path    : path where CSV cache is stored / read from
    force_download: if True, re-download even when cache exists

    Returns
    -------
    DataFrame with DatetimeIndex and one column per ticker (adjusted close).
    """
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_download:
        logger.info("Loading prices from cache: %s", cache_path)
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        logger.info("Loaded %d rows from cache (columns: %s)", len(df), list(df.columns))
        return df

    logger.info("Downloading %s from yfinance (start=%s) …", tickers, start)
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)

    # yfinance returns a MultiIndex -- pull adjusted close
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    prices.dropna(inplace=True)
    prices.index.name = "Date"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    logger.info("Saved %d rows to %s", len(prices), cache_path)

    return prices


def load_prices(
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """Convenience wrapper -- always returns the canonical price DataFrame."""
    return download_prices(cache_path=cache_path, force_download=force_download)
