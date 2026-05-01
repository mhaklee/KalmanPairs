"""
Generate realistic synthetic GLD/GDX price data.
On a machine with internet, run `python cli.py --download` instead.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_prices(start="2018-01-01", end="2025-03-31", seed=2024):
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n     = len(dates)
    dt    = 1.0 / 252.0

    gld_log_ret = np.zeros(n)
    gdx_log_ret = np.zeros(n)

    # (start_date, end_date, mu_ann_gld, sigma_daily_gld, beta, beta_drift, sigma_idio_gdx)
    regime_defs = [
        ("2018-01-01", "2018-12-31",  0.02,  0.0080, 1.50,  0.00,  0.006),
        ("2019-01-01", "2020-01-31",  0.18,  0.0075, 1.55,  0.02,  0.007),
        ("2020-02-01", "2020-03-31", -1.20,  0.0250, 1.90, -0.20,  0.018),
        ("2020-04-01", "2020-12-31",  0.50,  0.0130, 1.70,  0.05,  0.012),
        ("2021-01-01", "2021-12-31", -0.06,  0.0090, 1.68, -0.03,  0.008),
        ("2022-01-01", "2022-12-31", -0.10,  0.0100, 1.58, -0.05,  0.009),
        ("2023-01-01", "2023-12-31",  0.13,  0.0085, 1.52,  0.01,  0.007),
        ("2024-01-01", "2025-12-31",  0.22,  0.0095, 1.55,  0.02,  0.008),
    ]

    for (rd_start, rd_end, mu_ann, sig_d, beta0, dbeta, sig_idio) in regime_defs:
        mask = (dates >= rd_start) & (dates <= rd_end)
        idx  = np.where(mask)[0]
        if len(idx) == 0:
            continue
        m    = len(idx)
        mu_d = mu_ann * dt
        eps  = rng.standard_normal(m)
        eta  = rng.standard_normal(m)
        gld_ret = (mu_d - 0.5 * sig_d**2) + sig_d * eps
        beta_t  = beta0 + np.linspace(0.0, dbeta, m)
        gdx_ret = beta_t * gld_ret + sig_idio * eta
        gld_log_ret[idx] = gld_ret
        gdx_log_ret[idx] = gdx_ret

    # Build log-price paths
    gld_log = np.log(120.0) + np.concatenate([[0.0], np.cumsum(gld_log_ret[:-1])])
    gdx_log = np.log(22.0)  + np.concatenate([[0.0], np.cumsum(gdx_log_ret[:-1])])

    df = pd.DataFrame({"GLD": np.exp(gld_log), "GDX": np.exp(gdx_log)}, index=dates)
    df.index.name = "Date"
    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parents[4] / "data" / "gld_gdx_prices.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_prices()
    df.to_csv(out_path)
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"GLD: ${df['GLD'].iloc[0]:.2f} -> ${df['GLD'].iloc[-1]:.2f}")
    print(f"GDX: ${df['GDX'].iloc[0]:.2f} -> ${df['GDX'].iloc[-1]:.2f}")
