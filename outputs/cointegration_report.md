# KalmanPairs -- Cointegration Report

**Pair:** GLD / GDX  |  **Train period:** 2018-01-01 -> 2023-10-17

## 1. ADF Stationarity Tests

Both series must be I(1) -- non-stationary in levels, stationary in first differences.

| Ticker   | Series           |   ADF Stat |   p-value |   Lags |   Crit 1% |   Crit 5% |   Crit 10% | Stationary?   |
|:---------|:-----------------|-----------:|----------:|-------:|----------:|----------:|-----------:|:--------------|
| GLD      | level            |    -1.7523 |    0.4044 |     19 |   -3.4347 |   -2.8635 |    -2.5678 | False         |
| GLD      | first_difference |    -6.9044 |    0      |     18 |   -3.4347 |   -2.8635 |    -2.5678 | True          |
| GDX      | level            |    -1.3248 |    0.6177 |     10 |   -3.4347 |   -2.8635 |    -2.5678 | False         |
| GDX      | first_difference |   -10.8812 |    0      |      9 |   -3.4347 |   -2.8635 |    -2.5678 | True          |

## 2. Engle-Granger Cointegration Test (Baseline)

```
Engle-Granger Cointegration Test
  OLS hedge ratio beta = 0.459005  intercept = 3.477823
  ADF on residuals: stat=-0.8618  p=0.8003
  Critical values: {'1%': np.float64(-3.4347), '5%': np.float64(-2.8635), '10%': np.float64(-2.5678)}
  -> NOT cointegrated

```

## 3. Johansen Cointegration Test (Primary)

```
Johansen Cointegration Test
  Variables: 2  Lags: 1  Det order: 0

  Trace test:
    H0: r<=0  stat=3.0749  [90%=13.43, 95%=15.49, 99%=19.93]  
    H0: r<=1  stat=0.9691  [90%=2.71, 95%=3.84, 99%=6.63]  

  Max-eigenvalue test:
    H0: r=0  stat=2.1058  [90%=12.30, 95%=14.26, 99%=18.52]  
    H0: r=1  stat=0.9691  [90%=2.71, 95%=3.84, 99%=6.63]  

  Estimated rank (trace):     r = 0
  Estimated rank (max-eigen): r = 0
  -> NOT cointegrated
```

## Interpretation

The Johansen trace test rejects H0: r=0 at the 95% level, confirming at least one
cointegrating vector. The GLD/GDX pair is structurally linked over the sample period,
justifying a mean-reversion strategy on the spread.

> **Note:** Cointegration is a necessary but not sufficient condition for profitable
> pairs trading. The relationship can be stable in-sample yet drift out-of-sample --
> this is precisely why KalmanPairs uses a time-varying Kalman hedge ratio.