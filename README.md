# Stock Quant Suite

A direct port of the crypto quant analysis project, adapted for **21 publicly traded equities, ETFs, and commodities**, using **Yahoo Finance** (via `yfinance`) instead of Hyperliquid/ccxt.

---

## Asset Universe

| Key | Ticker | Notes |
|---|---|---|
| AAPL | AAPL | Apple |
| MSFT | MSFT | Microsoft |
| GOOGL | GOOGL | Alphabet / Google |
| AMD | AMD | Advanced Micro Devices |
| INTC | INTC | Intel |
| MU | MU | Micron Technology |
| QCOM | QCOM | Qualcomm |
| MRVL | MRVL | Marvell Technology |
| ORCL | ORCL | Oracle |
| DELL | DELL | Dell Technologies |
| SNDK | SNDK | Sandisk Corp (2024 WDC spin-off) |
| SKHYNIX | 000660.KS | SK Hynix — KRX-listed |
| SAMSUNG | 005930.KS | Samsung Electronics — KRX-listed |
| BX | BX | Blackstone |
| MSTR | MSTR | MicroStrategy |
| BB | BB | BlackBerry |
| RKLB | RKLB | Rocket Lab *(SpaceX is private — closest public proxy)* |
| GLD | GLD | SPDR Gold Shares ETF |
| SLV | SLV | iShares Silver Trust ETF |
| BNO | BNO | United States Brent Oil Fund ETF |
| SPY | SPY | S&P 500 ETF |

> **SpaceX** has no public ticker. RKLB (Rocket Lab) is used as the closest publicly traded space-launch company. If you prefer another proxy (e.g. `AJRD`, `MAXR`) update `SYMBOLS` in `data_loader.py`.

> **Sandisk**: as of 2024, Western Digital spun off `SNDK`. If `SNDK` doesn't have enough history in your region, swap it for `WDC` in `data_loader.py`.

---

## Installation

```bash
pip install yfinance pandas numpy scipy matplotlib seaborn \
            statsmodels scikit-learn arch cvxpy
```

- `arch` — GARCH family models (scripts 9, 8, 4, 11)
- `cvxpy` — portfolio optimisation (scripts 1, 11) — optional but recommended

---

## File Structure

```
stock_quant_suite/
├── data_loader.py                    ← shared data fetcher (edit symbols/lookback here)
├── run.py                            ← master runner / CLI
│
├── 1_density_distribution_analysis.py
├── 2_extreme_value_analysis.py
├── 3_montecarlo_options_pricing.py
├── 4_multi_asset_forecasting.py
├── 5_dimensionality_reduction.py
├── 6_regression_models.py
├── 7_basic_time_series.py
├── 8_arma_models.py
├── 9_volatility_models.py
├── 10_state_space_models.py
└── 11_full_forecast_system.py
```

---

## Usage

### Run everything
```bash
python run.py
```

### Run specific scripts
```bash
python run.py --scripts 1 3 9
```

### Override tickers (subset)
```bash
python run.py --tickers AAPL MSFT GOOGL SPY
```

### Override lookback window
```bash
python run.py --days 500
```

### Combine overrides
```bash
python run.py --scripts 4 9 11 --tickers MSTR AMD NVDA --days 730
```

### List scripts
```bash
python run.py --list
```

### Run a single script directly
```bash
python 9_volatility_models.py
```

---

## Script Summary

| # | Script | Key Output |
|---|---|---|
| 1 | Density Distribution | Best-fit PDF, AIC/BIC, QQ-plot, CVaR, CVXPY portfolio weights |
| 2 | Extreme Value Theory | GEV block-maxima, GPD POT excesses, VaR/CVaR at 95%/99% |
| 3 | Monte Carlo Options | GBM / Merton / Heston paths, Call price, Greeks, IV smile |
| 4 | Multi-Asset Forecast | Kalman + ARIMA + GARCH ensemble, 1d/1w/1m horizons |
| 5 | Dimensionality Reduction | PCA scree, factor loadings, vol-surface PCA |
| 6 | Regression Models | Market-β, volume-β, R², DW, BP, VIF per asset |
| 7 | Basic Time Series | Seasonal decomposition, ADF/KPSS stationarity |
| 8 | ARMA / ARIMA | Grid-search best order, diagnostics, OOS forecast |
| 9 | Volatility Models | GARCH family comparison, persistence, leverage (GJR) |
| 10 | State Space | Local-Level MLE, EKF, Adaptive KF, latent state plots |
| 11 | Full Forecast System | Ensemble FC, VaR/CVaR, quantile trading signals, CVXPY |

---

## Customising Tickers

Edit the `SYMBOLS` dict in `data_loader.py`:

```python
SYMBOLS = {
    "NVDA":  "NVDA",        # add NVIDIA
    "TSM":   "TSM",         # add TSMC
    "ASML":  "ASML",        # add ASML
    # ...
}
```

Any valid `yfinance` ticker works — US equities, foreign ADRs (e.g. `TSM`), KRX (`000660.KS`), ETFs, indices (`^GSPC`), crypto (`BTC-USD`).

---

## Notes

- All scripts import `data_loader.py` from the same directory, so **run them from inside `stock_quant_suite/`** or use the `run.py` CLI.
- KRX-listed stocks (SK Hynix, Samsung) trade in KRW. All analysis is on log-returns so currency scaling is irrelevant.
- The risk-free rate in Script 3 defaults to **5 %** (US 2024 level). Update `MC_CONFIG["risk_free_rate"]` for other regimes.
- Script 11's Random Forest uses only lagged returns and rolling vol as features — a simple baseline. Add more domain features as needed.
