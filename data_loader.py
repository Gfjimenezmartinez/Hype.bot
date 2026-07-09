"""
================================================================
Stock Quant Suite — Shared Data Loader & Symbol Configuration
================================================================
v2: adds file-based caching so each script re-uses the same
    parquet files instead of hitting Yahoo Finance 11× per run.
================================================================
"""

import os
import hashlib
import time
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ── Cache directory (same folder as this file) ───────────────
_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_DIR, ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ============================================================
# ASSET UNIVERSE
# ============================================================
# Notes:
#   • SpaceX is private — RKLB (Rocket Lab) used as proxy.
#   • SK Hynix  → 000660.KS  (KRX, prices in KRW — log-returns
#     are currency-scale-free so analysis is unaffected)
#   • Samsung   → 005930.KS  (KRX, same note)
#   • Sandisk   → SNDK  (2024 WDC spin-off; swap for WDC if
#     history is too short in your region)

SYMBOLS = {
    # ── Tech / Semiconductors ────────────────────────────────
    "AAPL":    "AAPL",
    "MSFT":    "MSFT",
    "GOOGL":   "GOOGL",
    "AMD":     "AMD",
    "INTC":    "INTC",
    "MU":      "MU",
    "QCOM":    "QCOM",
    "MRVL":    "MRVL",
    "ORCL":    "ORCL",
    "DELL":    "DELL",
    "SNDK":    "SNDK",
    "SKHYNIX": "000660.KS",
    "SAMSUNG": "005930.KS",
    # ── Finance / Strategy ───────────────────────────────────
    "BX":      "BX",
    "MSTR":    "MSTR",
    # ── Mobile / Space ───────────────────────────────────────
    "BB":      "BB",
    "RKLB":    "RKLB",
    # ── Commodities (ETF proxies) ────────────────────────────
    "GLD":     "GLD",
    "SLV":     "SLV",
    "BNO":     "BNO",
    # ── Broad market ─────────────────────────────────────────
    "SPY":     "SPY",
}

DISPLAY_NAMES = {
    "AAPL":    "Apple",
    "MSFT":    "Microsoft",
    "GOOGL":   "Google / Alphabet",
    "AMD":     "AMD",
    "INTC":    "Intel",
    "MU":      "Micron",
    "QCOM":    "Qualcomm",
    "MRVL":    "Marvell",
    "ORCL":    "Oracle",
    "DELL":    "Dell",
    "SNDK":    "Sandisk",
    "SKHYNIX": "SK Hynix (KRW)",
    "SAMSUNG": "Samsung (KRW)",
    "BX":      "Blackstone",
    "MSTR":    "MicroStrategy",
    "BB":      "BlackBerry",
    "RKLB":    "Rocket Lab",
    "GLD":     "Gold ETF",
    "SLV":     "Silver ETF",
    "BNO":     "Brent Oil ETF",
    "SPY":     "S&P 500 ETF",
}

TIMEFRAME    = "1d"
LOOKBACK_DAYS = 365
_QUIET        = False


# ============================================================
# CACHE HELPERS
# ============================================================

def _cache_path(ticker: str, period_days: int) -> str:
    key = hashlib.md5(f"{ticker}_{period_days}".encode()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{ticker.replace('/', '_')}_{key}.parquet")


def _cache_valid(path: str, max_age_hours: float = 12.0) -> bool:
    if not os.path.exists(path):
        return False
    age_h = (pd.Timestamp.now().timestamp() - os.path.getmtime(path)) / 3600
    return age_h < max_age_hours


def clear_cache():
    """Delete all cached parquet files."""
    for f in os.listdir(CACHE_DIR):
        if f.endswith(".parquet"):
            os.remove(os.path.join(CACHE_DIR, f))
    print("Cache cleared.")


# ============================================================
# DATA FETCHER
# ============================================================

def fetch_ohlcv(ticker: str, period_days: int = LOOKBACK_DAYS,
                use_cache: bool = True) -> "pd.DataFrame":
    """
    Fetch daily OHLCV for *ticker* via yfinance with parquet caching.

    Returns DataFrame with columns:
        open, high, low, close, volume,
        log_return, simple_return, volatility_20d
    Index: DatetimeIndex (date).  Returns None on failure.
    """
    cpath = _cache_path(ticker, period_days)

    # ── Try cache first ──────────────────────────────────────
    if use_cache and _cache_valid(cpath):
        try:
            df = pd.read_parquet(cpath)
            return df
        except Exception:
            pass  # fall through to fresh fetch

    # ── Fresh download ───────────────────────────────────────
    last_error = None
    for attempt in range(3):
        try:
            raw = yf.download(
                ticker,
                period=f"{period_days + 30}d",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            if raw is None or len(raw) < 30:
                last_error = RuntimeError("insufficient data")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                print(f"  ✗ {ticker}: insufficient data")
                return None

            # Flatten MultiIndex columns (yfinance ≥ 0.2)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            df.index.name = "timestamp"
            df = df[df["close"] > 0].copy()
            df = df.iloc[-period_days:]

            # Derived columns
            df["log_return"]     = np.log(df["close"]).diff()
            df["simple_return"]  = df["close"].pct_change()
            df["volatility_20d"] = df["log_return"].rolling(20).std() * np.sqrt(252)
            df.dropna(subset=["log_return"], inplace=True)

            # Save to cache
            try:
                df.to_parquet(cpath)
            except Exception:
                pass

            return df

        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue

    print(f"  ✗ {ticker}: {last_error}")
    return None


def load_all_assets(
    symbols: dict = None,
    period_days: int = None,
    min_rows: int = 60,
    use_cache: bool = True,
    verbose: bool = None,
) -> dict:
    """
    Fetch data for every symbol.  Uses parquet cache (12-hour TTL)
    so repeated calls within the same session are instant.
    Returns dict {name: DataFrame}.
    """
    if symbols is None:
        symbols = SYMBOLS
    if period_days is None:
        period_days = LOOKBACK_DAYS
    if verbose is None:
        verbose = not _QUIET

    if verbose:
        print("=" * 65)
        print("FETCHING MARKET DATA  (Yahoo Finance / yfinance)")
        print("=" * 65)

    assets = {}
    for name, ticker in symbols.items():
        df = fetch_ohlcv(ticker, period_days, use_cache=use_cache)
        if df is not None and len(df) >= min_rows:
            assets[name] = df
            if verbose:
                price_str = f"${df['close'].iloc[-1]:>10.2f}"
                print(f"  [OK] {name:<10} {ticker:<14} {len(df):>3}d  close={price_str}")
        else:
            if verbose:
                rows = len(df) if df is not None else 0
                print(f"  [SKIP] {name:<10} {ticker:<14} only {rows} rows — skipped")

    if verbose:
        print(f"\n  Loaded {len(assets)} / {len(symbols)} assets.\n")
    return assets


# ============================================================
# INTRADAY DATA
# ============================================================

INTRADAY_INTERVALS = {"1m": 7, "5m": 60, "15m": 60, "1h": 730}

def fetch_intraday(ticker: str, interval: str = "5m",
                   use_cache: bool = True) -> "pd.DataFrame":
    """
    Fetch intraday OHLCV via yfinance.
    Limits: 1m=7 days, 5m/15m=60 days, 1h=730 days.
    Returns DataFrame with same derived columns as daily, or None.
    """
    max_days = INTRADAY_INTERVALS.get(interval, 60)
    ckey     = hashlib.md5(f"{ticker}_{interval}_intra".encode()).hexdigest()[:10]
    cpath    = os.path.join(CACHE_DIR, f"{ticker.replace('/', '_')}_{ckey}.parquet")

    if use_cache and _cache_valid(cpath, max_age_hours=1.0):
        try:
            return pd.read_parquet(cpath)
        except Exception:
            pass

    try:
        raw = yf.download(
            ticker, period=f"{max_days}d", interval=interval,
            auto_adjust=True, progress=False,
        )
        if raw is None or len(raw) < 20:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index.name = "timestamp"
        df = df[df["close"] > 0].copy()

        df["log_return"]    = np.log(df["close"]).diff()
        df["simple_return"] = df["close"].pct_change()
        df["vwap"]          = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
        df.dropna(subset=["log_return"], inplace=True)

        try:
            df.to_parquet(cpath)
        except Exception:
            pass
        return df
    except Exception as e:
        print(f"  [intraday] {ticker} {interval}: {e}")
        return None


def load_all_intraday(interval: str = "5m", symbols: dict = None,
                      verbose: bool = True) -> dict:
    """Fetch intraday data for all symbols."""
    if symbols is None:
        symbols = SYMBOLS
    assets = {}
    if verbose:
        print(f"  Fetching intraday ({interval}) data ...")
    for name, ticker in symbols.items():
        df = fetch_intraday(ticker, interval)
        if df is not None and len(df) >= 20:
            assets[name] = df
            if verbose:
                print(f"    {name:<10} {len(df):>5} bars")
    if verbose:
        print(f"  Loaded {len(assets)} / {len(symbols)} intraday.\n")
    return assets


# ============================================================
# SUMMARY STATS
# ============================================================

def calculate_asset_metrics(data_dict: dict) -> dict:
    metrics = {}
    for name, df in data_dict.items():
        r = df["log_return"].dropna()
        metrics[name] = {
            "current_price":   float(df["close"].iloc[-1]),
            "n_obs":           len(r),
            "mean_return_pct": float(r.mean() * 100),
            "volatility_pct":  float(r.std() * 100),
            "ann_vol_pct":     float(r.std() * np.sqrt(252) * 100),
            "sharpe_ratio":    float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
            "skewness":        float(r.skew()),
            "kurtosis":        float(r.kurtosis()),
            "min_return_pct":  float(r.min() * 100),
            "max_return_pct":  float(r.max() * 100),
        }
    return metrics


# ============================================================
# QUICK SELF-TEST
# ============================================================
if __name__ == "__main__":
    assets  = load_all_assets()
    metrics = calculate_asset_metrics(assets)
    print("\nAsset Summary")
    print("-" * 85)
    hdr = f"{'Name':<10} {'Price':>12} {'AnnVol%':>9} {'Sharpe':>7} {'Skew':>7} {'Kurt':>7}"
    print(hdr)
    print("-" * 85)
    for name, m in metrics.items():
        print(
            f"{name:<10} "
            f"${m['current_price']:>11.2f} "
            f"{m['ann_vol_pct']:>8.1f}% "
            f"{m['sharpe_ratio']:>7.2f} "
            f"{m['skewness']:>7.3f} "
            f"{m['kurtosis']:>7.3f}"
        )
