"""
Quantile price ladder, 2026-11-13 -- read-only, public Hyperliquid candles.

For every coin the bot has traded (main_trades_log.csv; pair legs count
separately), the price at the 5th / 10th / 50th / 90th / 95th percentile of
its own past forward returns over 1 hour, 4 hours, 1 day, 1 week, 1 month,
3 months and 1 year, applied to the current mid price.
Long levels: take profit at q90/q95, stop beyond the in-window dip low q10.
Short levels: take profit at q10/q05, stop beyond the in-window spike high q90.

Data: 1h bars (~208 days) for the 1h/4h rows, daily bars for 1d..1y --
full listing history, except 1 week, which uses the last 365 days
(HORIZON_WINDOW_BARS: the full-history 1-week band tested too wide). The
1-day row also carries model_q* columns: the bot's fitted next-day model
(17_trade_planner.quantile_levels), the best-calibrated next-day band. Every overlapping window counts, so long horizons rest
on few independent periods -- see history_periods / confidence ("thin"
under 10, "very thin" under 4). A row needs >= 2 non-overlapping periods.
These are historical, unconditional ranges, not forecasts.

Writes quantile_ladder_multi_horizon.csv (grouped by asset, most-traded
first), quantile_ladder_multi_horizon.xlsx (an "all" sheet plus one
sheet per horizon) and quantile_levels_tradingview.pine (every horizon's
levels for every coin, each horizon switchable in the indicator settings).

Usage: python quantile_ladder.py [--coins BTC ETH ...]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
INFO_URL = "https://api.hyperliquid.xyz/info"
LEDGER_PATH = os.path.join(SUITE_DIR, "main_trades_log.csv")
OUT_CSV = os.path.join(SUITE_DIR, "quantile_ladder_multi_horizon.csv")
OUT_XLSX = os.path.join(SUITE_DIR, "quantile_ladder_multi_horizon.xlsx")

QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)
# (column label, base bar, bars per horizon)
HORIZONS = [("1 hour", "1h", 1), ("4 hours", "1h", 4), ("1 day", "1d", 1), ("1 week", "1d", 7),
            ("1 month", "1d", 30), ("3 months", "1d", 90), ("1 year", "1d", 365)]
LOOKBACK_DAYS = {"1h": 210, "1d": 4000}      # 1h: the API's ~5000-bar cap
SHEET = {"1 hour": "1h", "4 hours": "4h", "1 day": "1d", "1 week": "1w", "1 month": "1mo",
         "3 months": "3mo", "1 year": "1y"}
LEDGER_TO_HL = {"KPEPE": "kPEPE"}             # ledger upper-cases tickers; HL's names differ for k-coins


def _post(body, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(INFO_URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(5 * (i + 1))          # rate-limited: back off


def traded_coins():
    """{coin: trades this epoch} from the trade ledger, most traded first."""
    counts = {}
    try:
        keys = pd.read_csv(LEDGER_PATH)["key"].astype(str)
    except FileNotFoundError:
        return counts
    for k in keys:
        for c in k.split("/"):
            c = LEDGER_TO_HL.get(c, c)
            counts[c] = counts.get(c, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].upper())))


def candles(coin, interval, now_ms):
    raw = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval,
                 "startTime": now_ms - LOOKBACK_DAYS[interval] * 86_400_000, "endTime": now_ms}})
    df = pd.DataFrame(raw)
    if df.empty:
        return df
    for col in "ohlc":
        df[col] = df[col].astype(float)
    return df


# Horizons whose band uses only the most recent bars instead of full history.
# 2026-11-14 walk-forward check, 19 coins x 993 non-overlapping test weeks:
# full-history 1-week bands were too wide (12.7% of weeks outside q10-q90,
# target 20%; 2.7% above q95) -- the 2020-21 run inflates them. The last 365
# days: 4.4% / 4.8% beyond q05 / q95, 16.0% outside q10-q90, 18% narrower, same
# in both halves. Longer horizons stay on full history (a year holds ~12
# independent months -- too few to test or to trust).
HORIZON_WINDOW_BARS = {"1 week": 365 + 7}


def horizon_row(k, h, px):
    """Quantile levels for one coin/horizon from bars k (needs t,h,l,c)."""
    cl, hi, lo = k["c"].values, k["h"].values, k["l"].values
    n = len(cl)
    if n < 2 * h + 1:
        return None                                # under 2 non-overlapping periods
    r = np.log(cl[h:] / cl[:-h])
    if h > 1:
        lo_w = pd.Series(lo).rolling(h).min().shift(-h).values[:-h]
        hi_w = pd.Series(hi).rolling(h).max().shift(-h).values[:-h]
    else:
        lo_w, hi_w = lo[1:], hi[1:]
    dip = np.nanquantile(np.log(lo_w / cl[:-h]), 0.10)
    spike = np.nanquantile(np.log(hi_w / cl[:-h]), 0.90)
    out = {f"q{int(q * 100):02d}": px * np.exp(x) for q, x in zip(QUANTILES, np.quantile(r, QUANTILES))}
    out.update(dip=px * np.exp(dip), spike=px * np.exp(spike), periods=round(n / h, 1),
               since=pd.to_datetime(k["t"].iloc[0], unit="ms").date().isoformat())
    return out


def _round(x, ref):
    a = abs(ref)
    return round(x, 0 if a >= 1000 else 2 if a >= 100 else 3 if a >= 1 else 5 if a >= 0.01 else 7)


def model_1d_band(daily, px):
    """Next-day band from the bot's own model: 17_trade_planner.quantile_levels
    (fitted distribution, last 60 closed daily returns). Best calibrated of the
    three next-day methods checked 2026-11-14 (19 coins x 694 days walk-forward:
    6.2% / 6.3% beyond q05 / q95, 21.6% outside q10-q90, targets 5 / 5 / 20;
    the full-history band was too wide at 15.9%). {} when it can't be fitted."""
    if daily is None or daily.empty or len(daily) < 62:
        return {}
    try:
        planner = _quiet(__import__("importlib").import_module, "17_trade_planner")
        closed = daily["c"].iloc[:-1]                       # last candle is still forming
        r = np.log(closed).diff().dropna().reset_index(drop=True)
        lv = _quiet(planner.quantile_levels, r, px, lookback=60, quantiles=list(QUANTILES))
        return {f"q{int(q * 100):02d}": float(v) for q, v in lv.items()} if len(lv) == len(QUANTILES) else {}
    except Exception as e:
        print(f"  model band failed: {e}")
        return {}


def build(coins):
    now_ms = int(time.time() * 1000)
    mids = _post({"type": "allMids"})
    rows = []
    for coin, n_trades in coins.items():
        if coin not in mids:
            print(f"  {coin}: no Hyperliquid mid, skipped")
            continue
        px = float(mids[coin])
        bars = {}
        for iv in ("1h", "1d"):
            bars[iv] = candles(coin, iv, now_ms)
            time.sleep(1)                        # stay under the info API's rate limit
        model = model_1d_band(bars["1d"], px)
        for label, base, h in HORIZONS:
            if bars[base].empty:
                continue
            window = HORIZON_WINDOW_BARS.get(label)
            q = horizon_row(bars[base].tail(window) if window else bars[base], h, px)
            if q is None:
                continue
            f = lambda v: _round(v, px)
            pct = lambda v: round(100 * (v / px - 1), 2)
            extra = ({f"model_{k}_price": f(v) for k, v in model.items()}
                     if label == "1 day" and model else {})
            rows.append({
                "asset": coin, "trades_this_epoch": n_trades, "horizon": label, "current_price": f(px),
                **{k: v for qn in ("q05", "q10", "q50", "q90", "q95")
                   for k, v in ((f"{qn}_price", f(q[qn])), (f"{qn}_pct", pct(q[qn])))},
                "long_take_profit_q90": f(q["q90"]), "long_take_profit_q95": f(q["q95"]),
                "long_stop_beyond_dip_q10": f(q["dip"]), "long_stop_pct": pct(q["dip"]),
                "short_take_profit_q10": f(q["q10"]), "short_take_profit_q05": f(q["q05"]),
                "short_stop_beyond_spike_q90": f(q["spike"]), "short_stop_pct": pct(q["spike"]),
                "history_periods": q["periods"],
                "confidence": "ok" if q["periods"] >= 10 else "thin" if q["periods"] >= 4 else "very thin",
                "history_since": q["since"],
                **extra,
                "as_of_utc": pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M"),
            })
        print(f"  {coin}: {sum(1 for r in rows if r['asset'] == coin)} horizons")
    return pd.DataFrame(rows)


# ── support / resistance from the bot's own structure tools ──────────────

OUT_SR = os.path.join(SUITE_DIR, "support_resistance_levels.csv")
KEY_LEVELS_PATH = os.path.join(SUITE_DIR, "key_levels.json")
SR_PIVOT_LOOKBACK_DAYS = 365      # daily_structure's own default is 90 -- too short to find a floor
SR_SLOTS = 2                      # levels kept per side per source
# (slot prefix, label) in Pine/CSV order
SR_SOURCES = [("pivot", "pivot"), ("density", "density"), ("key", "key")]


def _quiet(fn, *a, **k):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def support_resistance(coin, px, key_levels=None):
    """Nearest SR_SLOTS supports below and resistances above `px` from:
      pivot   -- daily swing highs/lows over SR_PIVOT_LOOKBACK_DAYS, 2% clusters
                 (daily_structure._find_pivots/_cluster_levels, same rule the
                 momentum structure-fade signal uses, longer window);
      density -- daily time-weighted price-density zones, 90d
                 (daily_structure.get_density_zones);
      key     -- the hand-picked levels in key_levels.json, where the coin has them.
    Returns {"pivot_S1": (price, touches) ...}; missing slots are absent."""
    ds = _quiet(__import__, "daily_structure")
    out = {}
    sym = f"{coin.upper()}/USDC:USDC"
    try:
        df = _quiet(ds.fetch_ohlcv, sym, period_days=SR_PIVOT_LOOKBACK_DAYS)
    except Exception:
        df = None
    if df is not None and len(df) > 2 * ds.PIVOT_WINDOW_DAYS + 1:
        highs, lows = ds._find_pivots(df, SR_PIVOT_LOOKBACK_DAYS, ds.PIVOT_WINDOW_DAYS)
        levels = ds._cluster_levels(pd.concat([highs, lows]), ds.CLUSTER_PCT)
        below = sorted((l for l in levels if l[0] < px), key=lambda l: -l[0])[:SR_SLOTS]
        above = sorted((l for l in levels if l[0] > px), key=lambda l: l[0])[:SR_SLOTS]
        out.update({f"pivot_S{i + 1}": l for i, l in enumerate(below)})
        out.update({f"pivot_R{i + 1}": l for i, l in enumerate(above)})
    try:
        z = _quiet(ds.get_density_zones, coin, symbol=sym, price=px)
    except Exception:
        z = {}
    below = sorted((p for p, _ in z.get("support_zones", []) if p < px), reverse=True)[:SR_SLOTS]
    above = sorted(p for p, _ in z.get("resistance_zones", []) if p > px)[:SR_SLOTS]
    out.update({f"density_S{i + 1}": (p, None) for i, p in enumerate(below)})
    out.update({f"density_R{i + 1}": (p, None) for i, p in enumerate(above)})
    kl = (key_levels or {}).get(coin.upper()) or (key_levels or {}).get(coin)
    if kl:
        levels = sorted(set(kl.get("supports", []) + kl.get("resistances", [])))
        below = sorted((l for l in levels if l < px), reverse=True)[:SR_SLOTS]
        above = sorted(l for l in levels if l > px)[:SR_SLOTS]
        out.update({f"key_S{i + 1}": (float(p), None) for i, p in enumerate(below)})
        out.update({f"key_R{i + 1}": (float(p), None) for i, p in enumerate(above)})
    return out


SR_SLOT_NAMES = [f"{src}_{side}{i}" for src, _ in SR_SOURCES for side in ("S", "R") for i in range(1, SR_SLOTS + 1)]


def build_sr(df_ladder):
    """One row per coin: every support/resistance slot, as price + % from price."""
    try:
        with open(KEY_LEVELS_PATH, encoding="utf-8") as f:
            kj = json.load(f)
        key_levels, key_valid = kj.get("coins", {}), kj.get("valid_until", "")
    except Exception:
        key_levels, key_valid = {}, ""
    rows = []
    for coin, g in df_ladder.groupby("asset", sort=False):
        px = float(g["current_price"].iloc[0])
        sr = support_resistance(coin, px, key_levels)
        row = {"asset": coin, "current_price": px}
        for slot in SR_SLOT_NAMES:
            v = sr.get(slot)
            row[slot] = _round(v[0], px) if v else None
            row[f"{slot}_pct"] = round(100 * (v[0] / px - 1), 2) if v else None
            if slot.startswith("pivot") and v:
                row[f"{slot}_touches"] = v[1]
        row["key_levels_valid_until"] = key_valid if any(sr.get(s) for s in SR_SLOT_NAMES if s.startswith("key")) else ""
        row["as_of_utc"] = g["as_of_utc"].iloc[0]
        rows.append(row)
        print(f"  {coin}: {sum(1 for s in SR_SLOT_NAMES if sr.get(s))} support/resistance levels")
    return pd.DataFrame(rows)


PINE_DAYS = 7
OUT_PINE = os.path.join(SUITE_DIR, "quantile_levels_tradingview.pine")
# (column, label, kind) -- kind picks colour/style in the script:
# 0 upper band (blue), 1 lower band (red), 2 median (gray dotted), 3 stop (orange dashed), 4 S/R (purple, wide)
PINE_LEVELS = [("short_stop_beyond_spike_q90", "S-stop", 3),
               ("q95_price", "q95", 0),
               ("q90_price", "q90", 0),
               ("q50_price", "q50", 2),
               ("q10_price", "q10", 1),
               ("q05_price", "q05", 1),
               ("long_stop_beyond_dip_q10", "L-stop", 3)]
# Auto horizon mode shows the first PINE_AUTO_COUNT horizons spanning PINE_AUTO_MIN..PINE_AUTO_MAX
# bars of the chart's timeframe: 15m -> 1h+4h, 1h -> 4h+1d, 4h -> 1d+1w, 1D -> 1w+1mo, 1W -> 1mo+3mo.
PINE_AUTO_MIN, PINE_AUTO_MAX, PINE_AUTO_COUNT = 4, 60, 2
PINE_LABEL_ROWS = 22            # levels closer than (price range on screen / this) merge into one line + label
PINE_RANGE_BARS = 150           # fallback for the on-screen price range when the visible range is unknown
PINE_SHORT = {"1 hour": "1h", "4 hours": "4h", "1 day": "1d", "1 week": "1w", "1 month": "1mo",
              "3 months": "3mo", "1 year": "1y"}
PINE_DEFAULT_ON = {"1 day", "1 week", "1 month"}      # the rest start hidden; toggle in settings
HORIZON_MS = {"1 hour": 3_600_000, "4 hours": 14_400_000, "1 day": 86_400_000, "1 week": 604_800_000,
              "1 month": 30 * 86_400_000, "3 months": 90 * 86_400_000, "1 year": 365 * 86_400_000}


# Extra values per coin: (source column, label, group)
# group 0 = model 1d band (replaces the empirical 1d q95..q05 when on -- same horizon, better
# calibrated -- so it never adds lines of its own), 1 = pivots, 2 = density zones, 3 = key levels.
# The model entries must stay first and in q95, q90, q50, q10, q05 order (PINE_LEVELS j=1..5).
PINE_EXTRAS = ([(f"model_{q}_price", f"model {q}", 0) for q in ("q95", "q90", "q50", "q10", "q05")]
               + [(f"{src}_{side}{i}", f"{short} {side}{i}", g)
                  for g, (src, short) in enumerate((("pivot", "piv"), ("density", "dens"), ("key", "key")), start=1)
                  for side in ("S", "R") for i in range(1, SR_SLOTS + 1)])
PINE_EXTRA_GROUPS = [("showModel", "Use the fitted model for the 1d band (best-calibrated next-day)", "true"),
                     ("showPivots", "Pivot support/resistance (365d)", "true"),
                     ("showDensity", "Density zones (90d)", "true"),
                     ("showKey", "Key levels (hand-picked, key_levels.json)", "true")]


def _pine_val(row, col):
    try:
        v = float(row[col])
        return "float(na)" if v != v else repr(v)
    except (KeyError, TypeError, ValueError):
        return "float(na)"


def write_pine(df, path=OUT_PINE, sr=None):
    """TradingView Pine v5 indicator with every horizon's levels for every coin,
    plus the model 1d band and support/resistance (`sr`, from build_sr()), on
    whichever coin's chart it is added to (e.g. HYPERLIQUID:BTCUSDC.P).

    Kept readable on any timeframe:
      * Auto horizons -- only the PINE_AUTO_COUNT shortest horizons spanning
        PINE_AUTO_MIN..PINE_AUTO_MAX chart bars are drawn (manual toggles remain);
      * stops only for the shortest horizon shown; the fitted model replaces the
        empirical 1d band instead of adding a second one;
      * S/R levels only inside the drawn quantile envelope (no autoscale blow-out);
      * levels closer than (price range on screen / PINE_LABEL_ROWS) merge into one
        line whose label names up to two members (+n for the rest);
      * 5 colours by meaning (upper blue, lower red, median gray, stop orange,
        S/R purple); solid label backgrounds with white text;
      * every line runs from the as-of hour to the end of the longest horizon shown,
        so the labels line up in one column."""
    if df.empty:
        return None
    sr_by = {r["asset"]: r for _, r in sr.iterrows()} if sr is not None and not sr.empty else {}
    as_of = str(df["as_of_utc"].iloc[0])
    t0 = int(pd.Timestamp(as_of).floor("h").timestamp() * 1000)   # lines start at the top of the as-of hour
    labels = [h for h, _, _ in HORIZONS]
    nl = len(PINE_LEVELS)
    branches = []
    for i, (coin, g) in enumerate(df.groupby("asset", sort=False)):
        by_h = {r["horizon"]: r for _, r in g.iterrows()}
        vals = []
        for h in labels:
            r = by_h.get(h)
            vals += [repr(float(r[c])) if r is not None else "float(na)" for c, *_ in PINE_LEVELS]
        body = ",\n         ".join(", ".join(vals[k:k + nl]) for k in range(0, len(vals), nl))
        day = by_h.get("1 day")
        srow = sr_by.get(coin, {})
        ex = [(_pine_val(day, c) if day is not None else "float(na)") if c.startswith("model_")
              else _pine_val(srow, c) for c, *_ in PINE_EXTRAS]
        branches.append(f'{"if" if i == 0 else "else if"} isCoin("{str(coin).upper()}")\n'
                        f'    lv := array.from({body})\n'
                        f'    ex := array.from({", ".join(ex)})')
    extra_toggles = "\n".join(f'{n} = input.bool({d}, "{t}", group = "Our levels")' for n, t, d in PINE_EXTRA_GROUPS)
    toggles = "\n".join(
        f's{j} = input.bool({"true" if h in PINE_DEFAULT_ON else "false"}, "{h}", group = "Horizons", inline = "h{j // 4}")'
        for j, h in enumerate(labels))
    xcols = [c for c, *_ in PINE_EXTRAS]
    lcols = [c for c, *_ in PINE_LEVELS]
    n_model = sum(1 for c in xcols if c.startswith("model_"))
    m_q10, m_q90 = xcols.index("model_q10_price"), xcols.index("model_q90_price")
    h1d = labels.index("1 day")
    d_q10 = h1d * nl + lcols.index("q10_price")
    d_q90 = h1d * nl + lcols.index("q90_price")
    auto_opt, man_opt = "Auto (fit the chart timeframe)", "Manual (toggles below)"
    src = f'''//@version=5
// Generated by quantile_ladder.py -- levels as of {as_of} UTC (Hyperliquid prices).
// Historical forward-return quantiles for each horizon, applied to the price at that
// time; not a forecast. Rerun `python quantile_ladder.py` and re-paste to refresh.
indicator("Quantile levels (as of {as_of[:10]})", overlay = true, max_lines_count = 500, max_labels_count = 500)

hMode      = input.string("{auto_opt}", "Horizons", options = ["{auto_opt}", "{man_opt}"], group = "Horizons",
               tooltip = "Auto draws the {PINE_AUTO_COUNT} shortest horizons spanning {PINE_AUTO_MIN}-{PINE_AUTO_MAX} bars: 15m -> 1h+4h, 1h -> 4h+1d, 4h -> 1d+1w, 1D -> 1w+1mo, 1W -> 1mo+3mo")
{toggles}
showStops  = input.bool(true, "Stops (shortest horizon shown only)")
showLabels = input.bool(true, "Show labels")
rows       = input.int({PINE_LABEL_ROWS}, "Merge levels closer than screen range / N", minval = 5, maxval = 200,
               tooltip = "Higher = less merging. Merged lines list every member in one label.")
{extra_toggles}
showSig    = input.bool(true, "Buy/sell marks at the 1d q10 / q90", group = "Signals (marks only)")
sigDays    = input.int({PINE_DAYS}, "Mark for N days after the as-of hour", minval = 1, group = "Signals (marks only)")

T0 = {t0}
H_NAME = array.from({", ".join(f'"{PINE_SHORT[h]}"' for h in labels)})
H_MS   = array.from({", ".join(str(HORIZON_MS[h]) for h in labels)})
H_ON   = array.from({", ".join(f"s{j}" for j in range(len(labels)))})
L_NAME = array.from({", ".join(f'"{lbl}"' for _, lbl, _ in PINE_LEVELS)})
L_KIND = array.from({", ".join(str(k) for *_, k in PINE_LEVELS)})
X_NAME = array.from({", ".join(f'"{lbl}"' for _, lbl, _ in PINE_EXTRAS)})
X_GRP  = array.from({", ".join(str(g) for *_, g in PINE_EXTRAS)})
G_ON   = array.from({", ".join(n for n, _, _ in PINE_EXTRA_GROUPS)})

base = str.upper(syminfo.basecurrency)
tk   = str.upper(syminfo.ticker)
isCoin(s) => base == s or str.startswith(tk, s + "USD") or str.startswith(tk, s + "-") or tk == s

// {len(labels)} horizons x {nl} levels per coin, horizon-major:
// {", ".join(lbl for _, lbl, _ in PINE_LEVELS)}
var float[] lv = array.new_float(0)
var float[] ex = array.new_float(0)
{chr(10).join(branches)}

// Buy/sell MARKS (chart markings only -- not connected to the bot, places nothing).
// BUY  = a bar after the as-of hour dips to the 1d q10 and closes back above it
// SELL = a bar spikes to the 1d q90 and closes back below it
// Uses the fitted model 1d band (best calibrated), the empirical 1d band if missing.
// The 1d band is a NEXT-DAY range from the as-of price -- refresh it daily for fresh marks.
f_at(float[] a, int i) => array.size(a) > i ? array.get(a, i) : float(na)
buyLvl  = nz(f_at(ex, {m_q10}), f_at(lv, {d_q10}))
sellLvl = nz(f_at(ex, {m_q90}), f_at(lv, {d_q90}))
inWin   = time >= T0 and time < T0 + sigDays * 86400000
buyRej  = inWin and not na(buyLvl) and low <= buyLvl and close > buyLvl
sellRej = inWin and not na(sellLvl) and high >= sellLvl and close < sellLvl
buySig  = showSig and buyRej and not buyRej[1]
sellSig = showSig and sellRej and not sellRej[1]
plotshape(buySig, "Buy mark", shape.labelup, location.belowbar, color.rgb(27, 175, 122), text = "BUY", textcolor = color.white, size = size.small)
plotshape(sellSig, "Sell mark", shape.labeldown, location.abovebar, color.rgb(227, 73, 72), text = "SELL", textcolor = color.white, size = size.small)
alertcondition(buySig, "Quantile BUY mark", "{{{{ticker}}}} rejected the 1d q10 band")
alertcondition(sellSig, "Quantile SELL mark", "{{{{ticker}}}} rejected the 1d q90 band")

// kind: 0 upper band, 1 lower band, 2 median, 3 stop, 4 support/resistance
f_col(int k) => k == 0 ? color.rgb(42, 120, 214) : k == 1 ? color.rgb(227, 73, 72) : k == 2 ? color.rgb(120, 123, 134) : k == 3 ? color.rgb(235, 104, 52) : color.rgb(98, 80, 214)
f_sty(int k) => k == 2 ? line.style_dotted : k == 3 ? line.style_dashed : line.style_solid
// which member of a merged cluster sets the line's price/colour: stop > band > S/R > median
f_rank(int k) => k == 3 ? 0 : k <= 1 ? 1 : k == 4 ? 2 : 3

// price range of the bars on screen (plus the levels) sets the merge distance; the script
// recalculates when the chart is scrolled or zoomed. Last {PINE_RANGE_BARS} bars as a fallback.
var float visHi = na
var float visLo = na
if time >= chart.left_visible_bar_time and time <= chart.right_visible_bar_time
    visHi := na(visHi) ? high : math.max(visHi, high)
    visLo := na(visLo) ? low : math.min(visLo, low)
rangeHi = nz(visHi, ta.highest(high, {PINE_RANGE_BARS}))
rangeLo = nz(visLo, ta.lowest(low, {PINE_RANGE_BARS}))

var bool drawn = false
if barstate.islast and not drawn and array.size(lv) == {len(labels) * nl}
    drawn := true
    tfMs  = timeframe.in_seconds() * 1000.0
    autoH = hMode == "{auto_opt}"
    float[]  cp = array.new_float(0)
    string[] cn = array.new_string(0)
    int[]    ck = array.new_int(0)
    int   hFirst = -1
    int   nOn    = 0
    float tEnd   = 0.0
    for h = 0 to {len(labels) - 1}
        nb = array.get(H_MS, h) / tfMs
        on = autoH ? (nb >= {PINE_AUTO_MIN} and nb <= {PINE_AUTO_MAX} and nOn < {PINE_AUTO_COUNT}) : array.get(H_ON, h)
        if on and not na(array.get(lv, h * {nl} + 3))
            if hFirst == -1
                hFirst := h
            nOn += 1
            tEnd := math.max(tEnd, array.get(H_MS, h))
            for j = 0 to {nl - 1}
                k  = array.get(L_KIND, j)
                px = array.get(lv, h * {nl} + j)
                if h == {h1d} and showModel and j >= 1 and j <= {n_model}
                    m = f_at(ex, j - 1)
                    if not na(m)
                        px := m
                if not na(px) and (k != 3 or (showStops and h == hFirst))
                    array.push(cp, px)
                    array.push(cn, array.get(H_NAME, h) + " " + array.get(L_NAME, j))
                    array.push(ck, k)
    // S/R only inside the quantile envelope drawn above, so far-away levels never stretch the scale
    lo = array.size(cp) > 0 ? array.min(cp) : float(na)
    hi = array.size(cp) > 0 ? array.max(cp) : float(na)
    if array.size(ex) == {len(PINE_EXTRAS)}
        for k = {n_model} to {len(PINE_EXTRAS) - 1}
            px = array.get(ex, k)
            if not na(px) and array.get(G_ON, array.get(X_GRP, k)) and (na(lo) or (px >= lo and px <= hi))
                array.push(cp, px)
                array.push(cn, array.get(X_NAME, k))
                array.push(ck, 4)
    n = array.size(cp)
    if n > 0
        idx = array.sort_indices(cp, order.ascending)
        span = math.max(array.max(cp), nz(rangeHi, close)) - math.min(array.min(cp), nz(rangeLo, close))
        tol  = math.max(span, close * 0.01) / rows
        t1  = T0 + int(math.max(tEnd > 0 ? tEnd : {PINE_DAYS} * 86400000.0, 20 * tfMs))
        int i = 0
        while i < n
            a     = array.get(idx, i)
            p0    = array.get(cp, a)
            bestN = array.get(cn, a)
            bestK = array.get(ck, a)
            bestP = p0
            n1    = bestN
            n2    = ""
            cnt   = 1
            jx    = i + 1
            more  = jx < n
            // Pine does not short-circuit `and`, so the bounds check and the read are separate
            while more
                b = array.get(idx, jx)
                // measured from the drawn price, so drawn lines end up >= tol apart
                if array.get(cp, b) - math.max(p0, bestP) > tol
                    more := false
                else
                    kb = array.get(ck, b)
                    if cnt == 1
                        n2 := array.get(cn, b)
                    cnt += 1
                    if f_rank(kb) < f_rank(bestK)
                        bestK := kb
                        bestP := array.get(cp, b)
                        bestN := array.get(cn, b)
                    jx += 1
                    more := jx < n
            // the label leads with the member that sets the line's price, then one more, then +n
            txt = cnt == 1 ? bestN : bestN + " / " + (n1 == bestN ? n2 : n1) + (cnt > 2 ? " +" + str.tostring(cnt - 2) : "")
            col = f_col(bestK)
            line.new(T0, bestP, t1, bestP, xloc = xloc.bar_time, color = col, style = f_sty(bestK), width = bestK == 4 ? 2 : 1)
            if showLabels
                label.new(t1, bestP, txt + "  " + str.tostring(bestP, format.mintick), xloc = xloc.bar_time,
                          style = label.style_label_left, color = color.new(col, 10), textcolor = color.white, size = size.small)
            i := jx

if barstate.islast and array.size(lv) == 0
    var table t = table.new(position.top_right, 1, 1)
    table.cell(t, 0, 0, "No quantile levels for " + base + " in this script", text_color = color.gray)
'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    return path


def _copy_to_clipboard(path):
    import subprocess
    try:
        with open(path, encoding="utf-8") as f:
            subprocess.run(["powershell", "-NoProfile", "-Command", "$input | Out-String | Set-Clipboard"],
                           input=f.read(), text=True, encoding="utf-8", check=True)
        print("  copied to the clipboard -- paste it into TradingView's Pine Editor")
    except Exception as e:
        print(f"  clipboard copy failed ({e}); open {path} and copy it by hand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", nargs="+", help="coins to run (default: every coin in main_trades_log.csv)")
    ap.add_argument("--pine-only", action="store_true",
                    help="rewrite the TradingView script from the existing CSV, no download")
    ap.add_argument("--copy", action="store_true",
                    help="also copy the TradingView script to the clipboard (Windows)")
    args = ap.parse_args()
    if args.pine_only:
        sr = pd.read_csv(OUT_SR) if os.path.exists(OUT_SR) else None
        print(f"TradingView script -> {write_pine(pd.read_csv(OUT_CSV), sr=sr)}")
        if args.copy:
            _copy_to_clipboard(OUT_PINE)
        return
    coins = {c: 0 for c in args.coins} if args.coins else traded_coins()
    if not coins:
        print("No coins: main_trades_log.csv is empty or missing; pass --coins.")
        return
    df = build(coins)
    df.to_csv(OUT_CSV, index=False)
    sr = build_sr(df)
    sr.to_csv(OUT_SR, index=False)
    print(f"support/resistance -> {OUT_SR}")
    print(f"TradingView script -> {write_pine(df, sr=sr)}")
    if args.copy:
        _copy_to_clipboard(OUT_PINE)
    try:
        with pd.ExcelWriter(OUT_XLSX) as x:
            df.to_excel(x, sheet_name="all", index=False)
            sr.to_excel(x, sheet_name="support_resistance", index=False)
            for label, _, _ in HORIZONS:
                df[df.horizon == label].to_excel(x, sheet_name=SHEET[label], index=False)
    except (ImportError, PermissionError) as e:     # no openpyxl, or the xlsx is open in Excel
        print(f"  xlsx not written ({e}); the CSV is complete")
    print(f"\n{len(df)} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
