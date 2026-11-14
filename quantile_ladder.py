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
# (column, label, color, style) -- blue above price, red below, gray median, stops orange dashed
PINE_LEVELS = [("short_stop_beyond_spike_q90", "short stop", "#eb6834", "line.style_dashed"),
               ("q95_price", "q95", "#2a78d6", "line.style_solid"),
               ("q90_price", "q90", "#2a78d6", "line.style_solid"),
               ("q50_price", "q50", "#808080", "line.style_dotted"),
               ("q10_price", "q10", "#e34948", "line.style_solid"),
               ("q05_price", "q05", "#e34948", "line.style_solid"),
               ("long_stop_beyond_dip_q10", "long stop", "#eb6834", "line.style_dashed")]
PINE_SHORT = {"1 hour": "1h", "4 hours": "4h", "1 day": "1d", "1 week": "1w", "1 month": "1mo",
              "3 months": "3mo", "1 year": "1y"}
PINE_DEFAULT_ON = {"1 day", "1 week", "1 month"}      # the rest start hidden; toggle in settings
HORIZON_MS = {"1 hour": 3_600_000, "4 hours": 14_400_000, "1 day": 86_400_000, "1 week": 604_800_000,
              "1 month": 30 * 86_400_000, "3 months": 90 * 86_400_000, "1 year": 365 * 86_400_000}


def _rgb(hexcol):
    return f"color.rgb({int(hexcol[1:3], 16)}, {int(hexcol[3:5], 16)}, {int(hexcol[5:7], 16)})"


# Extra overlay lines per coin: (source column, label, color, style, width, group)
# group 0 = model 1d band, 1 = pivots, 2 = density zones, 3 = key levels
PINE_EXTRAS = ([(f"model_{q}_price", f"model 1d {q}", col, "line.style_dotted", 2, 0)
                for q, col in (("q95", "#2a78d6"), ("q90", "#2a78d6"), ("q50", "#808080"),
                               ("q10", "#e34948"), ("q05", "#e34948"))]
               + [(f"{src}_{side}{i}", f"{src} {side}{i}", col, sty, w, g)
                  for g, (src, col, sty, w) in enumerate((("pivot", "#6250d6", "line.style_solid", 2),
                                                          ("density", "#1baf7a", "line.style_dashed", 1),
                                                          ("key", "#e87ba4", "line.style_solid", 2)), start=1)
                  for side in ("S", "R") for i in range(1, SR_SLOTS + 1)])
PINE_EXTRA_GROUPS = [("showModel", "Model 1d band (fitted, best-calibrated next-day)", "true"),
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
    plus the model 1d band and support/resistance (`sr`, from build_sr()).
    Each horizon and each extra source has its own on/off switch; lines run
    PINE_DAYS from the top of the as-of hour (or each horizon's own length --
    a setting) on whichever coin's chart it is added to (e.g. HYPERLIQUID:BTCUSDC.P)."""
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
    m_q10, m_q90 = xcols.index("model_q10_price"), xcols.index("model_q90_price")
    d_q10 = labels.index("1 day") * nl + lcols.index("q10_price")
    d_q90 = labels.index("1 day") * nl + lcols.index("q90_price")
    src = f'''//@version=5
// Generated by quantile_ladder.py -- levels as of {as_of} UTC (Hyperliquid prices).
// Historical forward-return quantiles for each horizon, applied to the price at that
// time; not a forecast. Rerun `python quantile_ladder.py` and re-paste to refresh.
indicator("Quantile levels (as of {as_of[:10]})", overlay = true, max_lines_count = 500, max_labels_count = 500)

{toggles}
lenMode    = input.string("{PINE_DAYS} days", "Line length", options = ["{PINE_DAYS} days", "Horizon length"])
showStops  = input.bool(true, "Show long/short stops")
showLabels = input.bool(true, "Show labels")
{extra_toggles}
showSig    = input.bool(true, "Buy/sell marks at the 1d q10 / q90", group = "Signals (marks only)")
sigDays    = input.int({PINE_DAYS}, "Mark for N days after the as-of hour", minval = 1, group = "Signals (marks only)")

T0 = {t0}
H_NAME = array.from({", ".join(f'"{PINE_SHORT[h]}"' for h in labels)})
H_MS   = array.from({", ".join(str(HORIZON_MS[h]) for h in labels)})
H_ON   = array.from({", ".join(f"s{j}" for j in range(len(labels)))})
L_NAME = array.from({", ".join(f'"{lbl}"' for _, lbl, _, _ in PINE_LEVELS)})
L_COL  = array.from({", ".join(_rgb(col) for _, _, col, _ in PINE_LEVELS)})
L_STY  = array.from({", ".join(sty for *_, sty in PINE_LEVELS)})
L_STOP = array.from({", ".join("true" if "stop" in lbl else "false" for _, lbl, _, _ in PINE_LEVELS)})
X_NAME = array.from({", ".join(f'"{lbl}"' for _, lbl, *_ in PINE_EXTRAS)})
X_COL  = array.from({", ".join(_rgb(col) for _, _, col, *_ in PINE_EXTRAS)})
X_STY  = array.from({", ".join(sty for _, _, _, sty, _, _ in PINE_EXTRAS)})
X_W    = array.from({", ".join(str(w) for *_, w, _ in PINE_EXTRAS)})
X_GRP  = array.from({", ".join(str(g) for *_, g in PINE_EXTRAS)})
G_ON   = array.from({", ".join(n for n, _, _ in PINE_EXTRA_GROUPS)})

base = str.upper(syminfo.basecurrency)
tk   = str.upper(syminfo.ticker)
isCoin(s) => base == s or str.startswith(tk, s + "USD") or str.startswith(tk, s + "-") or tk == s

// {len(labels)} horizons x {nl} levels per coin, horizon-major:
// {", ".join(lbl for _, lbl, _, _ in PINE_LEVELS)}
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

var bool drawn = false
if barstate.islast and not drawn and array.size(lv) == {len(labels) * nl}
    drawn := true
    for h = 0 to {len(labels) - 1}
        if array.get(H_ON, h) and not na(array.get(lv, h * {nl}))
            t1 = lenMode == "Horizon length" ? T0 + array.get(H_MS, h) : T0 + {PINE_DAYS} * 86400000
            for j = 0 to {nl - 1}
                px = array.get(lv, h * {nl} + j)
                if not na(px) and (showStops or not array.get(L_STOP, j))
                    col = array.get(L_COL, j)
                    line.new(T0, px, t1, px, xloc = xloc.bar_time, color = col, style = array.get(L_STY, j), width = 1)
                    if showLabels
                        label.new(t1, px, array.get(H_NAME, h) + " " + array.get(L_NAME, j) + "  " + str.tostring(px, format.mintick),
                                  xloc = xloc.bar_time, style = label.style_label_left, color = color.new(col, 85),
                                  textcolor = col, size = size.small)
    if array.size(ex) == {len(PINE_EXTRAS)}
        t1x = T0 + {PINE_DAYS} * 86400000
        for k = 0 to {len(PINE_EXTRAS) - 1}
            px = array.get(ex, k)
            if not na(px) and array.get(G_ON, array.get(X_GRP, k))
                col = array.get(X_COL, k)
                line.new(T0, px, t1x, px, xloc = xloc.bar_time, color = col, style = array.get(X_STY, k), width = array.get(X_W, k))
                if showLabels
                    label.new(t1x, px, array.get(X_NAME, k) + "  " + str.tostring(px, format.mintick),
                              xloc = xloc.bar_time, style = label.style_label_left, color = color.new(col, 85),
                              textcolor = col, size = size.small)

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
