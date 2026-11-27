"""b14 -- Regime-switching allocation on BTC & ETH (Hamilton 1989; Ang & Bekaert
2002), with a Gaussian-mixture regime model fitted walk-forward.

  Features  daily, from BTC: 20d return, 20d realised vol, 20d vol of
            absolute returns (vol-of-vol), 50d return.
  Model     3-state Gaussian mixture (sklearn), refit every day on the
            trailing 730 days only (no look-ahead). States are labelled by
            their mean 20d return / 20d vol: highest = RISK-ON, lowest =
            RISK-OFF, the middle one = NEUTRAL.
  Position  posterior >= 0.6 for:
              RISK-ON  -> long BTC + ETH, 60% of equity each, vol-scaled
              RISK-OFF -> short BTC + ETH, 30% each (moderate-plus: shorts
                          at half size -- crypto's crash regimes also have
                          violent bear-market rallies)
              otherwise / NEUTRAL -> flat
            Vol scaling: x min(1, 50% / coin's 20d vol). Resize band 30%.
  Risk      disaster stop 20% per position.

Same family as the parent's 15_regime_detection (HMM) and 36_mixture_models,
but used directly as the trading signal instead of as a filter.
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 3000, "shadow": False, "score_by": "equity",
          "coins": ["BTC", "ETH"], "fit_days": 730, "n_states": 3, "min_post": 0.6, "long_w": 0.6,
          "short_w": 0.3, "vol_cap": 0.5, "band": 0.30, "disaster_stop": 0.20, "seed": 7}


def build_features(close):
    r = np.log(close).diff()
    f = pd.DataFrame({"ret20": r.rolling(20).sum(), "vol20": r.rolling(20).std() * np.sqrt(365),
                      "vov20": r.abs().rolling(20).std() * np.sqrt(365), "ret50": r.rolling(50).sum()})
    return f.dropna()


def regime(close, cfg):
    """Pure: (label, posterior, state table) for the last day, fitted on the
    trailing fit_days only."""
    from sklearn.mixture import GaussianMixture
    f = build_features(close).iloc[-cfg["fit_days"]:]
    if len(f) < 200:
        return "NEUTRAL", 0.0, None
    mu, sd = f.mean(), f.std().replace(0, 1)
    X = ((f - mu) / sd).values
    gm = GaussianMixture(cfg["n_states"], covariance_type="full", random_state=cfg["seed"], n_init=3).fit(X)
    lab = gm.predict(X)
    stats = pd.DataFrame({"state": lab, "ret20": f["ret20"].values, "vol20": f["vol20"].values}).groupby("state").mean()
    stats["score"] = stats["ret20"] / stats["vol20"]
    order = stats["score"].sort_values().index.tolist()
    names = {order[0]: "RISK-OFF", order[-1]: "RISK-ON"}
    post = gm.predict_proba(X[-1:])[0]
    s = int(np.argmax(post))
    return names.get(s, "NEUTRAL"), float(post[s]), stats


def on_cycle(ctx):
    cfg = ctx.cfg
    btc = ctx.hl.candles("BTC", "1d", cfg["fit_days"] + 80)
    if len(btc) < 300:
        raise RuntimeError(f"only {len(btc)} BTC daily bars -- not rebalancing on thin data")
    label, post, stats = regime(btc["c"], cfg)
    state = label if post >= cfg["min_post"] else "NEUTRAL"
    ctx.state["regime"] = {"label": label, "posterior": round(post, 3), "acting_on": state}
    ctx.log.info("regime %s (posterior %.2f) -> %s", label, post, state)
    eq = ctx.book.equity()
    targets = {}
    if state in ("RISK-ON", "RISK-OFF"):
        for coin in cfg["coins"]:
            d = ctx.hl.candles(coin, "1d", 40)
            vol = float(np.log(d["c"]).diff().iloc[-20:].std() * np.sqrt(365))
            scale = min(1.0, cfg["vol_cap"] / vol) if vol > 0 else 1.0
            w = cfg["long_w"] if state == "RISK-ON" else -cfg["short_w"]
            targets[coin] = w * scale * eq
    ctx.portfolio.rebalance(ctx, targets, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="regime",
                            meta={c: {"posterior": round(post, 3), "regime": state} for c in targets})
