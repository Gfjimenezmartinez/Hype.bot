"""Four more prediction-market strategies (b104-b111), each run on both venues with identical
parameters. Three replace ONE input of fair_value (b64/b65) and keep its rules, so each is a
clean test of that input; the fourth is a directional Guppy signal.

  fair_value_vol    variance from GARCH(1,1)-t forecast over the contract's remaining time
                    (vol_model "garch") or Deribit's DVOL implied vol ("implied"; BTC/ETH only)
                    instead of the 1h/4h realised blend.
  fair_value_hawkes Merton jump-diffusion whose jump rate is the Hawkes intensity integrated
                    over the remaining time (elevated right after a burst of jumps, relaxing to
                    its mean), instead of b83/b84's constant 16.7h average.
  guppy_direction   early in a window, bet the direction of a full Guppy separation (trader
                    group fully above/below an ordered investor group) on bars sized to the
                    window (1m for <=15m, 5m for <=1h, 15m for <=4h, 1h above), paying at most
                    fair + 3c -- b68/b69's momentum test with the guidebook's trend tool.
"""
from core import ta
from core.predmkt import feeds, feeds2, hawkes, pricing
from core.predmkt.strategies import _floor_tick, _info, _room, _side_fair, fair_value  # noqa: F401


def _reprice_var(fv, m, s2):
    """fv with the same spot/strike/time but another per-second variance."""
    if fv.get("touched"):
        return fv
    S, K, tau, tw = fv["S"], fv["K"], fv["tau"], m.get("twap_s", 0.0)
    p = pricing.prob_touch(S, K, s2, tau) if m["kind"] == "touch" else pricing.prob_above(S, K, s2, tau, tw)
    return None if p is None else dict(fv, fair=p, s2=s2)


def fair_value_vol(m, snap, fv, book, cfg):
    if fv is None:
        return
    if cfg["vol_model"] == "garch":
        s2 = feeds2.garch_var_per_s(m["coin"], fv["tau"])
    elif cfg["vol_model"] == "implied":
        s2 = feeds2.implied_var_per_s(m["coin"])
    else:
        raise ValueError(cfg["vol_model"])
    if not s2:
        return                                   # no forecast (fit failed / no DVOL): no trade
    fv2 = _reprice_var(fv, m, s2)
    if fv2 is not None:
        fair_value(m, snap, fv2, book, cfg)


def fair_value_hawkes(m, snap, fv, book, cfg):
    if fv is None:
        return
    if fv.get("touched"):
        fair_value(m, snap, fv, book, cfg)
        return
    hp, jp = feeds2.hawkes_jump_params(m["coin"]), feeds.jump_params(m["coin"])
    if not hp or not jp:
        return
    S, K, s2, tau, tw = fv["S"], fv["K"], fv["s2"], fv["tau"], m.get("twap_s", 0.0)
    expected_jumps = hawkes.integrated_intensity(hp["mu"], hp["branching"], hp["decay"], hp["lam0"], tau)
    lam_eff = expected_jumps / tau if tau > 0 else hp["lam0"]
    sd2 = s2 * jp["diff_share"]
    if m["kind"] == "touch":
        p = pricing.prob_touch_merton(S, K, sd2, lam_eff, 0.0, hp["rms_j"], tau)
    else:
        p = pricing.prob_above_merton(S, K, sd2, lam_eff, 0.0, hp["rms_j"], tau, tw)
    if p is not None:
        fair_value(m, snap, dict(fv, fair=p, lam_eff=lam_eff), book, cfg)


def _bar_interval(dur):
    return "1m" if dur <= 900 else "5m" if dur <= 3600 else "15m" if dur <= 14400 else "1h"


def guppy_direction(m, snap, fv, book, cfg):
    if fv is None or m["kind"] == "touch" or book.held(m["id"]) or not _room(book, cfg):
        return
    if fv["elapsed"] > cfg["max_elapsed"] or fv["tau"] < cfg.get("min_tau", 60):
        return
    iv = _bar_interval(m["dur"])
    df = feeds2.klines(m["coin"], iv, 120)
    if df is None or len(df) < 80:
        return
    g = ta.guppy(df)
    if g["t_min"].iloc[-1] > g["i_max"].iloc[-1] and ta.investors_ordered(g, 1):
        side = "yes"
    elif g["t_max"].iloc[-1] < g["i_min"].iloc[-1] and ta.investors_ordered(g, -1):
        side = "no"
    else:
        return
    q = snap[side]
    a = q["ask"]
    f = _side_fair(fv, side, cfg.get("fair_cap", 0.97))
    if a is None or q["ask_sz"] <= 0 or a > cfg["px_hi"] or a > f + cfg["max_premium"]:
        return
    fee = m.get("fee_rate", 0.0) * a * (1 - a) + m.get("settle_fee", 0.0) * f
    book.take(m, side, a, cfg["usd"], _info(fv, side, f - a - fee, bars=iv,
                                            spread=round(float(g["spread"].iloc[-1]), 5)))


MATH2_STRATEGIES = {"fair_value_vol": fair_value_vol, "fair_value_hawkes": fair_value_hawkes,
                    "guppy_direction": guppy_direction}
