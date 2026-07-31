"""
================================================================
Script 55 — Jump-Robust Hedge Ratio for Pairs Trading (EXPERIMENTAL)
================================================================
Standalone signal validator, NOT wired into 28_pairs_trading.py or any
live path -- same "prove it before you trust it" pattern as Scripts
46/47/51 (51's own Hawkes self-excitation approach to "jump-aware"
trading came back null on real data, 2026-07-30: almost no checkpoints
ever cleared its elevated-intensity threshold, and where it did, none of
the p-values were anywhere near significant). This explores the same
underlying idea -- "dynamic hedging in the presence of jumps" -- via a
completely different mechanism, so a null result on 51 doesn't imply a
null result here, and vice versa: they aren't testing the same thing.

Hypothesis: 28_pairs_trading.py's hedge ratio (compute_spread(), TLS
regression on the WHOLE window) is estimated including any large-jump
observations in either leg. A single big jump in one leg can pull the
fitted beta away from the co-movement relationship that holds during
normal (non-jump) periods -- exactly when a stable hedge ratio matters
most for controlling risk. A JUMP-ROBUST hedge ratio (Huber regression,
downweighting large-residual observations instead of treating a jump
bar as carrying equal information to a normal one) might produce a MORE
STABLE spread around jump events than the existing TLS estimate.

Method: for each cointegrated pair (reusing 28_pairs_trading.py's own
test_all_pairs/compute_spread directly, not reimplemented), fit BOTH a
static TLS hedge ratio and a jump-robust (Huber) hedge ratio on the same
window. Detect jump bars in either leg (3-sigma-of-rolling-vol, same
threshold convention 51_hawkes_cascade_model.py already uses). Compare
the two hedge ratios' resulting spreads' behavior in a window AROUND
each detected jump: absolute z-score excursion and realized volatility.
A jump-robust hedge ratio that's actually earning its keep should show
LOWER post-jump spread dislocation than the static one.

HONEST VALIDATION, same standard as 46/47/51: this does NOT assume the
jump-robust hedge ratio is better -- reports the comparison plainly.
Do not wire this into 28_pairs_trading.py, or anything live, until this
script's own numbers justify it on real data.
================================================================
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from importlib import import_module as _im
from data_loader import load_all_assets, LOOKBACK_DAYS

_r28 = _im("28_pairs_trading")
test_all_pairs = _r28.test_all_pairs
compute_spread = _r28.compute_spread
PVAL_CUTOFF = _r28.PVAL_CUTOFF

try:
    from sklearn.linear_model import HuberRegressor
    HUBER_AVAILABLE = True
except ImportError:
    HUBER_AVAILABLE = False

JUMP_SIGMA = 3.0            # same convention as 51_hawkes_cascade_model.py
VOL_WINDOW = 20             # rolling-std window the jump threshold is measured against
JUMP_EXCURSION_WINDOW = 5   # bars after a jump to measure spread dislocation over
MIN_JUMPS_TO_SCORE = 3      # too few real jump events in a pair's window -- not worth scoring
TOP_N_PAIRS = 8             # how many cointegrated pairs to run the comparison on


# ============================================================
# Jump-robust hedge ratio
# ============================================================
def compute_robust_spread(price_a, price_b):
    """Huber-regression analog of 28_pairs_trading.py's compute_spread()
    (method='tls') -- same inputs/outputs (spread, alpha, beta), different
    fit: downweights large-residual (jump) observations instead of
    treating every bar as equally informative about the co-movement
    relationship."""
    if not HUBER_AVAILABLE:
        return None, None, None
    huber = HuberRegressor()
    huber.fit(price_b.reshape(-1, 1), price_a)
    beta = float(huber.coef_[0])
    alpha = float(huber.intercept_)
    spread = price_a - (alpha + beta * price_b)
    return spread, alpha, beta


# ============================================================
# Jump detection (same convention as 51_hawkes_cascade_model.py)
# ============================================================
def detect_jump_bars(log_price, sigma_mult=JUMP_SIGMA, vol_window=VOL_WINDOW):
    returns = np.diff(log_price, prepend=log_price[0])
    roll_std = pd.Series(returns).rolling(vol_window, min_periods=vol_window // 2).std().values
    with np.errstate(invalid="ignore"):
        jump_mask = np.abs(returns) > sigma_mult * roll_std
    jump_mask = np.nan_to_num(jump_mask, nan=False).astype(bool)
    return np.where(jump_mask)[0]


# ============================================================
# Head-to-head comparison: static TLS vs jump-robust hedge ratio,
# scored on post-jump spread dislocation.
# ============================================================
def compare_hedge_ratios(price_a, price_b, window=JUMP_EXCURSION_WINDOW):
    spread_tls, _, beta_tls = compute_spread(price_a, price_b, method="tls")
    spread_robust, _, beta_robust = compute_robust_spread(price_a, price_b)
    if spread_robust is None:
        return None

    jumps_a = detect_jump_bars(price_a)
    jumps_b = detect_jump_bars(price_b)
    jump_bars = np.unique(np.concatenate([jumps_a, jumps_b])) if len(jumps_a) or len(jumps_b) else np.array([])
    jump_bars = jump_bars[(jump_bars + window) < len(price_a)]   # need `window` bars of runway after each jump
    if len(jump_bars) < MIN_JUMPS_TO_SCORE:
        return {"beta_tls": beta_tls, "beta_robust": beta_robust, "n_jumps": len(jump_bars), "scorable": False}

    def _post_jump_excursion(spread):
        spread = np.asarray(spread, dtype=float)
        s_std = max(np.std(spread), 1e-9)
        excursions = []
        for j in jump_bars:
            pre = spread[j]
            post_window = spread[j:j + window + 1]
            max_move = np.max(np.abs(post_window - pre)) / s_std   # in spread-std units, comparable across pairs
            excursions.append(max_move)
        return float(np.mean(excursions))

    excursion_tls = _post_jump_excursion(spread_tls)
    excursion_robust = _post_jump_excursion(spread_robust)

    return {
        "beta_tls": beta_tls, "beta_robust": beta_robust, "n_jumps": len(jump_bars),
        "scorable": True, "excursion_tls": excursion_tls, "excursion_robust": excursion_robust,
        "robust_better": excursion_robust < excursion_tls,
        "improvement_pct": (excursion_tls - excursion_robust) / excursion_tls if excursion_tls > 0 else 0.0,
    }


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 70)
    print("JUMP-ROBUST HEDGE RATIO FOR PAIRS TRADING (EXPERIMENTAL)")
    print("Static TLS vs Huber-robust hedge ratio, scored on post-jump spread dislocation")
    print("=" * 70)

    if not HUBER_AVAILABLE:
        print("\n  sklearn HuberRegressor not available -- cannot run this comparison.")
        return

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    names = list(assets_data.keys())
    if len(names) < 3:
        print("\n  Need >= 3 assets for a meaningful pairs screen -- skipping.")
        return

    min_len = min(len(df) for df in assets_data.values())
    log_prices = np.column_stack([
        np.log(assets_data[n]["close"].values[-min_len:]) for n in names
    ])
    print(f"\n  Screening {len(names)} assets ({len(names)*(len(names)-1)//2} pairs) for cointegration...")
    results = test_all_pairs(log_prices, names)
    tradeable = [r for r in results if r["pvalue"] < PVAL_CUTOFF][:TOP_N_PAIRS]
    if not tradeable:
        print(f"\n  No pairs cointegrated at p<{PVAL_CUTOFF} -- nothing to compare.")
        return

    print(f"\n  Comparing hedge ratios on top {len(tradeable)} cointegrated pair(s)...\n")
    scored, unscorable = [], 0
    for r in tradeable:
        i, j = names.index(r["A"]), names.index(r["B"])
        pa, pb = log_prices[:, i], log_prices[:, j]
        cmp = compare_hedge_ratios(pa, pb)
        pair_name = f"{r['A']}/{r['B']}"
        if cmp is None:
            print(f"  {pair_name}: skipped (Huber fit failed)")
            continue
        if not cmp["scorable"]:
            print(f"  {pair_name}: only {cmp['n_jumps']} jump bar(s) detected -- not enough to score "
                  f"(need >= {MIN_JUMPS_TO_SCORE})")
            unscorable += 1
            continue
        winner = "jump-robust" if cmp["robust_better"] else "static TLS"
        print(f"  {pair_name}: beta_tls={cmp['beta_tls']:+.3f}  beta_robust={cmp['beta_robust']:+.3f}  "
              f"n_jumps={cmp['n_jumps']}  excursion_tls={cmp['excursion_tls']:.3f}  "
              f"excursion_robust={cmp['excursion_robust']:.3f}  "
              f"winner={winner} ({cmp['improvement_pct']:+.1%})")
        scored.append(cmp)

    print("\n" + "=" * 70)
    print("HONEST RESULT")
    print("=" * 70)
    if not scored:
        print(f"  {unscorable} pair(s) had too few jump events to score, 0 pairs scorable.")
        print("  No evidence either way -- this comparison needs a longer lookback or a lower")
        print("  jump threshold to gather enough events, not a conclusion that jump-robust hedging works.")
        return

    n_robust_better = sum(1 for c in scored if c["robust_better"])
    avg_improvement = float(np.mean([c["improvement_pct"] for c in scored]))
    print(f"  Jump-robust hedge ratio produced lower post-jump spread dislocation in "
          f"{n_robust_better}/{len(scored)} scorable pair(s), avg improvement {avg_improvement:+.1%}.")
    if n_robust_better <= len(scored) / 2 or avg_improvement < 0.05:
        print("  Not a clear, real improvement -- reported honestly, not wired into anything live.")
    else:
        print("  A real, consistent improvement across pairs -- worth a proper walk-forward")
        print("  backtest (not just this single-window comparison) before considering live use.")

    print("\nJump-robust hedge ratio comparison complete.")


if __name__ == "__main__":
    main()
