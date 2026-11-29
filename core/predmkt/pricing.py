"""Fair value of a binary price contract under a driftless lognormal random walk.

A "Will X be >= K at time T?" contract is a digital option. With spot S, per-second
log-variance s2 and tau seconds left, P(S_T >= K) = N((ln(S/K) - v/2) / sqrt(v)), v = s2 * tau.

Settlement on an AVERAGE instead of one print (Polymarket: Chainlink 60s TWAP; some
Hyperliquid templates average over `seconds`) has less variance: an average over the last
W seconds before expiry has v = s2 * (tau - 2W/3) when tau >= W, and roughly
s2 * tau^3 / (3 W^2) once we are inside the averaging window (the part already averaged
is approximated by the current price -- a known simplification).

Touch ("hits K at any time before T"), by the reflection principle:
P = 2 * (1 - N(|ln(K/S)| / sqrt(v))).

This is the MODEL the bots compare market prices against. Fat tails and jumps make it
too confident far from the money; the predmkt stream logs every price next to the model's
value so it can be calibrated on our own data (research/predmkt/).
"""
import math


def ncdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def eff_var(s2, tau, twap_s=0.0):
    """Log-variance of the settlement value seen from now."""
    if tau <= 0:
        return 0.0
    w = max(0.0, float(twap_s or 0.0))
    if w <= 1.0:
        return s2 * tau
    if tau >= w:
        return s2 * (tau - 2.0 * w / 3.0)
    return s2 * tau ** 3 / (3.0 * w * w)


def prob_above(S, K, s2, tau, twap_s=0.0):
    """P(settlement value >= K). Ties resolve 'Yes'/'Up' on both venues."""
    if not (S and K and S > 0 and K > 0):
        return None
    v = eff_var(s2, tau, twap_s)
    if v <= 1e-14:
        return 1.0 if S >= K else 0.0
    return ncdf((math.log(S / K) - v / 2.0) / math.sqrt(v))


def prob_touch(S, K, s2, tau):
    """P(price touches K before expiry), not yet touched."""
    if not (S and K and S > 0 and K > 0):
        return None
    if tau <= 0:
        return 0.0
    v = s2 * tau
    if v <= 1e-14:
        return 0.0
    return min(1.0, 2.0 * (1.0 - ncdf(abs(math.log(K / S)) / math.sqrt(v))))
