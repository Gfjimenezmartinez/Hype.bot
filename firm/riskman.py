"""Firm risk manager: veto power only, no alpha (core.risk.FIRM limits).

Applied to the allocator's NET targets, in this order:
  1. kill switch    equity <= (1 - max_drawdown_kill) x peak -> every target 0,
                    latched until cleared by hand
  2. daily loss     today's P&L <= -daily_loss_limit x start-of-day equity ->
                    targets may only shrink toward 0 (no new or larger risk)
  3. per-coin cap   |notional| <= max_coin_pct x equity
  4. gross cap      sum |notional| <= max_gross x equity (scaled proportionally)
Every clip is returned as a veto record so the firm log shows what risk did.
"""
from core.risk import FIRM


class RiskState:
    def __init__(self, equity):
        self.peak = equity
        self.day = None
        self.day_start = equity
        self.killed = None

    def to_dict(self):
        return {"peak": self.peak, "day": self.day, "day_start": self.day_start, "killed": self.killed}

    @classmethod
    def from_dict(cls, d, equity):
        s = cls(equity)
        s.__dict__.update(d)
        return s


def apply(targets, current, equity, state, day, limits=FIRM):
    """targets/current: {coin: signed $}. Returns (clipped targets, vetoes)."""
    vetoes = []
    state.peak = max(state.peak, equity)
    if state.day != day:
        state.day, state.day_start = day, equity
    if state.killed or equity <= (1 - limits["max_drawdown_kill"]) * state.peak:
        if not state.killed:
            state.killed = f"{day}: equity {equity:.2f} <= {1 - limits['max_drawdown_kill']:.0%} of peak {state.peak:.2f}"
        vetoes.append(("*", "kill_switch", state.killed))
        return {c: 0.0 for c in set(targets) | set(current)}, vetoes
    out = dict(targets)
    if equity - state.day_start <= -limits["daily_loss_limit"] * state.day_start:
        for c in set(out) | set(current):
            cur, tgt = current.get(c, 0.0), out.get(c, 0.0)
            # only allow moves toward zero: same sign and smaller, or flat
            if cur == 0 or tgt * cur < 0 or abs(tgt) > abs(cur):
                new = 0.0 if cur == 0 or tgt * cur < 0 else cur
                if new != tgt:
                    vetoes.append((c, "daily_loss", f"target {tgt:.0f} -> {new:.0f}"))
                out[c] = new
    cap = limits["max_coin_pct"] * equity
    for c, v in list(out.items()):
        if abs(v) > cap:
            vetoes.append((c, "coin_cap", f"{v:.0f} -> {cap if v > 0 else -cap:.0f}"))
            out[c] = cap if v > 0 else -cap
    gross = sum(abs(v) for v in out.values())
    if gross > limits["max_gross"] * equity:
        k = limits["max_gross"] * equity / gross
        vetoes.append(("*", "gross_cap", f"gross {gross:.0f} scaled x{k:.3f}"))
        out = {c: v * k for c, v in out.items()}
    return out, vetoes
