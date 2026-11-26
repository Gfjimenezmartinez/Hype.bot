"""Lab-wide risk profile: "moderate-plus" (user, 2026-11-25: "slightly more than
moderate ... more than mod but less than risky").

Per bot, MAIN book only (shadow books are flat-sized signal records):
  base risk per trade   1.0% of equity (each bot's CONFIG risk_pct)
  optimal control       x0.5 .. x1.5 by the controller's agreement (core/control.py),
                        so a single trade risks 0.5% - 1.5%
  max notional / trade  100% of equity (1x) -- stops are usually 1-5% away
  max gross / bot       300% of equity -- new main entries are cut to fit
  circuit breaker       main equity 25% below its peak -> no new main entries
                        until someone reviews it and clears `halted` in state.json
                        (the shadow book keeps recording, so data never stops)

Firm level (for the future executor, see docs/QUANT_FIRM_OUTLINE.md):
  daily loss limit 4%, max drawdown kill switch 20%, gross 3x, one coin <= 25%.
"""

PROFILE = "moderate_plus"
MAX_NOTIONAL_PCT = 1.0
MAX_GROSS_PCT = 3.0
BREAKER_DRAWDOWN = 0.25
CONTROL_MIN, CONTROL_MAX = 0.5, 1.5

FIRM = {"daily_loss_limit": 0.04, "max_drawdown_kill": 0.20, "max_gross": 3.0, "max_coin_pct": 0.25}
