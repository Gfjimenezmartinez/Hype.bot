"""
Measurement epochs for this suite's live data (2026-10-06).

CLEAN_DATA_START: the first moment the bot's live record is uncontaminated
-- the 10/5-10/6 fixes were live (silent-close/re-protect/orphan fixes,
thread-race ML fix, 2h cooldown, trailing stop off) AND the user stopped all
manual trading / manual leverage changes on this account. Before it, live
data mixes the user's web-UI trades into bot positions (manual share
-$212 vs bot -$67, 9/16-10/5) and reflects a materially different bot.

Nothing is deleted: live_orders_log.csv is also the bot's working state
(open-position rows drive stops, tranche-2 reconciliation, cooldowns) and
the audit trail. Analyses of "how is the bot doing" default to this
cutoff; research on signals/vetoes may still use older data with
size-based attribution (see the project memory notes).
"""
CLEAN_DATA_START = "2026-10-06T06:29:00"   # UTC, naive -- same convention as live_orders_log timestamps
