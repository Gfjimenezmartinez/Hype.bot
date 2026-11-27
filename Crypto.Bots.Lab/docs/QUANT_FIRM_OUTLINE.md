# Outline: from a lab of bots to a small quant firm

Status: draft for discussion (2026-11-25). Nothing here is built yet beyond the lab.

## The idea in one picture

```
  ALPHA (research pods)            FIRM (one process, no alpha of its own)
  ┌──────────────────┐
  │ b1 trend         │──┐
  │ b2 pullback      │──┤   signals /       ┌───────────┐   ┌───────────┐   ┌────────────┐
  │ b3 majors bo     │──┼── target positions │ Allocator │──▶│   Risk    │──▶│ Execution  │──▶ Hyperliquid
  │ b4 xsec mom      │──┤   (signal bus)  ──▶│ (how much │   │ (hard     │   │ (orders,   │
  │ b5 z-fade        │──┤                    │ per bot)  │   │ limits,   │   │ exchange   │
  │ b6 carry         │──┤                    └───────────┘   │ veto only)│   │ stops,     │
  │ b9 squeeze       │──┘                                    └───────────┘   │ reconcile) │
  └──────────────────┘                                                       └─────┬──────┘
           ▲                                                                       │ fills
           └──────────── attribution: each bot's live P&L, slippage, costs ◀───────┘
```

Each layer is small and does one job. Strategies never place orders. The
executor never decides direction. The risk layer can only say no.

## 1. Alpha layer (exists: the lab)

- Each bot keeps its own frozen rules, its own paper ledger (main + shadow), and its own shadow ML.
- New: each bot **publishes** its output in one standard format, instead of only trading its own paper book:
  `signal_id, bot, time, coin, side, entry_ref, stop, target, time_stop, expiry, ml_proba, features`.
- Better still, each bot publishes a **target position** for each coin, in units of its own risk budget (e.g. "b2 wants +0.8R of ETH").
  Signals are events, which are easy to lose and hard to net. Targets are state, so they're easy to reconcile.

## 2. Signal bus (simple on purpose)

- One SQLite file in WAL mode: `signals`, `targets`, `orders`, `fills`, `positions_snapshot`.
- No Kafka/Redis. One writer per table, and readers poll every few seconds.
- Every message is append-only and timestamped, so the whole firm can be replayed from the DB for audits and post-mortems.

## 3. Allocator ("portfolio manager")

- Decides **how much risk each bot gets**, not what it trades.
- Stage 1: only bots that passed promotion (section 7) get capital. Each gets an equal risk budget, e.g. 0.5% of equity per trade.
- Stage 2: risk parity across bots, scaled by their realized volatility and correlation, with heavy shrinkage toward equal weights.
  Sample sizes are small, and performance-chasing allocators overfit.
- **Netting:** Hyperliquid holds ONE position per coin per account. If b2 is long ETH and b5 is short ETH, the firm holds the net amount.
  The executor trades only the difference between the new net target and the current net position, which saves fees.

## 4. Risk manager (veto only, no alpha)

Pre-trade checks, independent of any strategy:
- max gross and net exposure, max per coin, max per correlated cluster (alts move together in crashes);
- daily loss limit and drawdown kill switch on the **firm** (withdrawals handled properly; that was the 11/20 lesson);
- a liquidity floor (e.g. $3M/day) and max % of book depth per order;
- stale-data and stale-heartbeat guards: if a bot's heartbeat is old, its targets go to zero.

## 5. Execution ("the main bot")

- Turns the net target into orders: limit-then-market logic, minimum order size, rounding.
- **Exchange-side stops for every position, right after the fill** (the 9/21 lesson: the laptop sleeps).
- Reconciliation every cycle: the exchange is the source of truth. Unknown positions are flagged and nothing is adopted silently.
- Attribution: each fill is linked back to the targets that caused it. Each bot keeps a virtual ledger at its own target prices, and
  the executor's slippage against those prices is reported separately (implementation shortfall). So we can tell
  "the strategy is bad" apart from "execution is bad".

## 6. Monitoring

- Heartbeats + `health.py` (already in the lab), extended to the executor.
- Alerts to phone/email for: a stale heartbeat, a reconciliation mismatch, a risk veto storm, or the kill switch.
- A daily one-page report: firm P&L, per-bot attribution, exposure, and promotion status.

## 7. Promotion pipeline (the most important part)

```
 idea → candle backtest → lab shadow → lab main (paper) → live small (10% budget) → live full
                             ▲ demote on: drawdown > 2x expected, or live mean-R CI turns negative
```
Promotion criteria are fixed in advance (see the lab README): the 95% CI on mean R is above zero, the bot beats
b0_random_baseline, and there are at least N trades. A bot's ML can gate or size trades only
after its own live AUC beats chance out of sample.

## Phased plan

| Phase | When | What | Risk |
|---|---|---|---|
| 0 | now → 2026-12-02 | Lab collects one week of data (main + shadow + ML + control); design discussion only. | none (paper) |
| 1 | from ~2026-12-02 | **Paper executor** (one main wallet): reads the bus, applies allocator + risk, simulates net orders. Check that firm P&L = sum of bot ledgers − costs. | none (paper) |
| 2 | when ≥1 bot is *proven* | Executor goes live for proven bots only, small budget, exchange-side stops, reconciliation. | small |
| 3 | months later | Allocator by risk parity; more bots; sub-accounts per bot. | grows with evidence |

## Open questions to decide together

1. **Signals or target positions** from the bots? (I recommend targets.)
2. **One account with netting, or one Hyperliquid sub-account per bot?** Sub-accounts give perfect isolation and attribution
   with no virtual ledgers, but no netting, split margin, and more minimum-size problems.
3. **Capital.** At $10 minimum order size and ~0.5% risk per trade, each live bot needs roughly $2–5k to trade properly.
   How much would actually go live?
4. **Where it runs.** The executor should not live on a laptop that sleeps. A small cloud VM (~$5–10/month) for the executor?
5. **The old main bot:** decided: it stays its own bot (see Decisions).

## Decisions (2026-11-25, with the user)

| Question | Decision | Notes |
|---|---|---|
| Signals or targets | **Target positions** per bot per coin, in R units | state is reconcilable; events get lost |
| Account structure | **Sub-accounts per bot eventually; one main wallet for now** | sub-accounts give clean isolation + attribution; start simple |
| Capital | **All paper/shadow for now**, $10,000 per bot book | sizing for live money is decided later, from the data |
| Risk appetite | **Moderate-plus**: 1% base risk x control (0.5-1.5), 3x gross, 25% bot breaker; firm 4% daily loss, 20% kill switch | "more than moderate, less than risky" (user's call delegated to Claude) |
| Optimal control | Sizes every main book in the lab (core/control.py); shadow books stay flat so its value is measured | the parent's controller never changed a size (saturated tanh) |
| Where it runs | Decide later | |
| Old main bot | **Stays its own bot**, collecting its own data. No edge -> becomes a research tool. Edge -> keeps running as its own bot. Either way its scripts are the parts bin for the new executor | it never becomes a signal source behind the executor |

## Timeline (revised)

1. **Now -> 2026-12-02:** gather one week of lab data (10 bots, main + shadow + ML + control). This is a discussion phase: no executor code yet.
2. **From ~2026-12-02:** start building the executor (paper first), on a single main wallet, consuming target positions.
3. The 2027-02-23 lab review (README) still decides which bots count as *proven*; one week is enough to build plumbing, not to judge edge.
