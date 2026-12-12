# Build a Polymarket bot: the technical guide

This is the path we took: a paper bot in our own lab, then a copy on a paper wallet that uses
Polymarket's real order book (PolySimulator), then a small real-money copy on Polymarket US.
Each stage answers one question before you risk the next dollar.

| Stage | Money | Question it answers |
|---|---|---|
| 1. Lab paper bot | none | Does the rule have an edge at real prices? |
| 2. PolySimulator copy | paper | Do the orders actually fill on a real order book, in time? |
| 3. Real copy, tiny size | real, capped | Does the edge survive real fills, fees and latency? |

Not financial advice. Check which Polymarket you are legally allowed to use where you live
(international Polymarket and Polymarket US are different exchanges with different books and prices).

---

## 0. Tools

- Python 3.11+, `requests`, `pandas`, `numpy`, `scipy` (optional).
- A price feed for the underlying (for crypto up/down markets: spot BTC/ETH/SOL/XRP from any big exchange's public API).
- Polymarket's public APIs: the Gamma API (market list and metadata) and the CLOB API (order books, prices). Reading them needs no account.
- Later: a PolySimulator account (paper wallet) and the official order SDK for the exchange you trade on.
- **Claude Code** as the pair programmer (section 7). It wrote most of our code, tests and reports.

Keep keys in git-ignored files outside the code (`config.*.json`, `.env`) and never print them.

---

## 1. Pick one market type and one timeframe

We trade the crypto "Up or Down" markets: will BTC (or ETH, SOL, XRP) end a 15-minute window
above where it started? They open every 15 minutes, settle fast, and give you hundreds of bets a
week, which is what you need to measure anything.

**Lesson: one timeframe per bot.** Our first good bot traded 5m, 15m, 1h and 4h markets together.
Split out, the 15-minute part was the one with the edge. Mixed timeframes hide which part works.

---

## 2. The pricing model (fair value vs. the price you pay)

A bet on "Up" pays $1 if the price ends above the start price, else $0. So a share's fair price is the
probability of "Up". With spot price `S`, window start price `K`, volatility `σ` (annualized) and
time left `τ` (in years), a no-drift lognormal model gives:

```python
from math import log, sqrt
from statistics import NormalDist

YEAR_S = 365 * 24 * 3600

def fair_up(spot, start_price, sigma_annual, seconds_left):
    """Probability the window ends above its start price (no drift)."""
    if seconds_left <= 0:
        return 1.0 if spot > start_price else 0.0
    d = log(spot / start_price) / (sigma_annual * sqrt(seconds_left / YEAR_S))
    return NormalDist().cdf(d)

def edge(fair, best_ask):
    """Expected profit per $1 share if you buy at best_ask."""
    return fair - best_ask
```

The bot buys the side whose `edge` is above a minimum (we use about 1 cent after fees), sized by
how much is offered at that price. Where `σ` comes from (recent realized volatility, options-implied
volatility, a GARCH fit) is where bots differ. Our reference bot uses implied volatility.

**Rules we learned the hard way:**
- Price against the **ask you can actually buy at**, with the depth available, never the mid price.
- Very cheap longshots (≤10c) and mid-priced favorites behave differently; check calibration by price band
  before trusting one number for all bets.
- A filter on an existing bot's bets (price band, hours, time left) is a **virtual test first**:
  score it on the parent's logged bets. Only build a new bot if it needs data the parent never sees.

---

## 3. Stage 1: the paper bot

A paper bot runs the full loop with fake money and real prices:

```
every few seconds:
    list open markets (Gamma API)  ->  read each book (CLOB API)
    read spot + volatility         ->  fair value per side
    if edge >= min_edge:           ->  "fill" at the real ask, up to the depth shown
    at settlement:                 ->  pay $1 or $0, write the result
```

Write everything down:
- `state.json`: open positions, cash, equity (rewritten after each fill, so other programs can read it).
- `trades.csv`: one row per bet: time, market, side, price, shares, fair value, edge, result, PnL.

How we ran it:
- $10,000 paper wallet per bot, many variants side by side (a "lab"), each with a number (b106, b279, ...).
- One shut-off rule only: a bot that falls below a set equity is turned off. No other early retirement.
- Judge a bot on **forward data from the day it started**, never on its backtest. Several of our
  bots with great replays lost live.
- Log the ML signal (if any) for every bet, so you can later test whether it would have helped.

Move on when the bot has a few hundred settled bets and the profit is clearly above zero
(a t-statistic around 2 or a bootstrap interval that excludes zero).

---

## 4. Stage 2: copy it to PolySimulator

PolySimulator is a paper wallet that trades against Polymarket's real order book. It tells you whether
your orders would really fill, which a lab paper bot can't.

We did not rewrite the rule. A small **copier** watches the paper bot and repeats its bets:

```
every 1-2 s:
    read the paper bot's state.json (read only)
    for each NEW position opened < MAX_AGE seconds ago:
        size  = bot's shares x scale (bot has $10k, sim wallet $1k -> 0.1 to 0.5)
        skip if size < exchange minimum
        send a limit order at the bot's own fill price, fill-and-kill
        log: sent / filled / partial / rejected, with the price
```

Details that mattered:
- **Never pay more than the paper bot did.** The limit price is the bot's fill price.
- **Freshness window.** Copies that arrived 30+ seconds late filled mostly the losing bets (the price
  had already moved for the good ones). We keep the window around 20 seconds.
- **Order limits.** The free plan allows a fixed number of orders per day, so we skip the smallest bets,
  which carry little of the profit.
- Map sides carefully: Up/Yes and Down/No are separate token IDs; a swapped side is a silent disaster.

---

## 5. Stage 3: real money, tiny and fenced

The real copier is the same program pointed at a real exchange, wrapped in safety switches.
Every one of these has saved us at least once:

| Switch | What it does |
|---|---|
| `"enabled": false` by default | The real copier only logs "would send" until you flip it yourself. |
| Hard loss cap | Realized losses + money at risk in open bets + the new bet must stay under a cap ($30-50 for us). |
| Kill file | If a file named e.g. `LIVE_KILL` exists, no new orders. Anyone can stop it in one second. |
| Price check after each fill | If the fill is more than 3c off the expected price, it writes the kill file. |
| Max price worse | Fill-or-kill limit at most a few cents above the paper bot's price. |
| Minimum size | 1 share; scaled from the paper bot so the copy keeps the bot's proportions. |
| Key handling | Key in a git-ignored file, loaded only in live mode, never printed or logged. |

Compare three books on the **same bets**: lab paper, PolySimulator, real. A daily gap report shows
where money leaks: missed fills, worse prices, fees, or a different exchange's prices.

Sizing note: flat-sized copies of our bot lost money while the bot made money on the same bets,
because the bot puts its big bets where the edge is. Copy proportions, not a flat amount.

---

## 6. Operations: keep it running and know when it isn't

Most of our real losses of time came from the bot silently not trading, not from bad bets.

- **Watch fills, not log freshness.** One night the log kept updating while every order was refused for
  7 hours. The watchdog now alerts when orders stop filling.
- **Never filter errors out of alerts.** Read them.
- **Keepalive.** A scheduled task restarts the copiers if they die, and stays quiet during the
  exchange's maintenance window.
- **The machine matters.** A laptop on battery throttled the bots with no error at all. Windows Update
  rebooted the PC and killed everything. Run on power, control updates, or use a small server.
- **Rate limits.** Too many API calls get HTTP 429. Batch reads and back off.
- **Hours.** Look at results by hour of day. Our 15-minute bot made money at night (US time) and lost
  in the daytime, so the real copier now runs at night only.

---

## 7. How we used Claude Code

Claude Code (Anthropic's coding agent in the terminal and VS Code) was the engineer on this project.
What worked:

1. **A `CLAUDE.md` file** in the repo with the rules: where data lives, how to run tests, never open key
   files, how big files must be read. Claude reads it at the start of every session.
2. **Memory.** Decisions ("copy proportions, not flat size", "night only", "never restart the lab
   without an order") are saved so the next session doesn't repeat old mistakes.
3. **Several sessions in parallel, each with a lane** (trading, prediction markets, performance, articles),
   each writing only its own notes file, with LOCK lines before touching shared files.
4. **Ask for evidence, not opinions.** Good prompts:
   - "Build a paper bot for 15-minute BTC up/down markets that prices with implied vol. Log every bet. Add tests."
   - "Replay the candidate filter on b279's logged bets and compare it to the current rule, with a confidence interval."
   - "Write a copier that sends b279's new bets to PolySimulator at the bot's own price, dry-run by default."
   - "Add a hard loss cap, a kill file and a post-fill price check before this goes live."
   - "Why did the copier not fill last night? Check fills, not log timestamps."
5. **You keep the switches.** Claude builds everything OFF and dry-run; the human turns real money on,
   loads keys by hand, and decides on restarts.

---

## 8. Checklist

- [ ] One market type, one timeframe.
- [ ] Fair value model priced against the real ask and depth.
- [ ] Paper bot logging every bet; a few hundred settled bets; profit clearly above zero on forward data.
- [ ] Copier to PolySimulator: own fill price as limit, ~20 s freshness, correct side mapping.
- [ ] Real copier OFF by default, hard loss cap, kill file, price check, keys git-ignored.
- [ ] Three-book gap report.
- [ ] Watchdog on fills, keepalive, machine on power.
- [ ] Results by hour of day and by price band before you scale.
