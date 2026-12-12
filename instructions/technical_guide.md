# Build a Polymarket bot: getting-started guide (technical)

A map of the parts every Polymarket bot needs, in the order we built them: API keys, project setup, data, a timeframe, a backtest, paper trading, position limits, then a small live start. Your own trading rule plugs into step 5. We do not share ours, and nothing here is a strategy.

PDF: [Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Technical_v2.pdf](Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Technical_v2.pdf)

## 0. Accounts and API keys

```text
0. accounts + API keys
   ├─ Polymarket (international) ... order API = the CLOB. Signs with a Polygon wallet
   │                                 private key; py-clob-client derives your API key,
   │                                 secret and passphrase from it
   │                                 (client.create_or_derive_api_creds()).
   │                                 Reading markets and order books needs NO key.
   ├─ Polymarket US ................ a separate, US-regulated exchange: its own order book,
   │                                 prices and rules. Create API keys in your account and
   │                                 use the official Polymarket US SDK (follow its docs).
   ├─ PolySimulator ................ paper-money wallet that trades on Polymarket's real
   │                                 order book. Sign up, copy the API key from the
   │                                 dashboard. The free plan caps orders per day.
   ├─ Claude Code .................. AI coding agent for the terminal and VS Code. Install
   │                                 it, then run `claude` inside your project folder.
   └─ key hygiene .................. keys live in a git-ignored file (.env), are loaded only
                                     in live mode, never printed, never logged, never pasted
                                     into chat. Use a dedicated wallet that holds only money
                                     you can afford to lose.
        │
        ▼
```

## 1. Project setup

```text
1. project setup
   ├─ python -m venv .venv
   │  pip install requests pandas numpy py-clob-client python-dotenv
   ├─ layout
   │    config.json ........ settings only, NO secrets (timeframe, limits, live=false)
   │    .env ............... secrets (git-ignored)
   │    data_loader.py ..... markets, books, prices, results -> local cache
   │    strategy.py ........ YOUR rule: one market in -> (side, probability) or "no bet"
   │    backtest.py ........ replays strategy.py on cached history
   │    paper_broker.py .... fake fills at real prices -> state.json + trades.csv
   │    live_broker.py ..... real orders, same interface as paper_broker
   │    risk.py ............ position limits + kill switch, used by BOTH brokers
   │    run.py ............. the loop: data -> strategy -> risk -> broker -> log
   ├─ .gitignore ............ .env, *.key, config.local.json, data/, logs/
   └─ CLAUDE.md ............. rules for Claude Code: where data lives, how to run tests,
                              never open .env or key files
        │
        ▼
```

## 2. Data

```text
2. data_loader.py
   ├─ Gamma API ....... market list: question, end time, outcomes, token IDs, status
   ├─ CLOB API ........ order book (bids/asks with sizes), last price, price history
   ├─ outside data .... whatever your rule needs (prices, polls, scores, weather, ...)
   ├─ cache to disk; store every timestamp in UTC -- local-time bugs silently stretch
   │  cache lifetimes and time windows
   ├─ rate limits: batch reads; on HTTP 429 back off with random jitter
   └─ outcomes: YES/NO (Up/Down) are separate token IDs -- a swapped side fails silently
        │
        ▼
```

## 3. Timeframe

```text
3. pick ONE timeframe per bot
   ├─ minutes (5m-15m markets) ... many bets a day, fast feedback; speed and fees matter most
   ├─ hours to days .............. fewer bets, simpler setup, slower to measure
   ├─ events (weeks-months) ...... very few bets; takes a long time to tell skill from luck
   └─ one timeframe per bot: mixing them hides which part works
        │
        ▼
```

## 4. Backtest

```text
4. backtest.py
   ├─ replay history in time order; the rule sees only data from before each decision
   ├─ fill at the ASK you could actually buy, up to its size -- never the mid price
   ├─ subtract fees; settle at $1 / $0 from the market's real result
   ├─ report: bets, win rate, profit per $ staked, max drawdown, bootstrap 95% interval
   ├─ walk-forward: tune on early periods, judge only on later periods you never tuned on
   └─ tested many variants? correct for it (Benjamini-Hochberg); the best of 50 looks
      good by luck alone
        │
        ▼
```

## 5. Your strategy

```text
5. strategy.py  (YOUR edge -- not part of this guide)
   ├─ input ....... one market + its order book + your outside data
   ├─ output ...... your probability p for YES, or "no bet"
   ├─ bet only if   p - ask - fees > a minimum edge you choose
   └─ log p, ask and edge for EVERY decision, taken or not, so you can grade it later
        │
        ▼
```

## 6. Position limits

```text
6. risk.py  (example starting values -- set your own for your bankroll)
   ├─ max per bet ............. 1-2% of bankroll
   ├─ max per market .......... one open position per market
   ├─ max open positions ...... 5-10
   ├─ max total exposure ...... 20-30% of bankroll at risk at once
   ├─ daily loss limit ........ no new bets for the day after -5%
   ├─ hard loss cap ........... the most the bot may ever lose (money you can lose)
   ├─ kill switch ............. if a file named STOP exists, send no new orders
   └─ minimum size ............ skip bets under the exchange's minimum order
        │
        ▼
```

## 7. Paper trading

```text
7. paper trade
   ├─ stage A: paper_broker.py fills at the live ask -> state.json, trades.csv
   ├─ run it on NEW data for weeks; compare with the backtest (a big gap = a bug)
   ├─ stage B: send the same orders to PolySimulator: do they really fill, how often,
   │  at what price?
   └─ move on after a few hundred settled bets with profit clearly above zero
        │
        ▼
```

## 8. Go live small

```text
8. go live small (live_broker.py)
   ├─ live=false by default; a person turns it on, never the code
   ├─ limit orders (fill-or-kill / fill-and-kill); never chase the price
   ├─ same risk.py limits, smallest size, hard loss cap = money you are fine losing
   ├─ compare each fill with the expected price; far off -> trip the kill switch
   └─ every day, compare paper vs PolySimulator vs real on the same bets
        │
        ▼
```

## 9. Operations

```text
9. keep it running
   ├─ watchdog on FILLS, not on "the log is still updating"
   ├─ keepalive: restart on crash; pause during exchange maintenance
   ├─ machine: plugged in, no surprise update reboots -- or a small server
   └─ read every error; never filter errors out of alerts
```

## 10. How we used Claude Code

- **Start with a CLAUDE.md** in the project: where data lives, how to run tests, which files are secret. Claude Code reads it at the start of every session.
- **Let it keep memory** of your decisions, so later sessions don't repeat old mistakes.
- **Ask for evidence, not opinions.** Example prompts: "Set up the project layout above with a .gitignore and a .env template." "Write data_loader.py that caches Gamma and CLOB data in UTC, with tests." "Write a backtest that fills at the ask, subtracts fees and reports a bootstrap interval." "Add the position limits and a STOP-file kill switch to both brokers." "Why didn't the bot trade yesterday? Check fills, not the log time."
- **You keep the switches.** Have it build everything with live=false. You add keys by hand, turn on real money and decide restarts.

## Method and limits

- A getting-started guide, not a strategy and not a performance report.
- Polymarket (international) and Polymarket US are different exchanges and are not available everywhere. Check which one you may legally use.
- Example limit values are starting points, not recommendations for your situation.
- Education, not investment advice. Only trade money you can afford to lose.
