# How we built a Polymarket bot: the simple version (Instagram + Threads)

Ready-to-post text. The technical guide is in [technical_guide.md](technical_guide.md).

---

## Instagram carousel (9 slides)

**Slide 1**
How we built a Polymarket betting bot 🤖
From fake money → paper wallet → real money.
(Swipe →)

**Slide 2: The idea**
Polymarket has markets like "Will Bitcoin be UP in the next 15 minutes?"
A share pays $1 if you're right, $0 if you're wrong.
If the price is 40¢ but the real chance is 50%, that's an edge.

**Slide 3: Step 1, fake money**
We built a "paper" bot: it bets with pretend money at real prices.
We ran dozens of versions side by side and only kept the ones that made money day after day.

**Slide 4: Step 2, paper wallet on the real market**
Then we copied the best bot to PolySimulator, a paper wallet on Polymarket's real order book.
This shows if your orders actually get filled, and fast enough.

**Slide 5: Step 3, real money (tiny)**
Only then: real money, with a hard loss limit, a one-click stop, and small bets.
Start with an amount you're fine losing.

**Slide 6: What surprised us**
⏱️ Being 30 seconds late turned winners into losers.
🌙 Our bot won at night and lost during the day.
🔋 A laptop on battery quietly slowed everything down.

**Slide 7: Our AI teammate**
We built it with Claude Code, an AI coding assistant.
It wrote the bots, tests and reports. We kept the "real money" switch.

**Slide 8: Start here**
1. Pick one market type
2. Paper trade it
3. Test fills on a paper wallet
4. Go live small, with a loss limit
5. Watch it every day

**Slide 9**
Full step-by-step guide (free) on our GitHub: Hype.bot → instructions folder.
Not financial advice. Check if Polymarket is legal where you live.

### Caption
We spent weeks building a Polymarket bot the slow way: fake money first, then a paper wallet on the real market, then a little real money. Here's the path and what we learned 👇 Full guide on our GitHub (Hype.bot/instructions). Not financial advice.

#polymarket #tradingbot #predictionmarkets #python #claudecode #ai #crypto #bitcoin #buildinpublic #quant

---

## Threads (7 posts)

**1/**
How we built a Polymarket bot, step by step 🧵
Fake money → paper wallet on the real market → small real money.
No shortcuts. Here's the path 👇

**2/**
The idea: Polymarket asks "Will BTC be UP in 15 minutes?"
Shares pay $1 or $0. If a share costs 40¢ but the true chance is 50%, you have an edge.
Our bot estimates that chance from price and volatility.

**3/**
Step 1: paper trading.
The bot bets with pretend money at real prices. We ran dozens of versions at once and judged them only on new data, not backtests. Many great backtests lost live.

**4/**
Step 2: PolySimulator.
A paper wallet that trades on Polymarket's real order book. It answers: do my orders actually fill, in time?
Lesson: copies that arrived 30s late mostly caught the losers.

**5/**
Step 3: real money, tiny.
Hard loss cap. A kill switch. Size copied in proportion to the paper bot.
And a watchdog that checks fills, not just "is the program running".

**6/**
We built it with Claude Code (AI coding agent). It wrote the bots, tests, replays and reports, and kept a memory of every decision.
The rule: AI builds everything OFF, the human flips the money switch.

**7/**
Full free guide (technical + simple) on GitHub: Hype.bot → /instructions
Not financial advice. Check whether Polymarket is legal where you live.
