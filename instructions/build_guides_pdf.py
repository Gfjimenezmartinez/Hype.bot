"""Builds the two getting-started guides for a Polymarket bot (Dec 12, 2026, v2).

Generic on purpose: API keys, setup, data, timeframe, backtest, paper trading, position limits,
going live, operations. It contains NO trading strategy; step 5 is left for the reader's own rule.

  Technical: letter pages, pipeline map in tree form (monospace), plus Claude Code section.
  Simple:    square slides for an Instagram carousel + caption + Threads thread.
Also writes technical_guide.md / simple_guide.md from the same text, and slide PNGs.
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer)

plt.rcParams["text.parse_math"] = False
sys.path.insert(0, os.path.expanduser("~/.cryptobotslab/report4h"))
from render_lib import GR, ZB, st  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLIDES = os.path.join(HERE, "simple_slides")
os.makedirs(SLIDES, exist_ok=True)
TECH = "Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Technical_v2.pdf"
SIMPLE = "Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Simple_v2.pdf"

_FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVuMono", os.path.join(_FONT_DIR, "DejaVuSansMono.ttf")))
tree_st = ParagraphStyle("tree", fontName="DejaVuMono", fontSize=7.0, leading=8.9, backColor=ZB,
                         borderColor=GR, borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=10)

# ----------------------------------------------------------------------------------------- text
INTRO = ("A map of the parts every Polymarket bot needs, in the order we built them: API keys, project setup, "
         "data, a timeframe, a backtest, paper trading, position limits, then a small live start. Your own "
         "trading rule plugs into step 5. We do not share ours, and nothing here is a strategy.")

TREE = [
    ("0. Accounts and API keys", r"""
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
"""),
    ("1. Project setup", r"""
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
"""),
    ("2. Data", r"""
2. data_loader.py
   ├─ Gamma API ....... market list: question, end time, outcomes, token IDs, status
   ├─ CLOB API ........ order book (bids/asks with sizes), last price, price history
   ├─ outside data .... whatever your rule needs (prices, polls, scores, weather, ...)
   ├─ cache to disk; store every timestamp in UTC -- local-time bugs silently stretch
   │  cache lifetimes and time windows
   ├─ rate limits: batch reads; on HTTP 429 back off with random jitter
   └─ outcomes: YES/NO (Up/Down) are separate token IDs -- a swapped side fails silently
"""),
    ("3. Timeframe", r"""
3. pick ONE timeframe per bot
   ├─ minutes (5m-15m markets) ... many bets a day, fast feedback; speed and fees matter most
   ├─ hours to days .............. fewer bets, simpler setup, slower to measure
   ├─ events (weeks-months) ...... very few bets; takes a long time to tell skill from luck
   └─ one timeframe per bot: mixing them hides which part works
"""),
    ("4. Backtest", r"""
4. backtest.py
   ├─ replay history in time order; the rule sees only data from before each decision
   ├─ fill at the ASK you could actually buy, up to its size -- never the mid price
   ├─ subtract fees; settle at $1 / $0 from the market's real result
   ├─ report: bets, win rate, profit per $ staked, max drawdown, bootstrap 95% interval
   ├─ walk-forward: tune on early periods, judge only on later periods you never tuned on
   └─ tested many variants? correct for it (Benjamini-Hochberg); the best of 50 looks
      good by luck alone
"""),
    ("5. Your strategy", r"""
5. strategy.py  (YOUR edge -- not part of this guide)
   ├─ input ....... one market + its order book + your outside data
   ├─ output ...... your probability p for YES, or "no bet"
   ├─ bet only if   p - ask - fees > a minimum edge you choose
   └─ log p, ask and edge for EVERY decision, taken or not, so you can grade it later
"""),
    ("6. Position limits", r"""
6. risk.py  (example starting values -- set your own for your bankroll)
   ├─ max per bet ............. 1-2% of bankroll
   ├─ max per market .......... one open position per market
   ├─ max open positions ...... 5-10
   ├─ max total exposure ...... 20-30% of bankroll at risk at once
   ├─ daily loss limit ........ no new bets for the day after -5%
   ├─ hard loss cap ........... the most the bot may ever lose (money you can lose)
   ├─ kill switch ............. if a file named STOP exists, send no new orders
   └─ minimum size ............ skip bets under the exchange's minimum order
"""),
    ("7. Paper trading", r"""
7. paper trade
   ├─ stage A: paper_broker.py fills at the live ask -> state.json, trades.csv
   ├─ run it on NEW data for weeks; compare with the backtest (a big gap = a bug)
   ├─ stage B: send the same orders to PolySimulator: do they really fill, how often,
   │  at what price?
   └─ move on after a few hundred settled bets with profit clearly above zero
"""),
    ("8. Go live small", r"""
8. go live small (live_broker.py)
   ├─ live=false by default; a person turns it on, never the code
   ├─ limit orders (fill-or-kill / fill-and-kill); never chase the price
   ├─ same risk.py limits, smallest size, hard loss cap = money you are fine losing
   ├─ compare each fill with the expected price; far off -> trip the kill switch
   └─ every day, compare paper vs PolySimulator vs real on the same bets
"""),
    ("9. Operations", r"""
9. keep it running
   ├─ watchdog on FILLS, not on "the log is still updating"
   ├─ keepalive: restart on crash; pause during exchange maintenance
   ├─ machine: plugged in, no surprise update reboots -- or a small server
   └─ read every error; never filter errors out of alerts
"""),
]

CLAUDE = [
    "<b>Start with a CLAUDE.md</b> in the project: where data lives, how to run tests, which files are secret. "
    "Claude Code reads it at the start of every session.",
    "<b>Let it keep memory</b> of your decisions, so later sessions don't repeat old mistakes.",
    "<b>Ask for evidence, not opinions.</b> Example prompts: \"Set up the project layout above with a .gitignore "
    "and a .env template.\" \"Write data_loader.py that caches Gamma and CLOB data in UTC, with tests.\" \"Write a "
    "backtest that fills at the ask, subtracts fees and reports a bootstrap interval.\" \"Add the position limits and "
    "a STOP-file kill switch to both brokers.\" \"Why didn't the bot trade yesterday? Check fills, not the log time.\"",
    "<b>You keep the switches.</b> Have it build everything with live=false. You add keys by hand, turn on real "
    "money and decide restarts.",
]

LIMITS = [
    "A getting-started guide, not a strategy and not a performance report.",
    "Polymarket (international) and Polymarket US are different exchanges and are not available everywhere. "
    "Check which one you may legally use.",
    "Example limit values are starting points, not recommendations for your situation.",
    "Education, not investment advice. Only trade money you can afford to lose.",
]

SLIDE_DATA = [
    ("Build your first Polymarket bot", ["API keys", "Backtest", "Paper trade", "Go live small"], "Swipe →"),
    ("Step 1: API keys", ["Polymarket: your wallet key creates your API keys.",
                          "PolySimulator: a free key for paper money on the real market.",
                          "Keep keys secret: a hidden file, never shared."], None),
    ("Step 2: Set up", ["Python + one project folder.",
                        "One file per job: data, strategy, risk, broker.",
                        "Claude Code writes the code with you."], None),
    ("Step 3: Pick a timeframe", ["Minutes: many bets, fast feedback.",
                                  "Days or events: fewer bets, slower to learn.",
                                  "One timeframe per bot."], None),
    ("Step 4: Backtest", ["Test your idea on past data.",
                          "Use real buy prices and fees.",
                          "Judge it on data you didn't tune on."], None),
    ("Step 5: Paper trade", ["Fake money, live prices, for weeks.",
                             "Then PolySimulator: does it really fill?",
                             "Only move on if it keeps working."], None),
    ("Step 6: Set your limits", ["1-2% of your money per bet.",
                                 "A max number of open bets.",
                                 "A daily loss limit and a stop switch."], None),
    ("Step 7: Go live small", ["Start with money you're fine losing.",
                               "Same limits as paper.",
                               "Check it every day."], None),
    ("Free full guide", ["GitHub: Hype.bot → instructions",
                         "Technical guide + this simple version."],
     "Not financial advice. Check if Polymarket is legal where you live."),
]
CAPTION = ("Want to build your own Polymarket bot? Here's the order we did it in: API keys, setup, backtest, "
           "paper trading, position limits, then a small live start. Free step-by-step guide on our GitHub "
           "(Hype.bot/instructions). Not financial advice.")
TAGS = "#polymarket #tradingbot #predictionmarkets #python #claudecode #ai #buildinpublic #quant"
THREAD = [
    "How to start building a Polymarket bot, step by step. Keys → setup → backtest → paper → live small. 🧵",
    "Step 1: API keys. Polymarket's order API uses your wallet key to create API keys. PolySimulator gives you a "
    "free key for paper money on the real order book. Keep every key in a hidden file. Never share it.",
    "Step 2: setup. Python, one folder, one file per job: data, strategy, risk, broker. We used Claude Code as the "
    "coding partner; it builds everything with real money OFF.",
    "Step 3: pick one timeframe. Minutes = many bets and fast feedback. Days or events = fewer bets, slower to "
    "learn. One timeframe per bot.",
    "Step 4: backtest at real buy prices with fees, and judge it on data you didn't tune on. Step 5: paper trade "
    "for weeks, then on PolySimulator to see if orders really fill.",
    "Step 6: limits before money: 1-2% per bet, a max number of open bets, a daily loss limit, a stop switch. "
    "Step 7: go live small, with money you're fine losing.",
    "Free guide (technical + simple) on GitHub: Hype.bot → /instructions. Not financial advice. Check whether "
    "Polymarket is legal where you live.",
]


# ----------------------------------------------------------------------------------------- technical
def build_tech():
    story = [Paragraph("Build a Polymarket Bot: Getting-Started Guide (Technical)", st["title"]),
             Paragraph("Quant build guide | December 12, 2026 | API keys, setup, backtest, paper trading, limits, "
                       "going live | Built with Claude Code", st["sub"]), Spacer(1, 8),
             Paragraph("Bottom line", st["h1"]), Paragraph(INTRO, st["p"]),
             Paragraph("The flow: keys → setup → data → timeframe → backtest → <b>your strategy</b> → limits → "
                       "paper → live small → operations. Each step must work before the next one.", st["p"])]
    for i, (head, tree) in enumerate(TREE):
        body = tree.strip("\n")
        if i < len(TREE) - 1:
            body += "\n        │\n        ▼"
        story += [CondPageBreak(1.4 * inch), KeepTogether([Paragraph(head, st["h1"]), Preformatted(body, tree_st)])]
    story += [CondPageBreak(1.6 * inch), Paragraph("10. How we used Claude Code", st["h1"])]
    story += [Paragraph(t, st["li"], bulletText="•") for t in CLAUDE]
    story += [CondPageBreak(1.4 * inch), Paragraph("Method and limits", st["h1"])]
    story += [Paragraph(t, st["li"], bulletText="•") for t in LIMITS]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.grey)
        c.drawString(0.6 * inch, 0.45 * inch, "Polymarket bot getting-started guide (technical) - December 12, 2026")
        c.drawRightString(letter[0] - 0.6 * inch, 0.45 * inch, f"Page {d.page}"); c.restoreState()
    out = os.path.join(HERE, TECH)
    SimpleDocTemplate(out, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch,
                      bottomMargin=0.7 * inch, title="Polymarket Bot Getting-Started Guide - Technical",
                      author="Crypto.Quant.AI research").build(story, onFirstPage=footer, onLaterPages=footer)
    return out


# ----------------------------------------------------------------------------------------- simple
NAVY, BLUE, INK = "#1f3a5f", "#2a6fdb", "#111827"


def slide_png(i, title, lines, foot, path):
    fig = plt.figure(figsize=(6, 6), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    first = i == 0
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=NAVY if first else "white"))
    if first:
        ax.text(0.08, 0.84, textwrap.fill(title, 20), color="white", fontsize=27, weight="bold", va="top")
        for k, t in enumerate(lines):
            ax.add_patch(FancyBboxPatch((0.08, 0.42 - k * 0.095), 0.84, 0.07, boxstyle="round,pad=0.01",
                                        fc=BLUE, ec="none"))
            ax.text(0.12, 0.455 - k * 0.095, f"{k + 1}  {t}", color="white", fontsize=15, va="center", weight="bold")
    else:
        ax.add_patch(plt.Rectangle((0, 0.84), 1, 0.16, color=NAVY))
        ax.text(0.07, 0.92, title, color="white", fontsize=21, weight="bold", va="center")
        y = 0.74
        for t in lines:
            w = textwrap.fill(t, 30)
            ax.text(0.08, y, w, color=INK, fontsize=19, va="top", linespacing=1.35)
            y -= 0.075 * (w.count("\n") + 1) + 0.06
    if foot:
        ax.text(0.08, 0.06, foot, color="white" if first else "#6b7280", fontsize=13 if first else 10.5,
                va="bottom", weight="bold" if first else "normal")
    ax.text(0.92, 0.035, f"{i + 1}/{len(SLIDE_DATA)}", color="#9ca3af", fontsize=9, ha="right")
    fig.savefig(path, facecolor=fig.get_facecolor()); plt.close(fig)


def build_simple():
    for f in os.listdir(SLIDES):
        if f.endswith(".png"):
            os.remove(os.path.join(SLIDES, f))
    paths = []
    for i, (t, lines, foot) in enumerate(SLIDE_DATA):
        p = os.path.join(SLIDES, f"slide_{i + 1:02d}.png"); slide_png(i, t, lines, foot, p); paths.append(p)
    side = 7.5 * inch
    story = [x for p in paths for x in (Image(p, width=side, height=side), PageBreak())]
    big = ParagraphStyle("bp", parent=st["p"], fontSize=11.5, leading=15.5, spaceAfter=7)
    hd = ParagraphStyle("bh", parent=st["h1"], fontSize=17, spaceAfter=8)
    story += [Paragraph("Instagram caption", hd), Paragraph(CAPTION, big), Paragraph(TAGS, big), Spacer(1, 10),
              Paragraph(f"Threads ({len(THREAD)} posts)", hd)]
    story += [Paragraph(f"<b>{k + 1}/</b> {t.replace('🧵', '').strip()}", big) for k, t in enumerate(THREAD)]
    out = os.path.join(HERE, SIMPLE)
    page = (side + 0.5 * inch + 14, side + 0.5 * inch + 14)
    SimpleDocTemplate(out, pagesize=page, leftMargin=0.25 * inch, rightMargin=0.25 * inch, topMargin=0.25 * inch,
                      bottomMargin=0.25 * inch, title="Polymarket Bot Getting-Started Guide - Simple",
                      author="Crypto.Quant.AI research").build(story)
    return out


# ----------------------------------------------------------------------------------------- markdown
def strip_tags(s):
    return s.replace("<b>", "**").replace("</b>", "**")


def build_md():
    t = ["# Build a Polymarket bot: getting-started guide (technical)", "", INTRO, "",
         "PDF: [" + TECH + "](" + TECH + ")", ""]
    for i, (head, tree) in enumerate(TREE):
        body = tree.strip("\n") + ("\n        │\n        ▼" if i < len(TREE) - 1 else "")
        t += [f"## {head}", "", "```text", body, "```", ""]
    t += ["## 10. How we used Claude Code", ""] + [f"- {strip_tags(x)}" for x in CLAUDE] + [""]
    t += ["## Method and limits", ""] + [f"- {x}" for x in LIMITS] + [""]
    open(os.path.join(HERE, "technical_guide.md"), "w", encoding="utf-8").write("\n".join(t))
    s = ["# Build a Polymarket bot: the simple version (Instagram + Threads)", "",
         "PDF: [" + SIMPLE + "](" + SIMPLE + "). Slide images: [simple_slides/](simple_slides/).", "",
         "## Instagram carousel", ""]
    for i, (title, lines, foot) in enumerate(SLIDE_DATA):
        s += [f"**Slide {i + 1}: {title}**"] + [f"- {x}" for x in lines] + ([f"- {foot}"] if foot else []) + [""]
    s += ["### Caption", "", CAPTION, "", TAGS, "", "## Threads", ""]
    s += [f"**{k + 1}/** {x}\n" for k, x in enumerate(THREAD)]
    open(os.path.join(HERE, "simple_guide.md"), "w", encoding="utf-8").write("\n".join(s))


if __name__ == "__main__":
    import shutil
    build_md()
    for f in (build_tech(), build_simple()):
        shutil.copy(f, os.path.join(ROOT, "reports", os.path.basename(f)))
        print("wrote", f)
