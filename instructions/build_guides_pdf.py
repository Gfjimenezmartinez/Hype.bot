"""Builds the two Polymarket-bot guide PDFs (Dec 12, 2026):
  Technical: house report style (letter pages, numbered sections, code blocks, a pipeline figure).
  Simple:    square 1080x1080-style slides for Instagram/Threads, plus a caption/thread page.
Outputs go to instructions/ and reports/. Slide PNGs (for Instagram upload) go to instructions/simple_slides/.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import textwrap
plt.rcParams["text.parse_math"] = False  # "$1 ... $0" stays plain text
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

sys.path.insert(0, os.path.expanduser("~/.cryptobotslab/report4h"))
from render_lib import ACC, GR, ZB, st  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, "fig")
SLIDES = os.path.join(HERE, "simple_slides")
os.makedirs(FIG, exist_ok=True)
os.makedirs(SLIDES, exist_ok=True)
TECH = "Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Technical.pdf"
SIMPLE = "Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Simple.pdf"

code_st = ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=9.4, backColor=ZB,
                         borderColor=GR, borderWidth=0.5, borderPadding=5, spaceBefore=4, spaceAfter=9)


# ---------------------------------------------------------------- technical
def pipeline_fig(path):
    fig, ax = plt.subplots(figsize=(9, 2.3), dpi=200)
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.3); ax.axis("off")
    boxes = [("1. Lab paper bot", "fake money, real prices\nDoes the rule have an edge?", "#2a6fdb"),
             ("2. PolySimulator copy", "paper wallet, real order book\nDo orders fill in time?", "#6b7280"),
             ("3. Real copy, tiny", "real money, hard loss cap\nDoes the edge survive?", "#1f3a5f")]
    for i, (h, t, c) in enumerate(boxes):
        x = 0.2 + i * 3.35
        ax.add_patch(FancyBboxPatch((x, 0.25), 2.85, 1.8, boxstyle="round,pad=0.04", fc=c, ec="none"))
        ax.text(x + 1.425, 1.6, h, ha="center", va="center", color="white", fontsize=11, weight="bold")
        ax.text(x + 1.425, 0.85, t, ha="center", va="center", color="white", fontsize=8.5)
        if i < 2:
            ax.annotate("", xy=(x + 3.3, 1.15), xytext=(x + 2.9, 1.15),
                        arrowprops=dict(arrowstyle="-|>", color="#111827", lw=1.6))
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(fig)


def tech_blocks():
    B = []
    h1 = lambda t: B.append(("h1", t))
    p = lambda t: B.append(("p", t))
    ul = lambda xs: B.append(("ul", xs))
    code = lambda t: B.append(("code", t))
    table = lambda rows, w, cap="": B.append(("table", (rows, w, cap)))

    h1("Bottom line")
    p("We built a Polymarket bot in three stages, and each stage answers one question before the next dollar is at "
      "risk: a paper bot in our own lab (is there an edge at real prices?), a copy on PolySimulator, a paper wallet on "
      "Polymarket's real order book (do the orders fill, in time?), then a small, capped real-money copy (does the edge "
      "survive real fills, fees and delay?). Most of our lost time came from the bot silently not trading, not from bad "
      "bets, so the safety switches and the watchdog matter as much as the model. Claude Code wrote most of the code; "
      "the human keeps the real-money switch.")
    B.append(("img", ("pipeline.png", "Figure 1. The three stages. Move right only when the stage's question is answered.")))

    h1("1. Tools")
    ul(["Python 3.11+ with requests, pandas and numpy.",
        "A spot price feed for the underlying (for crypto up/down markets: BTC, ETH, SOL, XRP from any large exchange's public API).",
        "Polymarket's public APIs: the Gamma API (market list) and the CLOB API (order books and prices). Reading needs no account.",
        "Later: a PolySimulator account, then the official order SDK of the exchange you trade on.",
        "Claude Code as the pair programmer (section 7).",
        "Keys live in git-ignored files outside the code and are never printed or logged."])

    h1("2. One market type, one timeframe")
    p("We trade the crypto <b>Up or Down</b> markets: will BTC end a 15-minute window above its start price? They open "
      "every 15 minutes and settle fast, which gives hundreds of bets a week, the sample size needed to measure anything.")
    p("<b>Lesson: one timeframe per bot.</b> Our first good bot traded 5-minute, 15-minute, 1-hour and 4-hour markets "
      "together. Split out, the 15-minute part carried the edge. Mixed timeframes hide which part works.")

    h1("3. The pricing model")
    p("An Up share pays $1 if the window ends above its start price and $0 otherwise, so its fair price is the "
      "probability of Up. With spot price S, start price K, annualized volatility sigma and time left tau (in years), "
      "a no-drift lognormal model gives P(Up) = N( ln(S/K) / (sigma * sqrt(tau)) ):")
    code('from math import log, sqrt\n'
         'from statistics import NormalDist\n\n'
         'YEAR_S = 365 * 24 * 3600\n\n'
         'def fair_up(spot, start_price, sigma_annual, seconds_left):\n'
         '    """Probability the window ends above its start price (no drift)."""\n'
         '    if seconds_left <= 0:\n'
         '        return 1.0 if spot > start_price else 0.0\n'
         '    d = log(spot / start_price) / (sigma_annual * sqrt(seconds_left / YEAR_S))\n'
         '    return NormalDist().cdf(d)\n\n'
         'def edge(fair, best_ask):\n'
         '    """Expected profit per $1 share if you buy at best_ask."""\n'
         '    return fair - best_ask')
    p("The bot buys the side whose edge clears a minimum (about 1 cent after fees for us), sized by the depth offered at "
      "that price. Bots differ mainly in where sigma comes from: recent realized volatility, options-implied volatility "
      "or a GARCH fit. Our reference bot uses implied volatility.")
    ul(["Price against the <b>ask you can buy at</b>, with its depth, never the mid price.",
        "Check calibration by price band: cheap longshots (10c or less) and mid-priced favorites behave differently.",
        "A filter on an existing bot's bets (price band, hours, time left) is a <b>virtual test first</b>: score it on "
        "the parent's logged bets. Build a new bot only if it needs data the parent never sees."])

    h1("4. Stage 1: the paper bot")
    p("The paper bot runs the full loop with pretend money and real prices:")
    code('every few seconds:\n'
         '    list open markets (Gamma API)  ->  read each order book (CLOB API)\n'
         '    read spot price + volatility   ->  fair value for each side\n'
         '    if edge >= min_edge            ->  "fill" at the real ask, up to the depth shown\n'
         'at settlement:\n'
         '    pay $1 or $0, write the result')
    ul(["<b>state.json</b>: open positions, cash and equity, rewritten after each fill so other programs can read it.",
        "<b>trades.csv</b>: one row per bet: time, market, side, price, shares, fair value, edge, result, profit.",
        "We gave each variant a $10,000 paper wallet and ran many side by side, each with a number (b106, b279, ...).",
        "One shut-off rule only: a bot that falls below a set equity is turned off.",
        "Judge a bot on <b>forward data from the day it started</b>, never on its backtest. Several bots with great "
        "replays lost live.",
        "Move on after a few hundred settled bets with profit clearly above zero (t-statistic near 2, or a bootstrap "
        "interval that excludes zero)."])

    h1("5. Stage 2: copy it to PolySimulator")
    p("PolySimulator is a paper wallet that trades against Polymarket's real order book, so it shows whether orders "
      "really fill. We did not rewrite the rule: a small <b>copier</b> watches the paper bot and repeats its bets.")
    code('every 1-2 s:\n'
         '    read the paper bot\'s state.json (read only)\n'
         '    for each NEW position opened less than MAX_AGE seconds ago:\n'
         '        size = bot shares x scale        # $10k paper bot -> $1k wallet\n'
         '        skip if size < exchange minimum\n'
         '        limit order at the bot\'s own fill price, fill-and-kill\n'
         '        log sent / filled / partial / rejected with the price')
    ul(["<b>Never pay more than the paper bot did</b>: the limit price is the bot's own fill price.",
        "<b>Freshness window</b>: copies that arrived 30+ seconds late filled mostly the losing bets, because the price "
        "had already moved on the good ones. We keep the window near 20 seconds.",
        "<b>Order limits</b>: the free plan caps orders per day, so skip the smallest bets, which carry little profit.",
        "Map sides carefully: Up/Yes and Down/No are separate token IDs, and a swapped side fails silently."])

    h1("6. Stage 3: real money, tiny and fenced")
    p("The real copier is the same program pointed at a real exchange, inside these switches:")
    table([["Switch", "What it does"],
           ["Off by default", "The real copier only logs 'would send' until a person turns it on."],
           ["Hard loss cap", "Realized losses + money at risk in open bets + the new bet must stay under a cap ($30-50 for us)."],
           ["Kill file", "If a file such as LIVE_KILL exists, no new orders. Anyone can stop it in one second."],
           ["Post-fill price check", "A fill more than 3c away from the expected price writes the kill file."],
           ["Max price worse", "Fill-or-kill limit at most a few cents above the paper bot's price."],
           ["Proportional size", "Scaled from the paper bot, minimum 1 share."],
           ["Key handling", "Git-ignored file, loaded only in live mode, never printed or logged."]],
          [1.5, 5.6], "Table 1. Safety switches on the real-money copier.")
    p("Compare three books on the <b>same bets</b>: lab paper, PolySimulator and real. A daily gap report shows where "
      "money leaks: missed fills, worse prices, fees, or a different exchange's prices.")
    p("Sizing: flat-sized copies of our bot lost money while the bot made money on the same bets, because the bot puts "
      "its big bets where the edge is. Copy proportions, not a flat amount.")

    h1("7. Operations")
    ul(["<b>Watch fills, not log freshness.</b> One night the log kept updating while every order was refused for "
        "7 hours. The watchdog now alerts when orders stop filling, and errors are never filtered out of alerts.",
        "<b>Keepalive.</b> A scheduled task restarts the copiers if they die and stays quiet in the exchange's "
        "maintenance window.",
        "<b>The machine matters.</b> A laptop on battery throttled the bots with no error at all, and an automatic "
        "update rebooted the PC. Run on power, control updates, or use a small server.",
        "<b>Rate limits.</b> Too many calls return HTTP 429. Batch reads and back off.",
        "<b>Hours.</b> Split results by hour of day. Our 15-minute bot made money at night (US time) and lost in the "
        "daytime, so the real copier now runs only at night."])

    h1("8. How we used Claude Code")
    p("Claude Code, Anthropic's coding agent for the terminal and VS Code, was the engineer on this project.")
    ul(["<b>A CLAUDE.md file</b> holds the project rules: where data lives, how to run tests, never open key files, "
        "how to read large files. Claude reads it at the start of every session.",
        "<b>Memory</b> keeps decisions (copy proportions, night only, no restarts without an order) so new sessions "
        "don't repeat old mistakes.",
        "<b>Parallel sessions with lanes</b> (trading, prediction markets, performance, articles). Each writes only its "
        "own notes file and places a LOCK before touching shared files.",
        "<b>Ask for evidence, not opinions.</b> Example prompts: 'Build a paper bot for 15-minute BTC up/down markets "
        "priced with implied vol; log every bet; add tests.' 'Replay this filter on the parent bot's logged bets and "
        "compare it to the current rule with a confidence interval.' 'Write a copier that sends the bot's new bets to "
        "PolySimulator at its own price, dry-run by default.' 'Add a hard loss cap, a kill file and a post-fill price "
        "check before this goes live.' 'Why did the copier not fill last night? Check fills, not log timestamps.'",
        "<b>The human keeps the switches.</b> Claude builds everything off and in dry-run; a person turns on real "
        "money, loads keys by hand and decides on restarts."])

    h1("9. Checklist")
    table([["#", "Step"],
           ["1", "One market type, one timeframe."],
           ["2", "Fair-value model priced against the real ask and depth."],
           ["3", "Paper bot logs every bet; a few hundred settled bets; profit above zero on forward data."],
           ["4", "PolySimulator copier: own fill price as the limit, ~20 s freshness, correct side mapping."],
           ["5", "Real copier off by default, hard loss cap, kill file, price check, keys git-ignored."],
           ["6", "Three-book gap report (paper, PolySimulator, real)."],
           ["7", "Watchdog on fills, keepalive, machine on power."],
           ["8", "Results by hour of day and by price band before scaling up."]],
          [0.35, 6.75], "")

    h1("Method and limits")
    ul(["This is a build guide drawn from our own project (Nov-Dec 2026), not a performance report. It quotes no "
        "returns on purpose: our samples are weeks long and one market regime.",
        "Polymarket (international) and Polymarket US are different exchanges with different books and prices, and "
        "they are not available everywhere. Check which one you may legally use.",
        "The pricing model ignores drift, fees and jumps; treat it as a starting point.",
        "This is education, not investment advice. Only bet money you can afford to lose."])
    return B


def build_tech():
    pipeline_fig(os.path.join(FIG, "pipeline.png"))
    story = [Paragraph("How to Build a Polymarket Bot: The Technical Guide", st["title"]),
             Paragraph("Quant build guide | December 12, 2026 | From paper trading to PolySimulator to Polymarket | "
                       "Built with Claude Code", st["sub"]), Spacer(1, 8)]
    for kind, pl in tech_blocks():
        if kind == "h1":
            story += [CondPageBreak(1.6 * inch), Paragraph(pl, st["h1"])]
        elif kind == "p":
            story.append(Paragraph(pl, st["p"]))
        elif kind == "ul":
            story += [Paragraph(t, st["li"], bulletText="•") for t in pl]
        elif kind == "code":
            story.append(KeepTogether([Preformatted(pl, code_st)]))
        elif kind == "img":
            f, cap = pl
            W = 7.1 * inch
            from PIL import Image as PI
            w, h = PI.open(os.path.join(FIG, f)).size
            story.append(KeepTogether([Image(os.path.join(FIG, f), width=W, height=W * h / w), Paragraph(cap, st["cap"])]))
        elif kind == "table":
            rows, widths, cap = pl
            data = [[Paragraph(str(c), st["hcell"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
            t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
            sty = [("BACKGROUND", (0, 0), (-1, 0), ACC), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                   ("LINEBELOW", (0, 0), (-1, -1), 0.25, GR), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                   ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]
            sty += [("BACKGROUND", (0, i), (-1, i), ZB) for i in range(2, len(rows), 2)]
            t.setStyle(TableStyle(sty))
            lead = []  # pull the section heading + intro line onto the table's page
            while story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h1", "p") and len(lead) < 2:
                lead.insert(0, story.pop())
            story.append(KeepTogether([*lead, t, Paragraph(cap, st["cap"]) if cap else Spacer(1, 6)]))

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.grey)
        c.drawString(0.6 * inch, 0.45 * inch, "Polymarket bot guide (technical) - December 12, 2026")
        c.drawRightString(letter[0] - 0.6 * inch, 0.45 * inch, f"Page {d.page}"); c.restoreState()
    out = os.path.join(HERE, TECH)
    SimpleDocTemplate(out, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch,
                      bottomMargin=0.7 * inch, title="Polymarket Bot Guide - Technical",
                      author="Crypto.Quant.AI research").build(story, onFirstPage=footer, onLaterPages=footer)
    return out


# ---------------------------------------------------------------- simple (square slides)
SLIDE_DATA = [
    ("How we built a Polymarket betting bot", ["Fake money", "Paper wallet", "Real money (tiny)"], "Swipe →"),
    ("The idea", ["Polymarket asks: \"Will Bitcoin be UP in 15 minutes?\"",
                  "A share pays $1 if you're right, $0 if you're wrong.",
                  "Price 40¢ but the real chance is 50%? That's an edge."], None),
    ("Step 1: fake money", ["A \"paper\" bot bets pretend money at real prices.",
                            "We ran dozens of versions side by side.",
                            "We kept only the ones that made money on new data, day after day."], None),
    ("Step 2: the real market", ["We copied the best bot to PolySimulator:",
                                           "a paper wallet on Polymarket's real order book.",
                                           "It shows if orders really fill, and fast enough."], None),
    ("Step 3: real money, tiny", ["Small bets copied from the paper bot.",
                                  "A hard loss limit and a one-click stop.",
                                  "Start with an amount you're fine losing."], None),
    ("What surprised us", ["30 seconds late turned winners into losers.",
                           "Our bot won at night and lost in the daytime.",
                           "A laptop on battery quietly slowed everything down."], None),
    ("Our AI teammate", ["We built it with Claude Code, an AI coding assistant.",
                         "It wrote the bots, tests and reports.",
                         "We kept the real-money switch."], None),
    ("Start here", ["1. Pick one market type", "2. Paper trade it", "3. Test fills on a paper wallet",
                    "4. Go live small, with a loss limit", "5. Check it every day"], None),
    ("Free full guide", ["GitHub: Hype.bot → instructions",
                         "Technical guide + this simple version."],
     "Not financial advice. Check if Polymarket is legal where you live."),
]
NAVY, BLUE, INK = "#1f3a5f", "#2a6fdb", "#111827"


def slide_png(i, title, lines, foot, path):
    fig = plt.figure(figsize=(6, 6), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    first = i == 0
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=NAVY if first else "white"))
    if not first:
        ax.add_patch(plt.Rectangle((0, 0.84), 1, 0.16, color=NAVY))
    tc = "white"
    if first:
        ax.text(0.08, 0.80, title, color=tc, fontsize=27, weight="bold", va="top", wrap=True,
                fontfamily="DejaVu Sans")
        for k, t in enumerate(lines):
            ax.add_patch(FancyBboxPatch((0.08, 0.40 - k * 0.11), 0.84, 0.08, boxstyle="round,pad=0.01",
                                        fc=BLUE if k < 2 else "#3b82f6", ec="none"))
            ax.text(0.12, 0.44 - k * 0.11, f"{k + 1}  {t}", color="white", fontsize=15, va="center", weight="bold")
    else:
        ax.text(0.07, 0.92, title, color=tc, fontsize=21, weight="bold", va="center")
        y = 0.74
        for t in lines:
            wrapped = textwrap.fill(t, 30)
            ax.text(0.08, y, wrapped, color=INK, fontsize=19, va="top", linespacing=1.35)
            y -= 0.075 * (wrapped.count("\n") + 1) + (0.06 if len(lines) <= 3 else 0.035)
    if foot:
        ax.text(0.08, 0.06, foot, color="white" if first else "#6b7280", fontsize=10.5 if not first else 13,
                va="bottom", weight="bold" if first else "normal")
    ax.text(0.92, 0.035, f"{i + 1}/{len(SLIDE_DATA)}", color="#9ca3af", fontsize=9, ha="right")
    fig.savefig(path, facecolor=fig.get_facecolor()); plt.close(fig)


def build_simple():
    paths = []
    for i, (t, lines, foot) in enumerate(SLIDE_DATA):
        pth = os.path.join(SLIDES, f"slide_{i + 1:02d}.png")
        slide_png(i, t, lines, foot, pth); paths.append(pth)
    side = 7.5 * inch
    story = [Image(p, width=side, height=side) for p in paths]
    story = [x for p in story for x in (p, PageBreak())]
    big = ParagraphStyle("bp", parent=st["p"], fontSize=11.5, leading=15.5, spaceAfter=7)
    hd = ParagraphStyle("bh", parent=st["h1"], fontSize=17, spaceAfter=8)
    story += [Paragraph("Instagram caption", hd),
              Paragraph("We spent weeks building a Polymarket bot the slow way: fake money first, then a paper wallet on "
                        "the real market, then a little real money. Here's the path and what we learned. Full guide on "
                        "our GitHub (Hype.bot/instructions). Not financial advice.", big),
              Paragraph("#polymarket #tradingbot #predictionmarkets #python #claudecode #ai #crypto #bitcoin "
                        "#buildinpublic #quant", big),
              Spacer(1, 10), Paragraph("Threads (7 posts)", hd)]
    thread = [
        "How we built a Polymarket bot, step by step. Fake money → paper wallet on the real market → small real money. No shortcuts. Here's the path 👇",
        "The idea: Polymarket asks \"Will BTC be UP in 15 minutes?\" Shares pay $1 or $0. If a share costs 40¢ but the true chance is 50%, you have an edge. Our bot estimates that chance from price and volatility.",
        "Step 1: paper trading. The bot bets pretend money at real prices. We ran dozens of versions at once and judged them only on new data, not backtests. Many great backtests lost live.",
        "Step 2: PolySimulator, a paper wallet on Polymarket's real order book. It answers: do my orders actually fill, in time? Lesson: copies that arrived 30s late mostly caught the losers.",
        "Step 3: real money, tiny. Hard loss cap. A kill switch. Size copied in proportion to the paper bot. And a watchdog that checks fills, not just \"is the program running\".",
        "We built it with Claude Code (AI coding agent). It wrote the bots, tests, replays and reports, and kept a memory of every decision. The rule: AI builds everything OFF, the human flips the money switch.",
        "Full free guide (technical + simple) on GitHub: Hype.bot → /instructions. Not financial advice. Check whether Polymarket is legal where you live.",
    ]
    story += [Paragraph(f"<b>{k + 1}/</b> {t.replace('👇', '').strip()}", big) for k, t in enumerate(thread)]

    out = os.path.join(HERE, SIMPLE)
    page = (side + 0.5 * inch + 14, side + 0.5 * inch + 14)
    SimpleDocTemplate(out, pagesize=page, leftMargin=0.25 * inch, rightMargin=0.25 * inch, topMargin=0.25 * inch,
                      bottomMargin=0.25 * inch, title="Polymarket Bot Guide - Simple",
                      author="Crypto.Quant.AI research").build(story)
    return out


if __name__ == "__main__":
    import shutil
    for f in (build_tech(), build_simple()):
        shutil.copy(f, os.path.join(ROOT, "reports", os.path.basename(f)))
        print("wrote", f)
