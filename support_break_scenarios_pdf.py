"""
Builds reports/Crypto_Quant_Report_2026-11-24_Support_Break_Scenarios.pdf from
the outputs of support_break_scenarios.py (run that first).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates
import matplotlib.ticker
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import support_break_scenarios as sbs

SUITE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(SUITE, "support_break_scenarios")
OUT_PDF = os.path.join(SUITE, "reports", "Crypto_Quant_Report_2026-11-24_Support_Break_Scenarios.pdf")
TITLE = "If Support Breaks: Scenarios, Levels and Fake Moves"
FOOT = "Support-break scenarios - Nov 24, 2026"

NAVY = colors.HexColor("#1f3a5f")
GREY = colors.HexColor("#6b7280")
ZEBRA = colors.HexColor("#f3f6fa")
C_SUP = "#2a6fdb"      # support zones (blue)
C_RES = "#d9622b"      # resistance zones (orange)
C_INK = "#374151"
C_MUTED = "#9ca3af"

S = json.load(open(os.path.join(D, "summary.json")))
EV = pd.read_csv(os.path.join(D, "break_events_bear.csv"))
FILT = pd.read_csv(os.path.join(D, "fake_filters.csv"))
LAD = pd.read_csv(os.path.join(D, "ladder.csv"))
RULES = pd.read_csv(os.path.join(D, "rule_summary.csv"))
TR = pd.read_csv(os.path.join(D, "rule_trades.csv"))
P18 = {c: pd.read_csv(os.path.join(D, f"path2018_{c}.csv"), parse_dates=["date"]) for c in ("BTC", "ETH")}

# ── curated zones (from levels.csv sources; see report text) ─────────────
ZONES = {
    "BTC": [
        # name, lo, hi, side, what is there
        ("R5", 71949, 72130, "res", "200-day average $72,130; Mar 2026 and Jun 2024 swing highs"),
        ("R4", 66508, 67253, "res", "Jun/Jul 2026 and Sep 2024 swing highs"),
        ("R3", 65257, 66134, "res", "key R $65,257; Nov 15 high $66,134 (closing above it ends the 2018 analog)"),
        ("R2", 63772, 64575, "res", "1w q95 $63,772; key R $63,922; 1w short-stop $64,123; Nov 23 fake-pump high $64,575"),
        ("R1", 61887, 62561, "res", "1d q95 $61,887; 1d short-stop $62,028; old Nov 8 support $62,400; key R $62,561"),
        ("S1", 57735, 59100, "sup", "key S $59,100 / $57,915; Jun 5, Jun 25 and Jul 1, 2026 swing lows; Nov 20 low $57,735"),
        ("S2", 55081, 56400, "sup", "Nov 21 wick low $55,081 (HL $55,170); 1d long-stop $56,134; Aug 2024 swing low; 1d q05 $56,400"),
        ("S3", 52140, 53550, "sup", "1w q05 $52,140; 1w long-stop $53,318; Jul/Sep 2024 swing lows $53,550 / $52,546"),
        ("S4", 49577, 50509, "sup", "Aug 5, 2024 crash low $49,577; -60% from the top $50,509"),
        ("S5", 43608, 44930, "sup", "1m long-stop $44,338; 1m q05 $44,930; 2018-path low $43,608 (raw)"),
        ("S6", 31568, 37882, "sup", "-70% from the top $37,882; -75% $31,568 (where the last three bears ended)"),
    ],
    "ETH": [
        ("R5", 2103, 2150, "res", "200-day average $2,116; Mar 2025 / Feb 2026 swing points"),
        ("R4", 1937, 1982, "res", "Jul/Aug 2026 swing highs; -60% from the top $1,982"),
        ("R3", 1800, 1865, "res", "1w q95 $1,841; key R $1,843; Nov 23 fake-pump high $1,843; 1w short-stop $1,865"),
        ("R2", 1717, 1771, "res", "key R $1,717 / $1,771; 1d short-stop $1,761; 1d q95 $1,766"),
        ("R1", 1662, 1690, "res", "key S $1,662 (lost today, now overhead); Apr 2025 swing high $1,690"),
        ("S1", 1536, 1580, "sup", "Nov 20 low $1,579; Nov 21 wick $1,536; Apr 2025 swing low $1,540; 1d long-stop $1,546"),
        ("S2", 1505, 1510, "sup", "2026 low $1,505 (Jun 6); key S $1,508; Jun 26 swing low"),
        ("S3", 1426, 1487, "sup", "1w q05 / long-stop $1,426; -70% from the top $1,487"),
        ("S4", 1312, 1386, "sup", "Apr 2025 low $1,386; 2018-path low $1,310 (vol-scaled)"),
        ("S5", 1095, 1239, "sup", "-75% from the top $1,239; 1m q05 $1,176; 2018-path low $1,106 (raw); 1m long-stop $1,095"),
    ],
}


def edge(z, px):
    """the edge of a zone price meets first"""
    return z[2] if z[2] < px else z[1]


# ── numbers ───────────────────────────────────────────────────────────────
DATA = {c: sbs.load(c) for c in ("BTC", "ETH")}
PX = {c: S[c]["price"] for c in ("BTC", "ETH")}
ODDS = {}
EXTRA = {"BTC": [55081, 57735, 66134, 53550, 62561, 61887, 56400, 65257], "ETH": [1536, 1580, 1662, 1690]}
for c in ("BTC", "ETH"):
    lv = [edge(z, PX[c]) for z in ZONES[c]] + EXTRA[c]
    o = sbs.touch_odds(DATA[c], PX[c], lv)
    ODDS[c] = o


def odd(c, level, h, col="p_touch"):
    o = ODDS[c]
    r = o[(o["horizon_days"] == h) & (np.isclose(o["level"], level))]
    return float(r[col].iloc[0]) if len(r) else np.nan


def q(c, h, k):
    o = ODDS[c]
    return float(o[(o["horizon_days"] == h) & (o["side"] == "quantiles")][k].iloc[0])


def m(x, ref=1000):
    if ref >= 1000 or x >= 1000:
        return f"${x:,.0f}"
    return f"${x:,.0f}" if x >= 100 else f"${x:,.2f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


# ── charts ────────────────────────────────────────────────────────────────
def mc(x):
    return m(x).replace("$", r"\$")


def level_chart(c, path):
    df = DATA[c].loc["2026-07-01":]
    px = PX[c]
    p18 = P18[c]
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=150)
    ax.vlines(df.index, df["low"], df["high"], color=C_MUTED, lw=0.8)
    ax.plot(df.index, df["close"], color=C_INK, lw=1.6, label="daily close")
    x_end = pd.Timestamp("2027-01-20")
    for name, lo, hi, side, _ in ZONES[c]:
        if hi < df["low"].min() * 0.78 or lo > df["high"].max() * 1.02:
            continue
        col = C_SUP if side == "sup" else C_RES
        ax.axhspan(lo, hi if hi > lo * 1.002 else lo * 1.002, color=col, alpha=0.16, lw=0)
        ax.text(x_end, (lo + hi) / 2, f" {name} {mc(lo)}" + (f"-{mc(hi)}" if hi > lo * 1.002 else ""),
                va="center", ha="left", fontsize=7.5, color=C_INK)
    fut = p18[p18["date"] >= pd.Timestamp("2026-11-20")]
    ax.plot(fut["date"], fut["raw"], color=C_INK, lw=1.4, ls=":", label="2018 path, raw")
    ax.plot(fut["date"], fut["vol_scaled"], color=C_INK, lw=1.4, ls="--", label="2018 path, vol-scaled")
    lo_i = fut["raw"].idxmin()
    ax.annotate(f"2018-path low {fut.loc[lo_i, 'date']:%b %d}: {mc(fut.loc[lo_i, 'raw'])} raw,\n"
                f"{mc(fut.loc[lo_i, 'vol_scaled'])} vol-scaled",
                (fut.loc[lo_i, "date"], fut.loc[lo_i, "raw"]), xytext=(-150, -4), textcoords="offset points",
                va="center", fontsize=7.5, color=C_INK, arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.8))
    # 1w and 1m ranges (zero-drift bootstrap)
    for h, xd in ((7, pd.Timestamp("2026-12-02")), (30, pd.Timestamp("2026-12-25"))):
        ax.vlines(xd, q(c, h, "q05"), q(c, h, "q95"), color=C_SUP, lw=6, alpha=0.30)
        ax.vlines(xd, q(c, h, "q25"), q(c, h, "q75"), color=C_SUP, lw=6, alpha=0.75)
        ax.plot([xd], [q(c, h, "q50")], "o", color="white", mec=C_INK, ms=5, zorder=5)
        ax.text(xd, q(c, h, "q95"), f"{'1 week' if h == 7 else '1 month'}\n90% range", ha="center",
                va="bottom", fontsize=7, color=C_INK)
    # fake moves
    for d_, txt, key in (("2026-11-21", "Nov 21 fake dump\n(wick, closed back up)", "low"),
                         ("2026-11-23", "Nov 23 fake pump\n(wick, closed back down)", "high")):
        t = pd.Timestamp(d_)
        if t in df.index:
            y = df.loc[t, key]
            ax.annotate(txt, (t, y), xytext=(-120, -30) if key == "low" else (-175, 6), textcoords="offset points",
                        fontsize=7.5, color=C_INK, arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.8))
    ax.axhline(px, color=C_INK, lw=0.6, alpha=0.5)
    ax.text(df.index[0], px, f" now {mc(px)}", va="bottom", fontsize=7.5, color=C_INK)
    ax.set_xlim(df.index[0], x_end + pd.Timedelta(days=24))
    lo_y = min(q(c, 30, "q05"), fut["raw"].min()) * 0.95
    ax.set_ylim(lo_y, df["high"].max() * 1.02)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(C_MUTED)
    ax.spines["bottom"].set_color(C_MUTED)
    ax.tick_params(colors="#4b5563", labelsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: mc(v)))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=3)
    ax.set_title(f"{c}: support (blue) and resistance (orange) zones, the 2018 path, and the 1-week / 1-month ranges",
                 fontsize=10, loc="left", color=C_INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fake_chart(path):
    rows = [("all breaks", "all"), ("volume >= 1.5x avg", "volume >= 1.5x 20d avg"), ("volume < 1.5x avg", "volume < 1.5x"),
            ("closed >= 2% through", "closed >= 2% through level"), ("closed < 2% through", "closed < 2% through")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.9), dpi=150, sharey=True)
    for ax, side, ttl in ((axes[0], "support", "Support breaks (fake dump = closed back above)"),
                          (axes[1], "resistance", "Resistance breaks (fake pump = closed back below)")):
        y = np.arange(len(rows))
        for j, (c, col, off) in enumerate((("BTC", C_SUP, -0.19), ("ETH", C_RES, 0.19))):
            f = FILT[(FILT["coin"] == c) & (FILT["side"] == side)].set_index("filter")
            v = [f.loc[k, "fake_pct"] for _, k in rows]
            n = [int(f.loc[k, "n"]) for _, k in rows]
            ax.barh(y + off, v, height=0.36, color=col, label=c)
            for yi, vi, ni in zip(y, v, n):
                ax.text(vi + 1.2, yi + off, f"{vi:.0f}% (n={ni})", va="center", fontsize=7, color=C_INK)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(ttl, fontsize=9, loc="left", color=C_INK)
        ax.set_xlabel("% of breaks that were fake", fontsize=8, color="#4b5563")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#4b5563", labelsize=8)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ── pdf helpers ───────────────────────────────────────────────────────────
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=21, leading=25,
                    textColor=NAVY, alignment=TA_LEFT, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=ss["Normal"], fontSize=8.5, textColor=GREY, spaceAfter=10)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=14, textColor=NAVY,
                    spaceBefore=10, spaceAfter=5, keepWithNext=1)
H3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-BoldOblique", fontSize=10.5,
                    textColor=NAVY, spaceBefore=6, spaceAfter=3, keepWithNext=1)
BODY = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9, leading=12.2, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=7.5, leading=9.5, textColor=GREY, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.4, leading=9, spaceAfter=0)
HCELL = ParagraphStyle("hcell", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=12) for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=9)


def table(rows, widths, zebra=True, bold_first_col=False):
    data = [[P(str(x), HCELL) for x in rows[0]]]
    for r in rows[1:]:
        data.append([P(str(x), CELL) for x in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        for i in range(1, len(data)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    t.setStyle(TableStyle(st))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(0.75 * inch, 0.5 * inch, FOOT)
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


def zone_table(c):
    px = PX[c]
    rows = [["Zone", "Range", "What sits there", "Touch 1 day", "Touch 1 week", "Touch 1 month",
             "Close through 1 week", "Close through 1 month"]]
    for name, lo, hi, side, what in ZONES[c]:
        e = edge((name, lo, hi), px)
        rng = m(lo) if hi <= lo * 1.002 else f"{m(lo)}-{m(hi)}"
        rows.append([f"<b>{name}</b>", rng, what, pct(odd(c, e, 1)), pct(odd(c, e, 7)), pct(odd(c, e, 30)),
                     pct(odd(c, e, 7, "p_any_close_beyond")), pct(odd(c, e, 30, "p_any_close_beyond"))])
    return table(rows, [0.38 * inch, 0.95 * inch, 2.75 * inch, 0.55 * inch, 0.48 * inch, 0.52 * inch,
                        0.75 * inch, 0.52 * inch])


def ev_stats(c, side):
    e = EV[(EV["coin"] == c) & (EV["side"] == side)]
    held = e[e["held3"]]
    fake = e[e["fake"]]
    return e, held, fake


# ── build ─────────────────────────────────────────────────────────────────
def build():
    level_chart("BTC", os.path.join(D, "chart_btc.png"))
    level_chart("ETH", os.path.join(D, "chart_eth.png"))
    fake_chart(os.path.join(D, "chart_fakes.png"))
    b, e = S["BTC"], S["ETH"]
    bs, es = b["support_bear"], e["support_bear"]
    br, er = b["resistance_bear"], e["resistance_bear"]
    p18b, p18e = P18["BTC"], P18["ETH"]

    def p18(c, d, col):
        r = P18[c][P18[c]["date"] == pd.Timestamp(d)]
        return float(r[col].iloc[0])

    fb = FILT[(FILT["coin"] == "BTC") & (FILT["side"] == "support")].set_index("filter")
    fbr = FILT[(FILT["coin"] == "BTC") & (FILT["side"] == "resistance")].set_index("filter")
    fe = FILT[(FILT["coin"] == "ETH") & (FILT["side"] == "support")].set_index("filter")
    ru = RULES[RULES["coin"] == "BTC+ETH"].set_index("rule")
    rb = RULES[RULES["coin"] == "BTC"].set_index("rule")
    re_ = RULES[RULES["coin"] == "ETH"].set_index("rule")
    tstat = TR.groupby("rule")["ret_pct"].agg(lambda x: x.mean() / (x.std() / np.sqrt(len(x))))

    # BTC after a held break of S1: apply the bear-market distribution to a ~-0.8% close below $57,735
    brk_close = 57735 * 0.992
    _, held_b, fake_b = ev_stats("BTC", "support")
    low30 = brk_close * (1 + held_b["max_favor30"].quantile([0.25, 0.5, 0.75]) / 100)
    end30 = brk_close * (1 + held_b["ret30"].quantile([0.25, 0.5, 0.75]) / 100)
    fake7 = brk_close * (1 + fake_b["ret7"].median() / 100)
    brk_e = 1536 * 0.992
    _, held_e, fake_e = ev_stats("ETH", "support")
    low30e = brk_e * (1 + held_e["max_favor30"].quantile([0.25, 0.5, 0.75]) / 100)

    st = []
    st.append(P(TITLE, H1))
    st.append(P(f"Quant research note &nbsp;|&nbsp; Nov 24, 2026 &nbsp;|&nbsp; BTC, ETH &nbsp;|&nbsp; 1-day, 1-week, "
                f"1-month &nbsp;|&nbsp; Prices to {S['as_of_utc']} UTC (BTC {m(PX['BTC'])}, ETH {m(PX['ETH'])})", SUB))
    st.append(P("Bottom line", H2))
    st.append(P("This note maps what happens if support breaks: where the next support sits, which broken level turns into "
                "resistance, how often breaks in a bear market turn out fake, and how far price usually travels on the "
                "1-day, 1-week and 1-month timeframes. Levels come from the bot's Nov 22 key-level rebuild, swing pivots "
                "on full daily history, and fresh quantile ladders. Probabilities come from a zero-drift bootstrap of the last "
                "365 days. Break statistics come from every swing-pivot break in BTC and ETH bear markets since 2011, "
                "defined as a close under the 200-day average and at least 40% below the high."))
    st.append(bullets([
        f"<b>BTC is sitting on its main support.</b> {m(PX['BTC'])} is inside S1, <b>$57,735-59,100</b>: seven levels "
        f"stack there (two key-level supports and the Jun-Jul 2026 lows). ETH ({m(PX['ETH'])}) has just lost its $1,662 key "
        f"support, so that level is now overhead resistance. ETH's next support is S1, $1,536-1,580.",
        "<b>The last five days printed one fake of each kind.</b> On <b>Nov 21</b>, BTC wicked to $55,081 ($55,170 on "
        "Hyperliquid) and closed at $60,078. ETH wicked to $1,536 and closed at $1,682. Those were fake dumps. On "
        "<b>Nov 23</b>, BTC spiked to $64,505 and closed at $61,209. ETH spiked to $1,843 and closed at $1,709. Those "
        "were fake pumps. Neither move closed through its level. A wick is not a break. Only the daily close counts.",
        f"<b>If S1 breaks on a daily close, the next stops are:</b> S2 $55,081-56,400, then S3 $52,140-53,550, then S4 "
        f"$49,577-50,509. Once broken, <b>S1 becomes resistance</b> at $57,735-59,100. In past bear markets, "
        f"{bs['held3_pct']:.0f}% of BTC support breaks held for three closes. Those that held were a median "
        f"{bs['ret30_med_held']:.1f}% lower 30 days later, with a median deepest drop of {bs['favor30_med_held']:.1f}%. From "
        f"a close just under S1, that puts the 30-day low around <b>{m(low30.iloc[1])}</b>. That is near the 2018 path's "
        f"vol-scaled low of {m(p18b['vol_scaled'].min())} on Dec 12.",
        f"<b>How to spot a fake.</b> BTC breaks that closed less than 2% through the level were fake "
        f"{fb.loc['closed < 2% through', 'fake_pct']:.0f}% of the time. Breaks that closed 2% or more through were fake "
        f"{fb.loc['closed >= 2% through level', 'fake_pct']:.0f}% of the time. On volume below 1.5x the 20-day "
        f"average, {fb.loc['volume < 1.5x', 'fake_pct']:.0f}% were fake, against "
        f"{fb.loc['volume >= 1.5x 20d avg', 'fake_pct']:.0f}% on heavier volume. A fake BTC dump was followed by a "
        f"median +{bs['ret7_med_fake']:.1f}% over 7 days.",
        f"<b>Upside path:</b> reclaim R1 $61,887-62,561, then R2 $63,772-64,575, then R3 $65,257-66,134. "
        f"<b>A daily close above $66,134 ends the 2018 analog.</b> In past bear markets, BTC resistance breaks were fake "
        f"{br['fake_pct']:.0f}% of the time. The fake ones gave back a median {br['ret30_med_fake']:.1f}% over 30 days.",
        f"<b>Odds at zero drift.</b> Over the next week, BTC has a {pct(odd('BTC', 57735, 7, 'p_any_close_beyond'))} chance "
        f"of at least one daily close below $57,735. It has a {pct(odd('BTC', 55081, 7))} chance of touching $55,081, "
        f"{pct(odd('BTC', 61887, 7))} of touching $61,887, and {pct(odd('BTC', 66134, 7, 'p_any_close_beyond'))} of closing "
        f"above $66,134. Over a month, it has a {pct(odd('BTC', 53550, 30))} chance of touching S3 and "
        f"{pct(odd('BTC', 65257, 30))} of touching R3. S1 sits 2% below price, so breaking it takes no trend at all. That "
        f"is why the fake filters above matter.",
        f"<b>The 2018 analog: the shape fits, the size doesn't.</b> Path correlation is still 0.93 at day 21. But by day 21, "
        f"2018 was down 41.5% from election day, against 22.8% now. The 2018 path puts BTC at "
        f"{m(p18('BTC', '2026-11-24', 'raw'))} raw ({m(p18('BTC', '2026-11-24', 'vol_scaled'))} vol-scaled) today, "
        f"while BTC trades $5-7k higher. 2018's second leg down hasn't happened. The Nov 21 wick was the closest it came.",
        f"<b>Trading the break, net of costs.</b> Shorting the first daily close below support, with the stop 2% above "
        f"the level, made {ru.loc['A short the first close below support', 'avg_ret']:+.1f}% a trade on average over "
        f"{int(ru.loc['A short the first close below support', 'n'])} bear-market breaks (t = "
        f"{tstat['A short the first close below support']:.1f}). The textbook trade, shorting the retest of broken "
        f"support, made only {ru.loc['C short the retest of broken support', 'avg_ret']:+.1f}% and was stopped out "
        f"{ru.loc['C short the retest of broken support', 'stop_pct']:.0f}% of the time. Buying a BTC fake dump won "
        f"{rb.loc['D buy the fake dump (close back above)', 'win_pct']:.0f}% of the time (n = "
        f"{int(rb.loc['D buy the fake dump (close back above)', 'n'])}). All of these are small, in-sample results.",
        "The bot has been halted since the Nov 21 withdrawal. Nothing in this note is being traded automatically.",
    ]))

    st.append(PageBreak())
    st.append(P("1. Where things stand", H2))
    rows = [["", "Price now", "Last close (Nov 24)", "50-day avg", "200-day avg", "From the top", "Daily vol (60d)",
             "2026 low"]]
    for c in ("BTC", "ETH"):
        x = S[c]
        rows.append([f"<b>{c}</b>", m(x["price"]), m(x["last_close"]), m(x["ma50"]), m(x["ma200"]),
                     f"{100 * x['dd_from_ath']:.0f}% (top {m(x['ath'])}, {pd.Timestamp(x['ath_date']):%b %d, %Y})",
                     pct(x["vol_daily_60d"], 1), f"{m(x['low_2026'])} ({pd.Timestamp(x['low_2026_date']):%b %d})"])
    st.append(table(rows, [0.45 * inch, 0.7 * inch, 0.85 * inch, 0.7 * inch, 0.75 * inch, 1.75 * inch, 0.65 * inch,
                           1.05 * inch]))
    st.append(P("Bitstamp daily bars (UTC), which carry the full history the break study needs. The bot trades "
                "Hyperliquid, where closes differ by about $50-150: the Nov 21 wick low was $55,170 there, and the Nov 24 "
                "close was $59,795. Price now is the Hyperliquid mid.", CAP))
    d5 = DATA["BTC"].loc["2026-11-18":"2026-11-24"]
    e5 = DATA["ETH"].loc["2026-11-18":"2026-11-24"]
    rows = [["Day", "BTC high", "BTC low", "BTC close", "ETH high", "ETH low", "ETH close", "What it was"]]
    notes = {"2026-11-19": "1st close under the Nov 8 support $62,400 (confirmed on the 3rd close, Nov 21)",
             "2026-11-20": "-7% intraday, closed inside S1",
             "2026-11-21": "<b>Fake dump</b>: BTC -6% intraday through S1, closed back above",
             "2026-11-22": "Recovery close",
             "2026-11-23": "<b>Fake pump</b>: BTC +5% intraday into R2, closed flat",
             "2026-11-24": "Back to the top of S1"}
    for t in d5.index:
        k = t.strftime("%Y-%m-%d")
        rows.append([f"{t:%a %b %d}", m(d5.loc[t, 'high']), m(d5.loc[t, 'low']), m(d5.loc[t, 'close']),
                     m(e5.loc[t, 'high']), m(e5.loc[t, 'low']), m(e5.loc[t, 'close']), notes.get(k, "")])
    st.append(table(rows, [0.75 * inch, 0.6 * inch, 0.6 * inch, 0.65 * inch, 0.55 * inch, 0.55 * inch, 0.6 * inch,
                           2.7 * inch]))
    st.append(P(f"Both regimes are bearish. BTC is {100 * (1 - b['last_close'] / b['ma200']):.0f}% under its 200-day "
                f"average and {100 * (1 - b['last_close'] / b['ma50']):.0f}% under its 50-day. ETH is "
                f"{100 * (1 - e['last_close'] / e['ma200']):.0f}% under its 200-day. In this regime the level map does most of the work. The trend tells you which side "
                "breaks are more likely to stick (support breaks), and the levels tell you where."))

    st.append(P("2. BTC: the level map", H2))
    st.append(Image(os.path.join(D, "chart_btc.png"), width=7.0 * inch, height=7.0 * 5.4 / 10.2 * inch))
    st.append(P("Grey bars: daily high-low. Dotted and dashed: BTC's 2018 post-midterm path from day 17 (Nov 20), raw "
                f"and scaled to today's volatility (x{p18b['vol_scale'].iloc[0]:.2f}). Blue bars: 1-week and 1-month "
                "ranges from the zero-drift bootstrap (light 5-95%, dark 25-75%, dot median).", CAP))
    st.append(KeepTogether([zone_table("BTC"),
                            P("Touch: the odds that the intraday high or low reaches the near edge of the zone. Daily close "
                              "through: the odds of at least one daily close beyond that edge. Both come from a stationary "
                              "block bootstrap of BTC's last 365 daily bars (block 5, 20,000 paths) with the drift removed, so "
                              "the odds measure how far price usually moves, not which way.", CAP)]))

    st.append(P("3. BTC: the scenario map - if this breaks, that's next", H2))
    st.append(P("Read each row as a rule. A break counts when the <b>daily close</b> (00:00 UTC) goes through the level. It "
                "is <b>confirmed</b> on the third close through, the same rule the bot's key-level log uses. It is "
                "<b>fake</b> if one of the next two closes comes back. Once a level breaks it changes sides: broken "
                "support becomes the first resistance, and a broken resistance becomes the first support."))
    rows = [["Step", "Break trigger (daily close)", "Confirmed", "Next support / target", "Broken level becomes",
             "Fake if", "2018-path timing"],
            ["<b>D1</b>", "below <b>$57,735</b> (S1)", "3rd close below", "S2 $55,081-56,400, then S3",
             "resistance $57,735-59,100", "close back above $59,100 within 2 days",
             f"~{m(p18('BTC', '2026-11-27', 'vol_scaled'))} by Nov 27 (vol-scaled)"],
            ["<b>D2</b>", "below <b>$55,081</b> (S2, Nov 21 wick)", "3rd close below", "S3 $52,140-53,550",
             "resistance $55,081-56,400", "close back above $56,400",
             f"{m(p18('BTC', '2026-12-03', 'vol_scaled'))} Dec 3 (vol-scaled)"],
            ["<b>D3</b>", "below <b>$52,140</b> (S3)", "3rd close below", "S4 $49,577-50,509",
             "resistance $52,140-53,550", "close back above $53,550",
             f"{m(p18('BTC', '2026-12-09', 'vol_scaled'))} Dec 9, FOMC (vol-scaled)"],
            ["<b>D4</b>", "below <b>$49,577</b> (S4)", "3rd close below", "S5 $43,608-44,930 (2018 raw low)",
             "resistance $49,577-50,509", "close back above $50,509",
             f"{m(p18b['raw'].min())} Dec 12 (raw)"],
            ["<b>D5</b>", "below <b>$43,608</b> (S5)", "3rd close below", "S6 $37,882, then $31,568 (-75%)",
             "resistance $43,608-44,930", "close back above $44,930", "beyond 2018 (a full-depth bear)"],
            ["<b>U1</b>", "above <b>$62,561</b> (R1)", "3rd close above", "R2 $63,772-64,575",
             "support $61,887-62,561", "close back below $61,887", "2018 path never got here"],
            ["<b>U2</b>", "above <b>$64,575</b> (R2)", "3rd close above", "R3 $65,257-66,134",
             "support $63,772-64,575", "close back below $63,772", "-"],
            ["<b>U3</b>", "above <b>$66,134</b> (R3)", "3rd close above", "R4 $66,508-67,253, then R5 $72,130 (200d)",
             "support $65,257-66,134", "close back below $65,257", "<b>2018 analog off</b>; 2022 path in play"]]
    st.append(table(rows, [0.38 * inch, 1.2 * inch, 0.72 * inch, 1.35 * inch, 1.2 * inch, 1.2 * inch, 1.15 * inch]))
    st.append(P("Targets are the next zone, not a forecast. The 2018 column shows where 2018's path would be on the "
                "same day count. Use it as a timing check: a breakdown that runs well ahead of or behind it is following "
                "a different script.", CAP))
    st.append(P("What a confirmed D1 break has looked like before", H3))
    st.append(P(f"Applying BTC's {int(bs['n_held'])} held bear-market support breaks to a close just under S1 "
                f"(about {m(brk_close)}): the 30-day low has ranged {m(low30.iloc[2])} to {m(low30.iloc[0])} "
                f"(25th-75th percentile, median {m(low30.iloc[1])}), and the close 30 days later {m(end30.iloc[0])} to "
                f"{m(end30.iloc[2])} (median {m(end30.iloc[1])}). The median low lands just under S4, next to "
                f"the 2018 path's vol-scaled low. The median 30-day close lands back in S3: held breaks usually bounced "
                f"off their low before the month was out. The lower quartile is wide because some breaks kept falling "
                f"all month. If the break is fake instead, the median fake recovered "
                f"{bs['ret7_med_fake']:+.1f}% in 7 days, which would put BTC back around {m(fake7)}, just under R1. "
                f"That is the Nov 21 pattern."))
    st.append(P("Broken support as resistance: less reliable than the textbook says", H3))
    st.append(P(f"After a held BTC support break in a bear market, price came back to test the broken level from below "
                f"within 30 days {bs['retest30_pct']:.0f}% of the time (median day {bs['retest_day_med']:.0f}). On those "
                f"retests the old support turned price away {bs['rejected_pct_of_retests']:.0f}% of the time. When it "
                f"did, the next 10 days ran a median {bs['after_retest_ret10_med_rejected']:.1f}%. The rest of the time "
                f"price reclaimed the level with three closes above. For ETH the rejection rate was only "
                f"{es['rejected_pct_of_retests']:.0f}%. So a retest of broken S1 is a decision point, not an automatic "
                f"short. Section 8 prices this out."))

    st.append(P("4. Fake pumps and fake dumps: what history says", H2))
    st.append(Image(os.path.join(D, "chart_fakes.png"), width=7.0 * inch, height=7.0 * 2.9 / 10.2 * inch))
    st.append(P("Each break is the first daily close through an unbroken swing pivot (5 bars each side, formed 10-180 days "
                "earlier) in a bear market. Fake = one of the next two closes back on the original side. BTC since 2011, "
                "ETH since 2017. Bitstamp daily bars.", CAP))
    rows = [["", "Breaks", "Fake", "Held 3 closes", "7d after (held)", "30d after (held)", "30d after (fake)",
             "Deepest move in 30d (held)", "Day-0 volume, fake vs held", "Close through, fake vs held"]]
    for c, side, x in (("BTC", "support", bs), ("ETH", "support", es), ("BTC", "resistance", br), ("ETH", "resistance", er)):
        rows.append([f"<b>{c} {side}</b>", x["n"], f"{x['fake_pct']:.0f}%", f"{x['held3_pct']:.0f}%",
                     f"{x['ret7_med_held']:+.1f}%", f"{x['ret30_med_held']:+.1f}%", f"{x['ret30_med_fake']:+.1f}%",
                     f"{x['favor30_med_held']:+.1f}%", f"{x['vol_ratio_med_fake']:.1f}x vs {x['vol_ratio_med_held']:.1f}x",
                     f"{x['depth_pct_med_fake']:.1f}% vs {x['depth_pct_med_held']:.1f}%"])
    st.append(table(rows, [0.95 * inch, 0.45 * inch, 0.4 * inch, 0.55 * inch, 0.6 * inch, 0.65 * inch, 0.65 * inch,
                           0.8 * inch, 0.85 * inch, 0.8 * inch]))
    st.append(P("Medians. Volume is the break day's volume over its prior 20-day average. Close through is how far past the "
                "level the break-day close landed.", CAP))
    st.append(P("Three rules come out of this.", BODY))
    st.append(bullets([
        "<b>Depth and volume separate real breaks from fakes; where the close lands in the bar doesn't.</b> Real "
        "BTC breaks closed about 3% past the level on about 2.3x normal volume. Fakes closed about 1% past it on "
        "about 1.4x. A close in the bottom quarter of the day's range made no difference (BTC 37.5% fake, "
        "against 36.4% otherwise).",
        f"<b>Support breaks stick more often than resistance breaks.</b> In bear markets, BTC support breaks "
        f"held {bs['held3_pct']:.0f}% of the time and ETH's {es['held3_pct']:.0f}%. Resistance breaks held "
        f"{br['held3_pct']:.0f}% and {er['held3_pct']:.0f}%. Fake pumps were expensive: a fake BTC upside break was "
        f"{br['ret30_med_fake']:+.1f}% 30 days later.",
        f"<b>ETH fakes less than BTC on the way down.</b> Only {es['fake_pct']:.0f}% of ETH bear-market support breaks "
        f"were fake, against {bs['fake_pct']:.0f}% for BTC. When both break together, ETH's break is the "
        "more reliable signal.",
    ]))
    st.append(P("The 2026 record at these exact levels", H3))
    y26 = EV[(EV["date"] >= "2026-01-01")].sort_values("date")
    rows = [["Date", "Coin", "Side", "Level", "Close", "Result", "7d after", "30d after"]]
    for _, r in y26.iterrows():
        rows.append([r["date"], r["coin"], r["side"], m(r["level"]), m(r["close"]),
                     "<b>fake</b>" if r["fake"] else "held", f"{r['ret7']:+.1f}%", f"{r['ret30']:+.1f}%"])
    st.append(table(rows, [0.85 * inch, 0.45 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch, 0.6 * inch, 0.65 * inch,
                           0.7 * inch]))
    st.append(P("BTC's $59,100 line, the top of today's S1, already failed once. On Jun 30 it closed under it at $58,526 "
                "and that was a fake dump: +8.2% in 7 days and +10.6% in 30. The Jun 25 break of $59,930 was fake too. S1 "
                "has two fakes on record this year and no real break. Events after Oct 25 are left out because they "
                "don't have 30 days of follow-through yet.", CAP))

    st.append(PageBreak())
    st.append(P("5. The 1-day, 1-week and 1-month ranges", H2))
    st.append(P("Two methods, shown side by side. The <b>quantile ladder</b> is the bot's own quantile_ladder.py, run "
                "fresh: past forward returns applied to today's price. The 1-day row uses the bot's fitted next-day "
                "model, the 1-week row the last 365 days, and the 1-month row full history. The <b>bootstrap</b> is the "
                "zero-drift resample used for the touch odds. Use the 1-day band to place entries and stops, the 1-week "
                "band for targets, and the 1-month band for which scenario rows are in reach."))
    rows = [["Coin", "Horizon", "Method", "5%", "10%", "Median", "90%", "95%", "Long stop (dip q10)",
             "Short stop (spike q90)"]]
    for c in ("BTC", "ETH"):
        for hz, h in (("1 day", 1), ("1 week", 7), ("1 month", 30)):
            r = LAD[(LAD["asset"] == c) & (LAD["horizon"] == hz)].iloc[0]
            if hz == "1 day" and not np.isnan(r.get("model_q05_price", np.nan)):
                vals = [r[f"model_q{k}_price"] for k in ("05", "10", "50", "90", "95")]
                meth = "ladder (model)"
            else:
                vals = [r[f"q{k}_price"] for k in ("05", "10", "50", "90", "95")]
                meth = "ladder"
            rows.append([f"<b>{c}</b>", hz, meth] + [m(v) for v in vals] +
                        [m(r["long_stop_beyond_dip_q10"]), m(r["short_stop_beyond_spike_q90"])])
            rows.append(["", "", "bootstrap"] + [m(q(c, h, k)) for k in ("q05", "q10", "q50", "q90", "q95")] +
                        [m(q(c, h, "dip_q10")), m(q(c, h, "spike_q90"))])
    st.append(table(rows, [0.4 * inch, 0.55 * inch, 0.8 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch,
                           0.6 * inch, 0.85 * inch, 0.85 * inch]))
    st.append(P("Long stop: the price above which 90% of past dips over the horizon stayed. Short stop: the price below "
                "which 90% of spikes stayed. Ladder 1-month bands use full history (2011 for BTC), which includes "
                "bull years, so they run wider and higher than the bootstrap.", CAP))
    st.append(P("How the timeframes line up with the zones", H3))
    st.append(bullets([
        f"<b>1 day:</b> BTC's 1-day band (model {m(LAD[(LAD.asset == 'BTC') & (LAD.horizon == '1 day')]['model_q05_price'].iloc[0])}"
        f"-{m(LAD[(LAD.asset == 'BTC') & (LAD.horizon == '1 day')]['model_q95_price'].iloc[0])}) spans S1 and reaches R1. "
        f"A break of S1 is a normal day. Reaching S2 in one day is about a {pct(odd('BTC', 56400, 1))} day "
        f"($56,134 is the 1-day long-stop). Nov 20-21 was one.",
        f"<b>1 week:</b> the 90% range ({m(q('BTC', 7, 'q05'))}-{m(q('BTC', 7, 'q95'))}) runs from S3 to R2/R3. "
        f"S2 and R1 are the realistic weekly targets on each side ({pct(odd('BTC', 56400, 7))} and "
        f"{pct(odd('BTC', 61887, 7))} touch odds).",
        f"<b>1 month:</b> the 90% range ({m(q('BTC', 30, 'q05'))}-{m(q('BTC', 30, 'q95'))}) reaches S4 on the way "
        f"down and the 200-day average on the way up. The 2018 raw low ({m(p18b['raw'].min())}) sits below the "
        f"bootstrap's 5% line. Hitting it within a month would take a move bigger than anything in the last year's "
        f"volatility.",
    ]))

    st.append(P("6. ETH: level map and scenarios", H2))
    st.append(Image(os.path.join(D, "chart_eth.png"), width=7.0 * inch, height=7.0 * 5.4 / 10.2 * inch))
    st.append(KeepTogether([zone_table("ETH"), P("Same method as BTC's table.", CAP)]))
    rows = [["Step", "Break trigger (daily close)", "Next support / target", "Broken level becomes", "Fake if",
             "2018-path timing"],
            ["<b>D1</b>", "below <b>$1,536</b> (S1)", "S2 $1,505-1,510 (2026 low), then S3", "resistance $1,536-1,580",
             "close back above $1,580", f"~{m(p18('ETH', '2026-11-30', 'vol_scaled'))} Nov 30 (vol-scaled)"],
            ["<b>D2</b>", "below <b>$1,505</b> (S2)", "S3 $1,426-1,487", "resistance $1,505-1,510",
             "close back above $1,536", f"{m(p18('ETH', '2026-12-03', 'vol_scaled'))} Dec 3 (vol-scaled)"],
            ["<b>D3</b>", "below <b>$1,426</b> (S3)", "S4 $1,312-1,386", "resistance $1,426-1,487",
             "close back above $1,487", f"{m(p18e['vol_scaled'].min())} Dec 11 (vol-scaled low)"],
            ["<b>D4</b>", "below <b>$1,312</b> (S4)", "S5 $1,095-1,239", "resistance $1,312-1,386",
             "close back above $1,386", f"{m(p18e['raw'].min())} Dec 11 (raw low)"],
            ["<b>U1</b>", "above <b>$1,690</b> (R1)", "R2 $1,717-1,771", "support $1,662-1,690",
             "close back below $1,662", "-"],
            ["<b>U2</b>", "above <b>$1,771</b> (R2)", "R3 $1,800-1,865", "support $1,717-1,771",
             "close back below $1,717", "-"],
            ["<b>U3</b>", "above <b>$1,865</b> (R3)", "R4 $1,937-1,982, then R5 $2,116 (200d)", "support $1,800-1,865",
             "close back below $1,800", "breaks ETH's 2018 analog"]]
    st.append(table(rows, [0.38 * inch, 1.3 * inch, 1.6 * inch, 1.25 * inch, 1.25 * inch, 1.42 * inch]))
    st.append(P(f"A confirmed ETH D1 break, run through ETH's {int(es['n_held'])} held bear-market support breaks: "
                f"30-day low {m(low30e.iloc[2])} to {m(low30e.iloc[0])} (25th-75th percentile, median {m(low30e.iloc[1])}). "
                f"The median lands in S5, below the 2018 vol-scaled low: ETH's held breaks ran deep. ETH's fake rate on "
                f"support breaks is low ({es['fake_pct']:.0f}%), and even low-volume ETH breaks were fake only "
                f"{fe.loc['volume < 1.5x', 'fake_pct']:.0f}% of the time. "
                "An ETH close under $1,536 deserves more respect than a BTC close under $57,735.", BODY))

    st.append(P("7. The 2018 path: checkpoints", H2))
    st.append(P("BTC's and ETH's 2018 post-midterm moves, continued from day 17 (Nov 20, 2026 close). Raw uses 2018's "
                f"moves as they were. Vol-scaled shrinks them by today's 60-day volatility over 2018's (BTC "
                f"x{p18b['vol_scale'].iloc[0]:.2f}, ETH x{p18e['vol_scale'].iloc[0]:.2f}). If 2018 is replaying, price "
                "should be near the vol-scaled column on these dates."))
    rows = [["Date", "Day", "BTC 2018 raw", "BTC vol-scaled", "BTC actual", "ETH 2018 raw", "ETH vol-scaled", "ETH actual",
             "Event"]]
    ev_d = {"2026-11-20": "day 17, start", "2026-11-24": "today", "2026-12-04": "jobs report",
            "2026-12-09": "FOMC", "2026-12-10": "CPI", "2026-12-12": "2018-path low", "2026-12-15": "PPI",
            "2026-12-31": "year end", "2027-01-09": ""}
    for d in ["2026-11-20", "2026-11-21", "2026-11-24", "2026-11-27", "2026-11-30", "2026-12-03", "2026-12-06",
              "2026-12-09", "2026-12-12", "2026-12-15", "2026-12-20", "2026-12-31", "2027-01-09"]:
        rb_, re2 = p18b[p18b["date"] == d].iloc[0], p18e[p18e["date"] == d].iloc[0]
        rows.append([f"{pd.Timestamp(d):%b %d}", int(rb_["day"]), m(rb_["raw"]), m(rb_["vol_scaled"]),
                     m(rb_["actual"]) if not np.isnan(rb_["actual"]) else "", m(re2["raw"]), m(re2["vol_scaled"]),
                     m(re2["actual"]) if not np.isnan(re2["actual"]) else "", ev_d.get(d, "")])
    st.append(table(rows, [0.55 * inch, 0.35 * inch, 0.8 * inch, 0.85 * inch, 0.75 * inch, 0.75 * inch, 0.8 * inch,
                           0.7 * inch, 0.95 * inch]))
    st.append(P("Bitstamp closes. Day = days since the Nov 3 election (Nov 6 in 2018).", CAP))
    st.append(P(f"<b>Status:</b> 2018 fell another 12% on day 18. 2026 tried the same thing on Nov 21 (day 18) with the "
                f"wick to $55,081, then closed up. Since then BTC has run {m(S['BTC']['last_close'] - p18('BTC', '2026-11-24', 'vol_scaled'))} "
                f"above even the vol-scaled path. The path correlation (0.93) mostly says both years fell after the "
                f"election. On size, 2026 is tracking about halfway between 2018 and 2022. For 2018 to be back on track, "
                f"BTC needs a confirmed D1-D2 break that reaches the low $50,000s by Dec 3-9. A daily close above $66,134 "
                f"rules it out."))

    st.append(P("8. Financial analysis: what trading the break has paid", H2))
    st.append(P("Each rule was run on the same bear-market events as Section 4, with daily bars, 0.10% round-trip costs, "
                "and the stop checked before the target whenever both fall on the same day. That last choice is "
                "conservative. Returns are per trade, unlevered."))
    rows = [["Rule", "Entry", "Stop", "Exit", "Trades", "Win", "Avg", "Median", "Stopped", "Profit factor", "t"]]
    spec = {"A short the first close below support": ("1st close below", "level +2%", "-10% or 30d"),
            "B short after 3 closes below": ("3rd close below", "level +2%", "-10% or 30d"),
            "C short the retest of broken support": ("touch of level -0.5%", "level +3%", "-10% or 30d"),
            "D buy the fake dump (close back above)": ("close back above", "break low -1%", "+8% or 14d"),
            "E buy the first close above resistance": ("1st close above", "level -2%", "+10% or 30d"),
            "F short the fake pump (close back below)": ("close back below", "spike high +1%", "-8% or 14d")}
    for rule, (en, sp, ex) in spec.items():
        r = ru.loc[rule]
        rows.append([f"<b>{rule[0]}</b> {rule[2:]}", en, sp, ex, int(r["n"]), f"{r['win_pct']:.0f}%",
                     f"{r['avg_ret']:+.1f}%", f"{r['med_ret']:+.1f}%", f"{r['stop_pct']:.0f}%",
                     f"{r['profit_factor']:.2f}", f"{tstat[rule]:.1f}"])
    st.append(table(rows, [1.75 * inch, 0.85 * inch, 0.7 * inch, 0.7 * inch, 0.45 * inch, 0.4 * inch, 0.45 * inch,
                           0.5 * inch, 0.5 * inch, 0.5 * inch, 0.3 * inch]))
    rows = [["Rule", "BTC trades", "BTC avg", "BTC win", "ETH trades", "ETH avg", "ETH win"]]
    for rule in spec:
        x, y = rb.loc[rule], re_.loc[rule]
        rows.append([f"<b>{rule[0]}</b> {rule[2:]}", int(x["n"]), f"{x['avg_ret']:+.1f}%", f"{x['win_pct']:.0f}%",
                     int(y["n"]), f"{y['avg_ret']:+.1f}%", f"{y['win_pct']:.0f}%"])
    st.append(table(rows, [2.6 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch]))
    st.append(P("BTC since 2011, ETH since 2017, bear-market days only. t = average / standard error. 2 or more is "
                "the usual bar, and only A and B clear it. A, B, D and E were positive in both halves of the sample "
                "(2011-19 and 2020-26). C and F were near zero in at least one half.", CAP))
    st.append(P("What this means for the current setup", H3))
    a = ru.loc["A short the first close below support"]
    stop_a = 57735 * 1.02
    stopA = TR[(TR["rule"] == "A short the first close below support") & (TR["exit"] == "stop")]["ret_pct"].mean()
    st.append(bullets([
        f"<b>Shorting a BTC close under S1 (rule A)</b> means an entry near {m(brk_close)}, a stop at {m(stop_a)} "
        f"({100 * (stop_a / brk_close - 1):.1f}% risk) and a target near {m(brk_close * 0.9)} (S3/S4). Over all "
        f"bear-market breaks it won {a['win_pct']:.0f}% and averaged {a['avg_ret']:+.1f}%. The edge comes from the "
        f"size of the winners: target hits made +9.9% and stop-outs lost {stopA:.1f}% on average (gaps past the "
        f"stop included). Risking 1% of equity at that stop means a position of about "
        f"{1 / (stop_a / brk_close - 1):.0f}% of equity. On BTC alone the average drops to "
        f"{rb.loc['A short the first close below support', 'avg_ret']:+.1f}% and the win rate to "
        f"{rb.loc['A short the first close below support', 'win_pct']:.0f}%. BTC fakes more.",
        f"<b>Waiting for three closes (rule B)</b> filters out fakes and raised the win rate to "
        f"{ru.loc['B short after 3 closes below', 'win_pct']:.0f}%. The cost is the entry: it comes later, so the "
        f"stop is further away (average risk {ru.loc['B short after 3 closes below', 'avg_risk']:.0f}%, against "
        f"{a['avg_risk']:.0f}%), and return per unit of risk falls. Use it at half size, or with a tighter stop "
        f"above the 3rd close's high.",
        f"<b>Shorting the retest (rule C) is the weakest rule</b> despite being the textbook play: "
        f"{ru.loc['C short the retest of broken support', 'avg_ret']:+.1f}% average and stopped out "
        f"{ru.loc['C short the retest of broken support', 'stop_pct']:.0f}% of the time. Broken support was "
        f"reclaimed more often than it held as resistance (Section 3).",
        f"<b>The Nov 21 trade was rule D:</b> buy the close back above the broken level, with the stop under the wick. "
        f"On BTC it won {rb.loc['D buy the fake dump (close back above)', 'win_pct']:.0f}% and averaged "
        f"{rb.loc['D buy the fake dump (close back above)', 'avg_ret']:+.1f}% (n = "
        f"{int(rb.loc['D buy the fake dump (close back above)', 'n'])}). On ETH it lost "
        f"({re_.loc['D buy the fake dump (close back above)', 'avg_ret']:+.1f}%, n = "
        f"{int(re_.loc['D buy the fake dump (close back above)', 'n'])}). The stop is wide: under the Nov 21 wick it "
        f"is about {m(55081 * 0.99)}, about 8% below today's price.",
        "<b>Upside breaks (rule E) won only 41% of the time</b>, but a held break ran far (median best +23% in 30 "
        "days). Fading a fake pump (rule F) was weak on BTC and strong on ETH, but each sample is under 10 trades.",
        "<b>Scenario weights for the month, from the bootstrap:</b> "
        f"{pct(odd('BTC', 55081, 30, 'p_close_beyond'))} chance BTC closes the month below S2, "
        f"{pct(odd('BTC', 62561, 30, 'p_close_beyond'))} above R1, and the rest in between. Those numbers come from "
        "volatility alone, not direction. The regime (bearish), the 2018 shape, and support breaks sticking more "
        "often than resistance breaks all lean to the downside rows. The Nov 21 fake dump and the gap to the 2018 "
        "path lean the other way. That's why the rules above trade the close, not a prediction.",
    ]))

    st.append(P("9. How much to trust this", H2))
    st.append(bullets([
        f"Small samples: {bs['n']} BTC and {es['n']} ETH bear-market support breaks, and fewer resistance breaks. "
        "BTC and ETH often break on the same days, so the pooled counts overstate how many independent events there are.",
        "Everything here is in-sample. The rule parameters (2% / 3% stops, 10% / 8% targets, 3-close confirmation) "
        "match the bot's existing conventions and were not tuned. They also weren't tested out of sample.",
        "Pivots (5 bars each side) and the bear-market filter (below the 200-day average and 40%+ off the top) are "
        "one definition. Other definitions will move the fake rates by several points.",
        "The bootstrap assumes the next month looks like the last year with the drift removed. Event days "
        "(jobs Dec 4, FOMC Dec 9, CPI Dec 10) can move price further than that.",
        "The 2018 analog rests on one year. It is a timing reference, not a forecast.",
    ]))
    st.append(P("Data and code: support_break_scenarios.py (analysis) and support_break_scenarios_pdf.py (this "
                "report). Outputs are in support_break_scenarios/: levels, touch odds, break events, fake filters, "
                "rule trades and the 2018 paths.", CAP))

    doc = SimpleDocTemplate(OUT_PDF, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch, title=f"{TITLE} - Nov 24, 2026",
                            author="Crypto.Quant.AI research")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    build()
