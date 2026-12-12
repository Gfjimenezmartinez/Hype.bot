# Instructions: build your own Polymarket bot

How we went from an idea to a bot that places real bets on Polymarket, in three stages:

**paper trading → PolySimulator (paper wallet on the real order book) → Polymarket with real money (small)**

## The two reports (PDF)

| PDF | For whom |
|---|---|
| [Technical guide](Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Technical.pdf) | Builders who write code: architecture, pricing model with code, copier design, safety switches, operations, how we used Claude Code, checklist. |
| [Simple guide](Crypto_Quant_Report_2026-12-12_Polymarket_Bot_Guide_Simple.pdf) | Everyone else: 9 square slides ready for an Instagram carousel, plus the caption and a 7-post Threads thread. |

The slides are also in [simple_slides/](simple_slides/) as PNGs, ready to upload to Instagram.
Markdown versions: [technical_guide.md](technical_guide.md), [simple_guide.md](simple_guide.md).
Rebuild the PDFs with `python instructions/build_guides_pdf.py`.

Not financial advice. Prediction markets can lose you money, and they are not legal everywhere:
check which Polymarket (international or the US exchange) you are allowed to use where you live.
