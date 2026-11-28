# Copy-trader selection, 2026-11-28 (bots b34–b43)

Goal (user): copy the 10 best Hyperliquid traders and vaults, each on its own $10k paper book, so the lab
measures what copying them actually earns after lag and fees, and the per-bot ML learns from their trades.

Hyperliquid is on-chain, so every account's positions, fills and P&L history are public through the info API.
Raw leaderboard ROE is a poor ranking: the top of it is mostly small accounts that got lucky with high leverage,
and November 2026 was a crash month (eight red BTC weeks), so a +100–700% month mostly means "was short".
The screen therefore looks for consistency over the account's whole history, then for copyability.

## Funnel

| Step | Source / rule | Left |
|---|---|---|
| Leaderboard | `stats-data.hyperliquid.xyz/Mainnet/leaderboard` | 46,951 accounts |
| Vaults | `stats-data.hyperliquid.xyz/Mainnet/vaults` | 9,480 vaults |
| Prefilter, accounts | equity ≥ $250k; month and all-time P&L > 0; month ROI > 3%; 30-day volume 0.5–60× equity (no market makers, no dormant accounts) | 868 |
| Prefilter, vaults | open; TVL ≥ $100k; normal (not HLP child); all-time and month P&L > 0; ≥ 90 days old | 20 |
| History pull | top 40 accounts (rank of month ROI + all-time ROI + log all-time P&L) + the 20 vaults: `portfolio` → perp all-time P&L and equity history | 60 |
| Consistency | ≥ 180 days; ≥ 6 30-day windows, ≥ 60% of them profitable; peak-to-trough give-back ≤ 80% of peak equity; no single step > 55% of total P&L; still ≥ $100k equity | 13 |
| Copyability | last 7 days of fills + current book: not a market maker (hundreds of maker fills/day at ~$200), not near-flat, not dormant | 9 |
| 10th slot | best copyable near-miss: Systemic Strategies HyperGrowth (largest vault, $6.7M, +$6.6M all-time; 53% of windows profitable) | 10 |

P&L-based measures are used because deposits and withdrawals distort return series for personal accounts.

Rejected at the copyability step: Goon Edging (217 fills/day, 100% maker, $200 median — a market maker),
Cold Process (maker scalper, nearly flat), FuturAI Low Vol (0.03× leverage — a copy holds almost nothing),
Citadel (no fills in 7 days). Near-misses not taken: +convexity (0.14× BTC only), Edge & Hedge (286 maker fills/day).

## The ten

See `selected_2026-11-28.csv` for all numbers (history, share of profitable 30-day windows, all-time P&L,
give-back, largest step, equity, positions, leverage, fills/day, maker share, top coins).

| Bot | Leader | Style at selection |
|---|---|---|
| b34 | account 0xfce0…c4f0 | 3 positions (BTC/ETH/HYPE), 9× gross, ~7 fills/day |
| b35 | account 0x418a…8888 | 2 positions (ETH/ENA), 6× gross, mostly maker entries |
| b36 | account 0x8e09…70c9 | BTC/ETH only, 7× gross, taker |
| b37 | vault Wonderland | 10 alts, 1.6× |
| b38 | vault Long HYPE & BTC / Short Garbage | 40 positions, 1.6×, rarely trades |
| b39 | vault FuturAI Labs – High Sharpe, Medium Vol | 40 positions, 2.1×, systematic |
| b40 | vault HyperNeutral #1 | 115 positions, 0.5×, market-neutral |
| b41 | vault Quantitative Market Neutral Strategy | 166 positions, 0.9×, market-neutral |
| b42 | vault 22Cap | 5 positions, 0.2× |
| b43 | vault Systemic Strategies HyperGrowth | 37 positions, 1.3× (plus a HYPE maker grid we can't copy) |

## What the copies can and can't do

- Positions are read every 5 minutes, so a copy enters up to 5 minutes late and pays taker fees: the gap
  between a leader's own P&L and its copy's P&L is the cost of copying.
- Lab caps apply: 1× equity per coin and 3× gross. b34–b36 run 6–9× and are scaled down across the whole
  book, so their copies hold the same mix at about a third of the leverage.
- Positions under $10 after scaling to $10k are skipped (Hyperliquid's minimum order); b38 and b40 lose
  their smallest legs this way.
- Resting orders, spot holdings and HIP-3 (builder-dex) perps are not copied.
- Leaders are frozen: a different leader, or a re-run of this screen, is a new bot.

## Reproduce

`pass1.py` (history + consistency) and `pass2.py` (copyability) are the scripts used; their outputs are the CSVs
here. Both throttle to the lab's 120-weight-per-minute study budget.
