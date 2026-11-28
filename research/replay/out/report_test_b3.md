# Replay report test_b3

1 bots replayed, 2 books graded (deflated Sharpe uses N = 2).
Frozen rules, live paper broker (taker 4.5bp + 2bp slippage, real funding), no tuning.
Caveats: today's universe (survivorship); exits on 15m/1h bars (stop wins ties -> conservative);
no OI history; ML off. Fidelity = live signals the replay reproduced over the overlap.

| bot | book | days | return % | Sharpe (ann.) | PSR | deflated | max DD % | trades | win % | mean R | t(R) | BH 10% | verdict | fidelity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b3_majors_breakout | main | 45 | -8.85 | -4.33 | 0.026 | 0.005 | -9.84 | 28 | 32.1 | -0.299 | -1.59 |  | LOSES | 2/2 live (2 replayed) |
| b3_majors_breakout | shadow | 45 | -9.29 | -4.72 | 0.016 | 0.002 | -10.27 | 28 | 32.1 | -0.299 | -1.59 |  | LOSES | 2/2 live (2 replayed) |

## Not replayable