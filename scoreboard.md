# Bot scoreboard

| bot                  |   days |   open |   trades |   win% |   mean_R | R_95ci   |   vs_random_R |   net_$ |   equity |   return% |   max_dd% |   sharpe |   n_for_0.1R |
|:---------------------|-------:|-------:|---------:|-------:|---------:|:---------|--------------:|--------:|---------:|----------:|----------:|---------:|-------------:|
| b0_random_baseline   |      0 |      1 |        0 |    nan |      nan |          |           nan |       0 |  9998.43 |     -0.02 |         0 |      nan |          nan |
| b1_trend_donchian    |      0 |      0 |        0 |    nan |      nan |          |           nan |       0 | 10000    |      0    |         0 |      nan |          nan |
| b2_pullback_in_trend |      0 |      0 |        0 |    nan |      nan |          |           nan |       0 | 10000    |      0    |         0 |      nan |          nan |
| b3_majors_breakout   |      0 |      0 |        0 |    nan |      nan |          |           nan |       0 | 10000    |      0    |         0 |      nan |          nan |
| b4_xsec_momentum     |      0 |     10 |        0 |    nan |      nan |          |           nan |       0 |  9993.5  |     -0.07 |         0 |      nan |          nan |
| b5_xsec_zfade        |      0 |      0 |        0 |    nan |      nan |          |           nan |       0 | 10000    |      0    |         0 |      nan |          nan |
| b6_funding_carry     |      0 |      0 |        0 |    nan |      nan |          |           nan |       0 | 10000    |      0    |         0 |      nan |          nan |

An edge counts only when the R 95% CI is above zero AND vs_random_R > 0. Portfolio bots (b4, b6) are judged on Sharpe/drawdown over months.
