# BTC / alt factor regressions (2026-11-28)

Daily book returns on BTC and EW-alts-minus-BTC, Newey-West SE (5 lags). alpha_ann% = intercept x 365.

| source             | bot                       | book   |   days |   ret_ann% |   alpha_ann% |   alpha_t |   beta_btc |   t_btc |   beta_altx |   t_altx |    R2 |   beta_share% |   alpha_sharpe |
|:-------------------|:--------------------------|:-------|-------:|-----------:|-------------:|----------:|-----------:|--------:|------------:|---------:|------:|--------------:|---------------:|
| A_binance_2022+    | b21_weekly_rsi_short      | shadow |   1746 |       69.5 |         74.9 |      2.84 |     -0.596 |    -9.5 |      -0.746 |     -7.5 | 0.385 |            -8 |           1.16 |
| A_binance_2022+    | b21_weekly_rsi_short      | main   |   1746 |       11   |         13.2 |      2.32 |     -0.194 |   -15   |      -0.176 |    -11.9 | 0.575 |           -21 |           1.08 |
| A_binance_2022+    | b20_support_break_short   | shadow |   1746 |        4.6 |          5.1 |      2.2  |     -0.025 |    -3.8 |      -0.001 |     -0.3 | 0.067 |           -10 |           1.08 |
| A_binance_2022+    | b20_support_break_short   | main   |   1746 |        6.2 |          6.8 |      2.13 |     -0.034 |    -3.7 |      -0.003 |     -0.4 | 0.066 |           -10 |           1.04 |
| A_binance_2022+    | b8_meanrevert             | shadow |   1746 |       15.7 |         16.1 |      2.05 |     -0.012 |    -1.1 |       0.022 |      2.3 | 0.004 |            -3 |           0.92 |
| A_binance_2022+    | b45_donchian_calm         | shadow |   1746 |       37.8 |         38   |      2.03 |      0.09  |     1.9 |       0.233 |      5.2 | 0.089 |            -0 |           0.93 |
| A_binance_2022+    | b44_donchian_pyramid      | shadow |   1746 |       48.2 |         49.8 |      1.71 |      0.006 |     0.1 |       0.22  |      2.9 | 0.025 |            -3 |           0.77 |
| A_binance_2022+    | b1_trend_donchian         | shadow |   1746 |       35.5 |         37.5 |      1.53 |     -0.044 |    -0.7 |       0.154 |      2.4 | 0.016 |            -6 |           0.69 |
| A_binance_2022+    | b19_spike_continuation    | shadow |   1746 |       39.8 |         36.9 |      1.48 |      0.268 |     4   |       0.271 |      2.6 | 0.117 |             7 |           0.65 |
| A_binance_2022+    | b2_pullback_in_trend      | shadow |   1746 |       11.6 |         12.1 |      1.47 |     -0.027 |    -2   |       0.004 |      0.3 | 0.005 |            -5 |           0.64 |
| A_binance_2022+    | b14_regime_switching      | main   |   1746 |       15   |         12.9 |      1.32 |      0.1   |     3.1 |      -0.024 |     -1.3 | 0.048 |            14 |           0.6  |
| A_binance_2022+    | b8_meanrevert             | main   |   1746 |        7.1 |          7.2 |      1.09 |      0.007 |     0.8 |       0.026 |      3.2 | 0.009 |            -1 |           0.51 |
| A_binance_2022+    | b18_funding_crowding_fade | shadow |   1746 |        7.9 |          7.9 |      1.02 |     -0     |    -0   |      -0.003 |     -0.5 | 0     |             0 |           0.63 |
| A_binance_2022+    | b18_funding_crowding_fade | main   |   1746 |        7.9 |          7.9 |      1    |      0     |     0.1 |      -0.003 |     -0.6 | 0     |             0 |           0.61 |
| A_binance_2022+    | b29_mayne_monday_range    | main   |   1746 |        5.6 |          5.9 |      0.79 |     -0.016 |    -1.4 |      -0.003 |     -0.5 | 0.006 |            -5 |           0.53 |
| A_binance_2022+    | b1_trend_donchian         | main   |   1746 |        1.8 |          2.4 |      0.35 |     -0.034 |    -1.9 |      -0.015 |     -0.9 | 0.021 |           -28 |           0.17 |
| A_binance_2022+    | b45_donchian_calm         | main   |   1746 |        1.7 |          1.7 |      0.22 |      0.009 |     0.5 |       0.013 |      0.8 | 0.003 |             4 |           0.12 |
| A_binance_2022+    | b22_unlock_prefade        | main   |   1746 |        0.3 |          0.2 |      0.14 |     -0     |    -0   |      -0.008 |     -2.1 | 0.004 |            22 |           0.04 |
| A_binance_2022+    | b19_spike_continuation    | main   |   1746 |        2   |          0.9 |      0.11 |      0.082 |     5.3 |       0.055 |      3.4 | 0.074 |            55 |           0.05 |
| A_binance_2022+    | b10_vol_target_tsmom      | main   |   1746 |       -0.9 |          0.1 |      0.03 |     -0.066 |    -4.7 |      -0.027 |     -1.6 | 0.158 |           nan |           0.01 |
| A_binance_2022+    | b4_xsec_momentum          | main   |   1746 |       -0.2 |         -0.3 |     -0.06 |      0.002 |     0.3 |      -0.006 |     -1   | 0     |           nan |          -0.02 |
| A_binance_2022+    | b31_td_sequential         | shadow |   1746 |       -0.3 |         -0.6 |     -0.08 |      0.015 |     1.1 |      -0.004 |     -0.4 | 0.002 |           nan |          -0.04 |
| A_binance_2022+    | b44_donchian_pyramid      | main   |   1746 |       -0.9 |         -0.8 |     -0.09 |     -0.006 |    -0.2 |      -0     |     -0   | 0     |           nan |          -0.05 |
| A_binance_2022+    | b17_drift_reversal        | main   |   1746 |       -0.8 |         -0.9 |     -0.21 |      0.005 |     0.7 |       0     |      0   | 0.001 |           nan |          -0.1  |
| A_binance_2022+    | b31_td_sequential         | main   |   1746 |       -0.8 |         -1   |     -0.25 |      0.009 |     1.2 |      -0.003 |     -0.4 | 0.003 |           nan |          -0.11 |
| A_binance_2022+    | b17_drift_reversal        | shadow |   1746 |       -3.4 |         -3.2 |     -0.31 |     -0.015 |    -0.6 |      -0.016 |     -0.7 | 0.003 |           nan |          -0.15 |
| A_binance_2022+    | b16_xsec_reversal_1d      | main   |   1746 |       -2.7 |         -2.7 |     -0.54 |      0.01  |     1   |       0.016 |      1   | 0.006 |           nan |          -0.21 |
| A_binance_2022+    | b30_cme_gap_fill          | shadow |   1746 |       -3.8 |         -3.9 |     -0.93 |      0.001 |     0.1 |      -0.01  |     -1.7 | 0.002 |           nan |          -0.43 |
| A_binance_2022+    | b9_short_squeeze          | main   |   1746 |       -0.2 |         -0.2 |     -1.05 |     -0     |    -1   |       0     |      1   | 0     |           nan |          -0.64 |
| A_binance_2022+    | b9_short_squeeze          | shadow |   1746 |       -0.4 |         -0.4 |     -1.05 |     -0     |    -1   |       0     |      1   | 0     |           nan |          -0.64 |
| A_binance_2022+    | b2_pullback_in_trend      | main   |   1746 |       -4.3 |         -4.1 |     -1.2  |     -0.016 |    -1.5 |      -0.011 |     -1.5 | 0.013 |           nan |          -0.45 |
| A_binance_2022+    | b0_random_baseline        | main   |   1746 |       -4.8 |         -4.6 |     -1.41 |     -0.013 |    -1.7 |      -0.008 |     -1.1 | 0.013 |           nan |          -0.63 |
| A_binance_2022+    | b13_capitulation_reversal | main   |   1746 |       -5.1 |         -4.9 |     -1.46 |     -0.012 |    -0.9 |       0.004 |      0.7 | 0.005 |           nan |          -0.65 |
| A_binance_2022+    | b5_xsec_zfade             | main   |   1746 |       -5.1 |         -4.8 |     -1.62 |     -0.013 |    -2   |       0.002 |      0.8 | 0.01  |           nan |          -0.77 |
| A_binance_2022+    | b30_cme_gap_fill          | main   |   1746 |       -4.5 |         -4.4 |     -1.7  |     -0.005 |    -0.9 |      -0.002 |     -0.7 | 0.003 |           nan |          -0.77 |
| A_binance_2022+    | b23_pair_relative_fade    | main   |   1746 |       -5.5 |         -5.7 |     -1.85 |      0.011 |     1.9 |      -0.002 |     -0.3 | 0.005 |           nan |          -0.79 |
| A_binance_2022+    | b11_low_vol_factor        | main   |   1746 |      -12.2 |        -13.7 |     -2.04 |      0.074 |     3.3 |      -0.009 |     -0.7 | 0.074 |           nan |          -1.06 |
| A_binance_2022+    | b29_mayne_monday_range    | shadow |   1746 |      -74.8 |        -73.1 |     -2.56 |     -0.086 |    -1.7 |       0.019 |      0.5 | 0.004 |           nan |          -1.17 |
| A_binance_2022+    | b0_random_baseline        | shadow |   1746 |      -69.9 |        -70.5 |     -4.44 |      0.018 |     0.7 |      -0.041 |     -1.7 | 0.003 |           nan |          -2    |
| A_binance_2022+    | b5_xsec_zfade             | shadow |   1746 |     -114.3 |       -112.9 |     -5.07 |     -0.193 |    -5.4 |      -0.291 |     -7.1 | 0.12  |           nan |          -2.25 |
| A_binance_2022+    | b13_capitulation_reversal | shadow |   1324 |     -424.7 |       -422.9 |     -5.87 |     -0.07  |    -0.6 |      -0.238 |     -1   | 0.007 |           nan |          -2.7  |
| B_hyperliquid_163d | b2_pullback_in_trend      | main   |    163 |       97.3 |         96.3 |      4.02 |     -0.097 |    -2.2 |      -0.015 |     -0.2 | 0.042 |             1 |           5.08 |
| B_hyperliquid_163d | b2_pullback_in_trend      | shadow |    163 |       76.9 |         76   |      3.92 |     -0.074 |    -2   |      -0.03  |     -0.5 | 0.041 |             1 |           4.68 |
| B_hyperliquid_163d | b19_spike_continuation    | shadow |    163 |      175.7 |        177.5 |      2.89 |      0.041 |     0.9 |       0.157 |      2   | 0.026 |            -1 |           4.72 |
| B_hyperliquid_163d | b19_spike_continuation    | main   |    163 |       60.1 |         61.6 |      1.99 |      0.057 |     1.7 |       0.113 |      2.1 | 0.064 |            -3 |           3.17 |
| B_hyperliquid_163d | b21_weekly_rsi_short      | shadow |    162 |       44.4 |         42   |      1.85 |     -0.341 |    -4.1 |      -0.122 |     -3   | 0.522 |             6 |           2.92 |
| B_hyperliquid_163d | b11_low_vol_factor        | main   |    162 |       39.3 |         42   |      1.43 |      0.735 |    11.9 |       0.002 |      0   | 0.607 |            -7 |           1.81 |
| B_hyperliquid_163d | b8_meanrevert             | shadow |    162 |       33.8 |         33.9 |      1.37 |     -0.007 |    -0.3 |       0.008 |      0.2 | 0.001 |            -0 |           2.84 |
| B_hyperliquid_163d | b1_trend_donchian         | shadow |    162 |       98.7 |        104.1 |      1.33 |      0.178 |     0.6 |       0.48  |      2   | 0.101 |            -6 |           1.74 |
| B_hyperliquid_163d | b21_weekly_rsi_short      | main   |    162 |       17.2 |         15.2 |      1.33 |     -0.264 |    -8   |      -0.1   |     -3.7 | 0.626 |            11 |           1.67 |
| B_hyperliquid_163d | b1_trend_donchian         | main   |    162 |       62.4 |         65.1 |      1.29 |      0.137 |     0.8 |       0.223 |      1.8 | 0.077 |            -4 |           1.76 |
| B_hyperliquid_163d | b14_regime_switching      | main   |    162 |       61.1 |         63   |      1.18 |      0.386 |     1.7 |       0.054 |      0.8 | 0.184 |            -3 |           1.91 |
| B_hyperliquid_163d | b8_meanrevert             | main   |    162 |       22   |         21.6 |      0.92 |     -0.002 |    -0.1 |      -0.037 |     -1.2 | 0.014 |             2 |           1.87 |
| B_hyperliquid_163d | b20_support_break_short   | main   |    162 |       12.4 |         12.2 |      0.78 |     -0.047 |    -1.5 |      -0.007 |     -0.3 | 0.041 |             2 |           1.3  |
| B_hyperliquid_163d | b20_support_break_short   | shadow |    162 |        8.5 |          8.3 |      0.78 |     -0.032 |    -1.5 |      -0.005 |     -0.3 | 0.04  |             2 |           1.31 |
| B_hyperliquid_163d | b22_unlock_prefade        | main   |    163 |        5.6 |          5.5 |      0.44 |      0.019 |     1   |      -0.033 |     -1.4 | 0.024 |             2 |           0.69 |
| B_hyperliquid_163d | b4_xsec_momentum          | main   |    162 |       22   |         26.6 |      0.39 |      0.164 |     1.3 |       0.402 |      2.7 | 0.1   |           -21 |           0.52 |
| B_hyperliquid_163d | b13_capitulation_reversal | main   |    163 |       16.5 |         17.6 |      0.29 |      0.031 |     0.4 |       0.087 |      0.8 | 0.01  |            -7 |           0.48 |
| B_hyperliquid_163d | b10_vol_target_tsmom      | main   |    162 |       -6.2 |         -5   |     -0.23 |     -0.02  |    -0.3 |       0.128 |      2.3 | 0.055 |           nan |          -0.27 |
| B_hyperliquid_163d | b23_pair_relative_fade    | main   |    163 |       -7.1 |         -6.6 |     -0.28 |     -0.048 |    -1.2 |       0.101 |      2.2 | 0.052 |           nan |          -0.42 |
| B_hyperliquid_163d | b9_short_squeeze          | shadow |    163 |      -18.5 |        -15.1 |     -0.34 |      0.255 |     3.7 |       0.118 |      2.1 | 0.149 |           nan |          -0.54 |
| B_hyperliquid_163d | b0_random_baseline        | main   |    163 |      -18.9 |        -19.1 |     -0.49 |     -0.032 |    -0.4 |       0.006 |      0.1 | 0.002 |           nan |          -0.65 |
| B_hyperliquid_163d | b18_funding_crowding_fade | main   |    163 |      -25.7 |        -23.8 |     -0.54 |      0.231 |     1.3 |      -0.016 |     -0.2 | 0.05  |           nan |          -0.61 |
| B_hyperliquid_163d | b16_xsec_reversal_1d      | main   |    162 |      -39.6 |        -40.2 |     -0.66 |      0.105 |     1.9 |      -0.105 |     -1.3 | 0.016 |           nan |          -1.05 |
| B_hyperliquid_163d | b9_short_squeeze          | main   |    163 |      -26.2 |        -23.3 |     -0.72 |      0.24  |     3.1 |       0.085 |      2.2 | 0.188 |           nan |          -1.06 |
| B_hyperliquid_163d | b17_drift_reversal        | main   |    162 |       -9.1 |         -9.4 |     -0.91 |     -0.018 |    -0.6 |      -0.017 |     -0.9 | 0.027 |           nan |          -1.52 |
| B_hyperliquid_163d | b13_capitulation_reversal | shadow |    163 |      -92.4 |        -89.8 |     -0.92 |      0.143 |     0.7 |       0.143 |      0.7 | 0.018 |           nan |          -1.42 |
| B_hyperliquid_163d | b17_drift_reversal        | shadow |    162 |      -13.4 |        -13.6 |     -1.01 |     -0.018 |    -0.4 |      -0.017 |     -0.7 | 0.014 |           nan |          -1.55 |
| B_hyperliquid_163d | b12_funding_carry_xsec    | main   |    162 |      -44.9 |        -44.8 |     -1.02 |     -0.13  |    -2.2 |       0.056 |      1.1 | 0.031 |           nan |          -1.59 |
| B_hyperliquid_163d | b5_xsec_zfade             | shadow |    163 |      -79.5 |        -81.1 |     -1.49 |     -0.07  |    -0.5 |      -0.109 |     -0.7 | 0.013 |           nan |          -1.79 |
| B_hyperliquid_163d | b18_funding_crowding_fade | shadow |    163 |     -138.9 |       -138.5 |     -1.66 |      0.167 |     0.8 |      -0.128 |     -0.4 | 0.01  |           nan |          -2.03 |
| B_hyperliquid_163d | b0_random_baseline        | shadow |    163 |      -86.5 |        -86.6 |     -2.07 |     -0.057 |    -0.7 |       0.045 |      0.5 | 0.004 |           nan |          -2.38 |
| B_hyperliquid_163d | b5_xsec_zfade             | main   |    163 |      -57.1 |        -57.4 |     -2.32 |     -0.011 |    -0.4 |      -0.019 |     -0.7 | 0.003 |           nan |          -3.68 |

## Per trade (15m replay): trade R on BTC's move over the trade, in R units

| source          | bot                                | book   | sides   |   trades |   mean_R |   alpha_R |   alpha_t |   beta_btc_r |   t_btc |    R2 |   btc_r_mean |   mean_R_when_btc_flat |   n_btc_flat |
|:----------------|:-----------------------------------|:-------|:--------|---------:|---------:|----------:|----------:|-------------:|--------:|------:|-------------:|-----------------------:|-------------:|
| C_per_trade_15m | b7_momentum (15m replay)           | shadow | all     |     4242 |    0.056 |    -0.01  |     -0.38 |        0.991 |    12   | 0.282 |        0.067 |                 -0.04  |         2378 |
| C_per_trade_15m | b7_momentum (15m replay)           | shadow | shorts  |     3753 |    0.077 |    -0.002 |     -0.05 |        1.021 |    14.2 | 0.294 |        0.077 |                 -0.033 |         2098 |
| C_per_trade_15m | b7_momentum (15m replay)           | shadow | longs   |      489 |   -0.105 |    -0.094 |     -2.14 |        0.797 |     4.2 | 0.206 |       -0.014 |                 -0.095 |          280 |
| C_per_trade_15m | b7_momentum (15m replay)           | main   | all     |      905 |    0.014 |    -0.019 |     -0.55 |        0.846 |     5.4 | 0.276 |        0.039 |                 -0.067 |          440 |
| C_per_trade_15m | b7_momentum (15m replay)           | main   | shorts  |      783 |    0.045 |    -0.007 |     -0.16 |        0.942 |     8   | 0.302 |        0.055 |                 -0.054 |          378 |
| C_per_trade_15m | b7_momentum (15m replay)           | main   | longs   |      122 |   -0.185 |    -0.153 |     -1.83 |        0.543 |     2.6 | 0.19  |       -0.06  |                 -0.146 |           62 |
| C_per_trade_15m | b33_momentum_short_v2 (15m replay) | shadow | all     |     3187 |    0.066 |     0.016 |      0.63 |        0.741 |     7.8 | 0.261 |        0.067 |                  0.04  |         2090 |
| C_per_trade_15m | b33_momentum_short_v2 (15m replay) | shadow | shorts  |     3187 |    0.066 |     0.016 |      0.63 |        0.741 |     7.8 | 0.261 |        0.067 |                  0.04  |         2090 |
| C_per_trade_15m | b33_momentum_short_v2 (15m replay) | main   | all     |      668 |    0.056 |     0.021 |      0.7  |        0.488 |     3.8 | 0.191 |        0.071 |                  0.02  |          419 |
| C_per_trade_15m | b33_momentum_short_v2 (15m replay) | main   | shorts  |      668 |    0.056 |     0.021 |      0.7  |        0.488 |     3.8 | 0.191 |        0.071 |                  0.02  |          419 |
