# Gold macro & political event study

Generated 2026-11-21 16:28 UTC by gold_macro_study.py. Gold applies directly to PAXG (tracks spot 1:1). `*` = p<0.10 vs random days, `**` = also BH-FDR q<0.10. Everything else is indistinguishable from an ordinary day at this sample size.

## 1. Elections -- gold (daily 2000+ and monthly 1972+), S&P 500 1950+

### GOLD

| group | n | 1d | 1w | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|---|---|
| all | 13 | -0.22% (23%)* | -0.30% (46%) | +1.86% (69%) | +4.52% (54%) | +4.93% (77%) | +13.79% (77%) |
| presidential | 7 | -0.06% (29%) | -1.80% (43%)* | -0.81% (43%) | -1.68% (29%) | +1.35% (57%) | +4.98% (71%) |
| midterm | 6 | -0.83% (17%)* | +0.83% (50%) | +2.43% (100%) | +7.44% (83%) | +8.03% (100%) | +17.92% (83%) |
| result_unified_R | 5 | -0.06% (40%) | +0.23% (60%) | +2.51% (60%) | -1.44% (40%) | +1.70% (80%) | +9.29% (100%) |
| result_unified_D | 2 | -1.35% (0%) | -2.51% (0%) | -1.33% (50%) | +6.25% (50%) | +7.00% (50%) | +14.15% (50%) |
| result_divided | 6 | -0.78% (17%)* | +0.14% (50%) | +2.10% (83%) | +6.78% (67%) | +5.93% (83%) | +15.86% (67%) |
| pres_won_R | 4 | +0.10% (50%) | -1.89% (50%) | -0.40% (50%) | -1.56% (25%) | +1.53% (75%) | +7.14% (100%) |
| pres_won_D | 3 | -0.75% (0%) | -1.80% (33%) | -0.81% (33%) | -2.58% (33%) | -5.08% (33%) | -7.98% (33%) |
| WH_changed_party | 5 | -0.75% (20%)* | -3.23% (20%)* | -3.69% (40%) | -1.68% (40%) | +1.35% (60%) | +4.98% (80%) |
| WH_kept_party | 2 | +0.52% (50%) | +2.13% (100%) | +3.71% (50%) | -2.01% (0%) | -6.87% (50%) | -8.50% (50%) |
| any_control_change | 11 | -0.75% (18%)* | -0.39% (36%) | +1.86% (73%) | +6.47% (64%) | +6.93% (82%) | +17.91% (82%) |
| no_control_change | 2 | +0.52% (50%) | +2.13% (100%) | +3.71% (50%) | -2.01% (0%) | -6.87% (50%) | -8.50% (50%) |
| house_to_D | 2 | -0.65% (50%) | -1.17% (0%) | +0.96% (100%) | +6.78% (100%) | +5.93% (100%) | +23.41% (100%) |
| house_to_R | 2 | -0.78% (0%) | +3.67% (100%) | +3.60% (100%) | +3.60% (50%) | +13.69% (100%) | +18.51% (100%) |
| midterm_WH_party_lost_a_chamber | 5 | -1.43% (20%)* | -0.30% (40%) | +2.34% (100%) | +7.09% (80%) | +6.93% (100%) | +17.93% (80%) |
| midterm_WH_party_lost_both (2026 setup) | 1 | -1.50% (0%) | -0.30% (0%) | +0.06% (100%) | +6.47% (100%) | +6.93% (100%) | +28.88% (100%) |
| midterm_unified_to_divided (2026 setup) | 4 | -0.78% (25%) | +1.59% (50%) | +2.10% (100%) | +6.78% (75%) | +8.99% (100%) | +20.58% (100%) |
| _all days (baseline)_ | | +0.04% (52%) | +0.20% (55%) | +0.85% (57%) | +2.65% (63%) | +5.38% (70%) | +11.18% (75%) |

cells = median return (share of events up)

### GOLD_monthly

| group | n | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|
| all | 27 | -1.44% (41%) | +0.00% (48%) | +2.12% (56%) | +4.94% (59%) |
| presidential | 14 | -1.48% (29%) | -1.81% (29%)* | -2.18% (36%) | +2.86% (57%) |
| midterm | 13 | +0.26% (54%) | +2.35% (69%) | +3.41% (77%) | +9.23% (62%) |
| result_unified_R | 5 | -1.46% (40%) | +0.74% (60%) | +2.12% (60%) | +11.25% (100%) |
| result_unified_D | 5 | -2.65% (20%) | +0.00% (40%) | +5.15% (60%) | +25.65% (80%) |
| result_divided | 17 | -0.68% (47%) | +0.00% (47%) | +0.26% (53%) | -4.50% (41%) |
| pres_won_R | 8 | -1.48% (38%) | -1.30% (25%)* | -1.89% (38%) | +2.86% (62%) |
| pres_won_D | 6 | -1.62% (17%) | -3.07% (33%) | -4.12% (33%) | -0.52% (50%) |
| WH_changed_party | 8 | -2.06% (12%) | -1.81% (38%) | -0.29% (38%) | +5.18% (75%) |
| WH_kept_party | 6 | -0.25% (50%) | -2.56% (17%) | -5.00% (33%) | -7.42% (33%) |
| any_control_change | 16 | -1.52% (38%) | +1.04% (56%) | +3.33% (62%) | +11.67% (75%) |
| no_control_change | 11 | -0.68% (45%) | +0.00% (36%) | -4.19% (45%) | -5.95% (36%) |
| house_to_D | 2 | +3.71% (100%) | +6.77% (100%) | +10.20% (100%) | +23.04% (100%) |
| house_to_R | 3 | +2.06% (67%) | +1.33% (67%) | +9.86% (100%) | +14.10% (67%) |
| midterm_WH_party_lost_a_chamber | 7 | +0.49% (57%) | +2.35% (71%) | +5.68% (86%) | +14.10% (71%) |
| midterm_WH_party_lost_both (2026 setup) | 2 | +2.69% (50%) | +2.27% (50%) | +7.49% (100%) | +11.76% (50%) |
| midterm_unified_to_divided (2026 setup) | 5 | +2.06% (80%) | +6.14% (80%) | +9.86% (100%) | +20.74% (80%) |
| _all days (baseline)_ | | +0.70% (50%) | +2.12% (54%) | +4.24% (59%) | +8.55% (62%) |

cells = median return (share of events up)

### SPX

| group | n | 1d | 1w | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|---|---|
| all | 38 | +0.33% (63%) | +1.01% (63%) | +2.33% (71%) | +5.61% (82%)* | +9.17% (84%)* | +11.72% (84%) |
| presidential | 19 | -0.05% (47%) | +0.20% (53%) | +2.35% (63%) | +5.39% (74%) | +3.91% (68%) | +8.04% (68%) |
| midterm | 19 | +0.62% (79%)* | +1.36% (74%) | +2.32% (79%) | +6.41% (89%)* | +14.52% (100%)* | +12.72% (100%)* |
| result_unified_R | 6 | +1.01% (83%) | +1.05% (67%) | +4.46% (67%) | +4.76% (67%) | +0.87% (67%) | +10.04% (83%) |
| result_unified_D | 10 | +0.52% (60%) | +0.44% (50%) | +1.75% (70%) | +7.30% (80%) | +10.17% (80%) | +11.53% (90%) |
| result_divided | 22 | +0.18% (59%) | +1.10% (68%) | +2.53% (73%) | +5.61% (86%)* | +11.22% (91%)* | +11.81% (82%) |
| pres_won_R | 11 | +0.16% (55%) | +0.85% (64%) | +4.06% (73%) | +4.12% (73%) | +1.34% (64%) | +0.16% (55%) |
| pres_won_D | 8 | -0.36% (38%)* | -0.36% (38%)* | +0.46% (50%) | +5.90% (75%) | +9.35% (75%) | +16.20% (88%) |
| WH_changed_party | 11 | +0.28% (64%) | +1.26% (64%) | +4.06% (73%) | +4.12% (64%) | +1.34% (64%) | +3.97% (64%) |
| WH_kept_party | 8 | -0.61% (25%) | -1.45% (38%) | -0.25% (50%) | +5.45% (88%) | +5.50% (75%) | +10.18% (75%) |
| any_control_change | 20 | +0.33% (70%) | +1.01% (65%) | +2.55% (70%) | +4.02% (70%) | +5.08% (80%) | +8.69% (80%) |
| no_control_change | 18 | +0.41% (56%) | +1.01% (61%) | +1.76% (72%) | +5.91% (94%)* | +13.14% (89%)* | +14.23% (89%) |
| house_to_D | 3 | +2.02% (100%)* | +0.75% (67%) | +1.75% (67%) | +3.92% (67%) | +8.52% (100%) | +11.30% (100%) |
| house_to_R | 4 | +0.12% (50%) | +0.93% (75%) | +2.90% (75%) | +6.26% (100%) | +9.74% (100%) | +7.38% (100%) |
| midterm_WH_party_lost_a_chamber | 8 | +0.29% (75%) | +1.05% (75%) | +2.53% (75%) | +5.16% (88%) | +10.20% (100%) | +8.87% (100%) |
| midterm_WH_party_lost_both (2026 setup) | 3 | +0.21% (67%) | +0.75% (67%) | +1.75% (67%) | +3.92% (100%) | +11.87% (100%) | +23.04% (100%) |
| midterm_unified_to_divided (2026 setup) | 6 | +0.29% (67%) | +1.20% (67%) | +2.03% (67%) | +5.16% (83%) | +10.20% (100%) | +12.01% (100%) |
| _all days (baseline)_ | | +0.02% (52%) | +0.12% (56%) | +0.51% (60%) | +1.54% (64%) | +3.07% (67%) | +6.05% (70%) |

cells = median return (share of events up)

### DXY

| group | n | 1d | 1w | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|---|---|
| all | 27 | +0.04% (52%) | +0.38% (59%) | +0.25% (63%) | -0.38% (48%) | -1.00% (44%) | +0.33% (52%) |
| presidential | 14 | +0.04% (57%) | +0.34% (64%) | +0.92% (64%) | +2.23% (57%)* | +0.32% (50%) | -0.39% (43%) |
| midterm | 13 | -0.02% (46%) | +0.38% (54%) | +0.25% (62%) | -0.80% (38%) | -4.07% (38%) | +0.70% (62%) |
| result_unified_R | 5 | +0.61% (60%) | +0.60% (60%) | +0.25% (60%) | -2.36% (40%) | -1.32% (20%) | -3.16% (20%) |
| result_unified_D | 5 | -0.20% (20%) | -0.16% (40%) | +1.62% (80%) | -0.38% (40%) | -1.00% (40%) | +0.33% (60%) |
| result_divided | 17 | +0.05% (59%) | +0.38% (65%) | +0.20% (59%) | +0.33% (53%) | +1.04% (53%) | +1.12% (59%) |
| pres_won_R | 8 | +0.33% (75%) | +0.35% (75%) | +1.19% (62%) | +3.10% (62%)* | +0.62% (50%) | -1.89% (38%) |
| pres_won_D | 6 | -0.09% (33%) | +0.21% (50%) | +0.84% (67%) | +0.56% (50%) | -0.09% (50%) | +0.08% (50%) |
| WH_changed_party | 8 | +0.36% (62%)* | +1.01% (75%)* | +1.80% (75%) | +2.23% (62%) | -0.58% (38%) | -1.89% (38%) |
| WH_kept_party | 6 | +0.00% (50%)* | -0.26% (50%) | -0.13% (50%) | +1.36% (50%) | +3.74% (67%) | +2.08% (50%) |
| any_control_change | 16 | +0.08% (56%)* | +0.62% (62%)* | +0.96% (69%) | +0.45% (56%) | -2.17% (31%) | -3.29% (38%) |
| no_control_change | 11 | -0.03% (45%)* | +0.09% (55%) | +0.18% (55%) | -0.57% (36%) | +2.67% (64%) | +3.20% (73%) |
| house_to_D | 2 | -0.18% (0%) | +0.39% (50%) | -1.48% (50%) | -0.23% (50%) | -1.52% (50%) | -4.89% (50%) |
| house_to_R | 3 | +0.84% (67%)* | +0.93% (67%) | +3.47% (67%) | +0.57% (67%) | -5.84% (0%) | -3.41% (33%) |
| midterm_WH_party_lost_a_chamber | 7 | +0.05% (57%) | +0.63% (57%) | +0.20% (57%) | +0.33% (57%) | -4.93% (29%) | -3.41% (43%) |
| midterm_WH_party_lost_both (2026 setup) | 2 | +0.50% (50%) | +1.09% (50%) | +0.15% (50%) | +0.76% (50%) | -4.96% (0%) | -7.53% (0%) |
| midterm_unified_to_divided (2026 setup) | 5 | -0.02% (40%) | +0.93% (60%) | +0.20% (60%) | +0.33% (60%) | -4.93% (20%) | -3.41% (40%) |
| _all days (baseline)_ | | -0.00% (49%) | -0.01% (50%) | -0.02% (50%) | -0.08% (50%) | -0.16% (48%) | -0.30% (50%) |

cells = median return (share of events up)

### BTC

| group | n | 1d | 1w | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|---|---|
| all | 6 | +1.59% (83%) | +4.71% (67%) | +9.71% (67%) | +28.56% (67%) | +36.67% (67%) | +52.90% (100%) |
| presidential | 3 | +1.87% (100%)* | +9.18% (100%)* | +33.12% (100%)* | +40.22% (100%)* | +90.54% (100%)* | +150.72% (100%)* |
| midterm | 3 | +1.06% (67%)* | -1.58% (33%) | -7.31% (33%)* | -37.45% (33%)* | -10.29% (33%) | +37.08% (100%) |
| result_unified_R | 2 | +5.27% (100%) | +12.00% (100%) | +20.68% (100%) | +37.33% (100%) | +61.94% (100%) | +137.81% (100%) |
| result_unified_D | 1 | +1.31% (100%) | +9.18% (100%) | +33.21% (100%) | +93.43% (100%) | +134.11% (100%) | +150.72% (100%) |
| result_divided | 3 | +1.06% (67%)* | -1.58% (33%) | -7.31% (33%)* | -37.45% (33%)* | -10.29% (33%) | +37.08% (100%) |
| pres_won_R | 2 | +5.27% (100%) | +12.00% (100%) | +20.68% (100%) | +37.33% (100%) | +61.94% (100%) | +137.81% (100%) |
| pres_won_D | 1 | +1.31% (100%) | +9.18% (100%) | +33.21% (100%) | +93.43% (100%) | +134.11% (100%) | +150.72% (100%) |
| WH_changed_party | 3 | +1.87% (100%)* | +9.18% (100%)* | +33.12% (100%)* | +40.22% (100%)* | +90.54% (100%)* | +150.72% (100%)* |
| any_control_change | 6 | +1.59% (83%) | +4.71% (67%) | +9.71% (67%) | +28.56% (67%) | +36.67% (67%) | +52.90% (100%) |
| house_to_D | 1 | +1.06% (100%) | -1.58% (0%) | -60.70% (0%) | -62.27% (0%) | -10.29% (0%) | +37.08% (100%) |
| house_to_R | 1 | -15.49% (0%) | -9.36% (0%) | -7.31% (0%) | +22.69% (100%) | +39.99% (100%) | +65.39% (100%) |
| midterm_WH_party_lost_a_chamber | 3 | +1.06% (67%)* | -1.58% (33%) | -7.31% (33%)* | -37.45% (33%)* | -10.29% (33%) | +37.08% (100%) |
| midterm_unified_to_divided (2026 setup) | 2 | -7.21% (50%) | -5.47% (0%) | -34.01% (0%) | -19.79% (50%) | +14.85% (50%) | +51.23% (100%) |
| _all days (baseline)_ | | +0.11% (52%) | +0.79% (54%) | +3.56% (57%) | +11.18% (59%) | +23.19% (65%) | +50.06% (71%) |

cells = median return (share of events up)

### PAXG

| group | n | 1d | 1w | 1m | 3m | 6m | 1y |
|---|---|---|---|---|---|---|---|
| all | 3 | -0.28% (0%)* | -1.80% (33%) | -3.83% (33%) | +4.22% (67%) | +18.19% (67%) | +12.73% (67%) |
| presidential | 2 | -1.46% (0%) | -4.16% (0%) | -3.92% (0%) | +0.39% (50%) | +7.45% (50%) | +14.90% (50%) |
| midterm | 1 | -0.28% (0%) | +4.19% (100%) | +5.04% (100%) | +9.00% (100%) | +18.19% (100%) | +12.73% (100%) |
| result_unified_R | 1 | -2.92% (0%) | -6.52% (0%) | -3.83% (0%) | +4.22% (100%) | +22.01% (100%) | +37.28% (100%) |
| result_unified_D | 1 | -0.01% (0%) | -1.80% (0%) | -4.02% (0%) | -3.45% (0%) | -7.12% (0%) | -7.48% (0%) |
| result_divided | 1 | -0.28% (0%) | +4.19% (100%) | +5.04% (100%) | +9.00% (100%) | +18.19% (100%) | +12.73% (100%) |
| pres_won_R | 1 | -2.92% (0%) | -6.52% (0%) | -3.83% (0%) | +4.22% (100%) | +22.01% (100%) | +37.28% (100%) |
| pres_won_D | 1 | -0.01% (0%) | -1.80% (0%) | -4.02% (0%) | -3.45% (0%) | -7.12% (0%) | -7.48% (0%) |
| WH_changed_party | 2 | -1.46% (0%) | -4.16% (0%) | -3.92% (0%) | +0.39% (50%) | +7.45% (50%) | +14.90% (50%) |
| any_control_change | 3 | -0.28% (0%)* | -1.80% (33%) | -3.83% (33%) | +4.22% (67%) | +18.19% (67%) | +12.73% (67%) |
| house_to_R | 1 | -0.28% (0%) | +4.19% (100%) | +5.04% (100%) | +9.00% (100%) | +18.19% (100%) | +12.73% (100%) |
| midterm_WH_party_lost_a_chamber | 1 | -0.28% (0%) | +4.19% (100%) | +5.04% (100%) | +9.00% (100%) | +18.19% (100%) | +12.73% (100%) |
| midterm_unified_to_divided (2026 setup) | 1 | -0.28% (0%) | +4.19% (100%) | +5.04% (100%) | +9.00% (100%) | +18.19% (100%) | +12.73% (100%) |
| _all days (baseline)_ | | +0.03% (51%) | +0.24% (56%) | +1.10% (58%) | +3.69% (67%) | +7.50% (72%) | +15.81% (79%) |

cells = median return (share of events up)

## 2. CPI / PPI / FOMC days

| series | event | group | n | day0 mean | day0 up | |day0| vs normal | day0+1 | reversal d0->d1 (base) | 5d mean |
|---|---|---|---|---|---|---|---|---|---|
| GOLD | CPI | all | 314 | +0.10% | 56% | 1.01x | +0.16% | 55% (53%) | +0.30% |
| GOLD | CPI | cool | 138 | +0.31%** | 63% | 1.02x | +0.29% | 55% (53%) | +0.44% |
| GOLD | CPI | hot | 141 | -0.05% | 55% | 1.01x | +0.10% | 56% (53%) | +0.29% |
| GOLD | CPI | inline | 33 | -0.06% | 39% | 0.90x | -0.01% | 55% (53%) | -0.15% |
| GOLD | CPI | core_cool | 115 | +0.38%** | 65% | 0.95x | +0.39%* | 60% (53%) | +0.64%* |
| GOLD | CPI | core_hot | 107 | -0.01% | 54% | 1.09x | +0.10% | 52% (53%) | +0.06% |
| GOLD | CPI | core_inline | 90 | -0.09% | 49% | 0.97x | -0.02% | 53% (53%) | +0.19% |
| GOLD | PPI | all | 314 | +0.01% | 54% | 0.96x | +0.01% | 51% (53%) | +0.23% |
| GOLD | PPI | cool | 59 | +0.21% | 54% | 0.86x | +0.27% | 53% (53%) | +0.44% |
| GOLD | PPI | hot | 82 | -0.09% | 49% | 0.87x | -0.10% | 45% (53%) | -0.03% |
| GOLD | PPI | inline | 12 | -0.82%* | 42% | 1.84x* | -0.90%* | 75% (53%) | -0.43% |
| GOLD | FOMC | all | 224 | +0.09% | 53% | 0.82x** | +0.13% | 51% (53%) | +0.17% |
| GOLD | FOMC | cut | 34 | +0.20% | 53% | 0.85x | +0.13% | 50% (53%) | +0.49% |
| GOLD | FOMC | hike | 38 | +0.12% | 61% | 0.63x* | +0.26% | 53% (53%) | +0.50% |
| GOLD | FOMC | hold | 152 | +0.06% | 51% | 0.86x* | +0.10% | 51% (53%) | +0.01% |
| GOLD | FOMC | scheduled | 209 | +0.05% | 53% | 0.75x** | +0.06% | 51% (53%) | +0.03% |
| GOLD | FOMC | unscheduled | 15 | +0.62%* | 60% | 1.82x** | +1.19%* | 53% (53%) | +2.06%** |
| SPX | CPI | all | 322 | +0.00% | 55% | 1.10x | -0.03% | 49% (49%) | +0.07% |
| SPX | CPI | cool | 139 | -0.00% | 58% | 1.24x* | -0.13% | 45% (49%) | +0.06% |
| SPX | CPI | hot | 146 | +0.05% | 55% | 1.00x | +0.06% | 56% (49%) | +0.09% |
| SPX | CPI | inline | 35 | -0.17% | 49% | 0.96x | -0.05% | 40% (49%) | -0.06% |
| SPX | CPI | core_cool | 117 | +0.20%* | 64% | 1.20x* | +0.02% | 44% (49%) | +0.18% |
| SPX | CPI | core_hot | 112 | -0.26%* | 48% | 1.23x* | -0.33%* | 54% (49%) | -0.19% |
| SPX | CPI | core_inline | 91 | +0.07% | 53% | 0.81x | +0.27% | 51% (49%) | +0.22% |
| SPX | PPI | all | 322 | -0.03% | 52% | 1.11x | +0.06% | 51% (49%) | +0.12% |
| SPX | PPI | cool | 59 | -0.18% | 53% | 1.12x | +0.36% | 54% (49%) | +0.50% |
| SPX | PPI | hot | 82 | -0.04% | 48% | 0.94x | +0.08% | 56% (49%) | -0.05% |
| SPX | PPI | inline | 12 | +0.11% | 58% | 1.03x | +0.23% | 50% (49%) | +0.33% |
| SPX | FOMC | all | 229 | +0.17%* | 52% | 1.36x** | +0.08% | 54% (49%) | +0.16% |
| SPX | FOMC | cut | 34 | -0.31% | 41% | 2.51x** | -0.04% | 62% (49%) | -0.74%* |
| SPX | FOMC | hike | 41 | +0.17% | 41% | 1.21x | -0.15% | 59% (49%) | -0.20% |
| SPX | FOMC | hold | 154 | +0.27%* | 58% | 1.14x | +0.17% | 51% (49%) | +0.46% |
| SPX | FOMC | scheduled | 214 | +0.21%* | 52% | 1.16x* | +0.11% | 53% (49%) | +0.25% |
| SPX | FOMC | unscheduled | 15 | -0.46% | 53% | 4.22x** | -0.30% | 73% (49%) | -1.05%* |
| DXY | CPI | all | 322 | -0.03% | 48% | 1.22x** | -0.03% | 51% (53%) | -0.04% |
| DXY | CPI | cool | 139 | -0.11%* | 47% | 1.34x** | -0.10%* | 51% (53%) | -0.14% |
| DXY | CPI | hot | 146 | +0.00% | 49% | 1.11x | +0.00% | 51% (53%) | -0.02% |
| DXY | CPI | inline | 35 | +0.11% | 49% | 1.21x | +0.12% | 51% (53%) | +0.27% |
| DXY | CPI | core_cool | 117 | -0.17%** | 39% | 1.22x* | -0.11% | 51% (53%) | -0.09% |
| DXY | CPI | core_hot | 112 | +0.04% | 54% | 1.30x** | -0.01% | 50% (53%) | -0.07% |
| DXY | CPI | core_inline | 91 | +0.05% | 52% | 1.14x | +0.03% | 53% (53%) | +0.06% |
| DXY | PPI | all | 322 | -0.03% | 46% | 1.03x | -0.03% | 53% (53%) | -0.04% |
| DXY | PPI | cool | 59 | -0.08% | 32% | 1.02x | -0.13% | 44% (53%) | -0.17% |
| DXY | PPI | hot | 82 | +0.05% | 55% | 0.81x* | +0.08% | 46% (53%) | +0.12% |
| DXY | PPI | inline | 12 | +0.11% | 50% | 0.81x | +0.36%* | 75% (53%) | +0.51% |
| DXY | FOMC | all | 229 | -0.12%** | 41% | 1.23x** | -0.08% | 47% (53%) | -0.01% |
| DXY | FOMC | cut | 34 | -0.27%** | 32% | 1.55x** | -0.24%* | 47% (53%) | -0.06% |
| DXY | FOMC | hike | 41 | -0.17%* | 39% | 1.22x | -0.01% | 56% (53%) | +0.10% |
| DXY | FOMC | hold | 154 | -0.07%* | 44% | 1.17x* | -0.06% | 45% (53%) | -0.03% |
| DXY | FOMC | scheduled | 214 | -0.12%** | 43% | 1.21x** | -0.07% | 46% (53%) | +0.01% |
| DXY | FOMC | unscheduled | 15 | -0.13% | 20% | 1.60x* | -0.17% | 67% (53%) | -0.31% |
| US10Y | CPI | all | 322 | -1bp* | 44% | 1.13x* | -1bp* | 52% (52%) | -1bp |
| US10Y | CPI | cool | 139 | -1bp* | 41% | 1.16x* | -2bp* | 50% (52%) | -2bp |
| US10Y | CPI | hot | 146 | -0bp | 45% | 1.10x | -1bp | 53% (52%) | -1bp |
| US10Y | CPI | inline | 35 | +1bp | 51% | 1.10x | -0bp | 51% (52%) | +2bp |
| US10Y | CPI | core_cool | 117 | -1bp* | 44% | 1.26x* | -2bp* | 53% (52%) | -2bp |
| US10Y | CPI | core_hot | 112 | -0bp | 46% | 1.12x | -1bp | 52% (52%) | -1bp |
| US10Y | CPI | core_inline | 91 | -0bp | 41% | 0.97x | -1bp | 49% (52%) | +0bp |
| US10Y | PPI | all | 322 | -0bp | 43% | 1.04x | -1bp | 57% (52%) | -0bp |
| US10Y | PPI | cool | 59 | -2bp** | 27% | 1.18x | -2bp* | 66% (52%) | -0bp |
| US10Y | PPI | hot | 82 | -0bp | 45% | 0.92x | -0bp | 52% (52%) | +1bp |
| US10Y | PPI | inline | 12 | +1bp | 58% | 0.63x | +1bp | 50% (52%) | -0bp |
| US10Y | FOMC | all | 229 | -1bp* | 47% | 1.25x** | -1bp* | 47% (52%) | -1bp |
| US10Y | FOMC | cut | 34 | -1bp | 41% | 1.92x** | -2bp | 29% (52%) | +0bp |
| US10Y | FOMC | hike | 41 | -2bp* | 34% | 0.95x | -2bp | 49% (52%) | +1bp |
| US10Y | FOMC | hold | 154 | -0bp | 52% | 1.18x* | -1bp | 51% (52%) | -1bp |
| US10Y | FOMC | scheduled | 214 | -1bp* | 47% | 1.12x | -1bp* | 45% (52%) | -0bp |
| US10Y | FOMC | unscheduled | 15 | -2bp | 47% | 3.01x** | -1bp | 73% (52%) | -7bp* |
| BTC | CPI | all | 145 | +0.08% | 50% | 1.29x** | +0.10% | 53% (52%) | +0.80% |
| BTC | CPI | cool | 59 | +0.37% | 58% | 1.29x* | +0.06% | 58% (52%) | +2.10% |
| BTC | CPI | hot | 69 | -0.08% | 45% | 1.36x* | +0.11% | 51% (52%) | -0.44% |
| BTC | CPI | inline | 15 | -0.10% | 47% | 1.08x | +0.21% | 40% (52%) | +2.38% |
| BTC | CPI | core_cool | 55 | +0.10% | 51% | 1.15x | +0.12% | 49% (52%) | +1.05% |
| BTC | CPI | core_hot | 48 | -0.46% | 48% | 1.45x** | -0.67% | 56% (52%) | -1.25% |
| BTC | CPI | core_inline | 40 | +0.77% | 52% | 1.32x* | +0.98% | 52% (52%) | +3.29%* |
| BTC | PPI | all | 145 | -0.53%* | 48% | 1.16x | -0.31% | 53% (52%) | -0.08% |
| BTC | PPI | cool | 57 | -0.66%* | 47% | 1.25x* | -0.47% | 51% (52%) | -0.92% |
| BTC | PPI | hot | 77 | -0.42% | 49% | 1.15x | -0.06% | 58% (52%) | +1.03% |
| BTC | PPI | inline | 11 | -0.56% | 36% | 0.77x | -1.29% | 27% (52%) | -3.46% |
| BTC | FOMC | all | 102 | +0.44% | 57% | 1.23x* | +0.51% | 52% (52%) | +0.01% |
| BTC | FOMC | cut | 11 | -0.21% | 36% | 0.98x | -0.58% | 36% (52%) | +0.24% |
| BTC | FOMC | hike | 21 | +0.02% | 67% | 1.12x | -0.05% | 76% (52%) | -1.62% |
| BTC | FOMC | hold | 70 | +0.66% | 57% | 1.31x* | +0.85% | 47% (52%) | +0.47% |
| BTC | FOMC | scheduled | 96 | +0.19% | 56% | 1.15x | +0.27% | 53% (52%) | -0.39% |
| BTC | FOMC | unscheduled | 6 | +4.33%** | 67% | 2.51x** | +4.35%* | 33% (52%) | +6.41% |
| PAXG | CPI | all | 85 | +0.29%* | 59% | 1.21x | +0.43%* | 56% (54%) | +0.60% |
| PAXG | CPI | cool | 34 | +0.70%** | 74% | 1.43x* | +0.68%* | 56% (54%) | +1.03%* |
| PAXG | CPI | hot | 40 | +0.07% | 52% | 1.08x | +0.36% | 57% (54%) | +0.40% |
| PAXG | CPI | inline | 9 | +0.12% | 44% | 0.79x | +0.32% | 56% (54%) | +0.38% |
| PAXG | CPI | core_cool | 38 | +0.82%** | 79% | 1.43x* | +0.88%** | 55% (54%) | +1.30%* |
| PAXG | CPI | core_hot | 24 | -0.22% | 50% | 1.05x | +0.16% | 50% (54%) | -0.13% |
| PAXG | CPI | core_inline | 21 | +0.09% | 38% | 0.92x | +0.13% | 67% (54%) | +0.39% |
| PAXG | PPI | all | 85 | -0.14% | 51% | 1.41x** | -0.20% | 51% (54%) | +0.19% |
| PAXG | PPI | cool | 32 | +0.21% | 59% | 1.01x | +0.20% | 50% (54%) | +0.69% |
| PAXG | PPI | hot | 47 | -0.21% | 43% | 1.38x* | -0.27% | 49% (54%) | +0.15% |
| PAXG | PPI | inline | 6 | -1.52%** | 67% | 3.74x** | -1.86%** | 67% (54%) | -2.20%* |
| PAXG | FOMC | all | 62 | +0.32%* | 63% | 1.54x** | +0.14% | 47% (54%) | -0.04% |
| PAXG | FOMC | cut | 9 | -0.05% | 44% | 1.83x* | -0.16% | 67% (54%) | -0.04% |
| PAXG | FOMC | hike | 12 | +0.56%* | 75% | 1.13x | +0.78%* | 33% (54%) | +0.44% |
| PAXG | FOMC | hold | 41 | +0.33%* | 63% | 1.59x** | +0.02% | 46% (54%) | -0.19% |
| PAXG | FOMC | scheduled | 56 | +0.19% | 61% | 1.44x** | +0.04% | 45% (54%) | -0.45%* |
| PAXG | FOMC | unscheduled | 6 | +1.54%** | 83% | 2.48x* | +1.13%* | 67% (54%) | +3.75%** |

Gold futures settle 13:30 ET, before the 14:00 FOMC statement: for GOLD read FOMC on `day0+1`. US10Y values are bp changes.

## 3. Party regimes -- calendar-year returns

| series | era | by | group | years | mean | median | up | rest mean | p |
|---|---|---|---|---|---|---|---|---|---|
| GOLD_monthly | all | config | divided | 35 | +3.39% | +0.62% | 51% | +18.01% | 0.02* |
| GOLD_monthly | all | config | unified_D | 10 | +20.14% | +17.24% | 80% | +5.89% | 0.05* |
| GOLD_monthly | all | config | unified_R | 9 | +15.64% | +14.31% | 89% | +7.11% | 0.25 |
| GOLD_monthly | all | president | D | 24 | +7.84% | +2.40% | 62% | +9.09% | 0.83 |
| GOLD_monthly | all | president | R | 30 | +9.09% | +8.22% | 63% | +7.84% | 0.82 |
| GOLD_monthly | all | cycle_year | 1 | 14 | +7.14% | +5.34% | 64% | +9.02% | 0.79 |
| GOLD_monthly | all | cycle_year | 2 | 13 | +12.11% | +8.19% | 69% | +7.40% | 0.51 |
| GOLD_monthly | all | cycle_year | 3 | 13 | +10.16% | +11.94% | 62% | +8.02% | 0.76 |
| GOLD_monthly | all | cycle_year | 4 | 14 | +5.09% | +2.16% | 57% | +9.74% | 0.49 |
| SPX | all | config | divided | 44 | +8.39% | +12.14% | 75% | +6.85% | 0.68 |
| SPX | all | config | unified_D | 20 | +7.41% | +11.37% | 75% | +7.88% | 0.91 |
| SPX | all | config | unified_R | 11 | +5.81% | +8.61% | 64% | +8.09% | 0.67 |
| SPX | all | president | D | 34 | +10.42% | +12.11% | 76% | +5.54% | 0.18 |
| SPX | all | president | R | 41 | +5.54% | +8.61% | 71% | +10.42% | 0.20 |
| SPX | all | cycle_year | 1 | 19 | +6.72% | +8.67% | 63% | +8.10% | 0.75 |
| SPX | all | cycle_year | 2 | 18 | +1.80% | +0.58% | 56% | +9.63% | 0.08* |
| SPX | all | cycle_year | 3 | 19 | +15.44% | +17.30% | 89% | +5.15% | 0.01* |
| SPX | all | cycle_year | 4 | 19 | +6.75% | +11.14% | 84% | +8.09% | 0.77 |
| GOLD_monthly | 1980+ | config | divided | 30 | +0.16% | -0.56% | 50% | +13.75% | 0.00* |
| GOLD_monthly | 1980+ | config | unified_D | 7 | +11.31% | +13.39% | 71% | +3.74% | 0.25 |
| GOLD_monthly | 1980+ | config | unified_R | 9 | +15.64% | +14.31% | 89% | +2.27% | 0.03* |
| GOLD_monthly | 1980+ | president | D | 21 | +3.14% | +1.03% | 57% | +6.36% | 0.50 |
| GOLD_monthly | 1980+ | president | R | 25 | +6.36% | +8.19% | 64% | +3.14% | 0.51 |
| GOLD_monthly | 1980+ | cycle_year | 1 | 12 | +2.57% | +1.23% | 58% | +5.71% | 0.59 |
| GOLD_monthly | 1980+ | cycle_year | 2 | 11 | +7.00% | +1.03% | 64% | +4.22% | 0.61 |
| GOLD_monthly | 1980+ | cycle_year | 3 | 11 | +7.44% | +11.94% | 64% | +4.09% | 0.55 |
| GOLD_monthly | 1980+ | cycle_year | 4 | 12 | +2.93% | +2.16% | 58% | +5.58% | 0.63 |
| SPX | 1980+ | config | divided | 30 | +10.59% | +13.71% | 80% | +6.07% | 0.38 |
| SPX | 1980+ | config | unified_D | 7 | +9.07% | +12.03% | 71% | +9.01% | 0.99 |
| SPX | 1980+ | config | unified_R | 9 | +3.74% | +8.61% | 67% | +10.31% | 0.27 |
| SPX | 1980+ | president | D | 21 | +12.83% | +17.84% | 76% | +5.82% | 0.14 |
| SPX | 1980+ | president | R | 25 | +5.82% | +11.69% | 76% | +12.83% | 0.15 |
| SPX | 1980+ | cycle_year | 1 | 12 | +13.65% | +19.41% | 83% | +7.39% | 0.26 |
| SPX | 1980+ | cycle_year | 2 | 11 | +2.15% | +10.79% | 55% | +11.18% | 0.09* |
| SPX | 1980+ | cycle_year | 3 | 11 | +14.70% | +17.84% | 82% | +7.24% | 0.19 |
| SPX | 1980+ | cycle_year | 4 | 12 | +5.49% | +10.40% | 83% | +10.27% | 0.37 |

cycle_year: 1 = inauguration year, 2 = midterm year, 3 = pre-election, 4 = election year. 2027 is cycle year 3 under divided government (R president, D Congress).

## 4. Now -- 2026 midterm

Result (early AP): House D, Senate D, President R -> divided; White-House party lost 2 chamber(s). Closest history: 1954, 1994, 2006 (president's party lost both chambers).

| kind | series | horizon | value | detail |
|---|---|---|---|---|
| realized_since_2026_midterm | GOLD | so_far | -11.41% | 2026-11-03 -> 2026-11-20, 13 bars, last=3515 |
| realized_since_2026_midterm | SPX | so_far | -9.10% | 2026-11-03 -> 2026-11-20, 13 bars, last=6910 |
| realized_since_2026_midterm | DXY | so_far | +1.89% | 2026-11-03 -> 2026-11-20, 13 bars, last=103.8 |
| realized_since_2026_midterm | US10Y | so_far | -4bp | 2026-11-03 -> 2026-11-20, 13 bars, last=4.912 |
| realized_since_2026_midterm | BTC | so_far | -25.58% | 2026-11-03 -> 2026-11-21, 18 bars, last=5.989e+04 |
| realized_since_2026_midterm | PAXG | so_far | -10.63% | 2026-11-03 -> 2026-11-21, 18 bars, last=3542 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 1d | -1.50% | n=1 (2006) mean=-1.50% range -1.50%..-1.50% hit=0%; all-days mean +0.04%; median applied to now -> 3463 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 1w | -0.30% | n=1 (2006) mean=-0.30% range -0.30%..-0.30% hit=0%; all-days mean +0.20%; median applied to now -> 3505 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 1m | +0.06% | n=1 (2006) mean=+0.06% range +0.06%..+0.06% hit=100%; all-days mean +0.85%; median applied to now -> 3518 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 3m | +6.47% | n=1 (2006) mean=+6.47% range +6.47%..+6.47% hit=100%; all-days mean +2.65%; median applied to now -> 3750 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 6m | +6.93% | n=1 (2006) mean=+6.93% range +6.93%..+6.93% hit=100%; all-days mean +5.38%; median applied to now -> 3768 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD | 1y | +28.88% | n=1 (2006) mean=+28.88% range +28.88%..+28.88% hit=100%; all-days mean +11.18%; median applied to now -> 4692 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD_monthly | 1m | +2.69% | n=2 (1994 2006) mean=+2.69% range -1.55%..+6.92% hit=50%; all-days mean +0.70%; median applied to now -> 3611 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD_monthly | 3m | +2.27% | n=2 (1994 2006) mean=+2.27% range -2.86%..+7.40% hit=50%; all-days mean +2.12%; median applied to now -> 3596 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD_monthly | 6m | +7.49% | n=2 (1994 2006) mean=+7.49% range +0.26%..+14.73% hit=100%; all-days mean +4.24%; median applied to now -> 3789 |
| analog:midterm_WH_party_lost_both (2026 setup) | GOLD_monthly | 1y | +11.76% | n=2 (1994 2006) mean=+11.76% range -1.81%..+25.34% hit=50%; all-days mean +8.55%; median applied to now -> 3954 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 1d | +0.21% | n=3 (1954 1994 2006) mean=+0.73% range -0.05%..+2.02% hit=67%; all-days mean +0.02%; median applied to now -> 6925 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 1w | +0.75% | n=3 (1954 1994 2006) mean=+1.60% range -0.13%..+4.19% hit=67%; all-days mean +0.12%; median applied to now -> 6962 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 1m | +1.75% | n=3 (1954 1994 2006) mean=+1.52% range -4.43%..+7.25% hit=67%; all-days mean +0.51%; median applied to now -> 7033 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 3m | +3.92% | n=3 (1954 1994 2006) mean=+7.21% range +3.28%..+14.42% hit=100%; all-days mean +1.54%; median applied to now -> 7186 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 6m | +11.87% | n=3 (1954 1994 2006) mean=+12.48% range +8.52%..+17.05% hit=100%; all-days mean +3.07%; median applied to now -> 7782 |
| analog:midterm_WH_party_lost_both (2026 setup) | SPX | 1y | +23.04% | n=3 (1954 1994 2006) mean=+19.38% range +6.44%..+28.66% hit=100%; all-days mean +6.05%; median applied to now -> 8701 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 1d | -0.78% | n=4 (2006 2010 2018 2022) mean=-0.72% range -1.50%..+0.20% hit=25%; all-days mean +0.04%; median applied to now -> 3488 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 1w | +1.59% | n=4 (2006 2010 2018 2022) mean=+1.25% range -2.03%..+3.86% hit=50%; all-days mean +0.20%; median applied to now -> 3572 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 1m | +2.10% | n=4 (2006 2010 2018 2022) mean=+2.28% range +0.06%..+4.86% hit=100%; all-days mean +0.85%; median applied to now -> 3590 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 3m | +6.78% | n=4 (2006 2010 2018 2022) mean=+5.19% range -1.85%..+9.05% hit=75%; all-days mean +2.65%; median applied to now -> 3762 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 6m | +8.99% | n=4 (2006 2010 2018 2022) mean=+9.81% range +4.93%..+16.33% hit=100%; all-days mean +5.38%; median applied to now -> 3846 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD | 1y | +20.58% | n=4 (2006 2010 2018 2022) mean=+20.96% range +13.79%..+28.88% hit=100%; all-days mean +11.18%; median applied to now -> 4319 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD_monthly | 1m | +2.06% | n=5 (1994 2006 2010 2018 2022) mean=+2.31% range -1.55%..+6.92% hit=80%; all-days mean +0.70%; median applied to now -> 3589 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD_monthly | 3m | +6.14% | n=5 (1994 2006 2010 2018 2022) mean=+5.03% range -2.86%..+13.16% hit=80%; all-days mean +2.12%; median applied to now -> 3738 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD_monthly | 6m | +9.86% | n=5 (1994 2006 2010 2018 2022) mean=+9.78% range +0.26%..+18.39% hit=100%; all-days mean +4.24%; median applied to now -> 3880 |
| analog:midterm_unified_to_divided (2026 setup) | GOLD_monthly | 1y | +20.74% | n=5 (1994 2006 2010 2018 2022) mean=+16.00% range -1.81%..+25.34% hit=80%; all-days mean +8.55%; median applied to now -> 4326 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 1d | +0.29% | n=6 (1954 1994 2006 2010 2018 2022) mean=+0.42% range -2.10%..+2.10% hit=67%; all-days mean +0.02%; median applied to now -> 6930 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 1w | +1.20% | n=6 (1954 1994 2006 2010 2018 2022) mean=+1.57% range -1.21%..+4.19% hit=67%; all-days mean +0.12%; median applied to now -> 6994 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 1m | +2.03% | n=6 (1954 1994 2006 2010 2018 2022) mean=+0.97% range -4.54%..+7.25% hit=67%; all-days mean +0.51%; median applied to now -> 7052 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 3m | +5.16% | n=6 (1954 1994 2006 2010 2018 2022) mean=+5.86% range -1.74%..+14.42% hit=83%; all-days mean +1.54%; median applied to now -> 7277 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 6m | +10.20% | n=6 (1954 1994 2006 2010 2018 2022) mean=+10.27% range +4.47%..+17.05% hit=100%; all-days mean +3.07%; median applied to now -> 7652 |
| analog:midterm_unified_to_divided (2026 setup) | SPX | 1y | +12.01% | n=6 (1954 1994 2006 2010 2018 2022) mean=+14.03% range +2.05%..+28.66% hit=100%; all-days mean +6.05%; median applied to now -> 7792 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 1d | -7.21% | n=2 (2018 2022) mean=-7.21% range -15.49%..+1.06% hit=50%; all-days mean +0.11%; median applied to now -> 5.572e+04 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 1w | -5.47% | n=2 (2018 2022) mean=-5.47% range -9.36%..-1.58% hit=0%; all-days mean +0.79%; median applied to now -> 5.67e+04 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 1m | -34.01% | n=2 (2018 2022) mean=-34.01% range -60.70%..-7.31% hit=0%; all-days mean +3.56%; median applied to now -> 4.262e+04 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 3m | -19.79% | n=2 (2018 2022) mean=-19.79% range -62.27%..+22.69% hit=50%; all-days mean +11.18%; median applied to now -> 4.914e+04 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 6m | +14.85% | n=2 (2018 2022) mean=+14.85% range -10.29%..+39.99% hit=50%; all-days mean +23.19%; median applied to now -> 6.948e+04 |
| analog:midterm_unified_to_divided (2026 setup) | BTC | 1y | +51.23% | n=2 (2018 2022) mean=+51.23% range +37.08%..+65.39% hit=100%; all-days mean +50.06%; median applied to now -> 9.997e+04 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 1d | -0.28% | n=1 (2022) mean=-0.28% range -0.28%..-0.28% hit=0%; all-days mean +0.03%; median applied to now -> 3532 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 1w | +4.19% | n=1 (2022) mean=+4.19% range +4.19%..+4.19% hit=100%; all-days mean +0.24%; median applied to now -> 3694 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 1m | +5.04% | n=1 (2022) mean=+5.04% range +5.04%..+5.04% hit=100%; all-days mean +1.10%; median applied to now -> 3725 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 3m | +9.00% | n=1 (2022) mean=+9.00% range +9.00%..+9.00% hit=100%; all-days mean +3.69%; median applied to now -> 3876 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 6m | +18.19% | n=1 (2022) mean=+18.19% range +18.19%..+18.19% hit=100%; all-days mean +7.50%; median applied to now -> 4249 |
| analog:midterm_unified_to_divided (2026 setup) | PAXG | 1y | +12.73% | n=1 (2022) mean=+12.73% range +12.73%..+12.73% hit=100%; all-days mean +15.81%; median applied to now -> 4023 |
| analog:midterm | GOLD | 1d | -0.83% | n=6 (2002 2006 2010 2014 2018 2022) mean=-0.83% range -1.90%..+0.20% hit=17%; all-days mean +0.04%; median applied to now -> 3486 |
| analog:midterm | GOLD | 1w | +0.83% | n=6 (2002 2006 2010 2014 2018 2022) mean=+1.10% range -2.03%..+3.86% hit=50%; all-days mean +0.20%; median applied to now -> 3545 |
| analog:midterm | GOLD | 1m | +2.43% | n=6 (2002 2006 2010 2014 2018 2022) mean=+2.50% range +0.06%..+4.86% hit=100%; all-days mean +0.85%; median applied to now -> 3602 |
| analog:midterm | GOLD | 3m | +7.44% | n=6 (2002 2006 2010 2014 2018 2022) mean=+7.27% range -1.85%..+15.06% hit=83%; all-days mean +2.65%; median applied to now -> 3787 |
| analog:midterm | GOLD | 6m | +8.03% | n=6 (2002 2006 2010 2014 2018 2022) mean=+8.28% range +1.28%..+16.33% hit=100%; all-days mean +5.38%; median applied to now -> 3809 |
| analog:midterm | GOLD | 1y | +17.92% | n=6 (2002 2006 2010 2014 2018 2022) mean=+16.06% range -5.36%..+28.88% hit=83%; all-days mean +11.18%; median applied to now -> 4205 |
| analog:midterm | GOLD_monthly | 1m | +0.26% | n=13 (1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+0.28% range -9.71%..+13.51% hit=54%; all-days mean +0.70%; median applied to now -> 3525 |
| analog:midterm | GOLD_monthly | 3m | +2.35% | n=13 (1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+4.35% range -3.85%..+13.16% hit=69%; all-days mean +2.12%; median applied to now -> 3599 |
| analog:midterm | GOLD_monthly | 6m | +3.41% | n=13 (1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+4.41% range -6.23%..+18.39% hit=77%; all-days mean +4.24%; median applied to now -> 3637 |
| analog:midterm | GOLD_monthly | 1y | +9.23% | n=13 (1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+10.61% range -10.61%..+54.63% hit=62%; all-days mean +8.55%; median applied to now -> 3855 |
| analog:midterm | SPX | 1d | +0.62% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+0.56% range -2.10%..+3.84% hit=79%; all-days mean +0.02%; median applied to now -> 6953 |
| analog:midterm | SPX | 1w | +1.36% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+1.08% range -3.61%..+4.19% hit=74%; all-days mean +0.12%; median applied to now -> 7005 |
| analog:midterm | SPX | 1m | +2.32% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+1.46% range -12.73%..+7.56% hit=79%; all-days mean +0.51%; median applied to now -> 7072 |
| analog:midterm | SPX | 3m | +6.41% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+7.01% range -8.82%..+14.42% hit=89%; all-days mean +1.54%; median applied to now -> 7368 |
| analog:midterm | SPX | 6m | +14.52% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+12.62% range +0.53%..+20.88% hit=100%; all-days mean +3.07%; median applied to now -> 7991 |
| analog:midterm | SPX | 1y | +12.72% | n=19 (1950 1954 1958 1962 1966 1970 1974 1978 1982 1986 1990 1994 1998 2002 2006 2010 2014 2018 2022) mean=+13.61% range +1.86%..+28.66% hit=100%; all-days mean +6.05%; median applied to now -> 7848 |
| analog:midterm | BTC | 1d | +1.06% | n=3 (2014 2018 2022) mean=-3.91% range -15.49%..+2.69% hit=67%; all-days mean +0.11%; median applied to now -> 6.053e+04 |
| analog:midterm | BTC | 1w | -1.58% | n=3 (2014 2018 2022) mean=-0.09% range -9.36%..+10.67% hit=33%; all-days mean +0.79%; median applied to now -> 5.895e+04 |
| analog:midterm | BTC | 1m | -7.31% | n=3 (2014 2018 2022) mean=-18.94% range -60.70%..+11.18% hit=33%; all-days mean +3.56%; median applied to now -> 5.567e+04 |
| analog:midterm | BTC | 3m | -37.45% | n=3 (2014 2018 2022) mean=-25.67% range -62.27%..+22.69% hit=33%; all-days mean +11.18%; median applied to now -> 4.118e+04 |
| analog:midterm | BTC | 6m | -10.29% | n=3 (2014 2018 2022) mean=-1.30% range -33.62%..+39.99% hit=33%; all-days mean +23.19%; median applied to now -> 5.404e+04 |
| analog:midterm | BTC | 1y | +37.08% | n=3 (2014 2018 2022) mean=+41.47% range +21.94%..+65.39% hit=100%; all-days mean +50.06%; median applied to now -> 8.677e+04 |
| analog:midterm | PAXG | 1d | -0.28% | n=1 (2022) mean=-0.28% range -0.28%..-0.28% hit=0%; all-days mean +0.03%; median applied to now -> 3532 |
| analog:midterm | PAXG | 1w | +4.19% | n=1 (2022) mean=+4.19% range +4.19%..+4.19% hit=100%; all-days mean +0.24%; median applied to now -> 3694 |
| analog:midterm | PAXG | 1m | +5.04% | n=1 (2022) mean=+5.04% range +5.04%..+5.04% hit=100%; all-days mean +1.10%; median applied to now -> 3725 |
| analog:midterm | PAXG | 3m | +9.00% | n=1 (2022) mean=+9.00% range +9.00%..+9.00% hit=100%; all-days mean +3.69%; median applied to now -> 3876 |
| analog:midterm | PAXG | 6m | +18.19% | n=1 (2022) mean=+18.19% range +18.19%..+18.19% hit=100%; all-days mean +7.50%; median applied to now -> 4249 |
| analog:midterm | PAXG | 1y | +12.73% | n=1 (2022) mean=+12.73% range +12.73%..+12.73% hit=100%; all-days mean +15.81%; median applied to now -> 4023 |
