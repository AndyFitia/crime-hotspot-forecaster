# Portability results

## Experiment 1: model vs local baselines (held-out test split)

| city | time_step | status | model | val_mae | test_mae | best_baseline | best_baseline_test_mae | test_mae_gain_pct | test_area_period_mae | test_poisson_deviance | test_top10_hit_rate | best_baseline_test_top10_hit_rate | beats_all_baselines_val | beats_all_baselines_test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chicago | week | trained | hist_gradient_boosting_poisson | 2.750 | 2.729 | baseline_rolling_4_avg | 2.858 | 4.516 | 7.493 | 1.372 | 0.884 | 0.886 | True | True |
| madagascar | month | pending | - | - | - | - | - | - | - | - | - | - | - | - |
| san_francisco | week | trained | hist_gradient_boosting_poisson | 2.450 | 2.498 | baseline_rolling_4_avg | 2.603 | 4.036 | 7.560 | 1.681 | 0.838 | 0.832 | True | True |
| toronto | week | trained | hist_gradient_boosting_poisson | 1.122 | 1.123 | baseline_rolling_4_avg | 1.170 | 3.975 | 2.142 | 1.434 | 0.624 | 0.597 | True | True |
| uk_met | month | pending | - | - | - | - | - | - | - | - | - | - | - | - |

## Experiment 2: direct transfer chicago -> san_francisco

37 test periods, 2026-01-05 to 2026-09-14.

| predictor | mae | area_period_mae | poisson_deviance | top10_hit_rate |
| --- | --- | --- | --- | --- |
| chicago model, not retrained | 2.578 | 7.756 | 1.732 | 0.841 |
| san_francisco model, trained locally | 2.498 | 7.560 | 1.681 | 0.838 |
| baseline_last_period | 3.101 | 9.293 | 7.144 | 0.792 |
| baseline_rolling_4_avg | 2.603 | 7.718 | 2.458 | 0.832 |
| baseline_same_period_last_year | 3.637 | 11.377 | 7.967 | 0.778 |

Transfer MAE minus local MAE: +0.081 (+3.2%), 95% CI [+0.044, +0.116] (bootstrap over weeks).

Bias of predicted totals, by crime family:

| crime_family | transfer_bias_pct | local_bias_pct |
| --- | --- | --- |
| drugs | -11.930 | -7.471 |
| property | 6.384 | 2.409 |
| public_order | -3.115 | -3.141 |
| vehicle | 11.269 | 8.753 |
| violent | 8.107 | 2.414 |

## Experiment 3: learning curve on san_francisco

Model: hist_gradient_boosting_poisson. Mean over 6 consecutive 8-week evaluation blocks; each window also uses 4 warm-up weeks to compute lags.

| train_weeks | val_mae | val_area_period_mae | val_poisson_deviance | val_top10_hit_rate | baseline_mae | baseline_area_period_mae | beats_baseline | origins_won | n_origins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 2.870 | 8.753 | 2.040 | 0.800 | 2.595 | 7.701 | False | 0 | 6 |
| 8 | 2.727 | 8.332 | 1.903 | 0.825 | 2.595 | 7.701 | False | 0 | 6 |
| 12 | 2.694 | 8.247 | 1.859 | 0.815 | 2.595 | 7.701 | False | 1 | 6 |
| 26 | 2.572 | 7.820 | 1.777 | 0.833 | 2.595 | 7.701 | False | 4 | 6 |
| 52 | 2.558 | 7.637 | 1.733 | 0.840 | 2.595 | 7.701 | True | 4 | 6 |

Minimum local history that beats the best baseline: **52 weeks**.
