# Decision Report (20261217)

- signal_date: **20261216**
- exec_date: **20261217**
- exit_date: **20261218**
- requested_trade_date: **auto**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.1742,volatility_mean=0.0482,intraday_risk_mean=0.750**
- guardrail_reason: **CAUTION:intraday_risk_mean=0.750,tail_risk_mean=0.1742**
- input_mode: **pred_plus_fs**
- fs_degrade_reason: **none**

## Input Status

- pred_loaded: **True**
- pred_rows: **29**
- features_base_loaded: **True**
- features_base_rows: **5576**
- features_limit_loaded: **True**
- features_limit_rows: **5576**
- truth_close_loaded: **True**
- truth_close_rows: **5576**
- meta_loaded: **True**

## Engine Status

- p_fill_pred_src: **rule**
- p_fill_model_loaded: **True**
- p_fill_model_kind: **lgbm**
- p_fill_degrade_reason: **model_rejected_by_learning_acceptance:model_meta_not_trained**
- eret_pred_src: **rule**
- eret_model_loaded: **True**
- eret_model_kind: **none**
- eret_degrade_reason: **model_rejected_by_learning_acceptance:selected_model_pass_false**

## Intraday Risk Status

- fields_present: **True**
- available_rows: **0** / **29**
- hard_risk_rows: **0**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.012**

## Decision Diagnostics

- primary_no_trade_reason: **positive_e_ret_cannot_cover_cost_and_risk**
- rows_scored: **29**
- selected_rows: **0**
- positive_ev_rows: **0**
- positive_ev_base_rows: **0**
- positive_e_ret_rows: **29**
- high_pfill_rows: **0**
- low_risk_rows: **0**
- max_EV: **-0.010866**
- max_EV_base: **-0.010866**
- max_E_ret: **0.013643**
- mean_cost: **0.001622**
- mean_risk_penalty: **0.020846**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261216.csv`
- execution_table: `data/decision/decision_execution_20261217.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261217.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261216.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 002133.SZ | 广宇集团 | 2→3 | 0 | -0.010866 | 0.573489 | 0.011476 | 0.001376 | 0.016071 |
| 2 | 600592.SH | 龙溪股份 | 1→2 | 0 | -0.012067 | 0.630569 | 0.009219 | 0.001196 | 0.016684 |
| 3 | 600877.SH | 电科芯片 | 2→3 | 0 | -0.012732 | 0.615654 | 0.00897 | 0.001176 | 0.017078 |
| 4 | 002641.SZ | 公元股份 | 1→2 | 0 | -0.013644 | 0.572868 | 0.013643 | 0.002235 | 0.019225 |
| 5 | 603040.SH | 新坐标 | 1→2 | 0 | -0.014012 | 0.623651 | 0.009861 | 0.001208 | 0.018954 |
| 6 | 600376.SH | 首开股份 | 3→4 | 0 | -0.01515 | 0.605918 | 0.011725 | 0.002116 | 0.020138 |
| 7 | 002472.SZ | 双环传动 | 1→2 | 0 | -0.015257 | 0.76442 | 0.010725 | 0.0018 | 0.021656 |
| 8 | 603926.SH | 铁流股份 | 2→3 | 0 | -0.015599 | 0.67514 | 0.009851 | 0.001267 | 0.020983 |
| 9 | 000068.SZ | 华控赛格 | 1→2 | 0 | -0.015653 | 0.610828 | 0.009201 | 0.002123 | 0.019151 |
| 10 | 603933.SH | 睿能科技 | 1→2 | 0 | -0.01568 | 0.607131 | 0.010039 | 0.001841 | 0.019934 |
| 11 | 603098.SH | 森特股份 | 1→2 | 0 | -0.015694 | 0.606235 | 0.009472 | 0.001928 | 0.019508 |
| 12 | 600793.SH | 宜宾纸业 | 1→2 | 0 | -0.015709 | 0.715948 | 0.010098 | 0.001507 | 0.021432 |
| 13 | 002045.SZ | 国光电器 | 1→2 | 0 | -0.015727 | 0.571741 | 0.008786 | 0.001208 | 0.019542 |
| 14 | 000586.SZ | 汇源通信 | 1→2 | 0 | -0.015817 | 0.626434 | 0.011014 | 0.001266 | 0.02145 |
| 15 | 601777.SH | 千里科技 | 1→2 | 0 | -0.015997 | 0.602015 | 0.011202 | 0.002241 | 0.0205 |
| 16 | 000546.SZ | 金圆股份 | 1→2 | 0 | -0.016102 | 0.611584 | 0.009419 | 0.002016 | 0.019846 |
| 17 | 603399.SH | 永杉锂业 | 1→2 | 0 | -0.016106 | 0.655284 | 0.008814 | 0.001277 | 0.020605 |
| 18 | 601908.SH | 京运通 | 1→2 | 0 | -0.016714 | 0.651943 | 0.009816 | 0.001537 | 0.021577 |
| 19 | 000676.SZ | 智度股份 | 1→2 | 0 | -0.016812 | 0.6516 | 0.009583 | 0.001243 | 0.021814 |
| 20 | 603728.SH | 鸣志电器 | 1→2 | 0 | -0.017028 | 0.634518 | 0.011517 | 0.001333 | 0.023002 |
| 21 | 002009.SZ | 天奇股份 | 1→2 | 0 | -0.017186 | 0.676515 | 0.009365 | 0.001519 | 0.022002 |
| 22 | 003021.SZ | 兆威机电 | 2→3 | 0 | -0.017249 | 0.632299 | 0.011003 | 0.001254 | 0.022952 |
| 23 | 002212.SZ | 天融信 | 1→2 | 0 | -0.017263 | 0.641999 | 0.009736 | 0.001239 | 0.022275 |
| 24 | 002692.SZ | 远程股份 | 1→2 | 0 | -0.017756 | 0.765143 | 0.008771 | 0.001981 | 0.022486 |
| 25 | 002979.SZ | 雷赛智能 | 1→2 | 0 | -0.01784 | 0.717942 | 0.008066 | 0.001645 | 0.021985 |
| 26 | 600103.SH | 青山纸业 | 1→2 | 0 | -0.017896 | 0.668053 | 0.010504 | 0.001613 | 0.0233 |
| 27 | 000818.SZ | 航锦科技 | 1→2 | 0 | -0.017948 | 0.659235 | 0.008657 | 0.00123 | 0.022425 |
| 28 | 603196.SH | 璞源材料 | 1→2 | 0 | -0.017979 | 0.64907 | 0.007971 | 0.001903 | 0.02125 |
| 29 | 002467.SZ | 二六三 | 1→2 | 0 | -0.023924 | 0.720838 | 0.007692 | 0.002766 | 0.026703 |

