# Decision Report (20261217)

- signal_date: **20261216**
- exec_date: **20261217**
- exit_date: **20261218**
- requested_trade_date: **20261216**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.1742,volatility_mean=0.0482**
- guardrail_reason: **CAUTION:open_board_max=5.0,tail_risk_mean=0.1742**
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
- available_rows: **29** / **29**
- hard_risk_rows: **4**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.004497**

## Decision Diagnostics

- primary_no_trade_reason: **selected_positive_weight**
- rows_scored: **29**
- selected_rows: **2**
- positive_ev_rows: **2**
- positive_ev_base_rows: **2**
- positive_e_ret_rows: **27**
- high_pfill_rows: **0**
- low_risk_rows: **2**
- max_EV: **0.002668**
- max_EV_base: **0.002668**
- max_E_ret: **0.019808**
- mean_cost: **0.001622**
- mean_risk_penalty: **0.017318**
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
| 1 | 002133.SZ | 广宇集团 | 2→3 | 0.07 | 0.002668 | 0.695422 | 0.018192 | 0.001376 | 0.008606 |
| 2 | 600376.SH | 首开股份 | 3→4 | 0.07 | 0.000039 | 0.730032 | 0.019808 | 0.002116 | 0.012305 |

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 3 | 600877.SH | 电科芯片 | 2→3 | 0 | -0.0004 | 0.734709 | 0.014384 | 0.001176 | 0.009792 |
| 4 | 600592.SH | 龙溪股份 | 1→2 | 0 | -0.001793 | 0.73628 | 0.013467 | 0.001196 | 0.010513 |
| 5 | 601777.SH | 千里科技 | 1→2 | 0 | -0.002388 | 0.724746 | 0.017276 | 0.002241 | 0.012668 |
| 6 | 002045.SZ | 国光电器 | 1→2 | 0 | -0.002814 | 0.691834 | 0.014738 | 0.001208 | 0.011801 |
| 7 | 603926.SH | 铁流股份 | 2→3 | 0 | -0.002957 | 0.77167 | 0.015464 | 0.001267 | 0.013623 |
| 8 | 603040.SH | 新坐标 | 1→2 | 0 | -0.005158 | 0.703869 | 0.013402 | 0.001208 | 0.013383 |
| 9 | 000068.SZ | 华控赛格 | 1→2 | 0 | -0.005223 | 0.718515 | 0.014498 | 0.002123 | 0.013517 |
| 10 | 603399.SH | 永杉锂业 | 1→2 | 0 | -0.006503 | 0.760375 | 0.012522 | 0.001277 | 0.014749 |
| 11 | 002009.SZ | 天奇股份 | 1→2 | 0 | -0.006544 | 0.780679 | 0.013663 | 0.001519 | 0.015691 |
| 12 | 600103.SH | 青山纸业 | 1→2 | 0 | -0.006676 | 0.768924 | 0.015301 | 0.001613 | 0.016827 |
| 13 | 603933.SH | 睿能科技 | 1→2 | 0 | -0.007151 | 0.709547 | 0.013132 | 0.001841 | 0.014628 |
| 14 | 000586.SZ | 汇源通信 | 1→2 | 0 | -0.007539 | 0.722547 | 0.013703 | 0.001266 | 0.016175 |
| 15 | 603098.SH | 森特股份 | 1→2 | 0 | -0.007557 | 0.674388 | 0.012328 | 0.001928 | 0.013943 |
| 16 | 000546.SZ | 金圆股份 | 1→2 | 0 | -0.007852 | 0.69867 | 0.013696 | 0.002016 | 0.015404 |
| 17 | 601908.SH | 京运通 | 1→2 | 0 | -0.007985 | 0.750443 | 0.014039 | 0.001537 | 0.016984 |
| 18 | 000676.SZ | 智度股份 | 1→2 | 0 | -0.008061 | 0.747415 | 0.013058 | 0.001243 | 0.016578 |
| 19 | 002212.SZ | 天融信 | 1→2 | 0 | -0.008332 | 0.728124 | 0.01367 | 0.001239 | 0.017047 |
| 20 | 000818.SZ | 航锦科技 | 1→2 | 0 | -0.008593 | 0.760523 | 0.012513 | 0.00123 | 0.016879 |
| 21 | 600793.SH | 宜宾纸业 | 1→2 | 0 | -0.010403 | 0.794923 | 0.013491 | 0.001507 | 0.01962 |
| 22 | 603728.SH | 鸣志电器 | 1→2 | 0 | -0.01193 | 0.710704 | 0.013593 | 0.001333 | 0.020257 |
| 23 | 603196.SH | 璞源材料 | 1→2 | 0 | -0.013524 | 0.738585 | 0.010964 | 0.001903 | 0.019719 |
| 24 | 002979.SZ | 雷赛智能 | 1→2 | 0 | -0.014775 | 0.766956 | 0.009595 | 0.001645 | 0.020488 |
| 25 | 002467.SZ | 二六三 | 1→2 | 0 | -0.015961 | 0.826558 | 0.012549 | 0.002766 | 0.023568 |
| 26 | 002641.SZ | 公元股份 | 1→2 | 0 | -0.02545 | 0.50079 | 0.004453 | 0.002235 | 0.025445 |
| 27 | 003021.SZ | 兆威机电 | 2→3 | 0 | -0.026974 | 0.560573 | 0.003844 | 0.001254 | 0.027875 |
| 28 | 002472.SZ | 双环传动 | 1→2 | 0 | -0.033811 | 0.633787 | -0.00056 | 0.0018 | 0.031656 |
| 29 | 002692.SZ | 远程股份 | 1→2 | 0 | -0.035279 | 0.682709 | -0.001189 | 0.001981 | 0.032486 |

