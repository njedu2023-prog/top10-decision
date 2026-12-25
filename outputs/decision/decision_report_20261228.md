# Decision Report (20261228)

- signal_date: **20261225**
- exec_date: **20261228**
- exit_date: **20261229**
- requested_trade_date: **20261225**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.1647,volatility_mean=0.0475**
- guardrail_reason: **CAUTION:tail_risk_mean=0.1647**
- input_mode: **pred_plus_fs**
- fs_degrade_reason: **none**

## Input Status

- pred_loaded: **True**
- pred_rows: **23**
- features_base_loaded: **True**
- features_base_rows: **5577**
- features_limit_loaded: **True**
- features_limit_rows: **5577**
- truth_close_loaded: **True**
- truth_close_rows: **5577**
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
- available_rows: **23** / **23**
- hard_risk_rows: **2**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.003835**

## Decision Diagnostics

- primary_no_trade_reason: **selected_positive_weight**
- rows_scored: **23**
- selected_rows: **4**
- positive_ev_rows: **4**
- positive_ev_base_rows: **4**
- positive_e_ret_rows: **22**
- high_pfill_rows: **0**
- low_risk_rows: **4**
- max_EV: **0.002154**
- max_EV_base: **0.002154**
- max_E_ret: **0.019714**
- mean_cost: **0.001579**
- mean_risk_penalty: **0.015671**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261225.csv`
- execution_table: `data/decision/decision_execution_20261228.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261228.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261225.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 002212.SZ | 天融信 | 2→3 | 0.07 | 0.002154 | 0.697326 | 0.01584 | 0.001152 | 0.00774 |
| 2 | 002101.SZ | 广东鸿图 | 4→5 | 0.07 | 0.00061 | 0.69534 | 0.019714 | 0.001969 | 0.011129 |
| 3 | 600152.SH | 维科技术 | 1→2 | 0.07 | 0.000161 | 0.732692 | 0.013645 | 0.001361 | 0.008476 |
| 4 | 600293.SH | 三峡新材 | 2→3 | 0.07 | 0.000064 | 0.746036 | 0.014645 | 0.001228 | 0.009634 |

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 5 | 002882.SZ | 金龙羽 | 1→2 | 0 | -0.000467 | 0.726288 | 0.011483 | 0.001143 | 0.007664 |
| 6 | 600579.SH | 中化装备 | 2→3 | 0 | -0.001886 | 0.710928 | 0.014035 | 0.001121 | 0.010744 |
| 7 | 603906.SH | 龙蟠科技 | 1→2 | 0 | -0.002102 | 0.729672 | 0.017104 | 0.001227 | 0.013354 |
| 8 | 600868.SH | 梅雁吉祥 | 1→2 | 0 | -0.002923 | 0.784133 | 0.014739 | 0.001467 | 0.013013 |
| 9 | 000985.SZ | 大庆华科 | 2→3 | 0 | -0.004815 | 0.690127 | 0.016247 | 0.001321 | 0.014706 |
| 10 | 600120.SH | 浙江东方 | 1→2 | 0 | -0.005271 | 0.782297 | 0.015262 | 0.001496 | 0.015715 |
| 11 | 002012.SZ | 凯恩股份 | 1→2 | 0 | -0.005319 | 0.717403 | 0.015329 | 0.001962 | 0.014354 |
| 12 | 002645.SZ | 华宏科技 | 1→2 | 0 | -0.005782 | 0.732344 | 0.015313 | 0.001266 | 0.01573 |
| 13 | 002702.SZ | 海欣食品 | 1→2 | 0 | -0.005796 | 0.801678 | 0.014889 | 0.001605 | 0.016127 |
| 14 | 002889.SZ | 东方嘉盛 | 1→2 | 0 | -0.005803 | 0.816454 | 0.014002 | 0.001639 | 0.015596 |
| 15 | 603138.SH | 海量数据 | 1→2 | 0 | -0.006392 | 0.738123 | 0.01461 | 0.00128 | 0.015896 |
| 16 | 603232.SH | 格尔软件 | 1→2 | 0 | -0.00796 | 0.724436 | 0.015432 | 0.002137 | 0.017003 |
| 17 | 600392.SH | 盛和资源 | 1→2 | 0 | -0.007961 | 0.750381 | 0.014401 | 0.001428 | 0.017339 |
| 18 | 002474.SZ | 榕基软件 | 1→2 | 0 | -0.008433 | 0.797979 | 0.013302 | 0.001819 | 0.017228 |
| 19 | 002439.SZ | 启明星辰 | 1→2 | 0 | -0.009601 | 0.850888 | 0.016592 | 0.002124 | 0.021595 |
| 20 | 603221.SH | 爱丽家居 | 3→4 | 0 | -0.011863 | 0.832623 | 0.012474 | 0.001704 | 0.020544 |
| 21 | 002104.SZ | 恒宝股份 | 3→4 | 0 | -0.01324 | 0.792175 | 0.01239 | 0.002123 | 0.020933 |
| 22 | 002235.SZ | 安妮股份 | 1→2 | 0 | -0.026352 | 0.593854 | 0.00242 | 0.001492 | 0.026297 |
| 23 | 600058.SH | 五矿发展 | 1→2 | 0 | -0.032793 | 0.572325 | -0.001602 | 0.002253 | 0.029623 |

