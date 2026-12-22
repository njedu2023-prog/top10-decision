# Decision Report (20261223)

- signal_date: **20261222**
- exec_date: **20261223**
- exit_date: **20261224**
- requested_trade_date: **20261222**
- regime: **RISK_ON**
- risk_budget: **1**
- regime_reason: **tail_risk_mean=0.1501**
- guardrail_reason: **CAUTION:tail_risk_mean=0.1501**
- input_mode: **pred_plus_fs**
- fs_degrade_reason: **none**

## Input Status

- pred_loaded: **True**
- pred_rows: **30**
- features_base_loaded: **True**
- features_base_rows: **5575**
- features_limit_loaded: **True**
- features_limit_rows: **5575**
- truth_close_loaded: **True**
- truth_close_rows: **5575**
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
- available_rows: **30** / **30**
- hard_risk_rows: **7**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.004501**

## Decision Diagnostics

- primary_no_trade_reason: **selected_positive_weight**
- rows_scored: **30**
- selected_rows: **4**
- positive_ev_rows: **4**
- positive_ev_base_rows: **4**
- positive_e_ret_rows: **27**
- high_pfill_rows: **0**
- low_risk_rows: **3**
- max_EV: **0.003294**
- max_EV_base: **0.003294**
- max_E_ret: **0.020925**
- mean_cost: **0.001779**
- mean_risk_penalty: **0.01828**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261222.csv`
- execution_table: `data/decision/decision_execution_20261223.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261223.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261222.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 000736.SZ | 中交发展 | 2→3 | 0.1 | 0.003294 | 0.678543 | 0.01906 | 0.001318 | 0.00832 |
| 2 | 603352.SH | 至信股份 | 1→2 | 0.1 | 0.001909 | 0.721474 | 0.013872 | 0.001151 | 0.006949 |
| 3 | 002406.SZ | 远东传动 | 1→2 | 0.1 | 0.000349 | 0.726321 | 0.015033 | 0.001331 | 0.009239 |
| 4 | 603696.SH | 安记食品 | 1→2 | 0.1 | 0.000093 | 0.731546 | 0.016356 | 0.001356 | 0.010517 |

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 5 | 000573.SZ | 粤宏远Ａ | 4→5 | 0 | -0.000206 | 0.700204 | 0.020925 | 0.002156 | 0.012702 |
| 6 | 603777.SH | 来伊份 | 2→3 | 0 | -0.00133 | 0.775713 | 0.016183 | 0.001224 | 0.012659 |
| 7 | 603196.SH | 璞源材料 | 1→2 | 0 | -0.002224 | 0.723828 | 0.013966 | 0.001214 | 0.011119 |
| 8 | 603080.SH | 新疆火炬 | 2→3 | 0 | -0.00389 | 0.853622 | 0.01889 | 0.002038 | 0.017976 |
| 9 | 603719.SH | 良品铺子 | 1→2 | 0 | -0.0045 | 0.714134 | 0.013454 | 0.001863 | 0.012245 |
| 10 | 603395.SH | 红四方 | 1→2 | 0 | -0.004691 | 0.739525 | 0.012167 | 0.001395 | 0.012293 |
| 11 | 002482.SZ | 广田集团 | 2→3 | 0 | -0.005064 | 0.735019 | 0.015889 | 0.002229 | 0.014513 |
| 12 | 603178.SH | 圣龙股份 | 1→2 | 0 | -0.005075 | 0.695335 | 0.015342 | 0.001755 | 0.013988 |
| 13 | 002366.SZ | 融发核电 | 1→2 | 0 | -0.00521 | 0.761443 | 0.01316 | 0.001298 | 0.013932 |
| 14 | 603712.SH | 七一二 | 2→3 | 0 | -0.005437 | 0.771002 | 0.013469 | 0.001406 | 0.014416 |
| 15 | 000796.SZ | 凯撒旅业 | 3→4 | 0 | -0.005613 | 0.762754 | 0.012785 | 0.001356 | 0.014009 |
| 16 | 000525.SZ | 红太阳 | 2→3 | 0 | -0.006676 | 0.76482 | 0.011842 | 0.001713 | 0.014021 |
| 17 | 000908.SZ | 石药景峰 | 1→2 | 0 | -0.007165 | 0.702531 | 0.014617 | 0.00217 | 0.015263 |
| 18 | 603293.SH | 埃泰克 | 2→3 | 0 | -0.008423 | 0.764887 | 0.015337 | 0.002041 | 0.018112 |
| 19 | 000795.SZ | 英洛华 | 1→2 | 0 | -0.011921 | 0.787664 | 0.010957 | 0.001471 | 0.01908 |
| 20 | 603677.SH | 奇精机械 | 1→2 | 0 | -0.012306 | 0.746639 | 0.012699 | 0.002141 | 0.019647 |
| 21 | 002662.SZ | 峰璟股份 | 1→2 | 0 | -0.012944 | 0.729689 | 0.012909 | 0.002308 | 0.020056 |
| 22 | 603755.SH | 日辰股份 | 1→2 | 0 | -0.013506 | 0.808502 | 0.011869 | 0.001823 | 0.02128 |
| 23 | 002642.SZ | 荣联科技 | 1→2 | 0 | -0.015421 | 0.840802 | 0.013667 | 0.003217 | 0.023695 |
| 24 | 002101.SZ | 广东鸿图 | 1→2 | 0 | -0.023009 | 0.542397 | 0.007571 | 0.002129 | 0.024986 |
| 25 | 000985.SZ | 大庆华科 | 1→2 | 0 | -0.026794 | 0.573684 | 0.002234 | 0.001311 | 0.026765 |
| 26 | 002918.SZ | 蒙娜丽莎 | 1→2 | 0 | -0.027207 | 0.581469 | 0.000393 | 0.001238 | 0.026198 |
| 27 | 603069.SH | 海汽集团 | 1→2 | 0 | -0.035372 | 0.617281 | -0.004314 | 0.001698 | 0.031012 |
| 28 | 001325.SZ | 元创股份 | 2→3 | 0 | -0.036628 | 0.661041 | 0.003204 | 0.002796 | 0.03595 |
| 29 | 605118.SH | 力鼎光电 | 2→3 | 0 | -0.037423 | 0.647161 | -0.004516 | 0.001769 | 0.03273 |
| 30 | 003026.SZ | 中晶科技 | 1→2 | 0 | -0.039427 | 0.650122 | -0.003473 | 0.002448 | 0.034721 |

