# Decision Report (20261224)

- signal_date: **20261223**
- exec_date: **20261224**
- exit_date: **20261225**
- requested_trade_date: **20261223**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.1813,volatility_mean=0.0483**
- guardrail_reason: **CAUTION:open_board_max=5.0,tail_risk_mean=0.1813**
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
- hard_risk_rows: **6**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.004593**

## Decision Diagnostics

- primary_no_trade_reason: **selected_positive_weight**
- rows_scored: **30**
- selected_rows: **4**
- positive_ev_rows: **4**
- positive_ev_base_rows: **4**
- positive_e_ret_rows: **28**
- high_pfill_rows: **0**
- low_risk_rows: **5**
- max_EV: **0.003465**
- max_EV_base: **0.003465**
- max_E_ret: **0.02273**
- mean_cost: **0.001766**
- mean_risk_penalty: **0.018525**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261223.csv`
- execution_table: `data/decision/decision_execution_20261224.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261224.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261223.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 002101.SZ | 广东鸿图 | 2→3 | 0.07 | 0.003465 | 0.746951 | 0.016916 | 0.001214 | 0.007956 |
| 2 | 000573.SZ | 粤宏远Ａ | 5→6 | 0.07 | 0.002573 | 0.701042 | 0.015787 | 0.001165 | 0.00733 |
| 3 | 603335.SH | 迪生力 | 1→2 | 0.07 | 0.002042 | 0.71718 | 0.016921 | 0.00114 | 0.008954 |
| 4 | 002519.SZ | 银河电子 | 1→2 | 0.07 | 0.001809 | 0.726296 | 0.014667 | 0.00124 | 0.007604 |

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 5 | 603696.SH | 安记食品 | 2→3 | 0 | -0.000697 | 0.757015 | 0.014083 | 0.00153 | 0.009828 |
| 6 | 002969.SZ | 嘉美包装 | 1→2 | 0 | -0.001964 | 0.616492 | 0.02273 | 0.002113 | 0.013865 |
| 7 | 002005.SZ | 德豪润达 | 1→2 | 0 | -0.002242 | 0.73742 | 0.016902 | 0.002364 | 0.012342 |
| 8 | 002191.SZ | 劲嘉股份 | 1→2 | 0 | -0.002983 | 0.785681 | 0.014858 | 0.001499 | 0.013157 |
| 9 | 002918.SZ | 蒙娜丽莎 | 2→3 | 0 | -0.004066 | 0.746045 | 0.013903 | 0.001518 | 0.01292 |
| 10 | 003043.SZ | 华亚智能 | 1→2 | 0 | -0.006281 | 0.744873 | 0.01356 | 0.001233 | 0.015148 |
| 11 | 003039.SZ | 顺控发展 | 1→2 | 0 | -0.006365 | 0.67358 | 0.012146 | 0.001741 | 0.012805 |
| 12 | 600467.SH | 好当家 | 1→2 | 0 | -0.006626 | 0.732908 | 0.011646 | 0.001656 | 0.013506 |
| 13 | 603122.SH | 合富中国 | 1→2 | 0 | -0.007004 | 0.759856 | 0.013132 | 0.001388 | 0.015595 |
| 14 | 603221.SH | 爱丽家居 | 1→2 | 0 | -0.007848 | 0.699574 | 0.013865 | 0.001905 | 0.015643 |
| 15 | 001296.SZ | 长江材料 | 1→2 | 0 | -0.007936 | 0.789493 | 0.010687 | 0.001417 | 0.014956 |
| 16 | 603307.SH | 扬州金泉 | 1→2 | 0 | -0.008774 | 0.762753 | 0.012758 | 0.001356 | 0.017149 |
| 17 | 603880.SH | 南卫股份 | 1→2 | 0 | -0.010694 | 0.796284 | 0.009746 | 0.001473 | 0.016981 |
| 18 | 000795.SZ | 英洛华 | 2→3 | 0 | -0.011333 | 0.819607 | 0.012735 | 0.001798 | 0.019973 |
| 19 | 605108.SH | 同庆楼 | 1→2 | 0 | -0.011541 | 0.739388 | 0.011051 | 0.001886 | 0.017827 |
| 20 | 003012.SZ | 东鹏控股 | 1→2 | 0 | -0.012677 | 0.828422 | 0.011559 | 0.002492 | 0.019761 |
| 21 | 002086.SZ | 东方海洋 | 1→2 | 0 | -0.012854 | 0.699899 | 0.015047 | 0.002166 | 0.02122 |
| 22 | 002889.SZ | 东方嘉盛 | 1→2 | 0 | -0.015422 | 0.859684 | 0.013635 | 0.00226 | 0.024884 |
| 23 | 002242.SZ | 九阳股份 | 1→2 | 0 | -0.017477 | 0.764589 | 0.01275 | 0.002012 | 0.025213 |
| 24 | 002696.SZ | 百洋股份 | 1→2 | 0 | -0.020292 | 0.769867 | 0.008782 | 0.002627 | 0.024425 |
| 25 | 001278.SZ | 一彬科技 | 1→2 | 0 | -0.021129 | 0.548215 | 0.004419 | 0.00118 | 0.022372 |
| 26 | 002104.SZ | 恒宝股份 | 1→2 | 0 | -0.022582 | 0.519861 | 0.004362 | 0.001164 | 0.023685 |
| 27 | 603578.SH | 三星新材 | 1→2 | 0 | -0.032067 | 0.625493 | -0.000364 | 0.001633 | 0.030206 |
| 28 | 002017.SZ | 东信和平 | 1→2 | 0 | -0.036252 | 0.657149 | 0.001047 | 0.002229 | 0.03471 |
| 29 | 002584.SZ | 西陇科学 | 1→2 | 0 | -0.036787 | 0.668594 | 0.003255 | 0.002239 | 0.036725 |
| 30 | 002197.SZ | 证通电子 | 1→2 | 0 | -0.044075 | 0.642955 | -0.002678 | 0.003353 | 0.039 |

