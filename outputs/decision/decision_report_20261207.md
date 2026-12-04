# Decision Report (20261207)

- signal_date: **20261204**
- exec_date: **20261207**
- exit_date: **20261208**
- requested_trade_date: **auto**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.2489,volatility_mean=0.0517,intraday_risk_mean=0.750**
- guardrail_reason: **CAUTION:intraday_risk_mean=0.750,tail_risk_mean=0.2489**
- input_mode: **pred_plus_fs**
- fs_degrade_reason: **none**

## Input Status

- pred_loaded: **True**
- pred_rows: **32**
- features_base_loaded: **True**
- features_base_rows: **5578**
- features_limit_loaded: **True**
- features_limit_rows: **5578**
- truth_close_loaded: **True**
- truth_close_rows: **5578**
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
- available_rows: **0** / **32**
- hard_risk_rows: **0**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.012**

## Decision Diagnostics

- primary_no_trade_reason: **positive_e_ret_cannot_cover_cost_and_risk**
- rows_scored: **32**
- selected_rows: **0**
- positive_ev_rows: **0**
- positive_ev_base_rows: **0**
- positive_e_ret_rows: **32**
- high_pfill_rows: **0**
- low_risk_rows: **0**
- max_EV: **-0.009298**
- max_EV_base: **-0.009298**
- max_E_ret: **0.015755**
- mean_cost: **0.001689**
- mean_risk_penalty: **0.022368**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261204.csv`
- execution_table: `data/decision/decision_execution_20261207.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261207.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261204.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 002226.SZ | 江南化工 | 2→3 | 0 | -0.009298 | 0.579488 | 0.010899 | 0.001128 | 0.014486 |
| 2 | 002042.SZ | 华孚时尚 | 1→2 | 0 | -0.011046 | 0.606002 | 0.009092 | 0.001221 | 0.015335 |
| 3 | 600839.SH | 四川长虹 | 1→2 | 0 | -0.012504 | 0.554791 | 0.007933 | 0.001393 | 0.015512 |
| 4 | 002855.SZ | 捷荣技术 | 1→2 | 0 | -0.012882 | 0.62423 | 0.009564 | 0.001152 | 0.0177 |
| 5 | 002298.SZ | 中电鑫龙 | 1→2 | 0 | -0.013596 | 0.602596 | 0.008674 | 0.001123 | 0.0177 |
| 6 | 000521.SZ | 长虹美菱 | 1→2 | 0 | -0.015271 | 0.585914 | 0.010314 | 0.001756 | 0.019559 |
| 7 | 603838.SH | 四通股份 | 1→2 | 0 | -0.016057 | 0.597478 | 0.015755 | 0.00227 | 0.0232 |
| 8 | 000066.SZ | 中国长城 | 1→2 | 0 | -0.016343 | 0.603214 | 0.011666 | 0.001239 | 0.022141 |
| 9 | 000555.SZ | 神州信息 | 2→3 | 0 | -0.016868 | 0.561744 | 0.014884 | 0.002029 | 0.0232 |
| 10 | 001255.SZ | 博菲电气 | 2→3 | 0 | -0.016948 | 0.600551 | 0.009519 | 0.001712 | 0.020954 |
| 11 | 002026.SZ | 山东威达 | 1→2 | 0 | -0.016951 | 0.714551 | 0.009339 | 0.001792 | 0.021832 |
| 12 | 600171.SH | 上海贝岭 | 1→2 | 0 | -0.017129 | 0.640122 | 0.01148 | 0.001335 | 0.023142 |
| 13 | 603919.SH | 金徽酒 | 1→2 | 0 | -0.017203 | 0.70005 | 0.009917 | 0.00159 | 0.022555 |
| 14 | 002268.SZ | 电科网安 | 2→3 | 0 | -0.017233 | 0.560162 | 0.014253 | 0.002017 | 0.0232 |
| 15 | 600198.SH | 大唐电信 | 3→4 | 0 | -0.017261 | 0.685619 | 0.010074 | 0.001379 | 0.022789 |
| 16 | 600120.SH | 浙江东方 | 1→2 | 0 | -0.017274 | 0.764253 | 0.009205 | 0.001974 | 0.022334 |
| 17 | 000628.SZ | 高新发展 | 1→2 | 0 | -0.017638 | 0.674987 | 0.011022 | 0.001559 | 0.023519 |
| 18 | 603232.SH | 格尔软件 | 3→4 | 0 | -0.018105 | 0.508147 | 0.011286 | 0.001845 | 0.021995 |
| 19 | 600410.SH | 华胜天成 | 1→2 | 0 | -0.018185 | 0.705295 | 0.014423 | 0.00301 | 0.025347 |
| 20 | 600571.SH | 信雅达 | 1→2 | 0 | -0.018335 | 0.775695 | 0.009772 | 0.001916 | 0.024 |
| 21 | 605018.SH | 长华集团 | 1→2 | 0 | -0.018631 | 0.753453 | 0.008931 | 0.001724 | 0.023636 |
| 22 | 603038.SH | 华立股份 | 1→2 | 0 | -0.018935 | 0.668844 | 0.008394 | 0.001249 | 0.0233 |
| 23 | 000417.SZ | 合百集团 | 1→2 | 0 | -0.019041 | 0.681634 | 0.009282 | 0.001368 | 0.024 |
| 24 | 000536.SZ | 华映科技 | 3→4 | 0 | -0.019143 | 0.696576 | 0.008351 | 0.001785 | 0.023175 |
| 25 | 600895.SH | 张江高科 | 1→2 | 0 | -0.019179 | 0.722639 | 0.008898 | 0.001609 | 0.024 |
| 26 | 000545.SZ | 金浦钛业 | 2→3 | 0 | -0.019313 | 0.670359 | 0.008262 | 0.001551 | 0.0233 |
| 27 | 002959.SZ | 小熊电器 | 1→2 | 0 | -0.01941 | 0.656571 | 0.007845 | 0.001261 | 0.0233 |
| 28 | 603169.SH | 兰石重装 | 2→3 | 0 | -0.020676 | 0.707252 | 0.006845 | 0.001517 | 0.024 |
| 29 | 002889.SZ | 东方嘉盛 | 1→2 | 0 | -0.021132 | 0.704946 | 0.009446 | 0.001877 | 0.025914 |
| 30 | 600156.SH | 华升股份 | 1→2 | 0 | -0.021632 | 0.750317 | 0.008714 | 0.002135 | 0.026035 |
| 31 | 600371.SH | 万向德农 | 1→2 | 0 | -0.022577 | 0.682087 | 0.007145 | 0.00182 | 0.02563 |
| 32 | 002086.SZ | 东方海洋 | 1→2 | 0 | -0.025653 | 0.715222 | 0.008448 | 0.002695 | 0.029 |

