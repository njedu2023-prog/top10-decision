# Decision Report (20261207)

- signal_date: **20261204**
- exec_date: **20261207**
- exit_date: **20261208**
- requested_trade_date: **20261204**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.2489,volatility_mean=0.0517**
- guardrail_reason: **CAUTION:open_board_max=7.0,tail_risk_mean=0.2489**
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
- available_rows: **32** / **32**
- hard_risk_rows: **10**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.004396**

## Decision Diagnostics

- primary_no_trade_reason: **positive_e_ret_cannot_cover_cost_and_risk**
- rows_scored: **32**
- selected_rows: **0**
- positive_ev_rows: **0**
- positive_ev_base_rows: **0**
- positive_e_ret_rows: **28**
- high_pfill_rows: **0**
- low_risk_rows: **1**
- max_EV: **-0.001328**
- max_EV_base: **-0.001328**
- max_E_ret: **0.023115**
- mean_cost: **0.001689**
- mean_risk_penalty: **0.020974**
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
| 1 | 002268.SZ | 电科网安 | 2→3 | 0 | -0.001328 | 0.694647 | 0.023115 | 0.002017 | 0.015367 |
| 2 | 603838.SH | 四通股份 | 1→2 | 0 | -0.002299 | 0.725882 | 0.021131 | 0.00227 | 0.015367 |
| 3 | 600839.SH | 四川长虹 | 1→2 | 0 | -0.002876 | 0.674494 | 0.012149 | 0.001393 | 0.009677 |
| 4 | 002855.SZ | 捷荣技术 | 1→2 | 0 | -0.003146 | 0.709821 | 0.013076 | 0.001152 | 0.011276 |
| 5 | 603232.SH | 格尔软件 | 3→4 | 0 | -0.003461 | 0.65323 | 0.019207 | 0.001845 | 0.014162 |
| 6 | 000555.SZ | 神州信息 | 2→3 | 0 | -0.003676 | 0.696225 | 0.019706 | 0.002029 | 0.015367 |
| 7 | 600198.SH | 大唐电信 | 3→4 | 0 | -0.005268 | 0.790759 | 0.015295 | 0.001379 | 0.015984 |
| 8 | 001255.SZ | 博菲电气 | 2→3 | 0 | -0.005412 | 0.711839 | 0.014659 | 0.001712 | 0.014135 |
| 9 | 000628.SZ | 高新发展 | 1→2 | 0 | -0.005485 | 0.78232 | 0.015712 | 0.001559 | 0.016218 |
| 10 | 000066.SZ | 中国长城 | 1→2 | 0 | -0.005579 | 0.713006 | 0.016393 | 0.001239 | 0.016028 |
| 11 | 000545.SZ | 金浦钛业 | 2→3 | 0 | -0.006296 | 0.781634 | 0.012765 | 0.001551 | 0.014722 |
| 12 | 000417.SZ | 合百集团 | 1→2 | 0 | -0.007327 | 0.786743 | 0.014184 | 0.001368 | 0.017118 |
| 13 | 002959.SZ | 小熊电器 | 1→2 | 0 | -0.008983 | 0.758485 | 0.011909 | 0.001261 | 0.016755 |
| 14 | 600171.SH | 上海贝岭 | 1→2 | 0 | -0.010525 | 0.741806 | 0.013652 | 0.001335 | 0.019317 |
| 15 | 600371.SH | 万向德农 | 1→2 | 0 | -0.01117 | 0.782484 | 0.01211 | 0.00182 | 0.018826 |
| 16 | 002889.SZ | 东方嘉盛 | 1→2 | 0 | -0.012126 | 0.790816 | 0.012978 | 0.001877 | 0.020512 |
| 17 | 603919.SH | 金徽酒 | 1→2 | 0 | -0.01222 | 0.811067 | 0.013624 | 0.00159 | 0.021679 |
| 18 | 002026.SZ | 山东威达 | 1→2 | 0 | -0.012899 | 0.778205 | 0.011506 | 0.001792 | 0.020061 |
| 19 | 603169.SH | 兰石重装 | 2→3 | 0 | -0.014111 | 0.79118 | 0.011336 | 0.001517 | 0.021562 |
| 20 | 600156.SH | 华升股份 | 1→2 | 0 | -0.014131 | 0.843722 | 0.013322 | 0.002135 | 0.023237 |
| 21 | 600895.SH | 张江高科 | 1→2 | 0 | -0.014857 | 0.801011 | 0.012296 | 0.001609 | 0.023097 |
| 22 | 002086.SZ | 东方海洋 | 1→2 | 0 | -0.01759 | 0.812422 | 0.013087 | 0.002695 | 0.025527 |
| 23 | 002042.SZ | 华孚时尚 | 1→2 | 0 | -0.021598 | 0.549375 | 0.001609 | 0.001221 | 0.021261 |
| 24 | 002226.SZ | 江南化工 | 2→3 | 0 | -0.023163 | 0.415498 | -0.000679 | 0.001128 | 0.021753 |
| 25 | 002298.SZ | 中电鑫龙 | 1→2 | 0 | -0.023922 | 0.543799 | 0.00138 | 0.001123 | 0.023549 |
| 26 | 000521.SZ | 长虹美菱 | 1→2 | 0 | -0.025427 | 0.529417 | 0.002998 | 0.001756 | 0.025259 |
| 27 | 603038.SH | 华立股份 | 1→2 | 0 | -0.029076 | 0.599172 | 0.000985 | 0.001249 | 0.028417 |
| 28 | 000536.SZ | 华映科技 | 3→4 | 0 | -0.031624 | 0.61094 | -0.000381 | 0.001785 | 0.029606 |
| 29 | 600410.SH | 华胜天成 | 1→2 | 0 | -0.034016 | 0.602318 | 0.007208 | 0.00301 | 0.035347 |
| 30 | 605018.SH | 长华集团 | 1→2 | 0 | -0.03448 | 0.662111 | 0.001329 | 0.001724 | 0.033636 |
| 31 | 600120.SH | 浙江东方 | 1→2 | 0 | -0.034648 | 0.616669 | -0.000551 | 0.001974 | 0.032334 |
| 32 | 600571.SH | 信雅达 | 1→2 | 0 | -0.036584 | 0.670214 | -0.000997 | 0.001916 | 0.034 |

