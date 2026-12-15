# Decision Report (20261216)

- signal_date: **20261215**
- exec_date: **20261216**
- exit_date: **20261217**
- requested_trade_date: **20261215**
- regime: **CAUTION**
- risk_budget: **0.7**
- regime_reason: **tail_risk_mean=0.1912,volatility_mean=0.0478**
- guardrail_reason: **CAUTION:open_board_max=7.0,tail_risk_mean=0.1912**
- input_mode: **pred_plus_fs**
- fs_degrade_reason: **none**

## Input Status

- pred_loaded: **True**
- pred_rows: **38**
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
- available_rows: **38** / **38**
- hard_risk_rows: **5**
- intraday_ev_bonus_mean: **0**
- intraday_penalty_extra_mean: **0**
- intraday_execution_penalty_mean: **0.004522**

## Decision Diagnostics

- primary_no_trade_reason: **selected_positive_weight**
- rows_scored: **38**
- selected_rows: **1**
- positive_ev_rows: **1**
- positive_ev_base_rows: **1**
- positive_e_ret_rows: **35**
- high_pfill_rows: **0**
- low_risk_rows: **2**
- max_EV: **0.001216**
- max_EV_base: **0.001216**
- max_E_ret: **0.021172**
- mean_cost: **0.001571**
- mean_risk_penalty: **0.017354**
- mean_extra_penalty_total: **0**

## Artifacts

- candidates_snapshot: `data/decision/decision_candidates_20261215.csv`
- execution_table: `data/decision/decision_execution_20261216.csv`
- learning_table: `data/decision/decision_learning.csv`
- weights_latest: `docs/weights/weights_latest.csv`
- weights_dated: `docs/weights/weights_20261216.csv`
- top_evr_latest: `docs/signals/TopEVR_latest.csv`
- top_evr_dated: `docs/signals/TopEVR_20261215.csv`

## EV > 3% & RiskPenalty < 1%

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|

## TopN Targets

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 600171.SH | 上海贝岭 | 1→2 | 0.07 | 0.001216 | 0.694373 | 0.017631 | 0.001122 | 0.009904 |

## Full Candidate Pool

| rank | ts_code | name | 晋阶 | weight | EV | P_fill | E_ret | Cost | RiskPenalty |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 2 | 002077.SZ | 大港股份 | 1→2 | 0 | -0.000441 | 0.735543 | 0.014492 | 0.001179 | 0.009921 |
| 3 | 002674.SZ | 兴业科技 | 1→2 | 0 | -0.002088 | 0.72696 | 0.015342 | 0.001224 | 0.012017 |
| 4 | 603316.SH | 诚邦股份 | 1→2 | 0 | -0.00268 | 0.73888 | 0.014669 | 0.001372 | 0.012147 |
| 5 | 000890.SZ | 法尔胜 | 1→2 | 0 | -0.002776 | 0.768901 | 0.014519 | 0.001616 | 0.012324 |
| 6 | 603119.SH | 浙江荣泰 | 1→2 | 0 | -0.003441 | 0.70576 | 0.015714 | 0.001211 | 0.01332 |
| 7 | 002058.SZ | 紫竹高科 | 1→2 | 0 | -0.003444 | 0.736989 | 0.013208 | 0.001197 | 0.011981 |
| 8 | 000559.SZ | 万向钱潮 | 1→2 | 0 | -0.003549 | 0.704378 | 0.014838 | 0.001214 | 0.012787 |
| 9 | 600719.SH | 大连热电 | 3→4 | 0 | -0.003634 | 0.729851 | 0.015777 | 0.001885 | 0.013264 |
| 10 | 603637.SH | 镇海股份 | 1→2 | 0 | -0.003874 | 0.702568 | 0.013674 | 0.001211 | 0.01227 |
| 11 | 600903.SH | 贵州燃气 | 1→2 | 0 | -0.003897 | 0.712753 | 0.014845 | 0.001749 | 0.012729 |
| 12 | 600376.SH | 首开股份 | 2→3 | 0 | -0.004278 | 0.71468 | 0.01561 | 0.002107 | 0.013327 |
| 13 | 600641.SH | 先导基电 | 1→2 | 0 | -0.004331 | 0.799308 | 0.021172 | 0.001554 | 0.0197 |
| 14 | 003021.SZ | 兆威机电 | 1→2 | 0 | -0.004721 | 0.688188 | 0.015957 | 0.001227 | 0.014475 |
| 15 | 001259.SZ | 利仁科技 | 2→3 | 0 | -0.004806 | 0.740233 | 0.017193 | 0.002105 | 0.015428 |
| 16 | 000572.SZ | 海马汽车 | 2→3 | 0 | -0.005524 | 0.753417 | 0.01464 | 0.001406 | 0.015148 |
| 17 | 603926.SH | 铁流股份 | 1→2 | 0 | -0.005902 | 0.755858 | 0.015864 | 0.001326 | 0.016566 |
| 18 | 002031.SZ | 巨轮智能 | 1→2 | 0 | -0.00602 | 0.723535 | 0.01486 | 0.001286 | 0.015486 |
| 19 | 601127.SH | 赛力斯 | 1→2 | 0 | -0.007313 | 0.6947 | 0.014946 | 0.001879 | 0.015817 |
| 20 | 605555.SH | 德昌股份 | 1→2 | 0 | -0.007346 | 0.703386 | 0.014928 | 0.001984 | 0.015863 |
| 21 | 603400.SH | 华之杰 | 1→2 | 0 | -0.007378 | 0.792921 | 0.013728 | 0.001369 | 0.016894 |
| 22 | 002576.SZ | 通达动力 | 1→2 | 0 | -0.007968 | 0.76617 | 0.0126 | 0.00136 | 0.016263 |
| 23 | 603200.SH | 上海洗霸 | 1→2 | 0 | -0.008147 | 0.768501 | 0.013042 | 0.001249 | 0.016921 |
| 24 | 600877.SH | 电科芯片 | 1→2 | 0 | -0.008498 | 0.675704 | 0.014423 | 0.001922 | 0.016322 |
| 25 | 603203.SH | 快克智能 | 1→2 | 0 | -0.008676 | 0.752987 | 0.012128 | 0.001238 | 0.01657 |
| 26 | 000593.SZ | 德龙汇能 | 1→2 | 0 | -0.008872 | 0.756045 | 0.013992 | 0.001292 | 0.018158 |
| 27 | 600403.SH | 大有能源 | 1→2 | 0 | -0.00977 | 0.725009 | 0.011848 | 0.001311 | 0.017049 |
| 28 | 603135.SH | 中重科技 | 1→2 | 0 | -0.010263 | 0.782598 | 0.015362 | 0.002009 | 0.020276 |
| 29 | 001212.SZ | 中旗新材 | 2→3 | 0 | -0.010752 | 0.821071 | 0.014382 | 0.001574 | 0.020986 |
| 30 | 600375.SH | 汉马科技 | 1→2 | 0 | -0.01159 | 0.726851 | 0.014738 | 0.002145 | 0.020157 |
| 31 | 605488.SH | 福莱新材 | 1→2 | 0 | -0.011683 | 0.766263 | 0.012683 | 0.001582 | 0.019819 |
| 32 | 002480.SZ | 新筑股份 | 1→2 | 0 | -0.013063 | 0.84849 | 0.012572 | 0.001824 | 0.021905 |
| 33 | 600854.SH | 春兰股份 | 1→2 | 0 | -0.013555 | 0.764876 | 0.008097 | 0.001478 | 0.01827 |
| 34 | 002364.SZ | 中恒电气 | 2→3 | 0 | -0.021201 | 0.573475 | 0.00273 | 0.001324 | 0.021443 |
| 35 | 600712.SH | 南宁百货 | 1→2 | 0 | -0.029032 | 0.630339 | 0.000127 | 0.001687 | 0.027425 |
| 36 | 002133.SZ | 广宇集团 | 1→2 | 0 | -0.029121 | 0.498727 | -0.000342 | 0.001969 | 0.026981 |
| 37 | 600658.SH | 电子城 | 1→2 | 0 | -0.034511 | 0.623019 | -0.000829 | 0.001639 | 0.032356 |
| 38 | 603370.SH | 华新精科 | nan | 0 | -0.042448 | 0.629852 | -0.003816 | 0.002868 | 0.037176 |

