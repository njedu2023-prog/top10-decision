# top10-decision 最终 weights Top10 后验验证摘要

- 数据源：docs/weights/weights_YYYYMMDD.csv::target_rank_then_backup_rank
- 生成时间：2026-12-08T04:01:33
- 原始预测样本数：1920
- 已验证样本数：1886
- 未验证样本数：34
- 上涨数量：1079
- 上涨率：57.21%
- 涨停数量：468
- 涨停率：24.81%
- 下跌数量：783
- 下跌率：41.52%
- 平均涨跌幅：1.84%
- 中位涨跌幅：1.35%
- 平均上涨幅度：6.49%
- 平均下跌幅度：-4.53%
- 最大涨幅：20.21%
- 最大跌幅：-29.99%

## EV / RiskPenalty 相关性

- corr_EV_return：0.032214
- corr_RiskPenalty_return：0.022985
- corr_EV_up：0.023544
- corr_RiskPenalty_down：-0.015089
- 样本说明：样本>=300，可作为较稳定评估依据

已生成基于 docs/weights 最终排序的后验验证统计；核心看真实上涨率、涨停率、平均/中位涨跌幅、最大涨跌幅。
