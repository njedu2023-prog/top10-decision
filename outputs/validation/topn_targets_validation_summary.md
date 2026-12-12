# top10-decision 最终 weights Top10 后验验证摘要

- 数据源：docs/weights/weights_YYYYMMDD.csv::target_rank_then_backup_rank
- 生成时间：2026-12-12T07:26:44
- 原始预测样本数：1960
- 已验证样本数：1926
- 未验证样本数：34
- 上涨数量：1108
- 上涨率：57.53%
- 涨停数量：480
- 涨停率：24.92%
- 下跌数量：794
- 下跌率：41.23%
- 平均涨跌幅：1.87%
- 中位涨跌幅：1.39%
- 平均上涨幅度：6.48%
- 平均下跌幅度：-4.51%
- 最大涨幅：20.21%
- 最大跌幅：-29.99%

## EV / RiskPenalty 相关性

- corr_EV_return：0.030952
- corr_RiskPenalty_return：0.024684
- corr_EV_up：0.022137
- corr_RiskPenalty_down：-0.018436
- 样本说明：样本>=300，可作为较稳定评估依据

已生成基于 docs/weights 最终排序的后验验证统计；核心看真实上涨率、涨停率、平均/中位涨跌幅、最大涨跌幅。
