# top10-decision 最终 weights Top10 后验验证摘要

- 数据源：docs/weights/weights_YYYYMMDD.csv::target_rank_then_backup_rank
- 生成时间：2026-12-15T11:51:58
- 原始预测样本数：1970
- 已验证样本数：1946
- 未验证样本数：24
- 上涨数量：1120
- 上涨率：57.55%
- 涨停数量：485
- 涨停率：24.92%
- 下跌数量：802
- 下跌率：41.21%
- 平均涨跌幅：1.87%
- 中位涨跌幅：1.41%
- 平均上涨幅度：6.48%
- 平均下跌幅度：-4.50%
- 最大涨幅：20.21%
- 最大跌幅：-29.99%

## EV / RiskPenalty 相关性

- corr_EV_return：0.030048
- corr_RiskPenalty_return：0.026499
- corr_EV_up：0.021216
- corr_RiskPenalty_down：-0.020221
- 样本说明：样本>=300，可作为较稳定评估依据

已生成基于 docs/weights 最终排序的后验验证统计；核心看真实上涨率、涨停率、平均/中位涨跌幅、最大涨跌幅。
