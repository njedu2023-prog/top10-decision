# top10-decision 最终 weights Top10 后验验证摘要

- 数据源：docs/weights/weights_YYYYMMDD.csv::target_rank_then_backup_rank
- 生成时间：2026-12-22T20:46:52
- 原始预测样本数：2030
- 已验证样本数：1996
- 未验证样本数：34
- 上涨数量：1147
- 上涨率：57.46%
- 涨停数量：495
- 涨停率：24.80%
- 下跌数量：824
- 下跌率：41.28%
- 平均涨跌幅：1.86%
- 中位涨跌幅：1.39%
- 平均上涨幅度：6.45%
- 平均下跌幅度：-4.47%
- 最大涨幅：20.21%
- 最大跌幅：-29.99%

## EV / RiskPenalty 相关性

- corr_EV_return：0.028613
- corr_RiskPenalty_return：0.029538
- corr_EV_up：0.020221
- corr_RiskPenalty_down：-0.021691
- 样本说明：样本>=300，可作为较稳定评估依据

已生成基于 docs/weights 最终排序的后验验证统计；核心看真实上涨率、涨停率、平均/中位涨跌幅、最大涨跌幅。
