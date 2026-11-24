# 尾部不差于每日时，平均 P&L 最高的规则

按用户 2026-11-24 给出的验收方式做的研究：每个起息年 6,000 本账，规则最差 300 本的均值不低于每日对冲最差 300 本的均值，在此前提下让平均净 P&L 最高。两轮共 25 个替代方案，另含每日基准，在年度报告的十类组合、同一批账上回放，并在打乱路径和名册外股票上检验。[结果](results.md) · [报告 PDF](../../deliverables/06_cn_tail_constrained_rules.pdf) · [第一轮方案](protocol.md) · [第二轮方案](protocol_stage2.md) · [第三轮方案](protocol_stage3.md)

原方案以起息年推断结清，2016–2018 年初的可用资料因此被高估。修订后的滚动选择以真实可平仓日期为准，13 期全样本得分沿用原定义。[复核记录](../20261124_cn_recheck/README.md)

## 文件

| 文件 | 内容 |
|---|---|
| [run.py](run.py) | 回放。不带参数跑第一轮 15 条，`--second` 跑第二轮 10 条。逐本账写到 `outputs/20261124_cn_annual_objective/` |
| [summarize.py](summarize.py) | 逐年打分，做全样本选、逐年滚动选、稳健入选和第二轮判定 |
| [weekday.py](weekday.py) | 星期几的收益乘积、中证 500 上三段时间的检查日对比、各期限方差比 |
| [monitor.py](monitor.py) | 第三轮：按近期实现的持仓差切换新起息的账，结果在 [monitor_summary.csv](monitor_summary.csv) 和 [monitor_annual.csv](monitor_annual.csv) |
| [publish.py](publish.py) | 生成 PDF |
| [annual.csv](annual.csv)、[second_annual.csv](second_annual.csv) | 每类组合、每条规则、每个起息年的净增、节费和尾部差 |
| [ranking.csv](ranking.csv)、[second_ranking.csv](second_ranking.csv) | 全期汇总，含打乱路径的过关格数和尾部差分布 |
| [stress.csv](stress.csv)、[second_stress.csv](second_stress.csv) | 打乱路径逐年逐次结果 |
| [training_calendar.csv](training_calendar.csv) | 逐组合、逐起息年的保守可用日期。滚动选择只读取上年底前可结清的完整组年 |
| [rolling.csv](rolling.csv) | 逐年滚动选每年选中的规则和它当年的结果 |
| [decision_table.csv](decision_table.csv) | 十类组合的三种选法 |
| [outside.csv](outside.csv)、[second_outside.csv](second_outside.csv) | 名册外股票 2019–2024 年起息的结果 |
| [second_verdict.csv](second_verdict.csv) | 第二轮规则能否取代周末 0.05 带 |
| [weekday_pairs.csv](weekday_pairs.csv)、[weekday_index.csv](weekday_index.csv)、[variance_ratio.csv](variance_ratio.csv) | 机制诊断 |

## 复算

在含本地行情缓存的仓库里依次运行 `run.py`、`run.py --second`、`summarize.py`、`weekday.py`、`monitor.py`、`publish.py`。两轮回放各约 20 分钟，可断点续跑。回放时逐月核对：每日和周末 0.05 带与年度报告的逐本缓存一致，每 5 日和单边 0.03 带与此前两项研究的逐合约缓存一致。
