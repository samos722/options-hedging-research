# 报告入口

当前结果见[美国真实上市期权联合对冲](../studies/hedging_20261123/us_joint_results.md)、[中国联合对冲研究](../studies/hedging_20261123/conditional_tail_results.md)与[按组合特征的决策表](decision_table.csv)。表中区分中国市场模型期权与美国上市合约，并记录各自的成本口径、压力损失与适用边界。

| 业务组合 | 当前证据意味着什么 |
|---|---|
| 美国高成交额、同档较大市值 | 2016–2021 年真实上市期权、昨收决定的 100 只组合平均改善 1.07 bp，整账 ES95 增加 5.92 bp。目标预算为零时保留每日对冲。[资金口径及预算敏感性](../studies/hedging_20261123/us_long_prior_results.md) |
| 美国单一行业 | 计算机服务业 50 只、约 500 万美元的九个共同窗口，15:45 股票报价代理下 SPY/IGV 与 SPY/QQQ 分别多赚 5.84、7.02 bp。每股一张时排序改变，按前日 OI 10% 上限时固定组合无法形成。[行业、规模及压力](../studies/hedging_20261123/us_industry_results.md) |
| A 股高成交额、相对大市值 | 同一批 64 个错开窗口，用当时深市全体合格股票重建 50 只账，原交易压力规则的净收益差由旧名册的 +0.24 bp 变为 −0.87 bp，整账 ES 增加 18.15 bp。保留每日基准。[同日期名册复核](../studies/hedging_20261123/china_universe_results.md) |
| A 股低成交额、相对小市值 | 补入公司行动后，100 只股的配对延后规则在 140 个十日窗口净提高 0.81 bp，节费 0.49 bp，ES 差 −0.95 bp 的区间跨零。两边均由前收盘决定下一收盘委托。2025 年同样 18 窗改用当日 14:30、必要时取此前半小时最近成交，净差 −0.20 bp，ES 增加 2.21 bp，保留每日基准。国内个股期权按模型估值。[分组、时钟复核和数据缺口](../studies/hedging_20261123/china_universe_results.md) |
| 高波动与低波动的组合 | 国内模型期权 100 只样本，在波动率配对组中联合菜单分别使 ES 增加 31.63 和 22.03 bp。波动率标签本身不足以放慢调仓。[波动率及期权条款实验](../studies/hedging_20261123/conditional_tail_results.md) |

表中收益与 ES 差均为相同组合、相同评价期限及同一执行时钟下相对逐股每日账的 bp。正 ES 差表示候选的尾部损失更大。美国的额外滑点、融资费率和非线性冲击情景、国内整手佣金与模型期权假设均须随所在行的来源解读。

| 文件 | 定位 |
|---|---|
| [01_current_research.pdf](01_current_research.pdf) | 2026-11-23 执行与双目标研究汇总；属于研究报告，非实盘验收 |
| [02_historical_classification.pdf](02_historical_classification.pdf) | 项目 `outputs/report_etf236/` 的旧分类推荐报告；与当时设定一起阅读 |
| [03_user_supplied_classification.pdf](03_user_supplied_classification.pdf) | 用户最初放在根目录的 PDF 原件；与项目内同名文件内容不同，分别保留 |

这些 PDF 入口均为相对符号链接，不复制大型文件。详细来源：

- 当前报告：[研究说明](../studies/hedging_20261123/README.md)、[PDF源稿](../studies/hedging_20261123/hedging_report.tex)、[构建脚本](../studies/hedging_20261123/build_report.py)。
- 旧分类报告：[生成后的文字稿](../docs/分类账_推荐规则报告.md)、[模板源稿](../docs/分类账_推荐规则报告.src.md)、[构建脚本](../report/build_types349.py)。
- 用户原件：[归档说明](../archive/README.md)。

最新目标见[GOAL.md](../GOAL.md)。报告日期较新不等于所有业务假设均已确认，具体证据边界见[当前状态](../docs/CURRENT_STATE.md)。
