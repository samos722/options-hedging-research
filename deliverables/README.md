# 报告入口

A 股年度报告比较十类组合的 25 条规则，2025 年已结清的 5,500 本参与选择。入选规则是样本内研究候选：净增里省下的交易费只占一成多，其余来自慢对冲的持仓差，按逐本配对口径多数不过关。[逐类结果 PDF](04_cn_annual_portfolios.pdf) · [结果与读法](../studies/20261123_cn_book_risk/results.md) · [核查结果](../studies/20261124_audit/results.md) · [十类入选表](../studies/20261123_cn_book_risk/decision_table.csv)

接手研究先读[当前交接](../HANDOFF.md)。最新费率与完整日历的讨论见[美股缺窗报告](../studies/hedging_20261123/results/us/us_calendar_fee_results.md)。


将 13 本原定组合补回后，美股 50 股可估样本在股票免佣条件下每十日平均净增 0.134 bp；100 股免佣的净增下界仍跨零。不同账户可以直接带入每股、每单费用重算。[费率和全日历风险](../studies/hedging_20261123/results/us/us_calendar_fee_results.md)

[同一个十日尾险预算下应选哪条规则](../studies/hedging_20261123/results/us/us_paired_tv_results.md)提供五条规则的目标函数、两种估值和日期权重压力结果。[深市对照](../studies/hedging_20261123/results/china/china_mirror_results.md)给出 112 个组合逐项核对的持仓方向及失效样本。

[同一股票账上是否应增加 ETF](../studies/hedging_20261123/results/us/us_fund_tail_results.md)记录了美国尾部实测、真实 2017 尾盘留出和行业 ETF 的直接对照。[自有组合入口](../studies/hedging_20261123/results/us/us_fixed_book.md)可以复算同一测试。

美国 50 股高成交额、档内市值较大的卖方账，0.02 中心带在 2013–2015 年 69 个可估十日窗口通过独立确认。平均费后净增 0.125 bp，整账 ES95 降低 0.553 bp，5 本复杂交付账仍缺估值。[预登记结果及适用范围](../studies/hedging_20261123/results/us/us_band_confirm_results.md)

[越界后调多少股](../studies/hedging_20261123/results/portfolio/reset_depth_results.md)给出四种处理方式的十日费后收益及整账 ES，并追踪深市次日未补回库存的金额。

[导入自己的美国期权组合](../studies/hedging_20261123/results/us/us_fixed_book.md)后，可查看逐股和 ETF 的委托、成交、费用和独立现金账。[同一母账的股票数与权重比较](../studies/hedging_20261123/results/us/us_nested_results.md)及[完整日历](../studies/hedging_20261123/results/us/us_nested_ge_results.md)给出 50、75 和 100 只的配对结果。

[基准和验收规则](portfolio_decisions.md#基准与候选的验收)给出主基准、简单对照和尾部预算。[带宽分组结果](../studies/hedging_20261123/results/us/us_band_results.md)可追溯到每个日期的两本账。美股同档 100 只在 2021 年 25 期的 0.02 窄带节费约 0.219 bp；三窗块的 ES 差上界仍略高于零。[补全公司行动与盘口后的结果](../studies/hedging_20261123/results/us/us_band_recovery_2021_results.md)

同一套美股 100 只延期规则在 2020 和 2025 年都节费，按两日预计费用选单时，两年的平均净增益分别为 +1.21 和 −0.62 bp。美股四年及深市两年的固定组合中，若再要求延期后每条情景都追平每日账的财富，实际偏离次数为零。维持同钟逐股每日基准，次日能否补齐按实际数量单列。[中美结果和基准判断](../studies/hedging_20261123/results/us/us_reentry_results.md) [深市回补与联合区间](../studies/hedging_20261123/results/china/china_reentry_results.md)

[跨时期决策表](../studies/hedging_20261123/results/china/china_locked_results.md)列出深市八类冻结规则在旧五年和 2026 年首个十日窗口的净增益。高成交额、档内较大市值 50 只在相同 120 窗、两份盘中行情下净提高 0.61／0.55 bp。第二份行情的联合区间允许平均收益转负和尾部恶化。

先看[八类组合的选择与实测结果](portfolio_decisions.md)，其中列出 2024 年选定的规则、2025 年实际收益和 ES、ETF 收益来源，以及两国数据的区别。逐个估值、金额和风险口径见[完整决策表](decision_table.csv)。

| 业务组合 | 当前证据意味着什么 |
|---|---|
| 美国高成交额、同档较大市值 | 100 只的联合菜单在 2025 年 15:45 的七窗里净增 3.77 bp，ES 差 −6.41 bp。去掉一个最差基准窗后 ES 差变为 +2.66 bp。2016–2021 年昨收决定时，100 窗的 ES 差为 +5.92 bp。[尾盘验证](../studies/hedging_20261123/results/us/us_long_preclose_results.md) [长期与预算敏感性](../studies/hedging_20261123/results/us/us_long_prior_results.md) |
| 美国单一行业 | 计算机服务业 50 只、约 500 万美元的九个共同窗口，15:45 股票报价代理下 SPY/IGV 与 SPY/QQQ 分别多赚 5.84、7.02 bp。每股一张时排序改变，按前日 OI 10% 上限时固定组合无法形成。[行业、规模及压力](../studies/hedging_20261123/results/us/us_industry_results.md) |
| A 股高成交额、相对大市值 | 同一批 64 个错开窗口，用当时深市全体合格股票重建 50 只账，原交易压力规则的净收益差由旧名册的 +0.24 bp 变为 −0.87 bp，整账 ES 增加 18.15 bp。保留每日基准。[同日期名册复核](../studies/hedging_20261123/results/china/china_universe_results.md) |
| A 股低成交额、相对小市值 | 补入公司行动的 171 个十日窗，前收盘信号的配对延期净提高 0.94 bp，ES 差 −1.48 bp，区间跨零。2025 同一批 24 窗，14:30 最近成交信号净差 −0.11 bp，ES 增加 2.72 bp。保留每日基准。[同日核验](../studies/hedging_20261123/results/china/china_split_preclose.md) [普通送转、重整与零股情形](../studies/hedging_20261123/results/china/china_split_universe.md) |
| 高波动与低波动的组合 | 国内模型期权 100 只样本，在波动率配对组中联合菜单分别使 ES 增加 31.63 和 22.03 bp。波动率标签本身不足以放慢调仓。[波动率及期权条款实验](../studies/hedging_20261123/results/portfolio/conditional_tail_results.md) |

表中收益与 ES 差均为相同组合、相同评价期限及同一执行时钟下相对逐股每日账的 bp。正 ES 差表示候选的尾部损失更大。美国的额外滑点、融资费率和非线性冲击情景、国内整手佣金与模型期权假设均须随所在行的来源解读。

| 文件 | 定位 |
|---|---|
| [研究报告 PDF](../studies/hedging_20261123/hedging_report.pdf) | 执行和双目标研究的阶段汇总，可直接下载。后续实验见页首决策表。 |
| [历史分类报告全文](../docs/分类账_推荐规则报告.md) | 带当时假设的旧报告。原项目本机 PDF 位于 `outputs/report_etf236/`。 |
| [用户原件的归档记录](../maintenance/organization_moves.json) | 本机的 `deliverables/03_user_supplied_classification.pdf` 指向最初收到的独立 PDF。 |

- 当前报告：[研究说明](../studies/hedging_20261123/README.md)、[PDF源稿](../studies/hedging_20261123/hedging_report.tex)、[构建脚本](../studies/hedging_20261123/portfolio_methods/build_report.py)。
- 旧分类报告：[生成后的文字稿](../docs/分类账_推荐规则报告.md)、[模板源稿](../docs/分类账_推荐规则报告.src.md)、[构建脚本](../report/build_types349.py)。
- 用户原件：[归档说明](../archive/README.md)。

最新目标见[GOAL.md](../GOAL.md)。报告日期较新不等于所有业务假设均已确认，具体证据边界见[当前状态](../docs/CURRENT_STATE.md)。
