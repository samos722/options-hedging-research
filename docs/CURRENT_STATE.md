# 当前状态与证据边界

最新研究进度、已形成而缺估值的日期、下一步取证和运行命令集中在[研究交接](../HANDOFF.md)。2026-11-24 的[全仓库核查](../studies/20261124_audit/results.md)重新评定了 A 股年度报告和美股主表的证据等级。以下记录保留各实验当时的样本与结论。


按每股 gamma 与票据成本分配带宽，原样迁至美股后四年，50／100 股分别每十日净增 0.130／0.173 bp，两组的零额外尾险均未获确认；同窗固定 0.02 带的净增更高。深市 2026 年原 12 窗净增 0.194 bp，整账 ES 增加 0.362 bp。每日最多交易一次的模型在零额外尾险训练约束下选回固定 0.02；后四年 50 股的中价尾险差联合上界为 −0.137 bp，100 股相应为 +0.005 bp。[每日时钟的优化与比较](../studies/hedging_20261123/results/us/us_discrete_results.md) · [2018 年独立盘口检查](../studies/hedging_20261123/results/us/us_renewal_2018_results.md) · [数学推导、交易时钟与分组结果](../studies/hedging_20261123/results/us/us_renewal_results.md) · [深市费用与尾险](../studies/hedging_20261123/results/china/china_renewal_results.md)

对美国 69 本高成交额 50 股组合，原 0.02 窄带按实际期权中价的净增及 ES 改善成立于研究费率；期权始末均按 ask 后，ES 差 −0.405 bp，联合上界 +0.024 bp。按期初 gamma 集中度与价差优化的映射在随后 46 本平均费后净增 +0.136 bp，整个报价带下最坏 ES 差 +0.365 bp，仍未守住零额外尾险额度。[真实报价及传导](../studies/hedging_20261123/results/us/us_iv_proxy_results.md) · [组合优化的留出检验](../studies/hedging_20261123/results/us/us_quote_gate_results.md)

深市同一批 12 本账在最近月平放的创业板 ETF 期权估值下，原费用规则 ES 差 +1.522 bp；按中金所沪深 300 的收盘与结算代理则为 −0.862 和 −0.477 bp。严格夹住 30 日时创业板 ETF 只支持 8 本完整重估。单股 call 仍为模型账。[两类市场代理与数据覆盖](../studies/hedging_20261123/results/china/china_etf_iv_results.md)

历史上可找到真实 A 股单名认购权证。宝钢、武钢各两日的收盘隐波已与报载值核到 0.1 个百分点。三个早年深市 50 股固定组合与同期可查权证标的的交集均为零。美国实际持仓入口已支持同一组对冲成交按五种期权报价口径核算整账损失。[国内单股报价与名册交集](../studies/hedging_20261123/results/china/china_warrant_source.md) · [持仓回放](../studies/hedging_20261123/results/us/us_fixed_book.md)

深市同一高成交额、档内较大市值 50 股名册在 2026 年 2–8 月的 12 本十日账已全部估值。按预计节费选股，平均费后净增 0.199 bp，最坏窗损失比每日高 1.522 bp；加强所有情景尾部约束后分别为 +0.217、+1.461 bp。另在 11 月 2–16 日一条此前未用市场路径上，两种费用规则分别净增 0.096、0.188 bp，样本尚不足以估计 ES95。零额外尾部预算继续采用每日基准。[费用目标、分布约束和逐笔送转](../studies/hedging_20261123/results/china/china_stock_cost_results.md)

深市逐股选择哪些股票采用 0.02 带的开发实验已覆盖 319 本十日账。八组均节费，未通过费后净收益和整账 ES 的联合检验。与美国确认组对应的 50 股组合每本节费 0.103 bp、实现净差 −0.079 bp、整账 ES95 增加 0.159 bp。[逐股选择模型与同数量随机对照](../studies/hedging_20261123/results/china/china_stock_subset_results.md)

美股50股窄带的同账复验补入KMR与GOOG后，71本平均净增0.124 bp、整账 ES95 差−0.550 bp。末日未付的同额GOOG权益不影响这两个结果。原69本用最后成交价代理、原费率仍通过双界，取消最低佣金后净增下界跨零。[补充回放和剩余缺口](../studies/hedging_20261123/results/us/us_complex_recovery_results.md) · [成交与费用](../studies/hedging_20261123/results/us/us_center_execution_results.md)

2013–2015 年美国 50 股单一候选通过独立主检验。高成交额且档内市值较大的 69 个可估窗口每十日平均减少 112 笔成交，净增 0.125 bp，整账 ES95 下降 0.553 bp。74 本已形成的账在主检验时有 5 本因复杂公司行动缺失，随后补核 2 本，未能确定全体尾部。真实费率与成交仍须对账，100 股及深市保留每日基准。[独立确认](../studies/hedging_20261123/results/us/us_band_confirm_results.md) · [跨市场十日选择检验](../studies/hedging_20261123/results/portfolio/horizon_band_results.md)

在四个同类美国年度网格的 85 个可估十日窗里，高成交额、档内较大市值的 50 股 0.02 中心带平均净增 0.196 bp，整账 ES95 低 0.592 bp，两种块长的联合界均通过。新登记的 2023 年补集也节费，但其 ES 差上界仍高于零。深市按剩余风险市值允许部分补回后，八组均节费，ES 却均上升。该四年样本用于选出随后独立复验的美国 50 股窄带。[跨年汇总、独立补集与深市回放](../studies/hedging_20261123/results/portfolio/reset_depth_results.md)

新锁定的 2023 年美股每月十日窗中，50／100 股的隔夜延期规则相对每日净差为 −0.007／+0.086 bp；两者相对简单 0.02 带的平均净差均为负。保留每日基准及原风险额度。美股组合把隔夜订单按市场、行业和单股敞口筛选后仍有年度反转。深市可回补性检查把次日尚有库存差的延期从 110/948 降到 9/636，再加完整压力后为 8/616，八组均未通过费后净差与整账 ES 的联合界。[美国结果](../studies/hedging_20261123/results/us/us_structural_results.md) · [深市结果](../studies/hedging_20261123/results/china/china_structural_results.md)

美国逐票延期规则保留每日尾盘逐股基准，并另与 0.02 窄带比较。2025 年高成交额、档内较大市值的 100 股组每十日平均节费 0.573 bp，持仓差 −0.854 bp，费后净差 −0.280 bp。深市 319 个可估窗口另给出逐笔最低佣金能解释多少收益的上限。[美国跨年、尾部及基金联合选单](../studies/hedging_20261123/us_tail_fee_results.md) · [同一成交路径的中美最低费核算](../studies/hedging_20261123/ticket_floor_results.md)


同一母账内固定约 500 万美元，0.02 窄带的 25 期十日平均净增益在 50／75／100 只分别约为 +0.056／+0.153／+0.213 bp。继承逐股原张数后，100 减 50 的增益差缩至约 0.024 bp。单凭股票数选择带宽尚缺独立证据。[同额与同张数对照](../studies/hedging_20261123/results/us/us_nested_results.md) [全日历核验](../studies/hedging_20261123/results/us/us_nested_ge_results.md) [导入实际持仓与现金](../studies/hedging_20261123/results/us/us_fixed_book.md)

2021 年美股高成交额、档内较大市值的 100 只组合，补齐 25 个预定日期的可识别结果后，0.02 窄带十日平均少成交 210 笔、净增约 0.2125 bp，绝对 ES95 从 74.3173 降至 73.8124 bp。三窗区块的联合 ES 差上界 +0.0106 bp，六窗略低于零。50 只组合平均净增 0.0499 bp，收益下界低于零。深市历史八组窄带的整账 ES 均增加，2026 年单一连续二十日路径的六组 0.05 带净增益为正。保留每日主基准。[美股覆盖复验](../studies/hedging_20261123/results/us/us_band_recovery_2021_results.md) [中美比较](../studies/hedging_20261123/results/us/us_band_results.md) [深市连续账](../studies/hedging_20261123/china_band_forward_results.md)

同一套美股 100 只延期规则在 2020 和 2025 年都节费，按两日预计费用选单时，两年的平均净增益分别为 +1.21 和 −0.62 bp。美股四年及深市两年的固定组合中，若再要求延期后每条情景都追平每日账的财富，实际偏离次数为零。维持同钟逐股每日基准，次日能否补齐按实际数量单列。[中美结果和基准判断](../studies/hedging_20261123/results/us/us_reentry_results.md) [深市回补与联合区间](../studies/hedging_20261123/results/china/china_reentry_results.md)

深市八本已完成 2019–2023 回溯和 2026 年 1 月首个十日窗留出回放。高成交额、档内较大市值的 50 只组已核至 120/121 个历史日期，两套股票行情平均净增 0.61／0.55 bp，第二套的六窗联合收益下界为 −0.10 bp、ES 差上界 +0.95 bp。美国验证使用 OptionMetrics 真实上市期权，A 股采用真实股票、ETF 与模型个股 call。[按市场与时期的可复验结论](../studies/hedging_20261123/results/china/china_locked_results.md) [中美尾部公式及实测](../studies/hedging_20261123/results/portfolio/cross_market_theory.md)

更新日期：2026-11-23。本页导航到现有证据。当前范围以[研究目标](../GOAL.md)为准。新增 [WRDS／Yahoo 数据核验](../studies/hedging_20261123/results/portfolio/data_quality.md)及[文献与机制研究](../studies/hedging_20261123/results/portfolio/research_direction.md)；行情对账不等于旧执行模型和策略排名通过验收。

## 已经具备什么

[按组合类型的研究决策表](../deliverables/portfolio_decisions.md)给出 2024 年锁定、2025 年复验的八行决策。深市两年共有 319 个可估值的组合日期，三个跨年点估计达标组合均属高成交额。同步考虑全部 32 个比较后，尚无可按同一风险预算升级的规则。美国 2025 年的[尾盘真实上市期权核验](../studies/hedging_20261123/results/us/us_long_preclose_results.md)列出七个 100 只窗口的正向候选以及单日、持仓和成交约束的敏感性。

[美国盘中 delta 的四种估计](../studies/hedging_20261123/results/us/us_delta_results.md)表明，同日最终 delta 的误差可以下降，同时整账净收益和 ES 变差。独立的 TSLA 单日同时钟样本在线性更新下误差最小。

2020 年同型美国 100 只组合，原线性选量规则完整 19 窗平均净增 0.80 bp、整账 ES 差 −0.59 bp。独立核回三月 SPY 的交叉收盘后，20 窗净增 0.61 bp，ES 差仍为 −0.59 bp。原 16 项信号、策略及规模比较中有 3 项点估计达标，两种日期区块下均有 0 项通过联合验收。[压力年、费用归因和约束选择](../studies/hedging_20261123/results/us/us_delta_results.md)

[两日补单回放](../studies/hedging_20261123/results/portfolio/two_session_results.md)显示，2025 年深市低成交额、小市值 100 只组合的两日费用规则平均节费 0.10 bp，持仓偏离损失 0.94 bp。美国同类窗口加入次日预测后比简单隔日回补少 0.03 bp。另已推导[共同估值误差对整账 ES 差的精确界](../studies/hedging_20261123/common_mark_results.md)，用实际合约报价范围与国内期权模型扰动分别核算。

[按当日深市全体合格 A 股重建组合](../studies/hedging_20261123/results/china/china_universe_results.md)后，原 711 只名册中的高成交额、大市值 50 只规则在同日期上出现反转。国内使用真实股票行情和模型 call。低成交额、同档小市值 100 只的成对延期在[重建的 171 个十日窗口](../studies/hedging_20261123/results/china/china_split_universe.md)平均净提高 0.94 bp，卖方整账 ES 差的区间仍包含恶化。[2025 年全部 24 个同日期窗口](../studies/hedging_20261123/results/china/china_split_preclose.md)使用 14:30 最近实际成交后，净收益差 −0.11 bp，ES 差 +2.72 bp。美国同类 100 只组在 2022 年真实上市合约回放中有三个主动窗口，另六窗按每日对冲。

最新的[中美对冲模型与推导](../studies/hedging_20261123/results/portfolio/cross_market_theory.md)区分费用收益、持仓偏差和尾部重排。[A 股交易单位复验](../studies/hedging_20261123/results/china/china_transfer_results.md)中，高成交额、相对大市值的 100 只组合在错开日期按连续份额平均改善 0.32 bp，整手及最低佣金在无公司行动 28 窗为 −0.17 bp，补入核实的现金分红后 66 窗为 −0.06 bp。国内真实单股期权与可成交尾盘基准仍待验证。[美国 2016–2021 与 2025 年的真实期权](../studies/hedging_20261123/results/us/us_long_prior_results.md)亦显示，省费与满足整账 ES 是两项独立判断。

[最新联合调仓研究](../studies/hedging_20261123/results/portfolio/conditional_tail_results.md)覆盖市值、成交额、权重、期限、delta 与波动率，交付[可重建的决策表](../deliverables/decision_table.csv)。已完成美国真实上市期权 2023 年 12 个登记窗口的频率与成本检验，并在 2024 年一个窗口以 15:45 股票 NBBO 更新 delta。此后已将有限动作菜单转移至美国股票与 SPY／QQQ，在真实上市期权上按月配对验证。结果和不可成交案例见[美国联合对冲检验](../studies/hedging_20261123/results/us/us_joint_results.md)。随后已比较每名一张、固定总名义及固定单名名义的[逐股选量与压力约束](../studies/hedging_20261123/results/us/us_guard_results.md)。美国计算机服务业 50 只书和市值／成交额匹配的跨行业对照已完成[前收盘决策的上市期权与行业 ETF 实验](../studies/hedging_20261123/results/us/us_industry_results.md)。新的 2022 年按市值与成交额分组的[审计及覆盖](../studies/hedging_20261123/results/us/us_style_data_results.md)分别记录能组建与能估值的窗口。

此前的[净 P&L 与绝对尾部约束研究](../studies/hedging_20261123/results/portfolio/order_selection_results.md)给出 86 个后续窗口的决策、已公布行业配对和美国 100 张真实上市合约的小样本。在固定总名义的八类中国模拟组合中，最大化历史净收益的选法未在后续样本守住与每日对冲相同的 ES 点估计。

最新的[分组与受限执行检验](../studies/hedging_20261123/results/portfolio/size_execution_results.md)覆盖 122 个市场窗口。将 ETF 多头限制纳入选频后，8 类中 7 类的跟踪误差点估计低于研究额度，各类净收益差区间均包含零。

[最新研究](../studies/hedging_20261123/results/portfolio/paired_results.md)从组合 gamma 和联合协方差推导个股调仓频率、ETF 比例与成本的关系，在同一组 WRDS 历史窗口检验该模型的风险约束与费用预测。10 只 ETF 的独立日行情已从 WRDS 取得，[覆盖与质量记录](../studies/hedging_20261123/etf_source_summary.csv)列出日期与来源差异。

| 内容 | 当前可读入口 | 能支持什么 |
|---|---|---|
| 外部行情核验 | [数据质量](../studies/hedging_20261123/results/portfolio/data_quality.md) | 2013–2025 范围内大量价格／成交额一致；2026 仅次级抽查，复权口径和执行标志仍需处理 |
| 融资日数与创新边界 | [融资实验](../studies/hedging_20261123/results/portfolio/funding_calendar.md)、[研究方向](../studies/hedging_20261123/results/portfolio/research_direction.md) | 融资修正未改变本批配对结论；分散化存在明确模型边界，尚非新策略实证优势 |
| 旧分类账与候选 | [分类报告](分类账_推荐规则报告.md) | 原设定下的候选与分组结果；其中“大盘／小盘”按成交额划分 |
| 重新检查统计依赖 | [时间区块登记](../studies/hedging_20261123/protocol.md)、[核对记录](../studies/hedging_20261123/results/portfolio/audit.md) | 处理起息月重叠和重复抽账；不能增加独立市场历史 |
| 费用与持仓差拆分 | [成本核算](../studies/hedging_20261123/results/portfolio/original_costs.md)、[双目标](../studies/hedging_20261123/results/portfolio/dual_objectives.md) | 在已重建候选内分别计算成本节省与净收益；不是所有策略的全局最优 |
| 期限与终止处理 | [周年日复验](../studies/hedging_20261123/results/portfolio/anniversary.md) | 原个股交易日期限与周年日假设会影响尾部 |
| 报单时点 | [下一收盘执行](../studies/hedging_20261123/results/portfolio/lagged_execution.md)、[随机100只](../studies/hedging_20261123/results/portfolio/lagged_random100.md) | 同收盘计算并成交的结果不能直接推广到提前确定订单的流程 |
| 分类、部分调仓与 beta 分组 | [本轮研究首页](../studies/hedging_20261123/README.md) | 多类候选的探索；需保留各自执行和风险口径 |
| ETF 的既有探索 | [完整历史报告](最终报告_临界点与ETF.md)、研究日志第236–240及274步 | 测过宽基、行业及两层对冲；历史失败不能推出所有 ETF 联合策略均无效 |

## 还不能声称什么

- 不能声称“每类已经找到真实业务最优策略”：组合、费率、执行时点和风险预算尚未最终确定，已有候选集合也有限。
- 不能把旧材料的研究设定当成本次用户已确认的业务条件；本次已确认个股及指数／行业 ETF 可纳入研究，真实业务数据仍待考虑。
- 不能将股票历史行情与模型生成的 Greeks 等同于真实期权报价、持仓或成交回执。
- 不能把成交额分组称为市值分组，或仅凭标的数量判断分散程度。
- 不能把相对每日对冲的 ES 当作绝对期权组合的尾部风险，也不能把重抽通过率解释为未来盈利概率。
- 不能把同一历史反复筛选得到的候选说成干净样本外结果。现有文档已记录幸存者样本、共同行情、截止批次和重复使用样本的限制。

## 尚待业务或独立数据解决的事项

1. 对接真实组合、实际券商费率、融资及证券借贷额度，明确允许的绝对损失上限、考核期限，以及提前行权和 OTC 结算条款。
2. 国内已复验 14:30 股票和 ETF 行情，个股 call 使用模型估值。实际 OTC 估值、可成交盘口及回执仍待取得。美国盘中真实期权样本可作局部核验，主样本的盘中 delta 仍靠前日 Greeks 更新。
3. 在另行锁定的新日期、实际持仓或实时纸面账上，继续检验已冻结规则的扣费收益及卖方绝对尾部，记录所有不能组成或估值的组合日期。[不交易带证据与复现](../studies/hedging_20261123/results/us/us_band_results.md) [国内连续持仓验证](../studies/hedging_20261123/china_band_forward_results.md)

原整理只重写目标与导航、归档导入文件并纳入本地版本管理；本轮随后新增独立核验与模拟，旧结果表和历史报告里的数值仍保留。
