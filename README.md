# 卖出个股看涨期权的组合对冲研究

从 [Windows 交接说明](WINDOWS.md) 可以打开完整工作区、核对文件并复跑研究。最新四年费率实验补回 13 本原定组合，0.02 带在 77 本 50 股账、70 本 100 股账上，以研究最低票费计算每十日平均净增 0.209／0.231 bp。[费用与缺窗风险](studies/hedging_20261123/us_calendar_fee_results.md)

美国 50 股的对称 0.02 带在后四年 73 个十日窗平均节费 0.134 bp、费后净增 0.195 bp；即使在已见日期间不利地转移一个百分点的概率，仍净增至少 0.164 bp。放宽买入或卖出单侧门槛会带来有方向的隔夜持仓，深市 112 个窗口也观测到这一机制。[十日风险预算和美国对照](studies/hedging_20261123/us_paired_tv_results.md) · [深市镜像检验](studies/hedging_20261123/china_mirror_results.md)

在卖方整账的坏情景中，额外买 SPY 是否赚钱？后四年美国两种规模的 368 个实际可提案机会中，市场隐波情景都给出不利的尾部毛收益；2017 四个新核验窗口里，纯股票 0.02 带的 50／100 股账均逐窗节费提效。[整账尾险、行业 ETF 与新季度检验](studies/hedging_20261123/us_fund_tail_results.md)

同一批股票交易上加一只可跨日的宽基 ETF，美股 50／100 股在同一批 61 个十日窗中，ETF 本身平均贡献 +0.021／+0.027 bp；深市对称带的 ETF 边际收益在两个时期符号相反。[SPY 实验与交易费用](studies/hedging_20261123/us_persistent_etf_results.md) · [中证 500 ETF 的 53 本账](studies/hedging_20261123/china_persistent_etf_results.md)

按每股 gamma 与票据成本分配带宽，原样迁至美股后四年，50／100 股分别每十日净增 0.130／0.173 bp，两组的零额外尾险均未获确认；同窗固定 0.02 带的净增更高。深市 2026 年原 12 窗净增 0.194 bp，整账 ES 增加 0.362 bp。每日最多交易一次的模型在零额外尾险训练约束下选回固定 0.02；后四年 50 股的中价尾险差联合上界为 −0.137 bp，100 股相应为 +0.005 bp。[每日时钟的优化与比较](studies/hedging_20261123/us_discrete_results.md) · [2018 年独立盘口检查](studies/hedging_20261123/us_renewal_2018_results.md) · [数学推导、交易时钟与分组结果](studies/hedging_20261123/us_renewal_results.md) · [深市费用与尾险](studies/hedging_20261123/china_renewal_results.md)

卖出 50–100 个不同股票标的的 call 后，哪些组合值得少调个股、哪些交易可以用宽基或行业 ETF 替代？每个候选都和同一组合、同一报单时点的每日尾盘逐股 delta 对冲比较。主要指标是扣费后净收益和卖方整账十日预期损失（ES95，即最差 5% 情形的平均损失）。[研究目标](GOAL.md)

美股 69 本窄带账平均每十日净增 0.125 bp。若期权始末均按 ask 估值，ES 差点估计 −0.405 bp，五种口径同时推断的上界 +0.024 bp。深市 12 本的原费用策略用沪深 300 收盘隐波重估，ES 差为 −0.862 bp；用创业板 ETF 并对两个缺短期限的日期作平放假设，ES 差为 +1.522 bp。[美国真实合约与估值边界](studies/hedging_20261123/us_iv_proxy_results.md) · [深市 ETF 交叉检验](studies/hedging_20261123/china_etf_iv_results.md)

在深市 319 本十日组合中，五段历史压力下逐股重新选单的规则有 139 本具备足够历史，八个组合类型均未通过费后收益和整账尾险的联合检验。2026 年 12 本高成交额、档内较大市值的 50 股账每本平均省 0.150 bp，持仓偏离损失 0.155 bp，最差窗多亏 1.369 bp。[逐股重新选择的收益与归因](studies/hedging_20261123/china_stress_assignment_results.md)

## 阅读结果

| 想了解什么 | 从哪里看 |
|---|---|
| 更早的三份深圳 50 股组合能否独立检验 0.02 窄带 | [完整名册的逐笔覆盖、收益识别界和费用敏感性](studies/hedging_20261123/china_early_band_results.md)。 |
| 较长历史能否识别大亏，能否决定何时少调仓 | [深圳同名册五段共同波动压力与真实十日账](studies/hedging_20261123/china_long_stress_results.md)。 |
| 只按预计节费选股能否守住深市尾部预算 | [319 本研发回放、随后同名册的全部 12 窗与六笔送转](studies/hedging_20261123/china_stock_cost_results.md)。 |
| 深市逐股挑选少调仓的股票，能否比每日更好 | [319 本整账对照、选股优化与实现尾损](studies/hedging_20261123/china_stock_subset_results.md)。 |
| 复杂公司行动和实际执行会不会改变美股结果 | [71本及其余3本的风险界](studies/hedging_20261123/us_complex_recovery_results.md) · [收盘成交与费率边界](studies/hedging_20261123/us_center_execution_results.md)。 |
| 美股 50 股窄带通过独立样本了吗 | [2013–2015 年预登记确认、费用及缺失账界限](studies/hedging_20261123/us_band_confirm_results.md)。 |
| 期初按十日尾部预测选对冲，能否超过固定窄带 | [两地实测、共同门槛推导与失效边界](studies/hedging_20261123/horizon_band_results.md)。 |
| 越过 0.02 delta 带后要买卖多少股，能否同时节费并守住尾部 | [中美整股调仓量与组合 ES](studies/hedging_20261123/reset_depth_results.md)。 |
| 哪些小单能安全留到明天，有没有单独的行业效应 | [美国市场、行业和单股压力](studies/hedging_20261123/us_structural_results.md) · [深市实际回补与净收益](studies/hedging_20261123/china_structural_results.md) · [整账尾部的费用与持仓分解](studies/hedging_20261123/structural_tail_attribution.md)。 |
| 按每笔交易成本与整账 ES 决定延后哪些股票订单，ETF 能否帮忙 | [美国同账比较](studies/hedging_20261123/us_tail_fee_results.md)及[中美最低佣金的收益上限](studies/hedging_20261123/ticket_floor_results.md)。 |
| 导入实际期初持仓、比较订单和全账 P&L | [美股固定账本输入与运行示例](studies/hedging_20261123/us_fixed_book.md)支持 50–100 个标的、实际现金和两只对冲 ETF。 |
| 股票数本身能否解释窄带收益 | [50／75／100 只、两种配仓](studies/hedging_20261123/us_nested_results.md)及[25 期完整日历](studies/hedging_20261123/us_nested_ge_results.md)。 |
| 2021 年美股 25 个预定窗口都算进去，窄带是否达标 | [50／100 只的净收益、绝对尾部及费用](studies/hedging_20261123/us_band_recovery_2021_results.md)。 |
| 每日基准、隔日和固定 delta 带如何比较 | [跨市场结果、风险与费用](studies/hedging_20261123/us_band_results.md)及[深市连续二十日的同一本账](studies/hedging_20261123/china_band_forward_results.md)。 |
| 深市八类组合目前怎样对冲 | [逐类决策与数值解释](deliverables/portfolio_decisions.md)按股票数（50／100）、成交额（高／低）、档内市值（较大／较小）分组。[2024 年选定规则及 2025 年检验结果](studies/hedging_20261123/style_year_transfer.csv)逐行列出八组。 |
| 能否靠少交易一晚来节费 | [美国上市期权及中美检验结论](studies/hedging_20261123/us_reentry_results.md)和[深市回补、拒单及联合风险检验](studies/hedging_20261123/china_reentry_results.md) |
| 美国真实期权在不同 delta 估计下结果如何 | [四种公式的逐年盈亏与尾部](studies/hedging_20261123/us_delta_results.md)，附[真正同一 15:45 时点的期权核验](studies/hedging_20261123/us_intraday_option_source.md)。 |
| 国内与美国研究分别用了什么样本、时点和费用 | [研究索引及复现顺序](studies/hedging_20261123/README.md)和[当前证据与限制](docs/CURRENT_STATE.md) |
| 查阅更多策略、预算与来源 | [决策表 CSV](deliverables/decision_table.csv)及[报告导读](deliverables/README.md) |
| 阅读本轮较早完成的分类复验 | [研究 PDF](studies/hedging_20261123/hedging_report.pdf)记录周年日与报单时点比较。后续的八类组合见上方逐类决策。 |
| 核对原研究如何分类、如何产生推荐 | [2026-11-22 原分类报告文字稿](docs/分类账_推荐规则报告.md)、[历史文档索引](docs/README.md)和[归档材料来源](archive/README.md) |

## 克隆后快速核对

在仓库根目录运行以下命令。Python 3.9 或以上随附的标准库即可完成，无需行情账户。脚本核对阅读入口和已归档报告，复核深市八组样本外点估计，从美国逐窗账本重算净收益与整账 ES95，并核对美股 71 本、深市 319 本费用目标比较和随后完整 12 个窗口。

```bash
python3 maintenance/workspace.py check
```

## 文件和复现范围

- `studies/hedging_20261123/` 保存本轮研究的登记、代码、可分发的结果表与研究 PDF。具体实验使用的日期、时钟和数据源见对应登记。[本轮研究](studies/hedging_20261123/README.md)
- `src/`、`report/`、`docs/` 保存原研究实现、报告生成器与日志。历史代码有原机器路径和外部依赖。[代码地图](src/README.md) · [报告生成器](report/README.md)
- 全量回放需要另行恢复有权使用的行情、公司行动资料和历史中间结果。原始及授权行情、WRDS 查询缓存、外部文献和用户提供的 PDF 保存在本地。原数据目录、软件依赖和报告重建命令见[维护说明](maintenance/README.md)。[文件清点](docs/FILE_INVENTORY.md)记录原工作区当时的磁盘占用。
