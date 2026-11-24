# 动态对冲研究 · 2026 年 11 月 23 日

继续当前研究从[交接文档](../../HANDOFF.md)开始。费率与缺窗分析见[美股最新报告](results/us/us_calendar_fee_results.md)，深市证据见[组合对照](results/china/china_mirror_results.md)。仓库根目录的 `python research.py run 模块名` 可从新位置运行本研究中的原模块。

| 查找内容 | 目录 |
|---|---|
| 美国缺窗取证、策略带、组合、风险与行情 | `us_calendar/`、`us_bands/`、`us_portfolios/`、`us_risk/`、`us_market_data/` |
| 深市数据、组合、尾部风险 | `china_market_data/`、`china_portfolios/`、`china_risk/` |
| 共用方法和数据验证 | `portfolio_methods/`、`data_sources/` |
| 事前协议和可读结论 | `protocols/{us,china,portfolio}/`、`results/{us,china,portfolio}/` |
| 账本和缓存签名 | `delta_bands/` 及本目录中的历史表、签名使用的协议与核心模块 |

下列记录按各次样本和检验口径阅读。


按每股 gamma 与票据成本分配带宽，原样迁至美股后四年，50／100 股分别每十日净增 0.130／0.173 bp，两组的零额外尾险均未获确认；同窗固定 0.02 带的净增更高。深市 2026 年原 12 窗净增 0.194 bp，整账 ES 增加 0.362 bp。每日最多交易一次的模型在零额外尾险训练约束下选回固定 0.02；后四年 50 股的中价尾险差联合上界为 −0.137 bp，100 股相应为 +0.005 bp。[每日时钟的优化与比较](results/us/us_discrete_results.md) · [2018 年独立盘口检查](results/us/us_renewal_2018_results.md) · [数学推导、交易时钟与分组结果](results/us/us_renewal_results.md) · [深市费用与尾险](results/china/china_renewal_results.md)

按期初期权报价与 gamma 集中度选择整本是否用 0.02 窄带，在美国 2014–2015 年 46 本中启用 38 本。每十日平均净增 0.136 bp，逐合约最坏报价下整账 ES 差 +0.365 bp，零额外尾险预算未通过。[按组合特征优化的留出结果](results/us/us_quote_gate_results.md)

美股 69 本窄带账平均每十日净增 0.125 bp。若期权始末均按 ask 估值，ES 差点估计 −0.405 bp，五种口径同时推断的上界 +0.024 bp。深市 12 本的原费用策略用沪深 300 收盘隐波重估，ES 差为 −0.862 bp；用创业板 ETF 并对两个缺短期限的日期作平放假设，ES 差为 +1.522 bp。[美国真实合约与估值边界](results/us/us_iv_proxy_results.md) · [深市 ETF 交叉检验](results/china/china_etf_iv_results.md)

深市同一组 12 本账，原节费策略平均净增 0.199 bp。把中金所沪深 300 期权的隐波变化传入个股模型后，尾窗从 7 月换到 4 月或 6 月，整账 ES 差改变符号。按收盘和结算建立的两个代理，传导弹性的翻转位置分别约为 0.688、0.660。[市场隐波与卖方尾险](results/china/china_index_iv_results.md)

在深市 319 本十日组合中，五段历史压力下逐股重新选单的规则有 139 本具备足够历史，八个组合类型均未通过费后收益和整账尾险的联合检验。2026 年 12 本高成交额、档内较大市值的 50 股账每本平均省 0.150 bp，持仓偏离损失 0.155 bp，最差窗多亏 1.369 bp。[逐股重新选择的收益与归因](results/china/china_stress_assignment_results.md)

深市同一高成交额、档内较大市值 50 股名册在 2026 年 2–8 月的 12 本十日账已全部估值。按预计节费选股，平均费后净增 0.199 bp，最坏窗损失比每日高 1.522 bp；加强所有情景尾部约束后分别为 +0.217、+1.461 bp。另在 11 月 2–16 日一条此前未用市场路径上，两种费用规则分别净增 0.096、0.188 bp，样本尚不足以估计 ES95。零额外尾部预算继续采用每日基准。[费用目标、分布约束和逐笔送转](results/china/china_stock_cost_results.md)

深市逐股选择哪些股票采用 0.02 带的开发实验已覆盖 319 本十日账。八组均节费，未通过费后净收益和整账 ES 的联合检验。与美国确认组对应的 50 股组合每本节费 0.103 bp、实现净差 −0.079 bp、整账 ES95 增加 0.159 bp。[逐股选择模型与同数量随机对照](results/china/china_stock_subset_results.md)

美股50股窄带的同账复验补入KMR与GOOG后，71本平均净增0.124 bp、整账 ES95 差−0.550 bp。末日未付的同额GOOG权益不影响这两个结果。原69本用最后成交价代理、原费率仍通过双界，取消最低佣金后净增下界跨零。[补充回放和剩余缺口](results/us/us_complex_recovery_results.md) · [成交与费用](results/us/us_center_execution_results.md)

美国 50 股高成交额、档内市值较大的卖方账，0.02 中心带在 2013–2015 年 69 个可估十日窗口通过独立确认。平均费后净增 0.125 bp，整账 ES95 降低 0.553 bp，主检验当时有 5 本复杂交付账缺少估值，随后补核 2 本。[预登记结果及适用范围](results/us/us_band_confirm_results.md)

[越过 0.02 delta 带后调多少股](results/portfolio/reset_depth_results.md)比较整股／整手的中心、半程、边界及动态规则，区分美国上市期权和深市模型 call。

[美国市场、行业与单股隔夜压力](results/us/us_structural_results.md) · [深市回补可行性与尾部损失](results/china/china_structural_results.md) · [整账 ES 的精确分解](results/portfolio/structural_tail_attribution.md)

研究如何为已卖出的 50–100 个不同标的 call，对同一固定账本选择个股和 ETF 交易，在卖方十日绝对 ES 预算内提高扣费后预期净 P&L。按期初名义计 bp，配对比较每日逐股回到 delta 中性的基准。[研究目标](../../GOAL.md)

## 先看哪些结果

- [整笔延期与 ETF 联合选单](us_tail_fee_results.md)对比美国三个年份、逐股每日和 0.02 带。[逐笔最低佣金的收益上限](ticket_floor_results.md)分别核对美国与深市。

- [导入固定美股持仓及实际现金](results/us/us_fixed_book.md)可直接回放逐股每日、隔日、带宽和个股／ETF 选单。
- [同一批母账的 50／75／100 只嵌套比较](results/us/us_nested_results.md)将调整每股名义与增加股票数量分开。年度均值与整账 ES 可追溯到[全部 25 个预定日期](results/us/us_nested_ge_results.md)。

- [2021 年美股 25 个预定日期](results/us/us_band_recovery_2021_results.md)核清两种规模各 25 窗的尾部，列出 0.02 窄带的减单、节费、净收益和可能增加的损失。

- [每日基准、隔日和逐股 delta 带](results/us/us_band_results.md)分列节费、持仓收益、整本账绝对 ES 和分散效应。[ETF 借券条件检验](results/us/us_band_borrow_results.md)锁定逐股订单，单独衡量 ETF 交易的增量。[深市连续二十日留出](china_band_forward_results.md)保留中间库存和现金。

- [美股首次延期与次日回补](results/us/us_reentry_results.md)比较按预期财富和按费用选单，给出逐情景门槛、实际损益及联合区间。[深市对应检验](results/china/china_reentry_results.md)列出受交易限制后真实回补所需的天数。

- [盘中 delta 与整本卖方账](results/us/us_delta_results.md)并列四套公式、同信号每日基准与固定原基准，并用一个真实 15:45 期权样本检查信号。

- [2019–2023 年锁定规则与 2026 年首个十日窗口](results/china/china_locked_results.md)列出八类深市组合、补全至 120 窗后的结果及盘中行情换源敏感性。[中美卖方尾部数学界](results/portfolio/cross_market_theory.md)可直接与两地账本对照。

- [八类组合按年锁定的决策表](../../deliverables/portfolio_decisions.md)列出 2025 年真正转移成功和失败的候选、ETF 贡献、行情覆盖及联合区间。
- [美国 2025 年 15:45 真实上市期权](results/us/us_long_preclose_results.md)与[深市同一批 24 个日期的两种时钟](results/china/china_split_preclose.md)按各自市场的每日逐股基准比较，分列成本、持仓与绝对尾部。

- [两日实际补单成本与持仓偏离](results/portfolio/two_session_results.md)与[美国上市合约同规则核验](results/us/us_two_session_results.md)比较简单隔日回补和显式两日优化，并将实际反向需求和日后成交限制分开核算。
- [共同期权估值修订的精确 ES 差界](common_mark_results.md)检验国内模型 IV 和美国实际报价范围能否使既有对冲路径的尾部排名反转。

- [按当日深市股票池复核的中美分组结果](results/china/china_universe_results.md)覆盖 2018–2025 年的 171 个十日观察窗口，列出配对少交易的净收益、绝对 ES、公司行动缺口和美国 2022 年的同规则回放。
- [深市 2025 年两种报单时钟](china_preclose_2025_summary.csv)在同一批 18 个低成交额、同档小市值 100 只的固定窗口比较前收盘与当日 14:30 信号。后者每窗节费 0.21 bp，整账 ES 点估计增加 2.77 bp。[复现口径](protocols/china/china_preclose_protocol.md)

- [按相反方向配对个股订单](results/portfolio/paired_orders_results.md)包含可复验的费用与风险公式、两组日期的持仓归因及 2014–2015 年当时上市的深圳 A 股样本。

- [跨市场模型与数学推导](results/portfolio/cross_market_theory.md)给出不交易条件和共同压力的适用假设。[A 股整手复验](results/china/china_transfer_results.md)列出连续份额、整手成交及相同日期对照。
- [美国六年真实期权和后续年份](results/us/us_long_prior_results.md)列出同一组股票与 ETF 调仓规则在 2016–2021 年及 2025 年的净收益和绝对尾部；[2022 年 15:45 复验](results/us/us_guard_results.md)核对不同上市品种和交易时钟。

- [美国行业 ETF 与宽基 ETF 的逐账比较](results/us/us_industry_results.md)给出计算机服务股和匹配对照的扣费收益、固定 delta 跟踪误差、行业压力及成交冲击敏感性。
- [逐股选量与双重风险约束](results/us/us_guard_results.md)列出 2024 美国开发结果、可证明的压力等式和整数优化的核验。2022 年美国分组数据的来源与可回放范围见[数据审计](results/us/us_style_data_results.md)。

- [美国真实上市期权、个股与 ETF 的联合对冲](results/us/us_joint_results.md)给出 2024 年冻结月份的尾盘配对结果、原始样本覆盖、公司行动核对、未成交和压力损失。

- [联合调仓、尾部归因与真实期权检验](results/portfolio/conditional_tail_results.md)附[逐类决策表](../../deliverables/decision_table.csv)、[逐笔不交易条件](results/portfolio/tail_trade_condition.md)及[美国真实合约费用现金账](results/us/us_cost_results.md)。

- [按净 P&L 最大化、用卖方绝对 ES 约束选策略](results/portfolio/order_selection_results.md)汇总逐股选单、滚动时间验证、行业配对以及美国上市期权行情先导。

- [市值和成交额分组下的执行检验](results/portfolio/size_execution_results.md)比较 50／100 只组合、多头 ETF 约束和隔日调仓，列出样本内候选与不确定性。

- **理论与历史检验**：[成本最小化与风险预算](results/portfolio/paired_results.md)列出同一十日评价期的历史节费、风险和净收益；[公式推导](paired_theory.md)给出 ETF 比例的解析解与失效条件。
- **新增数据核验**：[WRDS／Yahoo 对账](results/portfolio/data_quality.md)覆盖原 711 只名册，区分行情准确性、复权现金流、缺失文件和执行标志；旧回测并未因此整体获得认证。
- **新增研究方向**：[文献、机制实验与创新假设](results/portfolio/research_direction.md)包括 36 个 gamma 分散化情景、32 个因子对冲可行性问题，以及[融资日数敏感性](results/portfolio/funding_calendar.md)。
- [研究报告](hedging_report.pdf)汇总历史重建、逐类判断、按成本与净收益排名及同收盘／下一收盘的差异。[分类决策表](research_decisions.csv)和[逐段指标](decision_metrics.csv)提供机读版本。
- [双目标选择](results/portfolio/dual_objectives.md)列出周年日同收盘下各类别实际比较的规则数、过线候选、两个训练段得分及原期限敏感性。[后移报单](results/portfolio/lagged_execution.md)解释随机 50 只如何出现结论翻转。
- [事前 β 分组](results/portfolio/systematic_allocation.md)及其[前一收盘定单复验](results/portfolio/lagged_small.md)比较相同名单和调仓名额下，系统分配与固定随机分配是否产生不同尾部。
- [成交逐笔重建](results/portfolio/replay.md)和[27 个限价例外](replay_limit_exceptions.csv)说明哪些数据能从原行情独立核准。[独立核对记录](results/portfolio/audit.md)列明复算范围、误差及数据限制。所有新策略来自研究模拟，无交易回执。

## 复现顺序

从本目录运行，需本地原项目中的行情和已归档的逐本/逐日数组。Python 依赖 NumPy、pandas、Numba、SciPy；编译中文报告另需 Matplotlib、XeLaTeX 及中文字体。大规模逐本产物按原项目惯例生成于 outputs/stocks/grid711/p3，不与研究代码混在一起。源行情中已知缺口和替代路径见 replay.md。各步骤从文件自身定位项目。

1. 运行 `python -m portfolio_methods.calendar_risk`、`python -m portfolio_methods.borderline` 和 `python replay.py` 重建旧推荐、按时间区块重抽、审计 2015 年 5 月起息批。
2. 运行 `python split_policy.py`、`python -m portfolio_methods.sector_policy` 重建原股和相位，再按真实逐股费用混合。
3. 运行 `python -m portfolio_methods.anniversary`、`python -m portfolio_methods.anniversary --styles`、`python -m portfolio_methods.sector_anniversary`、`python -m portfolio_methods.random50_anniversary`；对组合检查运行 `python -m portfolio_methods.random100 old`，对账后运行 `python -m portfolio_methods.random100 new`。
4. 运行 `python -m portfolio_methods.systematic_allocation`、`python -m portfolio_methods.dual_objectives --refresh-comparators`。各模型及扩展均有独立登记稿；β 分组按研究观察单列。
5. 运行 `python -m portfolio_methods.lagged_execution`、`python -m portfolio_methods.lagged_small`，再运行行业、风格和随机账追加脚本。最后用 `python -m portfolio_methods.build_report` 生成逐类摘要与 PDF。原随机账分项费用的归档核算方法见 [original_costs.md](results/portfolio/original_costs.md)。

## 怎样验证下一轮

先固定一次建账的实际时间戳，只使用该时点以前能知道的股票名册、成交额和行业分类。对有真实 14:30 行情的股票，预先确定样本，比较 14:30 决策、收盘成交和上一日决策的结果；每日对照用同一可用记录、成交规则和整手取整。单列无法取得盘中行情、限价参考或结算条款的股票日，同时记录每个交易日全账需要下单的股票数。

拟合必须向前滚动。训练中只允许使用在下一段起始日前已实际结清的合约，清除跨越边界的路径。校准在内层完成，外层锁定规则，四段已反复查看的历史继续标作研发。统计检验按市场月份成块，增加候选时对同一批路径上的多个检验一并校正；留存所有失败的候选。最终用首次封存的独立时期或上线前的前瞻模拟验收。若仍无可用独立数据，保留研究候选身份。

独立核验本金、费用、归档选股与相位不等于已经验证市场真实成交。项目按原要求限存续股票，历史行业标签、收盘限价队列、长期停牌资金成本和已知样本的重复使用均须跟随结论报告。
