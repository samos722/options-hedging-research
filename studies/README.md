# 研究目录

按时间倒序。每项研究的目录里有事前方案、代码、结果和小型汇总表。

| 研究 | 回答什么 | 结论入口 |
|---|---|---|
| [62 号 · 各组自己的间隔是不是真的更好](20261126_cn_interval_placebo/results.md) | 各组自己的错峰间隔与统一间隔、反着给的间隔相比有没有差别 | [全表](20261126_cn_interval_placebo/metrics.csv) · [对账](20261126_cn_interval_placebo/reconciliation.csv) |
| [61 号 · 周三只查低偏差速度的股票：单独验证](20261126_cn_low_gamma_check/results.md) | 60 号的意外发现经不经得起三个推论的检验：随机对照、剂量关系、换成周四 | [各组各设置](20261126_cn_low_gamma_check/metrics.csv) |
| [60 号 · 每周查几次按每只股票的 Gamma 定](20261126_cn_gamma_checks/results.md) | 周三只查偏差速度高的股票，能不能替代周三全查，得到按股票特征自动定制的规则 | [各组各设置](20261126_cn_gamma_checks/metrics.csv) · [周三占比](20261126_cn_gamma_checks/shares.csv) |
| [61 号 · 检查日直接全部回 Delta](20261126_cn_check_to_delta/results.md) | 周三和周末直接回 Delta 是否比查 WW 带好；去掉各组的排期会怎样 | [全表](20261126_cn_check_to_delta/metrics.csv) · [对账](20261126_cn_check_to_delta/reconciliation.csv) |
| [59 号 · 带宽按每只股票自己的交易成本定](20261126_cn_stock_cost_band/results.md) | 不按组挑规则，改用一个以个股成本为输入的公式来定带宽，能不能得到有用的定制 | [各组各设置](20261126_cn_stock_cost_band/metrics.csv) · [各组的倍数](20261126_cn_stock_cost_band/multiples.csv) |
| [58 号 · 周三和周末都按风险贡献选股](20261126_cn_risk_twice/results.md) | 按风险贡献选股做成一周两次，与一周两次查 WW 带正面比较 | [全表](20261126_cn_risk_twice/metrics.csv) · [对账](20261126_cn_risk_twice/reconciliation.csv) |
| [56 号 · 用宏观状态决定周三查不查](20261126_cn_macro_states/results.md) | 八个状态变量里哪些能用更少的周三检查拿到大部分尾部改善，外部宏观变量有没有用 | [十组平均](20261126_cn_macro_states/pooled.csv) · [全表](20261126_cn_macro_states/metrics.csv) · [状态逐日取值](20261126_cn_macro_states/states.csv) · [随机抽样](20261126_cn_macro_states/random_draws.csv) |
| [57 号 · 每周一次的检查放在星期几](20261126_cn_check_weekday/results.md) | 周末检查的好处是来自每周清一次，还是来自检查日在周末之前 | [各组各检查日](20261126_cn_check_weekday/weekdays.csv) · [大盘按星期几](20261126_cn_check_weekday/market_weekdays.csv) · [对账](20261126_cn_check_weekday/reconciliation.csv) |
| [55 号 · 信息技术与外围市场](20261126_cn_overseas_trigger/results.md) | 信息技术是否更受外围影响，外围大幅波动日加查一次能否改善尾部 | [外围与各组的关系](20261126_cn_overseas_trigger/link.csv) · [相对一周两次的变化](20261126_cn_overseas_trigger/effect.csv) · [触发日](20261126_cn_overseas_trigger/triggers.csv) |
| [54 号 · 同一种保护，按组合取不同的力度](20261126_cn_protection_dial/results.md) | 把日历检查做成九档力度，按尾部预算各组各选是否比十组统一一档好 | [各组入选与统一档](20261126_cn_protection_dial/picks.csv) · [全表](20261126_cn_protection_dial/metrics.csv) · [预算敏感性](20261126_cn_protection_dial/budgets.csv) · [对账](20261126_cn_protection_dial/reconciliation.csv) |
| [53 号 · 从理论出发的第二批尾部保护](20261126_cn_protection_theory/results.md) | 在周末检查之上再加八种有理论依据的保护哪种有用，周末检查为什么有效 | [净增与尾部图](20261126_cn_protection_theory/frontier.png) · [十组入选](20261126_cn_protection_theory/picks.csv) · [相对周末检查的变化](20261126_cn_protection_theory/effect.csv) · [按周几的次日关系](20261126_cn_protection_theory/weekday.csv) |
| [52 号 · 各组合的尾部保护规则](20261126_cn_tail_protection/results.md) | 各组用自己的对冲间隔时，八种尾部保护哪种有效，训练期选出来的在留出期是否站得住 | [净增与尾部图](20261126_cn_tail_protection/frontier.png) · [十组入选](20261126_cn_tail_protection/picks.csv) · [全表](20261126_cn_tail_protection/metrics.csv) · [对账](20261126_cn_tail_protection/reconciliation.csv) |
| [51 号 · 方差比与理论上的最优对冲间隔](20261126_cn_variance_ratio/results.md) | 十个组合的方差比是多少，按理论各自该多久对冲一次，理论与回测对不对得上 | [方差比图](20261126_cn_variance_ratio/variance_ratio.png) · [预测与回测图](20261126_cn_variance_ratio/net_gain.png) · [最优间隔](20261126_cn_variance_ratio/optimum.csv) · [与回测比较](20261126_cn_variance_ratio/validation.csv) |
| [50 号 · 周末加查数量与净 beta 定参](20261126_cn_weekend_beta_size/results.md) | 六档周末上限与六档净 beta 联合选择，早年锁定后实际成交几只、后五年能否守住尾部 | [逐组冻结结果](20261126_cn_weekend_beta_size/picks.csv) · [参数图](20261126_cn_weekend_beta_size/grid.png) · [相邻档配对](20261126_cn_weekend_beta_size/tradeoffs.csv) |
| [49 号 · 历史留出期的两种 beta](20261126_cn_beta_holdout/results.md) | 固定早年选定的其他参数，账本 beta 与沪深 300 beta 在收益、同账尾均和原年度门槛上各有何差别 | [十组固定参数](20261126_cn_beta_holdout/frozen.csv) · [完整 480 对](20261126_cn_beta_holdout/pairs.csv) |
| [48 号 · 错峰与同步的同账比较](20261126_cn_schedule_pairs/results.md) | 固定周期、条带、周末和 beta，错峰对收益及相对每日的尾部各有多大影响 | [720 对](20261126_cn_schedule_pairs/pairs.csv) · [后五年十组](20261126_cn_schedule_pairs/holdout.csv) |
| [46 号 · 十组固定规则的历史留出](20261126_cn_time_split/results.md) | 2013–2019 年选中的规则在 2021–2025 年保留多少收益，五年都守住门槛的是哪几组 | [十组固定规则](20261126_cn_time_split/picks.csv) · [测试逐年](20261126_cn_time_split/test_years.csv) |
| [44 号 · 十组当前推荐与两种 beta](20261125_cn_module96/results.md) | 两套 96 格共 144 条规则，沪深 300 与本账等权篮子的净 beta 限额在相同账上如何影响收益与尾部 | [十组推荐](20261125_cn_module96/picks.csv) · [480 对比较](20261125_cn_module96/beta_pairs.csv) · [完整筛选](20261125_cn_module96/screen.csv) · [逐年记录](20261125_cn_module96/annual.csv) |
| [42 号 · 整本 beta 限额](20261125_cn_beta_limits/results.md) | 1.5% 触发、回补到 0.75% 的风险收益代价，触发线和目标分别有何影响 | [十组推荐](20261125_cn_beta_limits/picks.csv) · [240 对开关](20261125_cn_beta_limits/pairs.csv) · [参数对照](20261125_cn_beta_limits/parameters.csv) |
| [41 号 · 两种错峰排班与周末逐只减险](20261125_cn_weekend_risk_half/results.md) | 高波动优先排周五能多赚多少、周末尾损是否收窄 | [十组推荐](20261125_cn_weekend_risk_half/picks.csv) · [120 对排班](20261125_cn_weekend_risk_half/pairs.csv) · [逐年门槛](20261125_cn_weekend_risk_half/annual.csv) |
| [47 号 · 反转因子能不能解释 44 号的十组推荐](20261126_cn_picks_factor/results.md) | 十组入选规则的净增各有多少来自节费、大盘和反转因子；开净 beta 限额少掉的是哪一项 | [归因](20261126_cn_picks_factor/attribution.csv) · [限额的影响](20261126_cn_picks_factor/limit_effect.csv) · [最差 5%](20261126_cn_picks_factor/tail.csv) · [对账](20261126_cn_picks_factor/reconciliation.csv) |
| [45 号 · 把股票仓差损益归因到反转因子](20261125_cn_reversal_factor/results.md) | 规则相对每日的改善能不能写成反转因子暴露乘因子收益，哪些年份因子失效 | [归因](20261125_cn_reversal_factor/attribution.csv) · [因子逐年](20261125_cn_reversal_factor/factor_years.csv) · [最差 5%](20261125_cn_reversal_factor/tail.csv) · [前一日涨跌与次日](20261125_cn_reversal_factor/next_day.csv) |
| [43 号 · 股票仓差损益拆成大盘、组合共同和个股](20261125_cn_reversal_split/results.md) | 放慢对冲多赚的钱和同账尾部各来自哪一层，能不能靠分散获得 | [平均值](20261125_cn_reversal_split/parts.csv) · [最差 5%](20261125_cn_reversal_split/tail.csv) · [稳定性](20261125_cn_reversal_split/stability.csv) · [去掉大盘部分](20261125_cn_reversal_split/without_market.csv) |
| [40 号十组推荐 · 288 格统一网格](20261125_cn_factorial288/results.md) | 六项因子如何影响收益、同账尾部与真实股票仓差 | [十组推荐](20261125_cn_factorial288/picks.csv) · [逐年](20261125_cn_factorial288/annual.csv) · [周末与频率](20261125_cn_factorial288/timing.csv) · [排名减随机](20261125_cn_factorial288/correlation_pairs.csv) |
| [38 号历史纯股票规则的排列组合](20261125_cn_rule_parameters/results.md) | 332 个 ID 的交易条件如何组合、哪些重复 | [297 组已测参数](20261125_cn_rule_parameters/combinations.csv) · [332 个原 ID 对照](20261125_cn_rule_parameters/parameters.csv) · [21 种结构](20261125_cn_rule_parameters/structures.csv) |
| [37 号历史规则池](20261125_cn_filtered_library/results.md) | 暂停 ETF，移出按代码、抽样位置或收益自相关选股的规则后还剩多少 | [332 个有效设置](20261125_cn_filtered_library/active.csv) · [退出清单](20261125_cn_filtered_library/excluded.csv) |
| [两个行业的相关性名单与同数量随机名单](20261125_cn_sector_corr/results.md) | 只换名单能多赚多少，整账和相对每日的尾部是否改善 | [逐年对照](20261125_cn_sector_corr/annual.csv) · [随机方案](20261125_cn_sector_corr/seeds.csv) · [均值与区间](20261125_cn_sector_corr/summary.csv) |
| [34 号十组推荐 · 精简纯股票规则](20261125_cn_simple_menu/results.md) | 删掉缺少交易依据的分组后，十组执行哪四条规则，均值和亏差改变多少 | [七个设置](20261125_cn_simple_menu/menu.csv) · [十组推荐](20261125_cn_simple_menu/picks.csv) · [全部候选筛选](20261125_cn_simple_menu/screen.csv) |
| [精简菜单有没有减少过拟合](20261125_cn_menu_overfit/results.md) | 从 497 条里挑、从 6 条里挑、固定一条不挑，三种做法的前推成绩；34 号筛选表的复算 | [三种做法汇总](20261125_cn_menu_overfit/summary.csv) · [逐组年](20261125_cn_menu_overfit/walk_forward.csv) · [两条规则固定用在十组](20261125_cn_menu_overfit/fixed_rules.csv) |
| [不用 ETF 的十组重新推荐](20261125_cn_stock_only_picks/results.md) | 497 个无 ETF 设置里每组选哪条，去掉 ETF 的代价，赚的是什么钱，什么行情下吃亏 | [指标](20261125_cn_stock_only_picks/metrics.csv) · [分项归因](20261125_cn_stock_only_picks/sources.csv) · [前推检验](20261125_cn_stock_only_picks/walk_forward.csv) · [案例](20261125_cn_stock_only_picks/case_books.csv) |
| [随机 100 停用 ETF 后的推荐](20261125_cn_random100_stock_only/results.md) | 在原库纯股票规则和新增错峰周期中择一，核对普通行情和反弹亏差 | [报告](../deliverables/31_cn_random100_stock_only.pdf) · [纯股票同口径排名](20261125_cn_random100_stock_only/stock_only.csv) · [1–30 日周末开关图表](../deliverables/31_cn_random100_frequency.pdf) |
| [27 号的独立核查](20261125_cn_book_cases_check/results.md) | 27 号的十行表、归因和案例对不对；股票价差到底依赖什么 | [逐项核对](20261125_cn_book_cases_check/attribution_check.csv) · [按涨跌幅分档](20261125_cn_book_cases_check/buckets.csv) · [打乱日序](20261125_cn_book_cases_check/shuffle.csv) |
| [随机 100 的周期、周末 WW 与创业板 ETF](20261125_cn_random100_grid/results.md) | 1–30 日各四种开关，哪些周期过年度门槛，盈亏来自哪笔股票和 ETF 交易 | [PDF](../deliverables/29_cn_random100_grid.pdf) · [120 格结果](20261125_cn_random100_grid/grid_summary.csv) · [ETF 持仓与空仓时段的损益](20261125_cn_random100_grid/case_holding_cash.csv) · [涨停成交压力](20261125_cn_random100_grid/stress_summary.csv) |
| [WW 带、错峰与相关性假设](20261125_cn_mechanisms/results.md) | 从交易成本、反转和分散风险的理论预期出发，用同账对照检验各机制 | [报告](../deliverables/28_cn_mechanisms.pdf) · [同频时钟](20261125_cn_mechanisms/clock_controls.csv) · [工业选股预测力](20261125_cn_mechanisms/industrial_summary.csv) |
| [固定规则的实际持仓与同账亏差](20261125_cn_book_cases/results.md) | 十组各选一条，逐股解释多持、少持、ETF 与融资，并在两种尾部口径下量化亏损 | [十行推荐表与二十个案例](../deliverables/27_cn_book_cases.pdf) · [逐股案例明细](20261125_cn_book_cases/case_stock_cny.csv) |
| [十个组合各选一条对冲规则](20261125_cn_portfolio_picks/results.md) | 按交易逻辑为每组固定一条候选，使用修正行情复核年度均值、尾部、节费与整月重抽 | [十组与逐组附录](../deliverables/26_cn_portfolio_picks.pdf) · [年度现金比较](20261125_cn_portfolio_picks/annual.csv) |
| [按交易所参考价修正复权因子](20261125_cn_factor_fix/results.md) | 000998 的五处因子错误修正后，1,841 个设置和十组入选规则变了多少 | [全库差异](20261125_cn_factor_fix/summary.json) · [翻转的 14 格](20261125_cn_factor_fix/flipped_cells.csv) · [十组前后](20261125_cn_factor_fix/winners.csv) |
| [规则库核查与简单规则的稳健性](20261125_cn_library_audit/results.md) | 1,841 个设置有没有算错，哪些一句话能说清的规则换起息日、换星期、打乱日序后仍站得住 | [独立回放对账](20261125_cn_library_audit/reconciliation.csv) · [全库过关数](20261125_cn_library_audit/screen.csv) · [换起息日](20261125_cn_library_audit/t2_summary.csv) |
| [十组统一对冲规则排名](20261124_cn_full_library/results.md) | 同一份完整菜单内哪些原规则被替换，额外净增及节费各是多少 | [23 号报告](../deliverables/23_cn_full_library.pdf) · [新旧差额](20261124_cn_full_library/decisions.csv) · [参数敏感性](20261124_cn_full_library/results.md#参数敏感性) |
| [随机 100 与工业 50 的周末 ETF 方向与错峰选股](20261124_cn_tail_frontier/results.md) | 能否同时提高平均净 P&L 和最弱年尾差，整月重抽是否稳定 | [22 号报告](../deliverables/22_cn_tail_frontier.pdf) · [与 21 号逐项比较](20261124_cn_tail_frontier/decisions.csv) |
| [随机 100 与工业 50 的尾部](20261124_cn_tail_repair/results.md) | 旧规则为什么失守，错峰、条带和 ETF 能否逐年双过 | [21 号报告](../deliverables/21_cn_stagger_band_etf.pdf) · [年度账](20261124_cn_tail_repair/annual.csv) |
| [963 只的 14:30 对冲复测](20261124_cn_963_intraday/results.md) | 十类组合、逐股与 ETF、逐年均值与尾部双约束、净改善与节费归因 | [20 号报告](../deliverables/20_cn_963_intraday.pdf) · [完整通过名单](20261124_cn_963_intraday/passing.csv) · [五只 ETF 历年实价覆盖](20261124_cn_963_intraday/etf_quote_years.csv) |
| [新一轮十个组合](20261124_cn_cni_monthly/results.md) | 963 只名册的抽样定义及四个国证单行业的历史容量 | [155 个月逐行业数字](20261124_cn_cni_monthly/monthly.csv) |
| [963 只的国证与申万行业归属](20261124_cn_shenwan/results.md) | 行业能否容纳 50 只、原“其他”102 只的去向，以及申万一级 155 个起息月的容量 | [国证一级](20261124_cn_shenwan/cni_l1_counts.csv) · [申万一级](20261124_cn_shenwan/current_counts.csv) · [申万二级](20261124_cn_shenwan/sw_l2_counts.csv) · [申万一级逐月容量](20261124_cn_shenwan/monthly_capacity.csv) |
| [963 只深市标的前复权日内与收盘行情](20261124_cn_1430_data/results.md) | 3,372 个交易日逐股核对，原缺 68 只均补入；区分无市、前序成交估值和跨源价差 | [逐年缺口](20261124_cn_1430_data/years.csv) · [交付文件与校验值](20261124_cn_1430_data/checks.json) |
| [逐年达标的规则能否逐月达标](20261124_cn_monthly_gates/results.md) | 每类 543 个已有设置，155 个月全部守住尾部者为零；低成交额两条规则同过 153 月 | [十类排名](20261124_cn_monthly_gates/decisions.csv) · [19 报告与十类月历](../deliverables/19_cn_monthly_gates.pdf) |
| [周五涨停买单只补至最新 WW 带边](20261124_cn_friday_ww_edge/results.md) | 原失守月救回 4 个，新增 13 个，11/13 年达标，节费 19.62 bp | [逐月四条规则](20261124_cn_friday_ww_edge/monthly.csv) · [18 报告](../deliverables/18_friday_ww_edge.pdf) |
| [周五涨停买单在下一可买日按 Delta 补仓](20261124_cn_friday_limit_retry/results.md) | 救回原 6 个中的 4 个，新增 13 个失守，补仓仍省 19.55 bp | [逐月三套账](20261124_cn_friday_limit_retry/monthly.csv) · [17 报告](../deliverables/17_friday_limit_retry.pdf) |
| [低成交额 WW 的 155 个起息月](20261124_cn_low_turnover_monthly/results.md) | 平均输 0 个月、尾部输 6 个月。新增 300641 与其余持仓的共振检验及 155 月相关性图 | [逐月账](20261124_cn_low_turnover_monthly/monthly.csv) · [16 报告与持仓图](../deliverables/16_low_turnover_monthly.pdf) |
| [低成交额 WW 的卖出时机和持仓归因](20261124_cn_low_turnover_case/results.md) | 77,500 本的买卖归因、实际发生月和绝对亏损的方差分组 | [交易员版与仓差检验](../deliverables/15_low_turnover_inventory_brief.pdf) · [成交时点核查](20261124_cn_low_turnover_case/timing_control.csv) |
| [逐年均值及尾部双约束的节费排名](20261124_cn_fee_annual_pnl/results.md) | 逐年平均净 P&L 至少持平每日后，三类更换规则，十类全期节费和整月重抽 | [入选表](20261124_cn_fee_annual_pnl/decisions.csv) · [15 报告](../deliverables/15_cn_fee_annual_pnl.pdf) |
| [原费率下逐年保尾的节费排名](20261124_cn_fee_objective/results.md) | 每类可节省的费税及冲击、与 P&L 入选者的取舍，实券 ETF 和整月重抽 | [逐组选择](20261124_cn_fee_objective/decisions.csv) · [14 报告](../deliverables/14_cn_fee_objective.pdf) |
| [2014 与 2017 起息账的差异](20261124_cn_2014_2017/results.md) | 两批账相对每日的差距来自哪些成交、哪些实际月份 | [逐类现金账](20261124_cn_2014_2017/annual.csv) · [13 报告](../deliverables/13_cn_2014_2017.pdf) |
| [现行规则的逐笔归因与选样风险](20261124_cn_winner_attribution/results.md) | 买卖方向、时间和费用从何处产生改善，计入候选数量后哪些增量仍有证据 | [归因汇总](20261124_cn_winner_attribution/summary.csv) · [12 报告](../deliverables/12_cn_winner_attribution.pdf) |
| [组合风险触发与累计 Gamma](20261124_cn_book_trigger/results.md) | 低成交额在内的十类，三条规则对每日年度尾部、10 号均值和整月重抽的结果 | [费用归因与重抽](20261124_cn_book_trigger/summary.csv) · [11 报告](../deliverables/11_cn_book_triggers.pdf) |
| [逐年尾部约束下十类组合再提高均值](20261124_cn_portfolio_uplift/results.md) | 每类新增 62 条，八类改善，披露相对旧规的额外节费、删月与逐年滚动检验 | [逐年现金账](20261124_cn_portfolio_uplift/annual.csv) · [10 报告](../deliverables/10_cn_portfolio_uplift.pdf) |
| [电子信息 50 股的条带、相关性与轮换](20261124_cn_electronics_rotation/results.md) | 72 条整手规则，三条逐年通过，均值最高者最弱年仅领先 125 元 | [逐年人民币账](20261124_cn_electronics_rotation/annual.csv) · [09 报告](../deliverables/09_cn_electronics_rotation.pdf) |
| [整手规则的严格逐年验收](20261124_cn_strict_annual/results.md) | 每类 19 条规则，逐年严格通过后比较均值，九类找到合格替代 | [逐年现金账](20261124_cn_strict_annual/annual.csv) · [08 报告](../deliverables/08_cn_strict_annual.pdf) |
| [逐本复核与滚动选规则的结清时点](20261124_cn_recheck/README.md) | 合并 04、06 两轮与 07 的逐本账，按两种下单方式重排，纠正滚动选择的可用日期 | [逐组入选和节费](20261124_cn_recheck/choices.csv) |
| [普通订单取整与周末收盘容量](20261124_cn_execution/README.md) | 同一批 775,000 本按整手成交，核对交易节费、两种尾部和单笔流动性 | [结果](20261124_cn_execution/results.md) · [07 报告与逐组附录](../deliverables/07_cn_lots_and_liquidity.pdf) |
| [尾部不差于每日时平均 P&L 最高的规则](20261124_cn_annual_objective/README.md) | 按“每年最差 300 本不低于每日”的验收方式，哪条规则平均最高、靠不靠得住 | [结果](20261124_cn_annual_objective/results.md) · [三种选法](20261124_cn_annual_objective/decision_table.csv) |
| [只放慢一个方向的对冲](20261124_cn_one_sided/README.md) | 只放慢卖出或只放慢买入能否守住尾部界限 | [结果](20261124_cn_one_sided/results.md) · [选择表](20261124_cn_one_sided/selection.csv) |
| [共同部分用指数对冲、个股部分放慢](20261124_cn_index_overlay/README.md) | 指数头寸能否把慢对冲的尾部压回界限内 | [结果](20261124_cn_index_overlay/results.md) · [选择表](20261124_cn_index_overlay/selection.csv) |
| [不依赖反转的对冲频率曲线](20261124_cn_frequency_frontier/README.md) | 去掉行情先后顺序后，少对冲省多少费、多担多少尾部 | [结果](20261124_cn_frequency_frontier/results.md) · [频率曲线](20261124_cn_frequency_frontier/frontier.csv) |
| [2025 年起息的账为什么失效](20261124_cn_2025_breakdown/README.md) | 持仓差何时停止、反转是否消失、能否事前识别 | [结果](20261124_cn_2025_breakdown/results.md) · [日历月结果](20261124_cn_2025_breakdown/calendar_months.csv) |
| [全部存续深市股票上的年度比较](20261124_cn_full_universe/README.md) | 原 711 名册之外的股票上结论是否成立 | [结果](20261124_cn_full_universe/results.md) · [汇总表](20261124_cn_full_universe/summary.csv) |
| [全仓库核查](20261124_audit/README.md) | 年度报告能否复算、有没有用到未来数据、净增来自哪里 | [核查结果](20261124_audit/results.md) |
| [A 股整本风险与交易成本归因](20261123_cn_book_risk/README.md) | 十类组合各比 25 条规则，即年度报告。入选规则是样本内研究候选 | [结果与读法](20261123_cn_book_risk/results.md) · [配对诊断](20261123_cn_book_risk/paired_tail.csv) |

## 被上面的研究当作引擎导入的目录

下面四项的结论已被年度报告取代，保留是因为回放引擎、月度输入和规则实现在这里。它们的结果页是历史记录。

| 目录 | 提供什么 |
|---|---|
| [20261123_cn_portfolio_recommendations](20261123_cn_portfolio_recommendations/README.md) | 月度输入的构建、合约条款、逐合约账本、组合抽样 |
| [20261123_cn_lowvol_daily](20261123_cn_lowvol_daily/README.md) | 组合抽样的一个入口 |
| [20261123_cn_lowvol_rotation](20261123_cn_lowvol_rotation/README.md) | 规则引擎、费用函数、2025 年输入和市场状态 |
| [20261123_cn_portfolio_rotation](20261123_cn_portfolio_rotation/README.md) | 九类组合的规则菜单和名称 |
| [hedging_20261123](hedging_20261123/README.md) | 日期表和行业抽样四个模块，其余已移出 |

新研究单独建 `studies/YYYYMMDD_主题/`，先写并提交 `protocol.md`，再算结果，完成后在上表加一行并更新[交接](../HANDOFF.md)。[约定](../README.md)
