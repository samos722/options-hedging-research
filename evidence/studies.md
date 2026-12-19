# 研究目录逐项索引

> [数据与复算](README.md) · [答辩原件](../deliverables/defense_call_snowball_1205.pptx) · [答辩表格](defense.csv) · [项目首页](../README.md)
> 以下为原工作区复核记录。文中 cms 对应仓库根目录，外层实验现放在 supplement，早期报告见发布附件 08，第三方文献仅保留目录。

按工作区目录排列，括号里的编号沿用原文。两篇 61 号分开列。点题目可看结论或方案，表格和代码数量按文件计，不代表独立试验次数。

[返回复核报告](review.md) · [项目研究索引](../studies/README.md) · [原始文件清单](inventory.csv)


## 11 月 23 日的历史候选

| 研究入口 | 复核要点 | 方案与明细 |
|---|---|---|
| [早期十类账](../studies/20261123_cn_book_risk/results.md) | 155 个月的年度筛选会通过一些逐本亏差很大的规则。先查门槛定义。 | [方案](../studies/20261123_cn_book_risk/protocol.md) · [目录](../studies/20261123_cn_book_risk) · 5 表 · 7 脚本 |
| [低波动小额调仓](../studies/20261123_cn_lowvol_daily/results.md) | 新增八种做法仍有年份尾部落后，2017 是关键压力年。 | [方案](../studies/20261123_cn_lowvol_daily/protocol.md) · [目录](../studies/20261123_cn_lowvol_daily) · 3 表 · 1 脚本 |
| [低波动轮换](../studies/20261123_cn_lowvol_rotation/results.md) | 用 LPR 切换周末规则在原样本过关，尚不能归因于利率信息。 | [方案](../studies/20261123_cn_lowvol_rotation/protocol.md) · [目录](../studies/20261123_cn_lowvol_rotation) · 5 表 · 4 脚本 |
| [首轮十二类组合](../studies/20261123_cn_portfolio_recommendations/results.md) | 早期十二组有十组找到了替代。旧名册、前一报价日信号，不能接续新成绩。 | [方案](../studies/20261123_cn_portfolio_recommendations/protocol.md) · [目录](../studies/20261123_cn_portfolio_recommendations) · 5 表 · 5 脚本 |
| [轮换规则](../studies/20261123_cn_portfolio_rotation/results.md) | 九类中七类换规则，LPR、Gamma 切换与选择效应混在一起。 | [方案](../studies/20261123_cn_portfolio_rotation/protocol.md) · [目录](../studies/20261123_cn_portfolio_rotation) · 10 表 · 3 脚本 |

## 11 月 24 日的口径核查、节费和逐月检验

| 研究入口 | 复核要点 | 方案与明细 |
|---|---|---|
| [历史核查](../studies/20261124_audit/results.md) | 打乱日收益先后后，周末固定带净增从约 107 降到 7 bp。旧结果的主要疑问在解释。 | [目录](../studies/20261124_audit) · 3 表 · 4 脚本 |
| [行情时钟](../studies/20261124_cn_1430_data/results.md) | 963 只，核对 13,482 个股票年份。检查停牌、熔断和有效价格对的定义。 | [方案](../studies/20261124_cn_1430_data/protocol.md) · [目录](../studies/20261124_cn_1430_data) · 4 表 · 10 脚本 |
| [13 · 2014 与 2017](../studies/20261124_cn_2014_2017/results.md) | 2014 起息十类两边绝对均值都亏，规则相对占优。区分少亏和盈利。 | [方案](../studies/20261124_cn_2014_2017/protocol.md) · [目录](../studies/20261124_cn_2014_2017) · 4 表 · 2 脚本 |
| [2025 起息失效](../studies/20261124_cn_2025_breakdown/results.md) | 旧 711 名册的周末固定带在 2025 年 5 月至 2026 年 10 月仓差合计 −11.5 bp。后段存续样本减少。 | [方案](../studies/20261124_cn_2025_breakdown/protocol.md) · [目录](../studies/20261124_cn_2025_breakdown) · 6 表 · 2 脚本 |
| [20 · 盘中信号](../studies/20261124_cn_963_intraday/results.md) | 14:30 决策与收盘模拟成交分开，八类通过。缺 2016 年 1 月。 | [方案](../studies/20261124_cn_963_intraday/protocol.md) · [目录](../studies/20261124_cn_963_intraday) · 17 表 · 25 脚本 |
| [06 · 年度目标](../studies/20261124_cn_annual_objective/results.md) | 连续股数口径周末 0.05 带六组全过，另外四组有失守年。 | [方案](../studies/20261124_cn_annual_objective/protocol.md) · [目录](../studies/20261124_cn_annual_objective) · 17 表 · 6 脚本 |
| [11 · 组合触发](../studies/20261124_cn_book_trigger/results.md) | 30 条组合与规则搭配，没有一条同时守住逐年尾部并超过 10 号入选者的平均净损益。 | [方案](../studies/20261124_cn_book_trigger/protocol.md) · [目录](../studies/20261124_cn_book_trigger) · 3 表 · 4 脚本 |
| [组合分组](../studies/20261124_cn_cni_monthly/results.md) | 国证归属采用事后固定分类。行业历史可得性仍要补证。 | [方案](../studies/20261124_cn_cni_monthly/protocol.md) · [目录](../studies/20261124_cn_cni_monthly) · 1 表 · 1 脚本 |
| [09 · 电子信息](../studies/20261124_cn_electronics_rotation/results.md) | 旧电子信息 50 组找到三条全过规则。注意同股净额成交假设。 | [方案](../studies/20261124_cn_electronics_rotation/protocol.md) · [目录](../studies/20261124_cn_electronics_rotation) · 4 表 · 5 脚本 |
| [07 · 成交](../studies/20261124_cn_execution/results.md) | 整手影响小。随机 50 周末调仓单里 6.58% 超过滞后日均额的 1%，每日为 0.54%。 | [方案](../studies/20261124_cn_execution/protocol.md) · [目录](../studies/20261124_cn_execution) · 5 表 · 6 脚本 |
| [15 · 节费与双门槛](../studies/20261124_cn_fee_annual_pnl/results.md) | 十类原样本节费 7.30–19.95 bp。加逐年均值限制后换掉三个节费第一名。 | [方案](../studies/20261124_cn_fee_annual_pnl/protocol.md) · [目录](../studies/20261124_cn_fee_annual_pnl) · 6 表 · 3 脚本 |
| [14 · 节费排名](../studies/20261124_cn_fee_objective/results.md) | 只守逐年尾部再按节费排序，不能据此推断每年均值也过关。 | [方案](../studies/20261124_cn_fee_objective/protocol.md) · [目录](../studies/20261124_cn_fee_objective) · 11 表 · 12 脚本 |
| [纯频率对照](../studies/20261124_cn_frequency_frontier/results.md) | 打乱路径后最大节费约 19 bp，配对最差 5% 落后约 250 bp。仅每日查 0.01 带过原界限。 | [方案](../studies/20261124_cn_frequency_frontier/protocol.md) · [目录](../studies/20261124_cn_frequency_frontier) · 5 表 · 3 脚本 |
| [17 · 周五涨停重试](../studies/20261124_cn_friday_limit_retry/results.md) | 全补救回四个月，新增十三个月失守。修补已知亏损有外溢代价。 | [方案](../studies/20261124_cn_friday_limit_retry/protocol.md) · [目录](../studies/20261124_cn_friday_limit_retry) · 4 表 · 3 脚本 |
| [18 · 只补带边](../studies/20261124_cn_friday_ww_edge/results.md) | 失守月份和全补相同。更精细的补仓量未改变主要结论。 | [方案](../studies/20261124_cn_friday_ww_edge/protocol.md) · [目录](../studies/20261124_cn_friday_ww_edge) · 4 表 · 3 脚本 |
| [23 · 全库排名](../studies/20261124_cn_full_library/results.md) | 1,841 个设置只有 1,795 个不同结果。历史多重试验需要计入。 | [方案](../studies/20261124_cn_full_library/protocol.md) · [目录](../studies/20261124_cn_full_library) · 7 表 · 5 脚本 |
| [名册外股票](../studies/20261124_cn_full_universe/results.md) | 2019–2024 年名册外周末固定带净增更大。同期市场仍然共享。 | [方案](../studies/20261124_cn_full_universe/protocol.md) · [目录](../studies/20261124_cn_full_universe) · 7 表 · 2 脚本 |
| [指数叠加](../studies/20261124_cn_index_overlay/results.md) | 中证 500 能缩小约一半偏差，六条可交易规则都没有通过全部打乱压力格。 | [方案](../studies/20261124_cn_index_overlay/protocol.md) · [目录](../studies/20261124_cn_index_overlay) · 5 表 · 2 脚本 |
| [低成交额案例](../studies/20261124_cn_low_turnover_case/results.md) | 每日和候选的绝对净损益、仓差与次日价格要分开阅读。 | [方案](../studies/20261124_cn_low_turnover_case/protocol.md) · [目录](../studies/20261124_cn_low_turnover_case) · 10 表 · 7 脚本 |
| [16 · 低成交额逐月](../studies/20261124_cn_low_turnover_monthly/results.md) | 13 年全过仍有 6 个起息月尾部落后。 | [方案](../studies/20261124_cn_low_turnover_monthly/protocol.md) · [目录](../studies/20261124_cn_low_turnover_monthly) · 9 表 · 3 脚本 |
| [19 · 全菜单逐月](../studies/20261124_cn_monthly_gates/results.md) | 5,430 个组合设置没有一个月月双过，最高 153/155。 | [方案](../studies/20261124_cn_monthly_gates/protocol.md) · [目录](../studies/20261124_cn_monthly_gates) · 3 表 · 2 脚本 |
| [单边条带](../studies/20261124_cn_one_sided/results.md) | 只放慢卖出的 0.03 带约省 3.3–4.8 bp，也形成持续多仓。原风险标准有别于后期。 | [方案](../studies/20261124_cn_one_sided/protocol.md) · [目录](../studies/20261124_cn_one_sided) · 5 表 · 2 脚本 |
| [10 · 净收益选优](../studies/20261124_cn_portfolio_uplift/results.md) | 八类超过先前入选者。若逐年尾部也要不低于旧规则，没有一类兼得。 | [方案](../studies/20261124_cn_portfolio_uplift/protocol.md) · [目录](../studies/20261124_cn_portfolio_uplift) · 6 表 · 5 脚本 |
| [逐本复核](../studies/20261124_cn_recheck/README.md) | 随机 50 周末带净增 107.29 bp，节费占 14.7%，其余需要持仓与融资解释。 | [方案](../studies/20261124_cn_recheck/protocol.md) · [目录](../studies/20261124_cn_recheck) · 1 表 · 1 脚本 |
| [行业容量](../studies/20261124_cn_shenwan/results.md) | 比较申万和国证分类及可容纳的持股数量。不能把两套行业标签视为同一组。 | [方案](../studies/20261124_cn_shenwan/protocol.md) · [目录](../studies/20261124_cn_shenwan) · 6 表 · 3 脚本 |
| [08 · 整手逐年](../studies/20261124_cn_strict_annual/results.md) | 19 条设置下九类通过，电子信息另见 09。 | [方案](../studies/20261124_cn_strict_annual/protocol.md) · [目录](../studies/20261124_cn_strict_annual) · 3 表 · 4 脚本 |
| [22 · ETF 与选股调整](../studies/20261124_cn_tail_frontier/results.md) | 随机 100、工业 50 改良了历史最弱年余量，不能替代独立测试。 | [方案](../studies/20261124_cn_tail_frontier/protocol.md) · [目录](../studies/20261124_cn_tail_frontier) · 8 表 · 4 脚本 |
| [21 · 错峰与 ETF](../studies/20261124_cn_tail_repair/results.md) | 修补 20 号两组。工业最弱年尾部只领先约 167 元。 | [方案](../studies/20261124_cn_tail_repair/protocol.md) · [目录](../studies/20261124_cn_tail_repair) · 11 表 · 8 脚本 |
| [12 · 早期收益归因](../studies/20261124_cn_winner_attribution/results.md) | 十组净增中节费占 11.4%–17.0%。关于持股方向的解释需结合 30 号。 | [方案](../studies/20261124_cn_winner_attribution/protocol.md) · [目录](../studies/20261124_cn_winner_attribution) · 4 表 · 4 脚本 |

## 11 月 25 日的机制、清洗和规则筛选

| 研究入口 | 复核要点 | 方案与明细 |
|---|---|---|
| [42 · Beta 限额](../studies/20261125_cn_beta_limits/results.md) | 240 对匹配开关都损失部分均值、改善周末尾部。检查指标是否等于业务风险。 | [方案](../studies/20261125_cn_beta_limits/protocol.md) · [目录](../studies/20261125_cn_beta_limits) · 10 表 · 6 脚本 |
| [27 · 逐账案例](../studies/20261125_cn_book_cases/results.md) | 十组各有领先、落后实例。用于解释交易过程，代表性另见 30 号。 | [方案](../studies/20261125_cn_book_cases/protocol.md) · [目录](../studies/20261125_cn_book_cases) · 12 表 · 9 脚本 |
| [30 · 独立审计](../studies/20261125_cn_book_cases_check/results.md) | 案例金额能复算。打乱次序后多持和少持收益相抵，普通日贡献大，极端日拖累。 | [方案](../studies/20261125_cn_book_cases_check/protocol.md) · [目录](../studies/20261125_cn_book_cases_check) · 8 表 · 3 脚本 |
| [25 · 复权](../studies/20261125_cn_factor_fix/results.md) | 只修正 000998，原十组第一名不变，239,330 格里 14 格过关状态翻转。 | [方案](../studies/20261125_cn_factor_fix/protocol.md) · [目录](../studies/20261125_cn_factor_fix) · 6 表 · 5 脚本 |
| [40 · 288 格](../studies/20261125_cn_factorial288/results.md) | 216 个正式候选与 72 个等量随机对照。九组有合格替代，原材料沿用每日。 | [方案](../studies/20261125_cn_factorial288/protocol.md) · [目录](../studies/20261125_cn_factorial288) · 13 表 · 6 脚本 |
| [37 · 规则池](../studies/20261125_cn_filtered_library/results.md) | 限制工具并移除依赖排序等规则后剩 332 个编号，包含每日基准。 | [方案](../studies/20261125_cn_filtered_library/protocol.md) · [目录](../studies/20261125_cn_filtered_library) · 3 表 · 1 脚本 |
| [24 · 全库核查](../studies/20261125_cn_library_audit/results.md) | 换起息日的周三加周末 0.05 带过 127 个组年。打乱后只过 49–55 个，原推荐要求未满足。 | [方案](../studies/20261125_cn_library_audit/protocol.md) · [目录](../studies/20261125_cn_library_audit) · 14 表 · 13 脚本 |
| [28 · 机制](../studies/20261125_cn_mechanisms/results.md) | 分别检查调至带边、全回、错峰、相关性和 ETF。股票与基金腿应分开归因。 | [方案](../studies/20261125_cn_mechanisms/protocol.md) · [目录](../studies/20261125_cn_mechanisms) · 19 表 · 7 脚本 |
| [35 · 择优偏差](../studies/20261125_cn_menu_overfit/results.md) | 497 个纯股票设置滚动选优，训练净增 112.4 bp，下一起息年 51.7 bp。精简后仍有损耗。 | [方案](../studies/20261125_cn_menu_overfit/protocol.md) · [目录](../studies/20261125_cn_menu_overfit) · 7 表 · 2 脚本 |
| [44 · 两种 Beta](../studies/20261125_cn_module96/results.md) | 命令行默认快照。144 个不同候选，九组合格，原材料每日。 | [方案](../studies/20261125_cn_module96/protocol.md) · [目录](../studies/20261125_cn_module96) · 8 表 · 5 脚本 |
| [26 · 固定方案](../studies/20261125_cn_portfolio_picks/results.md) | 随机 100 和低成交额两组在整月重抽中较稳，仍共用历史行情。 | [方案](../studies/20261125_cn_portfolio_picks/protocol.md) · [目录](../studies/20261125_cn_portfolio_picks) · 2 表 · 2 脚本 |
| [29 · 随机 100 网格](../studies/20261125_cn_random100_grid/results.md) | 创业板 ETF 两段节前后上涨贡献约七成价格收益，不能全部解释为降低风险。 | [方案](../studies/20261125_cn_random100_grid/protocol.md) · [目录](../studies/20261125_cn_random100_grid) · 22 表 · 8 脚本 |
| [31 · 随机 100 纯股票](../studies/20261125_cn_random100_stock_only/results.md) | 15 日错峰加周末 WW，历史净增 65.82 bp。外层实验还改了常规动作。 | [方案](../studies/20261125_cn_random100_stock_only/protocol.md) · [目录](../studies/20261125_cn_random100_stock_only) · 3 表 · 4 脚本 |
| [33 · 仅登记](../studies/20261125_cn_random50_wednesday/protocol.md) | 偶数位名单的对照没有执行，不能把问题列为已验证。 | [目录](../studies/20261125_cn_random50_wednesday) · 0 表 · 0 脚本 |
| [45 · 反转因子](../studies/20261125_cn_reversal_factor/results.md) | 全截面口径 0/20 达线。剔除前一日封板股是后加分析。 | [方案](../studies/20261125_cn_reversal_factor/protocol.md) · [目录](../studies/20261125_cn_reversal_factor) · 12 表 · 4 脚本 |
| [43 · 收益与风险来源](../studies/20261125_cn_reversal_split/results.md) | 两个固定规则的 20 格里，个股贡献平均仓差大头，配对最差 5% 中大盘项均最差。 | [方案](../studies/20261125_cn_reversal_split/protocol.md) · [目录](../studies/20261125_cn_reversal_split) · 10 表 · 4 脚本 |
| [38 · 参数去重](../studies/20261125_cn_rule_parameters/results.md) | 332 个编号对应 297 组执行参数和 21 种结构。 | [方案](../studies/20261125_cn_rule_parameters/protocol.md) · [目录](../studies/20261125_cn_rule_parameters) · 4 表 · 1 脚本 |
| [36 · 行业相关性](../studies/20261125_cn_sector_corr/results.md) | 信息技术 37 只名单相对等量随机多 5.47 bp，仅列观察。原材料不恢复。 | [方案](../studies/20261125_cn_sector_corr/protocol.md) · [目录](../studies/20261125_cn_sector_corr) · 4 表 · 2 脚本 |
| [34 · 精简菜单](../studies/20261125_cn_simple_menu/results.md) | 497 个纯股票设置收至含每日在内的七条。工业、原材料、可选消费退回每日。 | [方案](../studies/20261125_cn_simple_menu/protocol.md) · [目录](../studies/20261125_cn_simple_menu) · 3 表 · 1 脚本 |
| [32 · 移除 ETF](../studies/20261125_cn_stock_only_picks/results.md) | 九组找到合格替代，工业最多过 12 年。 | [方案](../studies/20261125_cn_stock_only_picks/protocol.md) · [目录](../studies/20261125_cn_stock_only_picks) · 12 表 · 5 脚本 |
| [39 · 网格定义](../studies/20261125_cn_uniform_grid/protocol.md) | 有 64 格方案和参数表，本目录没有独立结果报告。后接 40 号。 | [目录](../studies/20261125_cn_uniform_grid) · 1 表 · 1 脚本 |
| [41 · 排班](../studies/20261125_cn_weekend_risk_half/results.md) | 120 对高波动优先相对随机平均 −0.171 bp，未见普遍收益。 | [方案](../studies/20261125_cn_weekend_risk_half/protocol.md) · [目录](../studies/20261125_cn_weekend_risk_half) · 7 表 · 5 脚本 |

## 11 月 26 日的历史留出与保护规则

| 研究入口 | 复核要点 | 方案与明细 |
|---|---|---|
| [49 · Beta 历史留出](../studies/20261126_cn_beta_holdout/results.md) | 沪深 300 版本平均多 0.26 bp，配对尾均差 3.26 bp。十组固定参数通过数相同。 | [方案](../studies/20261126_cn_beta_holdout/protocol.md) · [目录](../studies/20261126_cn_beta_holdout) · 2 表 · 1 脚本 |
| [61 · 检查日回 Delta](../studies/20261126_cn_check_to_delta/results.md) | D2 十组全过，C2 净增高约 13.9 bp、两组各差一年。详见复核表。 | [方案](../studies/20261126_cn_check_to_delta/protocol.md) · [目录](../studies/20261126_cn_check_to_delta) · 2 表 · 2 脚本 |
| [57 · 星期几](../studies/20261126_cn_check_weekday/results.md) | 固定基础错峰和每周一次 WW，周一至周五净增相差 71.8 bp，推翻事前预期。 | [方案](../studies/20261126_cn_check_weekday/protocol.md) · [目录](../studies/20261126_cn_check_weekday) · 5 表 · 3 脚本 |
| [60 · Gamma 选股](../studies/20261126_cn_gamma_checks/results.md) | 按高偏差速度选股损失个股反转机会，弱于周三全部检查。 | [方案](../studies/20261126_cn_gamma_checks/protocol.md) · [目录](../studies/20261126_cn_gamma_checks) · 2 表 · 2 脚本 |
| [62 · 间隔对照](../studies/20261126_cn_interval_placebo/results.md) | 定制与统一 9 日平均差异很小。统一 11 日全过是看过结果后发现的。 | [方案](../studies/20261126_cn_interval_placebo/protocol.md) · [目录](../studies/20261126_cn_interval_placebo) · 2 表 · 2 脚本 |
| [61 · 低 Gamma 复核](../studies/20261126_cn_low_gamma_check/results.md) | 三项推论仅一项成立。按特征选一半没有稳定超过随机一半。 | [方案](../studies/20261126_cn_low_gamma_check/protocol.md) · [目录](../studies/20261126_cn_low_gamma_check) · 1 表 · 2 脚本 |
| [56 · 市场状态](../studies/20261126_cn_macro_states/results.md) | 三个内部状态达原标准，尾部仍落在随机挑日的波动范围附近。 | [方案](../studies/20261126_cn_macro_states/protocol.md) · [目录](../studies/20261126_cn_macro_states) · 5 表 · 4 脚本 |
| [55 · 海外触发](../studies/20261126_cn_overseas_trigger/results.md) | 信息技术对隔夜纳指较敏感，但据此多查一次使样本净增和尾部变差。 | [方案](../studies/20261126_cn_overseas_trigger/protocol.md) · [目录](../studies/20261126_cn_overseas_trigger) · 6 表 · 3 脚本 |
| [47 · 冻结候选归因](../studies/20261126_cn_picks_factor/results.md) | 剔除前日封板后九格解释率 81%–136%。同一批行情，不能当成独立确认。 | [方案](../studies/20261126_cn_picks_factor/protocol.md) · [目录](../studies/20261126_cn_picks_factor) · 4 表 · 3 脚本 |
| [54 · 保护力度](../studies/20261126_cn_protection_dial/results.md) | 训练期五组选择不同于统一档，留出期五组净增全落后。三次并未优于两次。 | [方案](../studies/20261126_cn_protection_dial/protocol.md) · [目录](../studies/20261126_cn_protection_dial) · 6 表 · 4 脚本 |
| [53 · 多种保护](../studies/20261126_cn_protection_theory/results.md) | 额外周三检查最有用。宏观方向、临到期和大偏差等保护没有分组优势。 | [方案](../studies/20261126_cn_protection_theory/protocol.md) · [目录](../studies/20261126_cn_protection_theory) · 6 表 · 6 脚本 |
| [58 · 风险排序](../studies/20261126_cn_risk_twice/results.md) | 一周两次的 R2 每股年交易约 72 次，W2 约 79 次。均值接近，R2 留出尾部更差。 | [方案](../studies/20261126_cn_risk_twice/protocol.md) · [目录](../studies/20261126_cn_risk_twice) · 2 表 · 2 脚本 |
| [48 · 同步与错峰](../studies/20261126_cn_schedule_pairs/results.md) | 错峰在 535/720 对改善相对尾均，全样本等权少赚 1.10 bp。 | [方案](../studies/20261126_cn_schedule_pairs/protocol.md) · [目录](../studies/20261126_cn_schedule_pairs) · 2 表 · 1 脚本 |
| [59 · 成本带宽](../studies/20261126_cn_stock_cost_band/results.md) | 改为个股费用后，留出期平均净增变化不到 1 bp。 | [方案](../studies/20261126_cn_stock_cost_band/protocol.md) · [目录](../studies/20261126_cn_stock_cost_band) · 2 表 · 2 脚本 |
| [52 · 保护比较](../studies/20261126_cn_tail_protection/results.md) | 周末查带或按风险选股在十组都改善均值与配对尾部。限额和行情触发各有代价。 | [方案](../studies/20261126_cn_tail_protection/protocol.md) · [目录](../studies/20261126_cn_tail_protection) · 3 表 · 5 脚本 |
| [46 · 时间留空](../studies/20261126_cn_time_split/results.md) | 训练起息截至 2019，2020 留空，2021–2025 双过 44/50 个组年。有菜单设计接触历史的限制。 | [方案](../studies/20261126_cn_time_split/protocol.md) · [目录](../studies/20261126_cn_time_split) · 3 表 · 1 脚本 |
| [51 · 方差比](../studies/20261126_cn_variance_ratio/results.md) | 全部报价日的预测失败。考虑涨跌停后改善，属于事后分析。 | [方案](../studies/20261126_cn_variance_ratio/protocol.md) · [目录](../studies/20261126_cn_variance_ratio) · 5 表 · 5 脚本 |
| [50 · 周末数量和限额](../studies/20261126_cn_weekend_beta_size/results.md) | 前七年选参后五年通过 42/50 个组年，原档 43/50。更多参数没有稳定增益。 | [方案](../studies/20261126_cn_weekend_beta_size/protocol.md) · [目录](../studies/20261126_cn_weekend_beta_size) · 6 表 · 6 脚本 |

## 公共引擎与理论

| 研究入口 | 复核要点 | 方案与明细 |
|---|---|---|
| [理论与公共引擎](../studies/hedging_20261123/paired_theory.md) | 保留 A 股调用的四个模块与配对理论。完整旧十日窗口研究在历史标签。 | [目录](../studies/hedging_20261123) · 0 表 · 5 脚本 |
