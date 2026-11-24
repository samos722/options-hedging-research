# 研究目录

| 研究 | 内容 | 继续入口 |
|---|---|---|
| [2025 年起息的账为什么失效](20261124_cn_2025_breakdown/README.md) | 把每日与周末固定带的持仓差逐日归到日历月，检查反转是否消失、行情结构和三个事前信号 | [结果](20261124_cn_2025_breakdown/results.md) · [日历月结果](20261124_cn_2025_breakdown/calendar_months.csv) |
| [全部存续深市股票上的年度比较](20261124_cn_full_universe/README.md) | 同一套引擎和 10 条规则用到约 2,000 只存续深市股票，分原 711 名册内外，2019–2024 年起息 | [结果](20261124_cn_full_universe/results.md) · [事前方案](20261124_cn_full_universe/protocol.md) · [汇总表](20261124_cn_full_universe/summary.csv) |
| [全仓库核查](20261124_audit/README.md) | 独立复算 A 股年度报告和美股主表，检查数据输入、验收口径和早期代码 | [核查结果](20261124_audit/results.md) · [缺失模块清单](20261124_audit/legacy_missing_modules.csv) |
| [A 股整本风险与交易成本归因](20261123_cn_book_risk/README.md) | 十类各比 25 条规则，2025 年 5,500 本纳入选择，每类一页附录。入选规则是样本内研究候选 | [结果与读法](20261123_cn_book_risk/results.md) · [配对诊断](20261123_cn_book_risk/paired_tail.csv) · [持股与融资归因](20261123_cn_book_risk/gain_attribution.csv) · [决策表](20261123_cn_book_risk/decision_table.csv) |
| [A 股十类组合动态对冲](20261123_cn_portfolio_rotation/README.md) | 上一轮。原费率重测九类，对照旧推荐并核验 2025 年已结清账 | [推荐变化](20261123_cn_portfolio_rotation/results.md) · [十类决策表](20261123_cn_portfolio_rotation/decision_table.csv) |
| [A 股低波动组合动态调仓](20261123_cn_lowvol_rotation/README.md) | 相关性、Gamma、三组轮换、每日风险排序与 LPR 切换，含 2025 年 1–11 月起息账 | [结果与原费率](20261123_cn_lowvol_rotation/results.md) · [2025 逐月](20261123_cn_lowvol_rotation/interim2025.csv) |
| [A 股低波动组合的小额调仓](20261123_cn_lowvol_daily/README.md) | 八项接近每日的调仓方法与 2012 年独立复算 | [十五项固定规则的边界](20261123_cn_lowvol_daily/results.md) |
| [A 股十二类组合年度推荐](20261123_cn_portfolio_recommendations/README.md) | 2013–2024 年每月 500 本，七种个股调仓替代与每日同账比较 | [逐类推荐](20261123_cn_portfolio_recommendations/results.md) · [PDF](../deliverables/04_cn_annual_portfolios.pdf) |
| [A 股年度尾部与 WW 条带](20261123_cn_annual_tail/README.md) | 每月 500 本、年度最差 300 本的整账净 P&L，与同账每日对冲比较 | [五个完整年度的结果](20261123_cn_annual_tail/results.md) · [年度验收方案](20261123_cn_annual_tail/protocol.md) |
| [A 股场内期权历史日行情](20261123_cn_listed_option_daily/README.md) | 上交所与深交所 ETF 期权、中金所股指期权的逐合约日数据、来源归档和成交量核对 | [实际覆盖与缺口](20261123_cn_listed_option_daily/results.md) · [逐品种计数](20261123_cn_listed_option_daily/coverage.csv) |
| [A 股期权数据覆盖](20261123_cn_option_sources/README.md) | 15 个原估值日的三个股指、九只 ETF 期权及八份合约的日线抽查 | [逐品种结果与个股数据缺口](20261123_cn_option_sources/results.md) |
| [hedging_20261123](hedging_20261123/README.md) | 中美 50–100 股卖出 call 账，策略、费用、完整日历与尾险 | [交接和下一窗口](../HANDOFF.md) · [美股费率结果](hedging_20261123/results/us/us_calendar_fee_results.md) · [深市组合对照](hedging_20261123/results/china/china_mirror_results.md) |

每个新问题单独建立 `studies/YYYYMMDD_主题/`。README 记录状态、输入、运行命令和当前限制；protocol 记录观察新结果前锁定的假设与判据；results 记录数值、窗口、失败和证据位置。授权原始数据和大型中间结果放 `outputs/<同名研究>/`。在上表新增一行并更新仓库交接。[目录与提交说明](../README.md)
