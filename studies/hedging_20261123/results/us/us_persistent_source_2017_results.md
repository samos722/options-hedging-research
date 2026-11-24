# 2017 年四个预定十日窗的 15:45 来源核验

**沿用 2018 的代码拼写要求，8 本中 4 本完整；加入当日 CRSP、TAQ Master 和股类链接对 BRK.B 的核证，8 本均完整。** 后一口径在四个季度取得 4,000/4,000 个股票和 80/80 个 ETF 决策格的合格全国双边。股票数按各季 100 股母簿去除嵌套重复，ETF 为 SPY、QQQ。两口径均要求最近 60 秒，所有成账使用原股票、同一个股 call 和原张数。2017 的前收盘策略已经评价过；本次新增的是原四段行情中的 15:45 信号。[来源登记](../../protocols/us/us_persistent_source_2017_protocol.md) · [完整覆盖与签名](../../delta_bands/us_persistent_source_2017_coverage.csv)

| 建账至终日 | 上期 OI | 50 / 100 股原张数 | 严格身份全账 50 / 100 | 核实股类后 50 / 100 | 100 股在 1,000 个决策格中的盘中 Delta 更新 |
|---|---|---:|---|---|---:|
| 01-03 至 01-18 | 2016-12-30 | 984 / 813 | 缺 / 缺 | 完整 / 完整 | 1,000 |
| 04-13 至 04-28 | 04-12 | 869 / 859 | 完整 / 缺 | 完整 / 完整 | 995 |
| 07-11 至 07-25 | 07-10 | 788 / 779 | 完整 / 完整 | 完整 / 完整 | 1,000 |
| 10-04 至 10-18 | 10-03 | 773 / 737 | 完整 / 缺 | 完整 / 完整 | 1,000 |

四个起点来自原全年 25 个十日网格，各季度取第一个，均用上一交易日 10% 持仓量上限及原约 500 万美元名义。每窗真实日终股票收盘与 OptionMetrics 正股价格在全 100 股的 1,100 个股票日均吻合；四窗合计 4,400 个固定 call 日的条款、买卖收盘价均通过原核验。四个十日期间无提前收市。7 月 100 股簿只有 BIVV 在建账前 120 日中仅有 109 个有效单日收益；下游使用原定历史回退。4 月共有五个已取得真实 15:45 股票双边的股日因前收盘 Greeks 缺失而沿用上一有效 Delta，其中两格属于 50 股子簿。股票 NBBO 与前收盘 Greeks 给出盘中 Delta 代理；期权自身的可核双边来自日终。[NYSE 2017 日历](https://ir.theice.com/press/news-details/2016/NYSE-Group-Announces-2017-Holiday-and-Early-Closings-Calendar/default.aspx)

### 身份和时钟怎样核定

- 三个季度的 BRK.B 在当期 CRSP 的 ticker 为 BRK。日版 Master 的 CTA 写作 BRK/B，SIP 键为原根 BRK、后缀 B。按预先补充登记，30 个决策日均核到同日唯一 PERMNO、CUSIP8、两栏 CRSP/TAQ CUSIP、股类 B 和一级链接。宽范围日版 Master 同根的 A、B 两类有各自唯一 CUSIP，实际只向 B 类取报价。严格口径分别在 1 月两个规模、4 月和 10 月各自的 100 股簿保留 10 格缺口。4 月母簿另有 10 格 CMCSA，按 2018 原有根和后缀规范直接通过。[股类补充登记](../../protocols/us/us_persistent_source_2017_class_protocol.md) · [严格缺口清单](../../delta_bands/us_persistent_source_2017_gaps.csv)
- 40 个 WRDS 完整 NBBO 日表均无单列纳秒余项，原 CQM 和 NBBOM 均有。普通合格格在开放区间内、末微秒档的经济状态唯一，按原时间外加 1 微秒计保守报价年龄，实际最大上界 58.477887 秒。4 月 28 日 INTC、CSCO 和 7 月 21 日 GILD 各有两种末档状态。逐条读取截至 15:45:00 的原始 SIP 全国变动，按纳秒重排并要求最新的两边价格和两边股数吻合。三个最新状态的原始纳秒时间与完整档所示微秒分别相差 49、197、444 纳秒（最后一项方向相反）。各季首决策日的 SPY 控制样本也与原 SIP 两侧价量、时间一致。所有恢复都保持 60 秒门槛。[交易所 TAQ 字段规范](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec.pdf) · [逐项摘要](../../delta_bands/us_persistent_source_2017_clock_checks.csv)

### 读取与离线复核

在研究目录执行 `python -m us_portfolios.us_persistent_source_2017 audit`。它在禁用网络查询的环境重构普通档，另核真实股类、原始时间并逐名复算前收盘及 15:45 代理信号。调用 `source_book(start,n,supplemental=False)` 返回 `(z, listing, lots, meta)`；核实 BRK/B 时传 `supplemental=True`。两种模式的 `stream(supplemental=...)` 均先核公开摘要签名并给出八个 `(start,n,z,lots,meta)`，包括有缺口的整本。日期行 0 为开账，行 1 至 10 为委托日。直接以 `meta["status"]` 判断完整性。逐日证券源、真实价格和查询回执仅在本机授权缓存。

三套既有对照另用原持续持仓程序与新准入程序的对应入口逐本核对。八本、三法共 24 套账，12 个名义、损益、费用与估值字段和 5 个成交、拒单与期末库存统计完全一致；公开核验表仅列差异和通过数。运行 `python -m us_portfolios.us_persistent_controls_2017` 可复核。四个行情起点只支持描述性留出。[核验输出](../../delta_bands/us_persistent_source_2017_controls.csv)
