# 2023 年美国年度网格补充队列的来源核验

**12 个预定起点全部签名。24 本中 23 本可按原规则建仓，22 本具备完整固定账估值来源。** 50 只账可用 12/12；100 只账可用 10/12。严格与补充来源的可用数相同。实物分拆造成一项存续期缺口，初始分档人数不足造成一项建仓缺口。

| 规模 | 建仓 | 全窗可估值 | 正常日股票 15:45 中价 | 使用当日中价与前收盘 Greeks | 正常日回退至前收盘 delta | 早收日使用前收盘 delta |
|---|---:|---:|---:|---:|---:|---:|
| 50 只 | 12/12 | 12/12 | 5,800/5,900 | 5,793 | 107 | 100 |
| 100 只 | 11/12 | 10/12 | 10,785/10,900 | 10,760 | 140 | 100 |

上表的信号覆盖包含已建仓的 LH 账，两个规模共享的行情只需获取一次。按互异资产日计，118 个正常决策日合计 11,444/11,586 个合格 NBBO，股票 11,208/11,350、两 ETF 236/236。135 格身份映射未通过，另 7 格最后状态未通过报价检查。226 个合格观测通过同日唯一证券 master 验证，最长合格报价年龄 58.916205 秒。两个提前收市日另外处理。

2026 年登记的原年度网格共 24 个起点。首批取各月第一个网格点，本批取剩余全部 12 个起点、每期 50 和 100 只两种规模。每份名册均从当时成交额较高的五档中取各档市值较大半区，固定个股、原标准上市 call 及张数十个交易日。初始按约 500 万美元股票名义整张配量，单一合约受上一交易日实际 OI 的 10% 上限约束。初始筛选使用建仓收盘数据，首个 15:45 决策发生于下一个市场日。[独立登记](../../protocols/us/us_grid_complement_2023_protocol.md) · [首批来源](us_later_source_2023.md)

形成的 23 本初始股票名义为 490.51 万至 507.49 万美元。涉及历史不足的三本均为 100 只账的 GEHC，3 月 16 日有 49 个完整一日收益、3 月 30 日有 59 个、4 月 28 日有 79 个。名册保留 GEHC，容量和风险输入按原回退约定处理。

本批与首批各有 120 个后续交易日，两组后续交易日交集为零。把建仓日计入，两组共用 22 个窗口边界收盘。在这些边界上，相同证券的 547 个 CRSP 行（含 ETF）及相同系列的 77 个 OptionMetrics 行，在两个队列各自的原始提取中逐字段相等。与更早的 2023 年月初前收盘研究相比，44 个后续市场日重叠。8 月 25 日也有先前 TSLA 的单标的时钟校准。两批属于同一年度，跨队列统计仍须保留市场时间顺序和相邻窗口的依赖。[此前月初研究登记](../../protocols/us/us_forward_protocol.md)

## 公司行动与原名册

6 月 27 日 100 只账持有 LH。7 月 3 日原固定系列的符号从 LH 变为 LH1，执行价和报价乘数维持，实际每张交付 100 股 Labcorp 加 100 股 Fortrea。OptionMetrics 原系列的 11 行中有连续 7 行使用新符号并标记为调整合约。CRSP 对应项目为其他证券实物分派（OS/SP），股票记录的除权日是 7 月 3 日、分配日是 6 月 30 日。沿用既定单股合约／美元现金模型时，需要新增 FTRE 库存、估值与双标的风险敞口，因此该整本保留原缺口。50 只账没有 LH。[OCC 原公告 52666](https://infomemo.theocc.com/infomemos?number=52666) · [发行人完成公告](https://ir.labcorp.com/news-releases/news-release-details/labcorp-completes-spin-fortrea)

11 月 16 日的开仓资格筛选有 360 名，核对前一交易日同系列 OI 与 20 日成交额后剩 320 名。高成交额五档在各自较大市值半区均有 16 名。50 只账每档取 10 名，正常形成；100 只账每档需 20 名，建仓日即能确定无法形成。没有延后起点、补入其他档或以未来股票代替。

## 数据时钟及复算

7 月 3 日和 11 月 24 日为美东 13:00 股票提前收市。对应日用最近已知有效收盘 delta，没有生成股票或 ETF 当天 15:45 中价；当天真实早收报价只进入随后成交或估值。正常日的盘中代理取 15:45 前最后合格股票 NBBO 和最近收盘期权 Greeks。收盘期权买卖价、delta、gamma 来自 OptionMetrics；SPY 和 QQQ 的 15:45 中价来自各自的真实股票市场 NBBO。给定 WRDS 当前历史版本可核对 SIP 消息发布时间，未取得历史订阅送达日志或实际成交回执。[NYSE／ICE 提前收市日历](https://ir.theice.com/press/news-details/2021/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar/default.aspx) · [NYSE TAQ 规格](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v3.3c.pdf) · [OptionMetrics 数据定义](https://optionmetrics.com/united-states/)

在研究目录导入 `us_grid_complement_2023.stream(supplemental=True)`。它返回 24 个 `(start,n,z,lots,meta)`，可完整估值的账有 `meta["status"] == "complete"`。`load_book(start,n)` 另提供与股票列同序的原始名册，返回 `(z,listing,lots,meta)`。`supplemental=False` 对应严格原始核查。`z.history_counts` 保留每名实际历史长度，`z.block_unknown_capacity` 触发原容量回退；提前收市与正常日个股回退分别计数。

持对应数据授权且本地缓存已齐时，运行 `python -m us_market_data.us_grid_complement_2023` 可离线复算两张覆盖表。新机可运行 `python -m us_market_data.us_grid_complement_2023 --fetch --workers 2` 取得本批来源。与首批的边界逐行核对需要首批缓存；字段包括 CRSP 的收盘、买卖价、分配及成交量，以及同一期权系列的报价、Greeks 和条款。仓库只保存组合覆盖、核验计数及来源指纹。[加载与审计程序](../../us_market_data/us_grid_complement_2023.py) · [逐账覆盖](../../us_grid_complement_2023_coverage.csv) · [逐期来源签名](../../us_grid_complement_2023_snapshots.csv)
