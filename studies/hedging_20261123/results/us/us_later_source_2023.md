# 2023 年美国固定股票期权簿的 15:45 来源核验

**12 个日期全部签名，24 本均可按原名册完成初始配量。严格口径有 19 本具备完整估值来源；核实现金调价和收盘倒挂后升至 23 本。** 50 只账 12/12，100 只账 11/12。唯一尚缺的是 2 月 100 只账的 SYY 中间日真实期权报价。各次合格候选池为 1,135–1,380 个发行人，初始股票名义为 493.19 万–504.41 万美元。各本单名张数占前日 OI 的最高比例均为 10%。

| 规模 | 严格已核 | 补充后已核 | 15:45 股票中价 | 以当日中价及昨日 Greeks 更新 | 前收盘 delta 回退 |
|---|---:|---:|---:|---:|---:|
| 50 只 | 11/12 | 12/12 | 5,950/6,000 | 5,943 | 57 |
| 100 只 | 8/12 | 11/12 | 11,906/12,000 | 11,880 | 120 |

上表覆盖所有固定名册，含 2 月 100 只账。两本规模共享每月行情，50 只是 100 只的子集。按互异资产日去重，股票中价 11,906/12,000，两 ETF 240/240，合计 12,146/12,240；87 格未通过身份映射，其余 7 格未通过最后报价检查，合格报价最大年龄 59.903375 秒。另有 250 个合格状态依靠同日唯一证券 master 身份验证。每期原始 TAQ、初始筛选及日频资料指纹列于逐期签名表。

120 日历史在 19/24 本全部齐备。6 月 100 只账 GEHC 有 109 个一交易日收益；8 月两本账 CAVA／KVUE 分别有 37／66 个；12 月两本账 ALNY／VLTO 分别有 118／43 个。固定股票仍在簿内，`history_counts` 及逐格缺值保留，按原策略执行容量及风险模型回退。该限制与当期真实收盘报价、期权终值可得性分别核验。

登记提交 `458c603` 固定了每月首个十交易日网格起点、50／100 只两本账和缺口处理。每个起点按当时的 20 日平均成交额划十档，取上五档，在每档市值较大半区固定抽 10／20 个发行人。每名固定一个上市标准 call 系列，以实际整数张数接近 500 万美元股票名义并受前一交易日同一合约 OI 的 10% 约束。1 月 3 日使用 2022 年 12 月 30 日的 OI。建仓使用当日收盘资料，15:45 决策从次一交易日开始。12 个窗口包含 120 个不同的后续正常交易日，13:00 提前收市的 7 月 3 日及 11 月 24 日均在窗外。[来源登记](../../protocols/us/us_later_source_2023_protocol.md) · [NYSE／ICE 官方日历](https://ir.theice.com/press/news-details/2021/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar/default.aspx)

这是在 2026 年锁定的后期历史检验。旧 2023 年研究按每月首个交易日开仓，使用另一固定名册及前收盘策略。两批有三个相同建仓日，120 个后续交易日中有 76 日重叠。此处只检查本次新账的时点、组成与来源可用性。[旧研究登记](../../protocols/us/us_forward_protocol.md)

每个形成的账有 11 行收盘数据（初始加十日），包含两个 ETF 的 120 行历史日收益和截至建仓的成交额。股票标识为 PERMNO，SPY／QQQ 分别为 84398／86755。期权及股票、ETF 的买卖价以美元计，`lots` 单位为张，每张初始交付 100 股。开仓以后，每日 15:45 代理 delta 用前一收盘有效 delta、gamma 和当天合格股票 NBBO 中价计算并截在 [0,1]。无合格更新时沿用最近前收盘有效 delta。ETF 同钟中价缺失状态单列。盘中报价为股票和 ETF；期权估值及原始 Greeks 由 OptionMetrics 提供收盘记录。[NYSE TAQ 时间字段定义](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v3.3c.pdf) · [OptionMetrics IvyDB US 产品说明](https://optionmetrics.com/united-states/)

## 合约与成交边界

1 月 100 只账持有 WRB。1 月 4 日 OCC 第 51719 号备忘录规定，1 月 12 日起行权价下调每股 0.50 美元，每张仍交付 100 股、权利金乘数 100。固定系列在 11 个估值日都有真实双边报价，行权价从 75.00 变为 74.50；CRSP 台账列示 1 月 12 日除息、1 月 24 日支付 0.50 美元。该日 15:45 的 delta 代理按已公布的价格调整将昨日收盘参考同时下调 0.50 美元。当天 BA 的收盘 NBBO 于 15:59:59.999478528 仍倒挂，两个报价方向与 CRSP 一致。补充口径冻结当天 BA 收盘成交，用 CRSP 和 OptionMetrics 一致的收盘价估值。[OCC 第 51719 号备忘录（MIAX 存档）](https://www.miaxglobal.com/sites/default/files/alert-files/WRB_Distribution_51719.pdf) · [发行人现金分配公告](https://ir.berkley.com/news/news-details/2023/W--R--Berkley-Corporation-Declares-Special-Dividend/default.aspx)

2 月 100 只账持有的 SYY 2023-03-03 到期、行权价 79 美元的 call 缺少 2 月 7 日整行，2 月 6 日及 8 日均有原系列。再按同标的、同日、同到期、同权利和同执行价独立查询 OptionMetrics，返回 0 行。这本账保留名册、原始张数和明确的中途估值缺口。该月 50 只账不含 SYY。

10 月 100 只账的 WMT 于 10 月 12 日 15:59:59.999406336 仍倒挂。身份与双边独立匹配，当天不成交，采用两库一致的收盘估值。

12 月两本账各有同样两项现金调价。PCAR 行权价 12 月 14 日从 95.00 降到 91.80 美元，股票 3.20 美元于 2024 年 1 月 4 日支付。WRB 行权价 12 月 15 日从 74.50 降到 74.00 美元，特殊股息 0.50 加普通股息 0.11 美元于 12 月 27 日支付。两份 OCC 公告均在生效日前发布。原始 OptionMetrics 符号、到期日、标准 100 股交付和逐日真实双边与公告逐一对应，PCAR 的原系列根符号为 PCAR。每次只在特殊股息生效日调整相应股价变动参考；普通 0.11 继续计入股票现金。[PCAR 的 OCC 第 53691 号备忘录](https://www.miaxglobal.com/sites/default/files/alert-files/PCAR_Distribution_53691.pdf) · [WRB 的 OCC 第 53717 号备忘录](https://www.miaxglobal.com/sites/default/files/alert-files/WRB_Distribution_53717.pdf) · [PCAR 发行人公告](https://investors.paccar.com/financial-news/news-details/2023/PACCAR-Announces-Extra-Cash-Dividend/default.aspx) · [WRB 发行人公告](https://ir.berkley.com/news/news-details/2023/W--R--Berkley-Corporation-Declares-Special-and-Regular-Quarterly-Cash-Dividends-f41d215d0/default.aspx)

## 可复算接口

在研究目录中，`us_later_source_2023.stream()` 依日期、50／100 规模产生 `(start, n, z, lots, meta)`。`meta["status"] == "complete"` 表示该口径可计算；其余记录保留原因。`load_book(start,n,supplemental=True)` 返回 `(z, listing, lots, meta)`，其中 listing 的顺序与 z 的股票列、lots 一致。`supplemental=False` 保留原合约及 CRSP 报价的严格检查。收盘核查产生的不可交易掩码只在模拟实际成交时使用。`z.block_unknown_capacity` 标示有历史短缺的账，应沿用既有逐股容量回退。[加载器](../../us_market_data/us_later_source_2023.py)

在原始授权缓存就绪的本机运行 `python -m us_market_data.us_later_source_2023 --offline` 可重建覆盖表并核签。新缓存按 `--fetch --workers 2` 获取登记窗口及相应收盘补证。已有常规来源的机器可用 `--fetch-closes` 单独补核收盘。逐期原始报价、合约记录和发行人名册在仓库忽略目录中。外部复算需要对应 WRDS 数据权限及相同数据版本。时点核查依据当前 WRDS 历史版本记录的 SIP 时间；当年的供应商送达日志与实际成交回执仍未知。[组合覆盖](../../us_later_source_2023_coverage.csv) · [逐期签名](../../us_later_source_2023_snapshots.csv)
