# 2026 年 1 月深市 14:30 固定组合的数据核验

**1 月 5 日收盘建账、1 月 19 日结束的十交易日窗口可以回放。** 可读取低成交额、档内小市值的嵌套 50/100 只，以及同日其余六本。八本各获得 120 个真实交易日收益及 119 组预建账历史情景。此日历晚于此前的 2025 年研究，但名单规则及验证协议是在 2026 年 11 月执行的历史留出检验。这里核行情、现金权益和下单可得性，策略收益另算。[登记口径](../../protocols/china/china_forward_source_protocol.md) [八本覆盖](../../china_forward_source_coverage.csv)

| 目标簿 | 实际股票收盘／期望股日 | 14:30 当分钟有交易 | 半小时内恢复 | 半小时无成交 | 公告全日停牌 |
|---|---:|---:|---:|---:|---:|
| 低成交额／小市值 50 只 | 545／550 | 486／500 | 9 | 0 | 5 |
| 低成交额／小市值 100 只 | 1,095／1,100 | 974／1,000 | 19 | 2 | 5 |

两本的全部实际股票收盘与独立分钟档 15:00 原价按股票报价精度核平。两只基金各 11 个收盘均核平，10 个下单日都有可用的 14:30 成交。恢复的最旧标记距 14:30 为 9 分钟。000608 因筹划控制权变更停牌，1 月 8 日开市起至 14 日，仅沿用最后交易价估值。另一个受影响的组合是高成交额、小市值 100 只，000821 于终点 1 月 19 日全日停牌。停牌日都禁止两方向委托；按原成交条件处置其余零量信号。[公司公告与哈希](../../china_forward_source_notices.csv)

**WRDS 的可见截止早于系统日历。** 11 月 23 日只读检查发现，CSMAR 深市 A 股逐日行情、正市值、股票分配除权日及 159915、510500 日行情均止于 2025-12-31，2026 年各为零行。基金分红全表有三条 2026 除息记录，分属三只基金、两个日期，最后一条为 1 月 7 日，两只研究基金都未列入。这些零行不能作为无分红证明。冻结股票分钟版整体止于 2026-08-07 10:21（最后完整尾盘至 8 月 6 日），ETF 分钟版止于 8 月 20 日 15:00。没有把报表核验外推至其余月份。[实查计数](../../china_forward_source_wrds.csv) [不可变股票分钟版](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/tree/ba589a11534825044fe5a6b84838f50ba8d8d188) [不可变 ETF 分钟版](https://huggingface.co/datasets/neigezhu/china-etf-1min-ohlcv/tree/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d)

**点时股票池。** 深交所 1 月 5 日公布主板 A 股 1,490 只、创业板 A 股 1,393 只，与按上市／退市日期重建的 2,883 只一致。日线有 2,877 只，余下 6 只全部有独立停牌记录。沿用真实市场日窗口、活跃度、成交额和市值筛选后有 2,853 只。年度 CSMAR 历史的休市填充行按全市场成交额及数量过滤。原市值接近境内发行 A 股数量乘本股未复权价。12 月 31 日对照的 2,880 个报价全部吻合，但东方财富全股本口径有 80 个市值误差超过 0.001%，1 月 5 日行情表另漏 002231、300344 两只当时合格的股票。使用 CSMAR 年末的 A 股口径、1 月 5 日收盘和当时已公布的股本变动，保留上述两只。1 月 5 日对应的亚太实业重整股本已在上月公告并反映于年末 CSMAR 口径。三家事后披露转股的证券，若提前采用新数字，高成交额／较大市值两本各会换 1 名，其余六本成分和次序均相同。原始数据来自现存快照，无法确证每个供应商字段当时首次入库的时刻。[深交所当日日报](https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate=2026-01-05) [股本口径与抽样](../../china_forward_source_external.py) [名单敏感性](../../china_forward_source_membership.csv) [公开数据快照](https://huggingface.co/datasets/zzlmgg/Quant_DataLake/tree/18256032931a7189f113019cea967ed07c68b604)

**行情和权益。** 窗口股票日行情使用固定版本的 TuShare 未复权收盘和成交额，盘中标记、数量及 15:00 核对使用原研究固定分钟档。两只基金逐日收盘与腾讯、搜狐交叉核对，分钟成交额合计同搜狐日额核对；510500 另核上交所日表。两只基金各与 2025 年末前 146 个 CSMAR 交易日对过数量和金额。涨跌停是按当时适用板块、逐日风险警示、真实除权参考价、报价刻度推算的边界，缺少逐证券逐日的官方上下限原字段。收市的可成交方向为模型判定，逐笔回执不可观测。[TuShare 日行情定义](https://tushare.pro/document/1?doc_id=27) [历史交易制度](https://www.szse.cn/lawrules/rule/fund/trade/t20210331_585336.html) [2026 年制度实施日期](https://www.szse.cn/lawrules/rule/trade/current/t20260424_620190.html)

目标簿的 301555、002357 均在 1 月 8 日每股分别到账 0.22、0.05 元。510500 于 1 月 9 日公告、15 日登记、16 日除息，每份毛现金 0.062 元，21 日支付并晚于窗口终点。000691 在 1 月 5 日已完成重整，新增股份全部用于重整投资和偿债，原股东无新股。其 12 月 31 日至建账只按原股东未复权价计算经济收益。窗口内各组合发行人现金公告、登记日、毛额及付款日均独立复核。[基金分红公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-01-09/510500_20260109_5K7U.pdf) [重整实施公告](https://static.cninfo.com.cn/finalpage/2025-12-27/1224902023.PDF) [逐项公告](../../china_forward_source_notices.csv)

**接口。** 运行 `china_forward_source.py` 核 WRDS，`china_forward_source_external.py` 生成名单，再运行 `china_forward_source_notices.py` 和 `china_forward_source_checks.py`。在研究目录导入 `china_forward_source_panel.load(adv_band,cap_band,n,carry_halts=True)`，返回 `entry,cov,path,source`。股票在前，ETF 依次为 510500、159915。日表为 11 × (n+2)，货币元、成交额元、收益小数。历史收益为 120 × (n+2)。`source['raw_close']` 保留实际缺价，`valuation_close` 仅经公告停牌沿用最后价，`known_halts`、`buy`、`sell` 是布尔矩阵。默认不生成缺真实收盘的 path。日事件表 `source['events']` 含证券、公告／登记／除息／发放日和每股毛现金。原账须区分除息应收与付款日在途融资。分钟原价文件和名单均在本机忽略缓存内。[数据面板](../../china_forward_source_panel.py) [分钟核验](../../china_market_data/china_forward_source_checks.py)
