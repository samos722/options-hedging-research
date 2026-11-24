# 完整 2015 年美国 50 股期权簿来源核验

**全部 25 个预定窗口均形成约 500 万美元的原固定账，14 本严格通过，核实收盘报价及一笔整倍拆股后可完整估值 22 本。** 2015 是已登记的 2013–2015 联合检验中的一个完整年度阶段。首窗 1 月 2 日至 16 日有 807 张，股票名义 5,006,421.50 美元，全 50 名和两只 ETF 各 120 个建仓前已完成日收益。全年名义范围 4,956,117.50–5,034,233.00 美元。[登记](../../protocols/us/us_earlier_source_2015_protocol.md) · [逐窗覆盖](../../us_earlier_source_2015_coverage.csv)

248 个正常决策日逐资产有 12,896 个固定格，12,629 格通过严格的历史身份核对，12,619 格有可用同钟 NBBO。股票为 12,125/12,400，SPY 与 QQQ 合计 494/496。7 格的最后 SIP 时间档有冲突状态；最大合格报价年龄 59.990 秒。股票使用最新合格中价和前收盘 Greeks 更新 12,059 格，另 341 格采用此前已知有效 delta。11 月 27 日及 12 月 24 日提前收市的 100 个股票格另用前收盘信号。历史逐格缺值与原容量回退保留在面板内。两个 SIP 在 7 月底和 8 月初相继改为微秒，程序按原生日内时间比较，始终排除截止时刻所在时间档。[逐期签名](../../us_earlier_source_2015_snapshots.csv) · [NYSE TAQ 规范](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v2.2a.pdf)

七本的严格问题来自 QQQ 的六个实际收盘日，分别为 3 月 3 日、4 月 2 日、9 月 3 日、9 月 18 日、9 月 23 日、10 月 5 日。3 月 3 日和 10 月 5 日各被两个相邻账引用。每个日期独立重查 16:00 前一分钟，均有单一、正常、非倒挂、正数量的真实股票市场 NBBO，作为补充成交源。盘中决策信号保持原值；每个日期的私有报价及原生时标均已签名。

三本涉及额外证券或零股的公司行动保留缺口。NKE 符合三年主协议中既已支持的整倍向前拆股；早年适配器最初遗漏了该转换。

| 建仓日 | 原系列 | 核查与处理 |
|---|---|---|
|04-15|GOOG|4 月 27 日起每股分派 0.0027455 股，并以现金处置零股。需要股票持仓与调整期权交割的独立零股权益。|
|05-28|PPL|6 月 2 日起调整合约交付 PPL 与 Talen Energy 股票及零股权益。|
|06-25|MAS|7 月 1 日起调整合约交付 Masco 与 TopBuild 股票及零股权益。|
|12-15|NKE|12 月 24 日提前收市日生效 2:1 拆分，原空头每张转两张、原股票每股转两股，执行价 129→64.50；核实原系列报价、权益单位和此前已知公告，早收日仍按前收 delta。|

官方资料包括 [GOOG 分配与日期](https://www.nasdaqtrader.com/TraderNews.aspx?id=ETA2015-52)、[GOOG 的 OCC 公告](https://www.miaxglobal.com/sites/default/files/alert-files/GOOG_Distribution_36629.pdf)、[PPL 的 OCC 公告](https://www.miaxglobal.com/sites/default/files/alert-files/PPL_Distribution_36769.pdf)、[MAS 的 OCC 公告](https://www.miaxglobal.com/sites/default/files/alert-files/MAS_Distribution_36919.pdf)及 [NKE 的 OCC 期权公告](https://www.miaxglobal.com/sites/default/files/alert-files/NKE_Split_37971.pdf)。

`us_earlier_source.stream(2015)` 产生 `(start,50,z,lots,meta)`。仅筛选 `meta["status"] == "complete"` 即得 22 本；`supplemental=False` 给严格 14 本。建仓在日期行 0 收盘，随后行 1–10 对应当日报单及估值。本机有授权原始缓存时，`python -m us_market_data.us_earlier_source 2015` 可离线重建覆盖表、核对合约／OI 和历史角色，并逐资产从原始身份和最新报价重建签名。外部需相同 WRDS 数据权限和版本。2015 后半年有 118 个本期决策日已在 2016 美国账的历史输入中出现。[通用加载器](../../us_market_data/us_earlier_source.py)
