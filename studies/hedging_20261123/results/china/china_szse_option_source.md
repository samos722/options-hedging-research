# 深交所创业板 ETF 期权历史来源核验

**2026-07-08 和 07-22 均能按日期取得深交所发布的 159915 合约风险指标。** 对当时已经挂牌、查询时仍存续的两份 12 月标准合约，也直接取到了交易所两日的开高低收、成交张数和成交金额。两份 8 月到期合约的历史风险指标仍在，交易所同一行情接口已返回“历史K线数据获取失败”。新浪按相同合约编码保留了至到期日的日线。[深交所合约风险指标](https://www.szse.cn/option/quotation/delay/risk/index.html) · [深交所延时行情价量图](https://www.szse.cn/option/quotation/delay/marketprice/index.html) · [聚合覆盖](../../china_szse_option_source_coverage.csv)

| 交易日 | 深市全部风险指标 | 159915 标准购 / 沽 | 159915 所含到期月及行数 |
|---|---:|---:|---|
| 07-08 | 448 | 68 / 68 | 7 月 30，8 月 28，9 月 44，12 月 34 |
| 07-22 | 382 | 58 / 58 | 8 月 36，9 月 44，12 月 36 |

交易日参数是 **txtSearchDate**。JSON 元数据的报告日期与请求相等，整表 Excel 的行数、合约码和首页五个指标逐项核对。表中有 Delta、Theta、Gamma、Vega、Rho，只有日期标签。07-22 为 7 月到期日，当天风险表没有 7 月系列；由此不能判断当天有无成交。此端点不发布历史盘中时点、买卖盘或 IV。[07-08 官方 JSON](https://www.szse.cn/api/report/ShowReport/data?CATALOGID=option_hyfxzb&txtSearchDate=2026-07-08) · [07-22 官方整表](https://www.szse.cn/api/report/ShowReport?CATALOGID=option_hyfxzb&txtSearchDate=2026-07-22&SHOWTYPE=xlsx&TABKEY=tab1)

## 真实合约与定价

每个期限都选 07-08 时离当日未复权 ETF 收盘最近、购沽同时挂牌的标准执行价 **3.900 元**，第二日沿用同码。8 月购/沽为 **90007697 / 90007706**，12 月购/沽为 **90007416 / 90007425**。交易代码中标的、购沽方向、到期年月、标准合约标志与执行价两日一致。基金收盘沿用本地逐分钟归档和腾讯未复权日线已核对的金额。标准单位 10,000 份、欧式行权，到期日分别为 08-26 和 12-23。[深交所合约基本条款](https://docs.static.szse.cn/www/disclosure/notice/W020220916720200148638.pdf)

公开行情页面的脚本为日线指定 cycleType=32、marketId=70。以八位合约编码及 moduleType=realoption 取得存续 12 月系列的日线，返回编码与官方简称一致。两合约、两天共四条，交易所 OHLC 的 16 个价格与新浪逐项一致。交易所上下两图的成交张数也一致，按 10,000 份换算的成交金额/成交份数均在日高低之间。新浪原始字段 v 在这四条既不同于交易所张数，也不同于交易所金额，未用于量和容量。已到期的 8 月购沽均只能用已核同码的新浪日线；四条现有验证属于单一价格来源。[交易所行情脚本](https://res.szse.cn/truerehearsal/modules/pricemap/js/pricemap.min.js) · [交易所 12 月购日线](https://www.szse.cn/api/market/ssjjhq/getHistoryData?code=90007416&marketId=70&cycleType=32&moduleType=realoption) · [新浪 8 月购日线](https://stock.finance.sina.com.cn/futures/api/jsonp_v2.php//StockOptionDaylineService.getSymbolInfo?symbol=CON_OP_90007697)

“当日合约”表的 selectDate 筛选**到期月**。把两个完整历史日期传给它均为零行，用 txtQueryDate 传 07-08 却返回报告标签 2026-11-24。该表所列 qjsjg 是对应静态表的前结算价。本次没有取得目标两天的历史结算或前结算。交易所日线应在合约仍存续时留存，后续冷启动能否再下载须重新核对。[深交所当日合约](https://www.szse.cn/option/quotation/contract/daycontract/index.html)

| 收盘日 | 到期日 | 购与沽分别反解的年化 IV 范围 | 模型与交易所 Delta 平均绝对差 |
|---|---|---:|---:|
| 07-08 | 08-26 | 36.79%–41.02% | 0.0114 |
| 07-22 | 08-26 | 40.37%–41.98% | 0.0115 |
| 07-08 | 12-23 | 32.10%–43.30% | 0.0216 |
| 07-22 | 12-23 | 37.71%–41.11% | 0.0210 |

IV 仅用当日实际期权和 ETF 收盘价、执行价和余期反解欧式 Black–Scholes。按实际日历日/365、零利率和零连续股息率，未使用交易所 Greeks 拟合。将年率设为 2% 时，四组中单份 IV 的最大变化为 1.02–2.38 个波动率百分点。购沽价格可能异步，零持有收益和分红是简化假设，表中范围仅为两份合约给出的市场收盘估值。此样本可校验同一 ETF 上市期权的日终模型价格与 Delta，对 14:30 的买卖盘口、二级市场对冲成交质量、逐股 OTC 期权定价或两日期间尾部风险均缺少直接观测。[衍生校准](../../china_szse_option_source_iv.csv)

用本地授权环境执行 `python -m china_market_data.china_szse_option_source` 离线重算。risk_sheet(day) 返回当日 159915 风险表及全市场行数，official(code) 返回交易所简称及日线表，sina(code) 返回同码供应商日线。逐合约数据、原始响应和 SHA-256 回执保存在忽略目录 outputs/data_validation_20261123/china_szse_option_source。仓库仅保存代码及聚合派生值。[读取与核验程序](../../china_market_data/china_szse_option_source.py)
