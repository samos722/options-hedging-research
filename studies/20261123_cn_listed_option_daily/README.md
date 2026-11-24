# A 股场内期权逐合约日行情

截止 2026-11-23。数据保存在本机仓库的 `outputs/20261123_cn_listed_option_daily/`。仓库提交复现代码、采集口径和覆盖汇总。每行行情对应一份合约、一个交易日。[实际覆盖与缺口](results.md) · [逐品种计数](coverage.csv) · [采集与核验口径](protocol.md)

| 本地路径 | 内容 |
|---|---|
| `daily/SH/YYYY.parquet`、`daily/SZ/YYYY.parquet` | ETF 期权交易日期、合约编码、标的、开高低收、成交量（张）、成交额（元）。沪市另含持仓量，深市该列留空。 |
| `daily/CFFEX/YYYY.parquet` | 股指期权日表。价格和行权价为指数点，另含前结算、今结算、成交量、成交金额（万元及换算的元）、持仓及交易所 Delta。 |
| `risk/{SH,SZ}/YYYY.parquet` | 两市交易所披露的逐合约日终 Greeks 及当日交易代码，沪市另有隐含波动率。 |
| `market_totals/YYYY.parquet` | ETF 期权按日和标的统计的成交量、认购认沽分项、持仓量及成交额（万元，原表未披露时为空）。 |
| `contracts.csv`、`sh_listing_terms.parquet` | ETF 合约编码与标的、风险表首末出现日和交易代码；上海挂牌原表另含行权价、单位、到期日、挂牌参考价。 |
| `contract_price_status.csv`、`date_source_status.csv`、`request_errors.csv` | 按合约、按日报的取数状态及失败原因。 |
| `volume_reconciliation.csv.gz` | 每日每标的的官方总量、已取日线的成交量加总及差额。无日线时该项留空。 |
| `sources.sqlite` | `source` 表存放 URL、可得的 UTC 下载时刻、原文件大小、SHA-256、状态及 gzip 压缩的原始响应。`failure` 表记录尚未解决的请求错误。 |

在项目的 Python 3.12 研究环境中，从仓库根目录运行以下命令。各下载阶段按已归档键续传。日历先于逐日报表，合约索引先于日线采集。网络恢复后可重跑相应阶段，重新构建与核验覆盖表。

```sh
python studies/20261123_cn_listed_option_daily/download.py calendar
python studies/20261123_cn_listed_option_daily/download.py cached
python studies/20261123_cn_listed_option_daily/download.py listings
python studies/20261123_cn_listed_option_daily/download.py risk
python studies/20261123_cn_listed_option_daily/build.py risk
python studies/20261123_cn_listed_option_daily/download.py bars
python studies/20261123_cn_listed_option_daily/download.py controls
python studies/20261123_cn_listed_option_daily/build.py bars
python studies/20261123_cn_listed_option_daily/build.py cffex
python studies/20261123_cn_listed_option_daily/build.py totals
python studies/20261123_cn_listed_option_daily/validate.py
```

可用 `--venue sh` 或 `--venue sz` 单独重跑某个市场。以 `--workers` 控制并发，`OPTION_REQUEST_INTERVAL` 指定同一下载进程内两次请求之间的最少秒数。数据入口为[上交所期权行情](https://www.sse.com.cn/assortment/options/price/)、[上交所风险指标](https://www.sse.com.cn/assortment/options/risk/)、[深交所期权行情](https://www.szse.cn/option/quotation/delay/marketprice/index.html)、[深交所持仓交易汇总](https://www.szse.cn/option/quotation/statistical/tabulate/index.html)及[中金所历史数据](http://www.cffex.com.cn/lsjysjxz/)。
