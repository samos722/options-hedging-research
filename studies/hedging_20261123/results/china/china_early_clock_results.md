# 深市早期固定名册的 14:30 来源核验

三个固定 50 股窗口共有 1,650 个证券日。1,504 个有下单前末笔成交，14 个为已核实全天停牌，132 个活跃证券日缺少可验证时钟。**完整的 14:30 实测簿为 0/3**。同名册的收盘、限价方向、120 个历史收益和全部缺项的当日实际成交高低价均已取齐。纯股票腿可以接前收盘数据，也可对缺失时钟作保守的事后区间分析。三窗均在库内可查旧账首次持仓前。2011 年 3 月的日行情曾进入旧风险估计。期权腿沿用模型 call。

| 收盘建账至第十日 | 当日深市 A 股 / 合格数 | 有时标成交 | 全天停牌 | 活跃缺钟 | 11 天时钟全的股票 |
|---|---:|---:|---:|---:|---:|
| 2010-03-01 至 03-15 | 889 / 669 | 482 | 2 | 66 | 44/50 |
| 2010-09-01 至 09-15 | 1,051 / 822 | 521 | 7 | 22 | 48/50 |
| 2011-03-01 至 03-15 | 1,208 / 957 | 501 | 5 | 44 | 46/50 |

每行含共同建仓收盘及随后十个决策日。仅数十个决策日，缺失 60、20、40 个证券日。缺失覆盖各名字全部 11 日，依次为 000594、000916、000780、000540、000562、000024；000046、000540；000418、000979、000022、000527。原名册及次序已保存摘要。各起点深市主板 A 股、中小板及创业板的交易所计数之和与 CSMAR 一致。过去 120 收益来自截至建账收盘的 121 个行情日，每窗 6,000 个收益均核对 CSMAR 含分红收益。名册日收盘也是总市值、初始风险和成交额筛选的最早可用时刻。[2010-03-01 深交所](https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate=2010-03-01) · [2010-09-01 深交所](https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate=2010-09-01) · [2011-03-01 深交所](https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate=2011-03-01)

## 分钟与现金的证据

通达信深圳历史成交接口有北京时间分钟时标，保留原始顺序。核验程序截取 14:00 到 14:29 内最后一个正量成交，以该分钟全部成交量之和、末笔价与 240 点分钟档相互验证，再核对分钟档 15:00 与 CSMAR 当日未复权收盘。两条成交/分钟接口来自同一供应商。1,492 个成交来自 14:29，11 个来自 14:28，1 个来自 14:27。后两类的后续完整分钟逐一核为零量。时间精度到分钟，用于 14:30:00 下单前的信息。实际订单的可执行价格由另行登记的成交模型确定。14 个全天停牌同时具备 CSMAR 人工填价、零量零额、收盘持平、通达信无正量及 TuShare 当日停牌记录。盘中短暂停牌且午后已有真实成交的普通证券日照常核验。

另取每窗固定第 1、21、41 股在历史首日、建账日与第十日，27/27 个直接源同时对上末笔、分时量及法定收盘。OpenFinMind 归档在同样 27 个点全部对上日收盘，其 14:30 价仅 18/27 对上末笔，成交量仅 3/27 对上。BaoStock 早年抽查的五分钟、三十分钟请求在三个建账日各取一股均为空，一分钟频率被接口拒绝。WRDS 现有 CSMAR 可见表目录未发现分钟或逐笔表。BigQuant 列有更早的 1 分钟表，本机未核准其可读权限。[OpenFinMind 固定归档](https://huggingface.co/datasets/OpenFinMind/stock_dataset/tree/51f2e1ea9c53fa9a8c47412724ff18559440521d) · [BigQuant 数据说明](https://bigquant.com/data/datasources/cn_stock_bar1m_c)

对 132 个主源缺项均取得 CSMAR loprc/hiprc 未复权实际成交价支持，以及其他归档的 14:29、14:30 两组价格和成交量。每组均核对本日 15:00 原收盘或其调整后对应值。121 个证券日有未复权元报价，另 11 个为 000022 调整后报价。该文件的量也经过调整，11 日原生量总和乘因子后与 CSMAR 日股数相差至多 0.0016%。两个相邻标签在 79/132 个证券日的收盘值不同，130/132 两栏均有正量。单靠这些记录无法证明最后一笔发生在下单时点以前。day_low/day_high 是事后数学支持，只能用于审计。两个相邻栏可作时标敏感性。000022 的原价候选另假设价格四舍五入至分、因子显示至六位，同时保留所有落入日内支持的整数分。[未复权归档](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/tree/ba589a11534825044fe5a6b84838f50ba8d8d188) · [有调整因子的归档](https://huggingface.co/datasets/q1232990/StockChina-Minute-Parquet/tree/9402df3620bcdbea5efd5f2f1f8c7fce8a2c018d)

三窗逐日用“原收盘＋除权现金”核对含权日收益，并交叉核 CSMAR 股本事件、TuShare 分配实施表和通达信除权记录。唯一事件是 002249 大洋电机 2011-02-23 公告、03-01 登记、03-02 除息并由中登代派到账。模型普通托管账户按每股税前 0.28 元（部分账户实收 0.252 元），公告另列公司自行派发的具名股东。两账共用登记日初始持股，选上述两种税款口径的直接现金差同为每登记股 0.028 元。后续融资效应须按各账实际余额计算。159915、510500 分别于 2011-12-09、2013-03-15 上市，股票腿之外的两基金订单在三窗都无真实报价。[发行人原公告](https://static.cninfo.com.cn/finalpage/2011-02-23/59032706.PDF) · [证券时报同日刊载](https://epaper.stcn.com/paper/zqsb/page/1/2011-02-23/D007/16271298392168272.pdf) · [深交所上市通知](https://www.szse.cn/disclosure/notice/fund/t20111207_516231.html) · [中证 500 ETF 上市日期](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2023-02-28/510500_20230228_3ELF.pdf)

## 复算入口与时序

china_early_clock_source.load(start) 返回 dict，dates 是建账收盘加十个随后市场日，members 按原五个高成交额档各取同档市值上半区 10 股排序。下列面板均为日期 × 同序 50 股。

| 字段 | 单位及用法 |
|---|---|
| preclose, preclose_tradable, clock_status, clock_age_minutes | 前 14:30 成交价（元）、有真实最近成交、核验类型、距 14:29 的整分钟数。全天停牌仅给上一收盘估值，活跃缺钟为 NaN。 |
| raw_close, valuation_close, known_halts, buy, sell | 交易日实际收盘、含核准停牌沿用价、全天停牌、当日**收盘执行**买卖可达性。 |
| missing_clock, day_low, day_high, limit_up, limit_down | 主时钟缺失、当日实际最低/最高成交、法定上下限。 |
| turnover, share_volume, adv, market_cap_thousands | 当日成交元、股数、截至该日收盘的近 20 日平均成交元、CSMAR 总市值（千元）。报单前取上一已结束市场日的 ADV。 |
| history_returns, sigma, daily_returns, events | 截至起点的 120×50 含权日收益、各股样本日波动、窗口日收益，以及毛分配、登记和付款日期。 |
| alternate_previous, alternate_at | 分别对应 14:29 和 14:30 **原文件数值**。后缀 _volume 为原文件量，_factor 为价格因子。_lo_cent/_hi_cent 为时标和还原假设下可行的整数人民币分，正量才提供。alternate_vendor 给来源。 |

用授权本地缓存执行 `python -m china_market_data.china_early_clock_source` 复算三窗覆盖。重新取源顺序为 `china_early_clock.py`、`china_early_clock_probe.py`、`china_early_clock_full.py`、`china_early_clock_support.py --ranges --alternates`。执行窗口与日线历史完整取数。120 个历史日的完整分钟轨迹仅做登记抽查。市场高低价、收盘方向、当日实际总成交额均只在相应时点可用。逐资产行情、原始逐笔和外部数据文件在本地忽略目录，仓库只含代码和聚合核验。
