# 内地 A 股单名权证能核对哪些隐波

**宝钢和武钢各有两日真实的备兑认购权证价格，四个收盘均能复现当时公布的隐波。** 2006 年 7 月 3、4 日沪深两市各有 10 个认购标的。两天之间只有一次隐波变化，且当时国内尚无挂牌的宽基 ETF 期权，两份权证也各只有一个期限。这些观测可以检验定价公式和历史日终估值。要估计 2026 年 50 股组合对市场隐波的传导，还缺同期、同标的、可比期限的成对变化。[7 月 3 日全市场表](https://finance.sina.com.cn/stock/t/20060704/0000778194.shtml) · [7 月 4 日全市场表](https://finance.sina.com.cn/stock/t/20060705/0000780841.shtml) · [上交所首个场内期权产品上市时间](https://www.sse.com.cn/aboutus/mediacenter/conference/c/c_20160129_4043852.shtml)

## 两个真实合约

两份权证的发行人都是上市公司的集团股东，成功行权时以每份约定价格购买一股既有 A 股。宝钢于 5 月 25 日除息并调整行权价，行权比例不变，末次交易 8 月 23 日，只能在 8 月 30 日行权。武钢于 6 月调整行权价，末次交易 11 月 15 日，随后五个交易日均可行权。按人民币元/股计价，两天的公开盈亏平衡溢价均与相应行权价吻合至所报精度。[宝钢除息公告](https://static.cninfo.com.cn/finalpage/2006-05-19/17123502.PDF) · [宝钢行权公告](https://static.cninfo.com.cn/finalpage/2006-08-22/18086298.PDF) · [武钢价格变更公告](https://finance.sina.com.cn/stock/t/20060609/0000736031.shtml) · [武钢行权公告](https://static.cninfo.com.cn/finalpage/2006-11-15/18856053.PDF)

| 权证 / A股 | K，元 | 剩余自然日 | 7 月 3 日公式 IV | 7 月 4 日公式 IV | 两日变动，百分点 |
|---|---:|---:|---:|---:|---:|
| 宝钢 JTB1，580000 / 600019 | 4.20 | 58→57 | 118.54% | 109.24% | −9.30 |
| 武钢 JTB1，580001 / 600005 | 2.62 | 142→141 | 127.38% | 120.89% | −6.49 |

《上海证券报》该栏由上交所投资者教育中心主办、平安证券供数。权证收盘与腾讯不复权日线逐项相等，4 个正股收盘与 WRDS CSMAR 未复权收盘逐项相等且成交量均为正。两条传播路径可能共享交易所上游。日线缺买卖两边及末笔时间，故仅作收盘对收盘估值，无法核实 14:30 的可成交价或两个末笔的同步性。[腾讯历史日线样例](https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh580000,day,2006-07-03,2006-07-04,10,) · [上交所 2006 市场资料权证表](https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170575/files/c8fb197bd52a4a578c678c9c25d23807.pdf)

表中以日终现货和权证价格反解欧式 Black–Scholes。假设平坦连续年息 2.25%、未来连续股息率为零、ACT/365；2.25% 也出现在宝钢发行人的估值示例中。两个行权价已反映先前的除息。对武钢，零未来股息、非负利率和无摩擦模型使提前行权没有额外价值；交易限制、费用及实际股息风险仍会改变估值。四个 IV 四舍五入至 0.1 个百分点，逐一等于报载 118.5%、109.2%、127.4%、120.9%。若统一设利率为零，两股 IV 变动分别为 −9.30、−6.50 个百分点。两家都是钢企，期限不同，也缺固定 30 日的近远期插值。[逐名派生变动](../../china_warrant_iv_changes.csv)

## 当时可覆盖多少个名字

- 两个交易日的全市场表各含 10 个认购、17 个认沽。合并同一标的后共 22 只 A 股。54 条日表报价中，53 条可与正成交量的第二份日线精确对上。缺口为 7 月 3 日原水 CTP1（580994），腾讯没有当日行，CSMAR 的原水 600649 同日成交量亦为零。该份报表上的价格保留为单源记录。[两日覆盖](../../china_warrant_coverage.csv)
- 一项覆盖 2007-01-04 至 2009-10-16 的原始研究逐约列出 48 份权证、41 个不同标的及其交易起止日。用交易期首尾重叠计数，期间同一时点的上限为 26 份权证、21 个不同标的；只计认购则为 20 个不同标的。停牌会进一步限制可交易数量。这组最大值仅适用于作者的样本期间。[论文表 1、逐约交易期](https://www.anderson.ucla.edu/documents/areas/fac/finance/warrant_main.pdf)
- 将该合约表内仍存续的交易期与本库三份早年深市固定名册按代码相交。2010-03-01、2010-09-01、2011-03-01 开始的各十日窗，分别查到 4、2、1 个权证标的，均为沪市股票。原三份名册各 50 股、哈希均重验，交集均为 **0/50**。2010 年 3 月 12 日的同期行情版也列明当时四只权证；深市中兴 ZXC1 的末次交易为 2 月 5 日。[原名册汇总](../../china_early_clock_books.csv) · [重核交集](../../china_warrant_early_overlap.csv) · [同期行情版](https://epaper.stcn.com/paper/zqsb/page/1/2010-03-13/A019/86351268410525353.pdf) · [中兴发行人公告](https://www.zte.com.cn/content/dam/zte-site/investorrelations/cn_announcement/2dd0a868856fb6fef34a566b763d79df.pdf)
- 分离交易可转债认股权证有不同的法律交付。例如长虹 CWB1（580027）2009 年上市时每份可认购一股新发 A 股，2011 年 8 月行权后公司实际增加 1,057,097,813 股。历史研究须按除权后的比例、融资和稀释、提前行权及是否有回售条款逐份定价。后来的上交所、深交所 ETF 期权品种也不能提供这 50 家发行人的单名成交价。[长虹上市公告](https://static.cninfo.com.cn/finalpage/2009-08-17/55982710.PDF) · [行权后股本登记](https://static.cninfo.com.cn/finalpage/2011-08-22/59850317.PDF) · [上交所品种公告](https://www.sse.com.cn/assortment/options/disclo/update/c/c_20260915_10832229.shtml) · [深交所期权品种](https://www.szse.cn/option/index/index.html)

## 数据访问与复核

2026-11-23 实查 WRDS PostgreSQL 的 CSMAR 关系目录，含历史 schema 和别名共 768 项，其中 411 项同时有 schema 使用权和 SELECT。权证/衍生品名称搜索只命中三处同名的 `fund_ptf_warrant`；可用表的实读字段是基金、报告期、权证持仓数量及公允价值。按两日 27 个权证代码实际查询 `csmar_trade.trdnew_dalyr` 为零行，22 个正股代码返回 44 行。这是本账户的可见范围。独立的国内 CSMAR 产品目录列有“中国权证市场研究数据库”，若需全量，可向馆方申请该模块，先以 580000、580001 及上述两日对账，再扩展至退市合约。[WRDS CSMAR 产品说明](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/china-stock-market-accounting-research-csmar/) · [电子科大数据库目录第 8 项](https://jgsy.uestc.edu.cn/info/1031/1165.htm)

在本目录运行 `python -m china_market_data.china_warrant_source --fetch --early` 可抓取缺少的源并验证已存三份私有名册。去掉 `--fetch` 即按源 URL/SQL 和 SHA-256 校验缓存，离线重算。去掉 `--early` 可独立核对两日市场和 2007–09 交易期。原始公告、网页、WRDS 数据和逐合约交叉核对均留在 Git 忽略的 `outputs/data_validation_20261123/china_warrant_audit/signed/`。新结果没有策略损益。
