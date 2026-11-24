# 其他 A 股期权的历史数据覆盖

## WRDS 日行情下载核查

2026 年 11 月 23 日登录 WRDS，从机构订阅页和供应商查询目录核对沪深交易所 ETF 期权及中金所股指期权。账号可查询 CSMAR 的交易、基金等模块。站内变量检索 `China ETF options` 返回三个基金投资收益、资产或配置字段；这些字段缺少合约代码、行权价、到期日和逐日合约价格。OptionMetrics 的正式订阅为 IvyDB US。LSEG Datastream 开放股票和期货等模块，其 WRDS 目录没有列出中国期权合约日价；Cboe 日终合约查询表显示无访问权限。Wind A Shares 未勾选订阅，WRDS 产品页列出的是 A 股股票日价和财务表。[WRDS 订阅页](https://wrds-www.wharton.upenn.edu/users/products/) · [CSMAR 查询目录](https://wrds-www.wharton.upenn.edu/pages/get-data/csmar/) · [OptionMetrics 查询目录](https://wrds-www.wharton.upenn.edu/pages/get-data/optionmetrics/) · [Datastream 查询目录](https://wrds-www.wharton.upenn.edu/pages/get-data/lseg/datastream/)

在本次账号可见范围内没有找到符合要求的日行情表，WRDS 新增下载为 0 条。下文的合约价格和风险指标沿用所列的交易所或供应商来源。

## 交易所及供应商日行情

2026 年 2 月 3 日至 11 月 16 日，沿用原 50 股研究离散的 15 个估值日。原回测用沪深 300 股指期权和创业板 ETF 期权做过隐波重估。这次逐品种清点，确认原始日表覆盖更广，并补取了上交所 ETF 期权风险指标。[原估值研究](../hedging_20261123/results/china/china_etf_iv_results.md) · [逐日计数与源摘要](coverage.csv)

| 来源和频率 | 核实的标的 | 能确认的字段与范围 |
|---|---|---|
| 中金所逐合约日表，原有缓存 | 上证 50（HO）、沪深 300（IO）、中证 1000（MO） | 15 天分别有 2,614、3,664、4,382 条合约日记录。其中收盘、结算及成交量同时为正的分别有 2,306、3,432、4,236 条。 |
| 上交所逐合约日终风险表，本次下载 | 上证 50ETF（510050）、沪深 300ETF（510300）、中证 500ETF（510500）、两只科创 50ETF（588000、588080） | 五只基金均覆盖 15 天，有交易所 Delta 等风险指标及隐含波动率字段。零隐波单列在正值计数之外。 |
| 深交所逐合约日终风险表，原有缓存 | 深证 100ETF（159901）、创业板 ETF（159915）、沪深 300ETF（159919）、中证 500ETF（159922） | 四只基金均覆盖 15 天，风险表有合约编码、认购认沽、行权价标识和五项 Greeks。价格另取逐合约日线。 |

11 月 16 日另查八份 12 月标准认购合约，八份都有当日开高低收和正成交量。深圳三个新增品种取深交所历史 K 线，上海五个品种用交易所合约编码匹配新浪日线。该项仅验证抽中的八份合约。15 天的风险表、单日抽查及全天候双边报价是不同的覆盖范围。[合约清单与原始响应摘要](price_samples.csv) · [上交所风险指标](https://www.sse.com.cn/assortment/options/risk/) · [深交所行情](https://www.szse.cn/option/quotation/delay/marketprice/index.html)

消费 ETF（159928）、信息技术 ETF（159939）在原实验中交易的是基金份额。这两只基金均未出现在上述 15 天的沪深 ETF 期权风险表中。此前项目还核过宝钢、武钢 2006 年的备兑认购权证。现有资料仍缺现代 50 股组合逐股、同期、同条款的场外期权报价、权利金和成交回执。协会挂钩标的名单可核对证券范围，验证成交仍需交易商的带时间报价与合约记录。本次清点未计算新的策略收益。[行业 ETF 实验](../../docs/最终报告_临界点与ETF.md) · [历史单名权证和 WRDS 权限核查](../hedging_20261123/results/china/china_warrant_source.md) · [证券业协会挂钩标的公告](https://www.sac.net.cn/tzg/202512/t20251231_77376.html)
