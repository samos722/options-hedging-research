# 2024 年美国个股期权、股票与基金数据登记

2026-11-23 10:49 UTC，计算本轮收益前登记。锁定 2024 年每个月 CRSP 市场日历首个交易日，随后十个交易日收盘。六月为开发窗，其余十一个月份此前未用于本研究的策略选择。沿用美国先导的当日公司和合约筛选、发行人唯一化、同一种子、嵌套 50/100 固定名单。候选不足或中间缺失时保留原账本记录。期权执行价、到期日、乘数、标的及标准系列必须全程一致，缺合约／买卖报价、股票交易条件失效、股票股份调整、分配核对失败时整本标记。中途供应商 delta 缺报的原始值保留，昨日信号仅可使用截至昨收的最近有效 delta。本数据层不计算策略盈亏。

SPY 和 QQQ 以建账日 CRSP 标识核对，按 PERMNO 跟踪整个窗口，取得与股票相同的实际收盘买卖价、收盘价、股数成交量、名义成交金额和现金分配。120 个 CRSP 市场交易日的日总收益率以小数表示，最后一天为建账日，供该日收盘后确定后续委托。不把持有期回报拼入估计窗。历史收益的原始缺格和窗口标记保留。成交额优先供应商实际美元额。若仅有成交股数及收盘价，则标明成交额估计口径。股息按除息日记录每股权利，并附 CRSP 实际美元付款日。建账前已取得的股息权利不作新持仓收入。所有行情是当前 WRDS 历史资料版本。

尾盘代理沿用六月冻结的当日 CUSIP、ticker、股类匹配与 15:45 最新完整 NBBO 的时间、价量及新鲜度规则。TAQ 信号只使用此前已知的收盘 Greeks 与当日截止时点的股票报价。实时 delta 缺报时回落至截至昨收的原信号，并单列使用情况。提前收市日没有可在 15:45 前形成并尚可于当日收盘执行的 15:45 信号，保留昨收口径。成交深度及真实盘中期权 Greeks 缺少直接观测。优先保证全部月份前收盘信号、历史及两只 ETF 校验。任何尚未取得 TAQ 的窗口均明确标识。

## 数据接口与时点

在研究目录导入 `from us_joint_data import starts, load`。调用 `starts()` 返回十二个 ISO 日期字符串，`load(start, 50)` 或 `load(start, 100)` 使用原固定名单。每个月至少有 100 个符合初始条件的发行人。两种规模共享同一抽样顺序，所有价格、收益率、Greeks、可用性掩码均为 pandas 对象。持有期面板列按名单 PERMNO 排列。`funds` 的顺序是 SPY、QQQ。

| 对象字段 | 维度 | 单位、时点 |
|---|---|---|
| `dates`, `regular_session` | 11 | 日期自建账收盘起。正常时长交易日为 True。7 月 3 日于 13:00 美东提前收市 |
| `names`, `tickers`, `optionid`, `strike`, `expiry` | n | 原名单、股票代码、固定期权标识、美元/股执行价、实际到期日 |
| `stock_bid`, `stock_ask`, `stock_mid`, `stock_close`, `om_stock_close` | 11×n | 美元/股。前四项为 CRSP，最后一项是 OptionMetrics 独立收盘价 |
| `option_bid`, `option_ask`, `delta`, `gamma`, `iv` | 11×n | 期权美元/股，乘数 100。供应商收盘 delta、每美元 gamma，年化隐含波动率小数。原始缺格保留 |
| `etf_bid`, `etf_ask`, `etf_mid`, `etf_close` | 11×2 | 美元/股，SPY 与 QQQ |
| `stock_volume`, `etf_volume`, `stock_dollar_volume`, `etf_dollar_volume` | 11×n 或 11×2 | 交易股数和美元。美元量取 CRSP DlyPrcVol，计算口径为日价格乘以股数。当日收盘额只可供后续委托使用 |
| `history_returns`, `history_dollar_volume`, `history_counts` | 120×(n+2)。各列计数 | 原始 CRSP 总回报小数、美元成交额估计。历史面板最后一天为建账日。只有前价格日等于上一市场交易日的有限收益进入 120 日面板 |
| `signal_lag`, `signal_preclose`, `preclose_used` | 11×n | 行 k 对应第 k 日要交易的目标 delta。首行是共同开账 delta。对 k>0，滞后口径只使用前一收盘时已知的最近有效 delta。尾盘口径用 15:45 股票报价及前一收盘有效 delta/gamma，限制在 [0,1]。遇缺或半日市回到滞后口径，掩码为 False |
| `stock_preclose_mid`, `etf_preclose_mid` | 11×n、11×2 | 实际合格 15:45 NBBO 的美元每股中间价。建账日共同初始库存无盘中信号，该行为空。缺报为 NaN。使用昨收中间价作委托估计时应记为回退 |
| `stock_div`, `etf_div`, `distributions` | 11×n、11×2 或事件表 | 前两项为每股除息应收美元。事件表给出 `asset`、`ex_date`、`pay_date`、`amount`、类型、支付币种。asset 为整数 PERMNO 或字符串基金代号 |
| `status`, `market_status`, `history_complete`, `preclose_ready`, `etf_preclose_ready` | 单窗 | `complete` 表示预定固定书及历史可核算。`market_status` 仅检查市场行情与现金分配。TAQ 批次完成单列，逐行是否真正使用看 `preclose_used` |

15:45 申报时点估价与日终成交估价须独立取数。当前日期收盘价差、成交量、期权报价、Greeks 与 IV 在 15:45 申报时尚不可见。对 15:45 代理的开发窗核验同时比对了旧 TAQ 每股逐日的选中记录，包含 SIP 时刻、纳秒余数、两边价量、状态及并列数量。美元成交额与半日市来源见 [CRSP 数据字典](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf)及 [NYSE 2024 年交易日历](https://ir.theice.com/press/news-details/2023/NYSE-Group-Announces-2024-2025-and-2026-Holiday-and-Early-Closings-Calendar/default.aspx)。
