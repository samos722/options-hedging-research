# 美股固定期权的 15:45 来源核验

**2025 年的原固定账只能用已获授权的股票 15:45 行情和期权日终 Greeks 校准。** 在另一份有确切盘中时标的 Cboe 公开文件中，2023-08-25 有 26 份符合事先条件的 TSLA call。在同一股票、同一下午，线性 delta–gamma 的平均绝对误差为 0.000652，昨收、两种有界曲线分别为 0.078758、0.002782、0.002521。

## TSLA 单日同时钟校准登记

在读取信号误差前登记。Cboe 公开的 2023-08-25 Option EOD Summary 示例含 TSLA 的 15:45 股票及期权报价、模型 delta 和 gamma。两个发布版本中只用不带指数授权字段的原文件。已检查日期、产品字段、证券、交付标记及标的报价是否唯一。该日位于原 2023 年 8 月十日窗之后，TSLA 也未入当月固定 100 股账。这是单股单日的信号校准，研究单位为不同到期日与执行价的合约，共享同一标的路径。数据发布时间与盘口可被观察的时刻分别记录。[Cboe 产品](https://datashop.cboe.com/option-eod-summary) [原四信号定义](protocols/us/us_delta_signal_protocol.md)

主样本从 8 月 24 日已存续的标准 TSLA 美式个股 call 确定。8 月 25 日至到期日的自然日差取 30 至 60（含端点），8 月 24 日 OptionMetrics 的 delta 取 0.30 至 0.70（含端点）。核对股票代码、点时 CUSIP、OSI 股票根／到期日／权利／执行价、标准交付及每张 100 股，并列出两源未匹配数。以 8 月 24 日有效 gamma、股票原收盘和 8 月 25 日 15:45 的股票中价作为输入。股票中价优先取截至该时刻符合原新鲜度与状态核验的 TAQ，逐价对照 Cboe 同时点的标的双边。若 TAQ 缺失，单列 Cboe 同时点且唯一、正数、未交叉的股票双边；若两者不同，分别报告结果。新数据中出现不同交付条款时保留原分母并标明缺口。Cboe 当日期权标签要求有效、正买价、未交叉、双边挂牌数量均正，且供应商模型 delta 有限并落在 [0,1]；该条件仅用于打分，列明因此不能评分的合约数。文件未给逐次期权报价年龄。

沿用 stale、linear、bounded、bounded_clock 四信号，分别报告同一合约集合上相对 Cboe 15:45 模型 delta 的平均绝对误差、均方根误差、带符号平均误差和最大绝对误差，每份合约等权。钟表版本按到期日 16:00 美东计算，8 月 25 日 15:45 的剩余时间比当日收盘多 15 分钟。四信号均不使用当日 16:00 股票价格或当期期权价格与 Greeks。主交集为零才另行列出各到期期限的覆盖。该场景不计入组合回放、样本窗数或 ES。[四信号实现](us_market_data/us_delta_signal.py)

## 2025 年固定账的实际读取权限

**截至 2026-11-23，当前 WRDS 身份可读取该批合约的日终期权记录和 15:45 股票 NBBO；本次在已核授权与项目缓存中取得的同合约 2025 年 15:45 期权双边或带此钟点的 Greeks 均为零。** 对 1 月 2 日、7 月 14 日建立的 100 股账，分别以 optionid 升序取三份原合约，回读建账日和次一交易日。6 份合约、12 个真实合约日的到期日、千分美元执行价、标准交付和方向逐项核平；bid、ask、delta、gamma 共 48 格逐值复现本地日终记录。[WRDS OptionMetrics 产品目录](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/optionmetrics/) [OptionMetrics 日终产品](https://optionmetrics.com/data-products/)

| 实查来源 | 权限和覆盖 | 对 15:45 的含义 |
|---|---|---|
| OptionMetrics `optionm_all.opprcd2025` | 物理表可读。原合约及标的日表覆盖 2025-01-02 至 08-29，26 个期权字段只有交易日、到期日等日期，没有盘中时刻。 | 给出日终报价、模型 delta 和 gamma，可用作报单后的终点评分。 |
| Cboe Hanweck 完整表 | 对 `cboe_eod.optprice_2025`、`ivlisted_2025` 及两张 `cboe` 下的同名视图分别发出只读单行请求，四次均为 SQLSTATE 42501，指向 `cboe_eod` schema。视图显示 USAGE、SELECT 均可，实际读数据时仍被拒。物理表字段标注 Pricing Date、Valuation Date。 | WRDS 将此项列为日终产品。Cboe DataShop 的双截面产品另有字段和授权。 |
| Cboe 可读资料 | `cboe_all.cboe` 包含 VIX 等指数日数据。股票期权样本 `cboe_sample.optprice` 与 `ivlisted` 各有 75,126 行，日期全在 2023-12，2025 为零。 | 只能校验下述 2023 年日终样本。 |
| 美国 TAQ 与其他目录 | 实际读成功 `taqm_2025.complete_nbbo_20250103`。全库按期权限字段、执行价和可识别时刻联查，命中欧洲 OptionMetrics、其别名和试用样本。`optionm.tick_option_price_2023` 实读指向受限欧洲 schema；PHLX 的有时钟交易表截止 1997 年。项目缓存含股票/ETF TAQ、CRSP 和日终期权。 | NYSE 将现用 TAQ 定义为 CTA／UTP 股票合并行情。要匹配美股个股期权，应使用带期权身份的切片或 OPRA。 |

OptionMetrics 的独立 IvyDB US Intraday 产品自 2018 年起有 10:00、14:00、15:45 切片，含期权双边、波动和 Greeks，官方说明 FTP 每夜更新。Cboe DataShop 的 Option EOD Summary 含 15:45 美东和收市两个切片，15:45 的 Greeks 属于可选计算字段，文件按日交付。两种历史产品所记市场时刻与文件送达研究者的时刻有别。Cboe FAQ 还明确早收市日“1545”栏记的是 12:45 ET。已取得的 Cboe 公开区间示例覆盖 2022-02-02、2023-09-21，其中 15:45 切片数为零；公开 EOD 示例实际日期为 2023-08-25。[OptionMetrics 盘中规格](https://optionmetrics.com/wp-content/uploads/2025/07/OM_IvyDB-US_Intraday_Flyer_WEB.pdf) [Cboe EOD 数据字段](https://datashop.cboe.com/option-eod-summary) [Cboe FAQ](https://datashop.cboe.com/faqs) [NYSE TAQ 产品](https://www.nyse.com/data-products/catalog/daily-taq) [WRDS Cboe 目录](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/cboe-chicago-board-options-exchange/)

## TSLA 的 15:45 同时钟结果

8 月 25 日的 Cboe 示例共有 2,119 份 TSLA call，期限 30–60 日的有 242 份。8 月 24 日 OptionMetrics 有 2,103 份标准 TSLA call，其中 226 份在期限档。前一日 delta 再筛出 26 份，全部与 Cboe 同日标准根、到期日、权利和执行价唯一匹配。期限档其余 16 份 Cboe 记录在上一交易日的标准合约清单中缺行。26 份主样本分布于 35 日（7 份）、42 日（9 份）、56 日（10 份），盘口与目标 delta 完整，前日 gamma 均有效。OptionMetrics 标的参考表记录美式行权，合约乘数均为 100，特殊交割标志均为零。股票日收盘的两库核对、拆分因子以及两日股票身份均通过。[合约与逐列检查](us_market_data/us_intraday_option_source.py)

以美东 15:44:59.875487980 的股票 TAQ 为输入，报价距 15:45 为 0.124512020 秒，股票 bid、ask 分别和 Cboe 同钟标的两边相等。在登记的同一切片内比较四种信号与 Cboe 15:45 模型 delta，单位为每股期权 delta。带符号误差取模型预测减去 Cboe 标签。[汇总数据](us_intraday_option_source.csv)

| 信号 | 平均绝对误差 | 均方根误差 | 平均有符号误差 | 最大绝对误差 |
|---|---:|---:|---:|---:|
| 昨收 delta | 0.078758 | 0.079516 | −0.078758 | 0.097131 |
| 线性 delta–gamma | **0.000652** | 0.000916 | −0.000428 | 0.003251 |
| 有界曲线 | 0.002782 | 0.003454 | −0.002090 | 0.008309 |
| 有界曲线加时钟 | 0.002521 | 0.002872 | −0.002386 | 0.006642 |

同一官方压缩包还提供另一标签版本。26 份合约的股票和期权双边价、期权挂牌数量逐项一致，24 份模型 delta 有差，最大 0.0004。将另一个版本只用于核验标签，四种 MAE 依次为 0.078601、0.000613、0.002670、0.002380，排序相同。期权盘口来自市场报价，delta 来自供应商模型。26 份期权共享一条股价路径，只给出这个日期的横截面表现。[正式样本下载入口](https://datashop.cboe.com/option-eod-summary)

## 固定账可对照的两个日终结果

2023 年 12 月的 Hanweck 样本包含 10 只可与 CRSP 当日普通股通过 ticker 和 CUSIP 前八位共同核对的标的，涵盖当月全部 20 个交易日。7,308 份期权中，3,633 份为美式标准 100 股 call，另有 21 份 call 交付 84 股。原 12 月固定 100 股账中，XOM 的 2023-12-29 到期、执行价 104 美元 call 在两库的 OSI、CUSIP、到期、执行价、方向和交付均吻合；该合约位于后 50 只。OptionMetrics 短码里的执行价先换为 OSI 的八位千分美元，才做身份连接。12 月 1 至 15 日 11 个账本日都有两边报价和有效 Greeks，其中 5 天 bid 一致、6 天 ask 一致，跨供应商日终 delta 平均绝对差 0.005192，最大 0.020375。此处数据字段只认证日期。2024 年 1 月账的交易日期与该样本的交集为零。[WRDS Hanweck 产品](https://wrds-www.wharton.upenn.edu/pages/data-announcements/cboe-hanweck-options-dataunderlying-securities-for-all-major-exchanges-across-the-us/)

2025 年按实际可完整估值且满足前日 OI 10% 的固定窗口，逐合约比较 15:45 股票更新值与最终 OptionMetrics delta。50 股账有 11 窗，正常交易日 5,500 个预期合约日中 5,466 个有可用终点；包含缺报价时沿用原值，MAE 从昨收的 0.056941 降至 0.017710。100 股账有 7 窗，7,000 个预期中 6,964 个可比，对应 0.056114 和 0.016350。单列同时有有效盘中报价和前日 Greeks 的 5,317／6,790 个合约日，两账的线性误差分别为 0.016586／0.015322。这里的标签是同日最终供应商估计，因此还包含 15:45 之后的标的变化和供应商重估差异。两种规模及 TSLA 个例分别解释。[2025 固定日历与覆盖](us_long_2025_preclose_coverage.csv) [四信号与两钟拆分](us_market_data/us_delta_signal.py)
