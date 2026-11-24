# 2019 美股固定期权簿的 15:45 数据来源

这批窗口的前收盘策略以前已研究。本次取得的是原 2019 高成交额、档内较大市值固定期权簿的真实股票和 ETF 盘中盘口。数据层只核身份、时点、合约、容量和报价覆盖。[来源登记](protocols/us/us_tail_fee_source_2019_protocol.md) · [原资格与容量](us_long_2019_capacity.csv)

**25 个起点全部取得并独立验证 15:45 快照。严格来源可用 50 股 23 本、100 股 17 本；加入经核的特别股息与收盘禁单后分别为 25 本、19 本。** 在 247 个正常决策日，50／100 两规模去重后要求 24,194 个股票及 ETF 盘口，有 23,824 个合格（98.47%）。其中股票 23,330／23,700，SPY、QQQ 共 494／494。370 个不可用格中，340 个无法证实身份，余 30 个映射通过但未获符合全部条件的最新报价。合格报价中 366 个依严格当日主表、在历史链接缺报时通过，最大盘口年龄 58.1025 秒。[逐簿覆盖及原因](us_tail_fee_source_2019_coverage.csv) · [25 个签名快照](us_tail_fee_source_2019_snapshots.csv)

| 规模 | 原名册及张数可形成 | 严格可估 | 补充可估 | 补充可估簿有完整 120 日历史 | 正常日逐股线性更新／预期格 | 正常日沿用已有 delta | 半日逐股前收盘后备 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 25 | 23 | 25 | 20 | 12,133／12,350 | 217 | 150 |
| 100 | 23 | 17 | 19 | 14 | 18,437／18,700 | 263 | 300 |

表中更新和后备按各规模补充可估簿计数。两规模在同一窗口共用标的和 ETF，因此这些格数不能相加当作独立观察。另有 5／5 个可估簿未满 120 日历史，数据仍可用于原机制允许的回退。[逐簿时钟与历史](us_tail_fee_source_2019_coverage.csv)

## 时间和身份

CRSP 交易日历与 SPY 的实有成交日逐日相同。每隔十个交易日取一期，首期开仓 01-02，最后一期开仓 12-13、估值 12-30。每个窗口有 11 个收盘和 10 个报单日。起点收盘建立原有仓位，盘中代理从下一个交易日开始。07-03、11-29、12-24 股票市场下午 1 点收市，分别落在 06-25、11-14、12-13 开仓窗。三天按原规则用前收盘 delta，全部 25 期共有 247 个正常 15:45 决策日。11-29 也是下一窗的期初，第一次盘中决策在 12-02。[NYSE／ICE 官方日历](https://ir.theice.com/press/news-details/2018/NYSE-Group-Announces-2019-2020-and-2021-Holiday-and-Early-Closings-Calendar/default.aspx)

每个起点使用当时的固定发行人和上市 call。初始 500 万美元目标、整张及上限逐窗与原资格结果核对。上限是前一交易日同一 optionid、标的、到期、执行价、标准 call 的未平仓量 10%；01-02 单独核到 2018-12-31 的 OptionMetrics 2018 表。120 个历史交易日观察截止建仓收盘。日常报单时，合格 SIP 报价的最晚时刻为美东 15:45:00.000000000，最早 15:44:00。若同刻存在冲突状态、身份有歧义、盘口不合格或过时，则按原规则沿用早先已知 delta。可更新时，只用前一收盘 delta、gamma、真实未复权收盘及当天股票中间价。SPY、QQQ 的盘口独立记录；各表将正常日和半日回退分开。[TAQ 采集](us_market_data/us_long_preclose.py) · [独立状态复核](us_market_data/us_style_checks.py) · [本年数据接口](us_risk/us_tail_fee_source_2019.py)

## 已核公司行动与其他缺口

| 起点／规模 | 原因与可用证据 |
|---|---|
| 02-14、10-17／100 | 原资格池无法在每个固定分档抽足 100 名，50 股簿可以形成。 |
| 05-13／100 | VFC 调整后每张交付 100 股 VFC、14 股 Kontoor Brands 及约 0.285714 股 KTB 的现金替代。原固定行情面板没有 KTB，股票权利的实付零股现金也未核定。[OCC 44996](https://www.miaxglobal.com/sites/default/files/alert-files/VFC_Distribution_44996.pdf) |
| 08-07／50、100 | 08-12 的 15／33 个倒挂盘口在独立 TAQ 的最后状态中逐边等于 CRSP 倒挂原值，最新状态唯一、条件合格，距 16:00 为 0.0079–2.2749 秒。两套股票数的对应资产均以跨库已核收盘估值、当日拒单。50 股簿得以完整估值。100 股簿另外有 BAH、ED 的 CRSP 与 OptionMetrics 收盘分别相差 $0.23、$0.74，超过一美分上限。[盘后源核对口径](protocols/us/us_tail_fee_source_2019_close_protocol.md) |
| 08-21／50、100 | ORI 的同一 09-20 call 于 09-05 从 K22.50 调为 K21.50，仍交付 100 股。OCC 于 08-28 公布，晚于建仓但早于生效。单独复核的期权参照只减特别现金 $1，另有普通股息 $0.20；两者实收日均为 09-16，在该窗末之后。[OCC 45564](https://www.miaxglobal.com/sites/default/files/alert-files/ORI_Dividend_45564.pdf) |
| 09-05／100 | TSS 于 09-18 并入 Global Payments，每旧股对应 0.8101 股 GPN。原股票收盘终止，原合约呈非标准交付，固定面板没有 GPN。CRSP 分配记录中的证券对价不能当作当日可用现金。[Global Payments SEC 年报](https://www.sec.gov/Archives/edgar/data/1123360/000112336022000007/gpn-20211231.htm) |
| 11-29／100 | STI 于 12-09 转成 TFC1，合约交付包括 129 股 Truist 和零股现金。原固定面板没有后继 TFC 的实时股票与零股付款路径。[OCC 46117](https://www.miaxglobal.com/sites/default/files/alert-files/STI_Merger_46117.pdf) |
| 12-13／100 | PCAR 的原同一 2020-01-17 call 于 12-19 从 K82.50 变为 K80.20，交付仍为 100 股。OCC 12-12 公布特别股息 $2.30，CRSP 付款日为 2020-01-08，不能计为 2019 年窗内现金。[OCC 46150](https://www.miaxglobal.com/sites/default/files/alert-files/PCAR_Distribution_46150.pdf) |

## 使用方法

`us_long_validation.load(start,n,"preclose")` 返回未修复的原固定簿。严格检查签名、满额资格、与原收盘状态后，可调用 `us_tail_fee_source_2019.load_book(start,n,supplemental=False)` 取得 `z, listing, lots, status`，其中 lots 已按前日 OI 分配；仅 `status=="complete"` 通过该口径的数据条件。历史短缺另由 `z.history_complete` 反映。独立来源补充使用 `supplemental=True`。其中特殊股息的美元 `z.strike_path` 在生效日前保留原执行价，生效日线性代理以扣除特别金额后的昨日股价作参照；普通股息保留原口径。未签名日期读取会提示缺少该日期签名。完整授权逐行行情、时间戳和数据库查询留在本机忽略缓存。
