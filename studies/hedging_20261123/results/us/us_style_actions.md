# 已核对的公司行动与不可成交报价

主样本沿用固定执行价规则。单列追加回放使用 `us_style_data.load_reconciled(start,n,adv_band,cap_band)`。先检查 `reconciled_ready`。初始固定书、逐日 OptionMetrics 合约、乘数、交割量、执行价、CRSP 除息／支付日和现金金额逐格核对。所有获准的期权调整均为每份仍交割 100 股的特殊现金股息，执行价按公告金额调低。普通股息作为另行登记的股票现金权利。下表列出全部匹配到这类变动的冻结组。

| 证券 | 生效日 | 付款日 | 每股特殊股息 / 执行价调低额，美元 | OCC 原始通知 |
|---|---|---|---:|---|
| SIRI | 2022-02-10 | 2022-02-25 | 0.25 | [50019](https://www.miaxglobal.com/sites/default/files/alert-files/SIRI_Distribution_50019.pdf) |
| APAM | 2022-02-11 | 2022-02-28 | 0.72 | [50011](https://www.miaxglobal.com/sites/default/files/alert-files/APAM_Distribution_50011.pdf) |
| SIGA | 2022-05-16 | 2022-06-02 | 0.45 | [50376](https://www.miaxglobal.com/sites/default/files/alert-files/SIGA_Dividend_50376.pdf) |
| DK | 2022-07-11 | 2022-07-20 | 0.20 | [50645](https://www.miaxglobal.com/sites/default/files/alert-files/DK_Distribution_50645.pdf) |
| EOG | 2022-09-14 | 2022-09-29 | 1.50 | [50835](https://www.miaxglobal.com/sites/default/files/alert-files/EOG_Dividend_50835.pdf) |
| CVI | 2022-11-10 | 2022-11-21 | 1.00 | [51281](https://www.miaxglobal.com/sites/default/files/alert-files/CVI_Distribution_51281.pdf) |
| AMR | 2022-12-14 | 2023-01-03 | 5.00 | [51351](https://www.miaxglobal.com/sites/default/files/alert-files/AMR_Distribution_51351.pdf) |

`strike_path` 是 11×n、美元/股的逐日报告执行价，缺行保留 NaN。盘中 delta 代理的原式为昨收 delta + 昨收 gamma ×（15:45 股票中价 − 昨收股票价），限制在 [0,1]。包括 SIRI 与 EOG 的除息当日，严格与追加接口使用同一信号。股票除息和执行价同时下调，原式只把股价波动作为更新项，未单独校正执行价变化。与真实盘中期权 delta 可能有偏差。

2022-02-03 SPY 的当日 CUSIP、ETF 类别及交易代码匹配后，TAQ 最后一条 15:59:59.993852160 美东 NBBO 与 CRSP 收盘双边逐价一致，均交叉。报价为唯一常规状态且双边数量为正。`tradeable=False` 表示该收盘禁止成交。持仓的估值取 CRSP 官方收盘，已和当日同 CUSIP 唯一 OptionMetrics 标的收盘核对。因当日交叉而不能观察有效价差时，`half_forecast` 保存截至该日最后一个有效收盘相对半价差。`tradeable`、`crossed_marks` 和 `half_forecast` 为 11×(n+2) 面板，最后两列依次为 SPY、QQQ，`crossed_marks` 仅在经验证的禁成交格有估值。历史不足 120 日的可算窗口标记 `fallback_daily`。无证据填补中间期权记录、换股交割和盘中拆股的窗口保留质量缺口。
