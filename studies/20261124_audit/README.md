# 全仓库核查 · 2026-11-24

对 2026-11-23 一天内生成的全部研究做独立复算和方法检查，重点是 A 股年度报告为什么比每日对冲多出约 100 bp。结论和逐项问题见[核查结果](results.md)。修正后的 A 股报告见[十类组合结果](../20261123_cn_book_risk/results.md)和 [PDF](../../deliverables/04_cn_annual_portfolios.pdf)。

## 复算

在仓库根目录建好 `.venv`（见 [Windows 说明](../../maintenance/WINDOWS.md)）后，在本目录运行。四个脚本都只读研究输入。

| 脚本 | 回答什么 | 需要的本地数据 | 输出 |
|---|---|---|---|
| `shuffle_test.py` | 周末固定带的净增是否来自行情的序列相关 | `outputs/20261123_cn_portfolio_recommendations/months/` | [打乱检验](shuffle_test.csv)、[自相关](autocorrelation.csv) |
| `input_checks.py` | 波动率、成交额、价格、涨跌停标记有没有用到未来数据；股票池含不含退市股 | 同上，另需 `data*/stocks*/` 原始行情 | 终端输出 |
| `us_main_table.py` | 美股交接主表能否从逐窗账复算，结论靠哪些窗口 | 本地 Git 标签 `pre-prune-20261124` 中的逐窗账 | 终端输出 |
| `legacy_imports.py` | `src/` 和 `report/` 的旧脚本缺哪些模块 | 本地 Git 标签 `pre-prune-20261124` 的源码快照 | [缺失模块清单](legacy_missing_modules.csv) |

配对口径的诊断放在被核查的研究里：[paired_tail.py](../20261123_cn_book_risk/paired_tail.py) 读逐本缓存，写出[逐规则逐段结果](../20261123_cn_book_risk/paired_tail.csv)，PDF 生成器随后读取它。

打乱检验抽取 2013–2024 年每年 2、6、10 月共 36 个起息月，逐合约回放每日对冲与周末 0.05 固定带。合约等权的均值对应随机组合的每本均值。
