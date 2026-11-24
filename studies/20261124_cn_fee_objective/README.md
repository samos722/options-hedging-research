# 14 · 每年保护尾部时的节费研究

[结论与逐组入选表](results.md) · [PDF 与十类附录](../../deliverables/14_cn_fee_objective.pdf) · [计算前登记](protocol.md) · [方法、数据和覆盖边界](scope.md)

每本卖出 50、60 或 100 只不同 A 股的一年期平值 call，每份名义 300 万元。先验收 2013–2025 每一起息年分别排序的最差 5% 净损益，合格者按全期每本实际模拟交易费用的节省金额排序。2025 年按实际 11 个月计算。

| 文件 | 用途 |
|---|---|
| [decisions.csv](decisions.csv) | 入选者、原 P&L 规则、纯费税目标、整月重抽和滚动 |
| [annual.csv](annual.csv) · [summary.csv](summary.csv) | 十类所有全期规则的金额、费用、尾部和排名条件 |
| [rolling.csv](rolling.csv) · [bootstrap_annual.csv](bootstrap_annual.csv) | 只用已结清年度选规则；每年整月重抽的尾差分布 |
| [fund_sources.csv](fund_sources.csv) · [fund_coverage.csv](fund_coverage.csv) | ETF 日线清单、校验值、可用月和缺月 |
| [fund_annual.csv](fund_annual.csv) · [fund_summary.csv](fund_summary.csv) | 每个实际 ETF、适用组合及设置在同一批可用账上与每日比较 |
| [archived_etf_tables.csv](archived_etf_tables.csv) · [legacy_catalog.csv](legacy_catalog.csv) | 原档案的 ETF 对照；较早研究的指标字段和文件名索引 |

## 复算

在 Git 根目录使用项目 Python 3.12。标准库可执行 `python studies/20261124_cn_fee_objective/verify.py`。含行情和账本的桌面项目可执行以下命令；以下以研究目录为工作目录，使用已激活的项目环境。大缓存位于 `outputs/20261124_cn_fee_objective/`。多进程运行实际 ETF 时，以 `--parts 3 --part 0`、`1`、`2` 分别运行三个互斥的月份分片，或用默认的单进程入口。

```text
python fund_sources.py
python paths.py stock
python paths.py book
python sleeves.py
python archived.py
python calendar_grid.py
python historical.py branch
python historical.py overlay
python funds.py
python score_fees.py --check
python fund_scores.py --check
python verify.py --books
python legacy_catalog.py
python publish.py
```

去掉两个评分命令的 `--check` 可重新生成表格。股票路径、组合成员及 2025 年补录行情沿用 08–11 号数据。同名规则的逐本费用和净损益、10 号完整年度表及 11 号触发器年度表都与入库值核对。独立核验用完整排序重算入选、旧规及纯费税入选的逐年尾均。每页附录对应一类组合，表格可在 PDF 中放大或按规则名搜索。
