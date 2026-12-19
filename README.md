# 少调仓对冲研究 · 从个股 Call 到组合与雪球

**卖出期权以后，哪些仓位可以等，哪些风险需要整本一起管？** 这项研究把少调仓相对每日 Delta 对冲的净改善拆成节费、股票持仓损益差和融资差，再查最差一批账会损失多少。十组 Call 的历史账支持把周三和每周最后一个交易日作为关键对照。按行业定制间隔的额外价值仍缺证据。

[研究脉络与答辩复核](evidence/review.md) · [75 个目录逐项导读](evidence/studies.md) · [答辩 PPT](deliverables/defense_call_snowball_1205.pptx) · [数据下载](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) · [数据字典与复算](evidence/README.md)

## 直接看数据

| 想核对什么 | 从哪里开始 |
|---|---|
| 答辩中每组 Call 和雪球的收益、节费和最差年份 | [PPT 第 17、32 页的 20 行原表转录](evidence/defense.csv) |
| 哪些规则能经受逐年检验 | [28 项汇总](evidence/summary.csv) · [十组全期 280 行](evidence/full.csv) · [逐年 3,640 行](evidence/annual.csv) · [逐月 43,120 行](evidence/monthly.csv) |
| 原始输入是否可靠 | [963 只股票年度核对](evidence/years.csv) · [逐股逐年](evidence/stock_years.csv) · [000998 修正记录](evidence/panel_fix.md) |
| 哪笔交易造成了差额 | [27 号逐股案例](studies/20261125_cn_book_cases/results.md) · [43 号持仓差分解](studies/20261125_cn_reversal_split/results.md) · [现金账复核范围](evidence/checks.md) |
| 找代码、报告、原始文件 | [研究索引](studies/README.md) · [报告目录](deliverables/README.md) · [历代版本与文献](evidence/library.md) · [附件内文件清单](evidence/files.csv) |

## 哪个取舍最重要

以 14:30 信号、收盘交易的 Call 账为例，十组等权，单位为整本名义金额的 bp。全部差值相对每日逐股 Delta。通过次数按十组、13 个起息年分别计数。

| 策略 | 平均净增 | 其中节费 | 同账差额最差 5% 的均值 | 年度双过 |
|---|---:|---:|---:|---:|
| C1 每周末全回 Delta | +83.21 | 12.03 | −55.38 | 114/130 |
| C2 周三和周末全回 | +67.37 | 8.07 | −16.07 | 128/130 |
| D2 在 C2 上增加各组 7 至 11 个报价日的错峰排期 | +53.48 | 7.01 | −14.28 | 130/130 |
| 62 号统一 11 日错峰，另加周三和周末全回 | +55.90 | 7.18 | −15.57 | 130/130 |

从 C1 到 C2，多一次周三检查平均少赚 15.84 bp，但同账落后最重的 5% 平均少落后 39.31 bp。C2 仍有两次年度尾部未通过，分别是 2019 年可选消费 50 和 2024 年高成交额 100。统一 11 日也能全部通过，这是事后对照。重复使用历史样本限制了外推能力。

**答辩的交易时钟和条款有变化。** 上表只覆盖仓库中的 Call 现金账。答辩采用收盘信号和收盘成交，并调整了终止条款。雪球有研究材料和估值表，缺少与最终方案逐笔对应的成交账，不能据此声称复现了答辩结果。

## 项目怎样走到这里

1. [带教原话](docs/带教的话.md)和[方法要求](docs/研究方法与要求.md)记录了单合约阶段的风险约束、带宽和预测探索。清理前的日志与代码保存在 [pre-prune-20261124](https://github.com/samos722/options-hedging-research/tree/pre-prune-20261124)。
2. [组合目标](docs/GOAL.md)把问题转到整本账。先让策略和每日基准使用相同合约，再分别考察均值、各自尾部和同账亏差。[25 号修正](studies/20261125_cn_factor_fix/results.md)是核对跨版本差异的起点。
3. [40 号统一网格](studies/20261125_cn_factorial288/results.md)和[44 号因子比较](studies/20261125_cn_module96/results.md)给出早期菜单。此后研究转向收益来源、[方差比](studies/20261126_cn_variance_ratio/results.md)、[保护方式](studies/20261126_cn_tail_protection/results.md)和[检查日选择](studies/20261126_cn_check_weekday/results.md)。
4. 两个 61 号分别检验[直接全回 Delta](studies/20261126_cn_check_to_delta/results.md)与[按 Gamma 挑选名单](studies/20261126_cn_low_gamma_check/results.md)。[62 号](studies/20261126_cn_interval_placebo/results.md)进一步发现统一间隔也能达到逐年门槛。继续研究前请读[交接](HANDOFF.md)，命令 `research.py status` 仍显示 44 号阶段。
5. [答辩复核](evidence/review.md)把这些结果与雪球正负 Gamma 分日、周三额外保护逐项对照。下一步要固定时钟和条款，在交易量接近的条件下比较指定名单和随机名单。

---

## 原研究仓库说明与阶段性推荐

下文保留自 `75a0650`。其中“当前”指各阶段写作时点。行情和缓存在本私有仓库的 Releases 中单独保存，克隆代码后按[恢复步骤](evidence/README.md)取用。

**44 号当前十组推荐**用 25 号修正数据，分别把沪深 300 和本账等权篮子作为净 beta 因子。两套 96 格共 144 个不同候选，九组有规则通过全部 13 年门槛，原材料 50 沿用每日。高成交额 100 选沪深 300 限额（较每日 +27.36 bp），低波动 100 和工业 50 选账本限额（+22.25、+60.93 bp），其余六个通过组关闭限额。同设置的 480 对里，从账本换成沪深 300 后平均净增变化 −0.83 bp，相对每日的同账最差 5% 均值变化 −3.77 bp。[十组规则与尾部](studies/20261125_cn_module96/results.md) · [480 对归因](studies/20261125_cn_module96/beta_pairs.csv)

**42 号**在 24 条错峰规则上逐条对照每日整本 beta 限额开关。1.5% 触发、回到 0.75% 的 240 对比较全部减少全期平均净 P&L、同时改善周末尾均。工业 50 改为 10 日随机错峰、固定 0.05 到边并开限额，较每日多 46.69 bp；其余九组推荐与 41 号相同。[十组推荐、参数与成交案例](studies/20261125_cn_beta_limits/results.md) · [全部配对](studies/20261125_cn_beta_limits/pairs.csv)

**41 号十组推荐**采用 12 个周期与动作组合、两种初始错峰排班，周末按整手订单能减少的组合方差逐只重排。五组选随机，一组选高波动优先，四组沿用每日。固定周期和动作的 120 对中，高波动优先有 38 对多赚、57 对改善周末尾均。[十组同账比较](studies/20261125_cn_weekend_risk_half/results.md) · [全部配对](studies/20261125_cn_weekend_risk_half/pairs.csv)

**40 号记录上一轮 288 格统一网格。** 216 条正式候选与 72 条随机名单对照均已实跑。九组合格，原材料 50 沿用每日。信息技术 50 的最弱年度尾均仅领先 0.0042 bp。[十组样本内推荐](studies/20261125_cn_factorial288/results.md) · [PDF](deliverables/40_cn_factorial288.pdf) · [全部规则定义](studies/20261125_cn_factorial288/grid.csv)

**38 号保留原规则库的参数对照。** 332 个原 ID 对应 297 组已测参数、21 种交易结构。[去重参数表](studies/20261125_cn_rule_parameters/combinations.csv) · [排列组合与读表例子](studies/20261125_cn_rule_parameters/results.md)

**37 号原库筛选范围为 332 个纯股票设置（含每日基准）。** 已暂停 ETF，移出按代码名次、抽样前后或收益一阶自相关分配调仓待遇的设置。[有效规则清单](studies/20261125_cn_filtered_library/active.csv) · [计数与边界](studies/20261125_cn_filtered_library/results.md)

[信息技术 50 和原材料 50 的相关性名单同账检验](studies/20261125_cn_sector_corr/results.md)：信息技术 50 的 R20-468 单独保留观察，原材料 50 的 R20-462 不恢复。

**34 号记录上一轮精简纯股票推荐。** 原 497 个纯股票设置收至 7 个（含每日），十组实际使用 4 条。随机 50、随机 100 和低成交额 100 共用 15 日错峰加周末 WW；工业、原材料、可选消费回到每日。[十组规则与精简代价](studies/20261125_cn_simple_menu/results.md)

[31 号随机 100 纯股票推荐](deliverables/31_cn_random100_stock_only.pdf)选 R21-287，15 日错峰回 Delta，周末加查 WW。每本平均比每日多 65.82 bp，13 个起息年均过关。[选择与实际仓位](studies/20261125_cn_random100_stock_only/results.md)

[29 号随机 100 周末检查与错峰周期](studies/20261125_cn_random100_grid/results.md)比较 1–30 日的四种股票和 ETF 开关。13 日不加查 WW、周末做多创业板 ETF 在预设年度门槛内平均第一，比每日多 112.82 bp，同账亏差最深的 5% 平均落后 55.74 bp。两段节前后上涨贡献了 ETF 价格收益的 70.4%。[报告 PDF](deliverables/29_cn_random100_grid.pdf)

[28 号机制归因](studies/20261125_cn_mechanisms/results.md)核对 WW 到边和全回 Delta 的差别、错峰的成交与尾部作用、相关性选股的预测力，以及 ETF 的实际风险抵消。[打印版](deliverables/28_cn_mechanisms.pdf)

[27 号十组推荐表和逐股案例](studies/20261125_cn_book_cases/results.md)把每组的收益与风险追到具体账本。每组各有一个领先和一个落后案例，列出规则相对每日实际多持或少持的股数、调仓后的涨跌、持仓损益、节费与两种尾部。[可打印报告](deliverables/27_cn_book_cases.pdf)

26 号当时冻结的逐组方案见 [26 号十组交易说明](deliverables/26_cn_portfolio_picks.pdf)。每组固定一条可解释的候选，按修正面板核对年度均值和尾部，并列出节费、持仓差及整月重抽结果。[固定选择与依据](studies/20261125_cn_portfolio_picks/results.md)

23 号记录了十组当时的全库排名。每组比较全部 1,841 个设置，先筛 13 个起息年的平均净 PnL 和最差 5% 尾均，再按全期均值选择。随机 50、低成交额 100 分别比原规则每本多 29.84、69.00 万元，额外节费分别为 −16.51、+29.22 万元；其他八组沿用。[23 号报告与十组附录](deliverables/23_cn_full_library.pdf) · [新旧差额及复算](studies/20261124_cn_full_library/results.md)

22 号在 21 号相同账本上找到两条更好的年度候选。随机 100 的周末创业板 ETF 改为只做多，整月重抽 13 年双过从 61.0% 升到 87.0%。工业 50 改选 37 只慢调，每本净改善 +23.86 bp，最弱年度尾差 +0.21 bp，逐月双过反而少 4 个月。[22 号报告](deliverables/22_cn_tail_frontier.pdf) · [规则、归因和验证](studies/20261124_cn_tail_frontier/results.md)

21 号在相同名册和时钟上补测随机 100 与工业 50。两组均找到年度双过的历史候选，工业最弱年每本尾均仅领先 167.46 元。[报告](deliverables/21_cn_stagger_band_etf.pdf) · [失守归因与新菜单](studies/20261124_cn_tail_repair/results.md)

最新一轮用 963 只固定深市名册，每份个股期权在当天 14:30 定价并算 Delta，于收盘调仓。十类组合按每个起息年分别比较平均净 P&L 和最差 5% 的整账盈亏，逐股及实券 ETF 叠加同场排名。[20 号报告](deliverables/20_cn_963_intraday.pdf) · [全部达标规则及节费归因](studies/20261124_cn_963_intraday/passing.csv) · [口径与复算](studies/20261124_cn_963_intraday/results.md)

研究 50–100 只不同 A 股的卖出一年期平值看涨期权怎样对冲。基准是每日收盘逐股调回 delta 中性。在相同的逐年尾部约束下，10 号按净 P&L 排名，14 号按交易费用节省额排名。15 号在节费排名上新增逐年平均净 P&L 至少持平每日的约束，十类中有三类更换规则。使用真实深市股票行情、模型期权和模拟成交。[15 号逐年守住均值和尾部的节费规则](deliverables/15_cn_fee_annual_pnl.pdf) · [14 号逐年保尾的节费规则](deliverables/14_cn_fee_objective.pdf) · [2014 与 2017 起息年的入选规则对每日](deliverables/13_cn_2014_2017.pdf) · [十类现行规则的可视化收益归因及过拟合检查](deliverables/12_cn_winner_attribution.pdf) · [组合风险触发、累计 Gamma 与现行逐本比较](deliverables/11_cn_book_triggers.pdf) · [10 号十类规则、对旧规增量和逐年尾差](deliverables/10_cn_portfolio_uplift.pdf) · [电子信息上一轮候选](deliverables/09_cn_electronics_rotation.pdf) · [原 19 条整手规则与十类年度表](deliverables/08_cn_strict_annual.pdf) · [研究目标](docs/GOAL.md) · [当前进度与下一步](HANDOFF.md) · [研究索引](studies/README.md)

逐月复核覆盖十类组合与每类 543 个完整设置。十类 P&L 第一名均通过 13 个起息年，逐月双过 130–146 个月。全菜单最高为 153/155。[19 号十类逐月排名与月历](deliverables/19_cn_monthly_gates.pdf)

## 运行

需要 Python 3.12。在仓库根目录建环境：

```text
python -m venv .venv
.venv/Scripts/python -m pip install -r maintenance/requirements-research.txt reportlab
```

Mac 和 Linux 把 `.venv/Scripts/python` 换成 `.venv/bin/python`。Windows 上没有 `python` 命令时见 [Windows 说明](maintenance/WINDOWS.md)。

| 命令 | 作用 |
|---|---|
| `python research.py status` | 从已入库的表格打印当前十组纯股票推荐，只用标准库 |
| `python research.py status --history` | 查看早期研究的状态摘要 |
| `python research.py check` | 核对全部文档链接和已入库的表格 |
| `python research.py check --books` | 另外从本地逐本缓存重新核对 04、06、07、08、09、10、11、12 的年度结果及归因、13 的两年对比、14 的逐类节费入选账、15 的全部年度均值与尾部约束及配对整月重抽、16 的 155 个起息月、组合相关性与最差批次持仓、17、18 的周五涨停补至 Delta 或 WW 带边的逐月现金账、19 的十类规则月度排名，以及两种执行方式下的逐类排名 |
| `python research.py check --local` | 另外要求仓库上一级目录里的导航副本是最新的 |
| `python maintenance/workspace.py links` | 重写上一级目录里的导航副本 |

各研究的复算命令写在各自目录的 README 里。复算需要本地的行情和缓存（`data/`、`data_ext*/`、`outputs/`），它们不入库，随完整工作区携带。

## 文件放在哪里

| 位置 | 内容 |
|---|---|
| [HANDOFF.md](HANDOFF.md)、[GOAL.md](docs/GOAL.md) | 当前结论、证据等级、下一步任务和长期目标 |
| [studies/](studies/README.md) | 按日期和问题分开的研究，每项含事前方案、代码、结果 |
| [deliverables/](deliverables/README.md) | 面向读者的报告 |
| [docs/](docs/README.md) | 带教原话、研究要求、文献综述和旧研究的一页摘要 |
| [maintenance/](maintenance/README.md) | 依赖清单、链接检查、数据缺损记录 |
| `data/`、`data_ext*/`、`outputs/` | 本地行情、授权下载和缓存，不入库 |

## 新研究与 Git

1. 在 `studies/YYYYMMDD_主题/` 建目录。`protocol.md` 写清样本、规则菜单、选择办法和事前预期，先提交推送，再算结果。
2. 同一目录保存代码、小型汇总表和 `results.md`。大缓存放 `outputs/<研究目录名>/`。新写的回放代码要与既有引擎逐合约对账。
3. 更新[研究索引](studies/README.md)和[交接](HANDOFF.md)，运行 `python research.py check --local`，提交并推送到 `origin/main`。

2026-11-24 清理前的完整仓库保存在标签 `pre-prune-20261124`。取回某个旧文件用 `git checkout pre-prune-20261124 -- <路径>`。[清理了什么](maintenance/README.md)
