# 在另一台机器上使用这个仓库

Windows 用户可按[整套工作区说明](../WINDOWS.md)验证 U 盘内容、创建环境并复算费率结果。

## 克隆和核对

```bash
git clone https://github.com/victorji2002/options-hedging-research.git
cd options-hedging-research
python3 maintenance/workspace.py check
```

需要该私有仓库的读取权限。最后一条命令只读文件，使用 Python 3.9+ 标准库。它检查主要导航、研究 PDF 和归档交接说明的 SHA-256，再将八类组合的 2025 年窗口数、净收益与 ES 差对照年度汇总。美国四种 delta 信号的净收益、费用恒等式和两本账各自的 ES95 也直接从已发布的逐窗账本重算。深市通过组数按原登记的点估计判据计算；联合区间结果在[逐类决策](../deliverables/portfolio_decisions.md)。

在研究目录中运行 `python us_reentry_checks.py`，可用已跟踪的回放数据复算美国延期规则的均值、费用和整账 ES。运行 `python -m china_risk.china_reentry_bounds` 可按已跟踪日历和损益重新抽样。原始行情可用时，`python us_reentry_checks.py --tape` 和 `python china_reentry_checks.py` 分别检查两地实盘时点输入及报单的因果顺序。三项程序使用研究环境的 NumPy、pandas 和 SciPy 等依赖。[美国复算说明](../studies/hedging_20261123/results/us/us_reentry_results.md) [深市复算说明](../studies/hedging_20261123/results/china/china_reentry_results.md)

## 各项复现所需的文件

| 任务 | 输入、依赖和命令 |
|---|---|
| 阅读或复查八类结果 | [2024 年选定的规则与 2025 年结果](../studies/hedging_20261123/style_year_transfer.csv)、[2025 年各候选汇总](../studies/hedging_20261123/china_intraday_styles_2025_summary.csv)。上面的 `check` 可离线运行。 |
| 重新排版本轮较早的研究 PDF | 已跟踪的 CSV、[TeX 源稿](../studies/hedging_20261123/hedging_report.tex)与[生成器](../studies/hedging_20261123/portfolio_methods/build_report.py)。安装 NumPy、pandas、Matplotlib、带 xeCJK 的 XeLaTeX，以及 Arial 和中文字体 Hiragino Sans GB 或 Noto Sans CJK SC。运行 `python3 studies/hedging_20261123/build_report.py` 会改写该目录下的 PDF、`research_decisions.csv` 和 `decision_metrics.csv`。 |
| 复核美国 delta 公式和已发布账本 | 在研究子目录运行 `python us_delta_signal_checks.py 2020 2024 2025`。离线读已发布结果，依赖项目的 Python 科学计算环境及 psycopg2，无需 WRDS 登录。覆盖解析曲线、拆股、收盘信息扰动、每组绝对 ES 和零冲击对账。[数据与结果](../studies/hedging_20261123/results/us/us_delta_results.md) |
| 重跑当前组合回测 | 从获准使用的来源恢复所选实验需要的行情、公司行动和中间数组。其中原始行情在 `data/` 与 `data_ext*/`，原逐日数组在 `outputs/stocks/grid711/p3/`。沿[研究说明中的复现顺序](../studies/hedging_20261123/README.md)运行。常用 NumPy、pandas、Numba、SciPy。联网取数的模块还可能需要 requests、psycopg2 和对应 WRDS 数据库权限。行情核查及查询缓存在 `outputs/data_validation_20261123/`。 |
| 恢复旧分类报告 | 克隆中可直接读[文字稿](../docs/分类账_推荐规则报告.md)。原机导出的 PDF 在 `outputs/report_etf236/`。如需重排，先恢复该目录的报告图表、准备生成器使用的中文字体和 PyMuPDF，再运行 `python3 report/build_types349.py pdf`。[历史报告生成器](../report/build_types349.py) |
| 恢复用户导入的 PDF | 从原件持有者或自己的备份取回文件，按[移动清单](organization_moves.json)恢复到记录的路径，并核对 SHA-256。原件和项目生成的历史 PDF 内容不同。 |

行情、WRDS 原始查询结果、文献 PDF、用户提供的 PDF 及大型缓存由本地单独保管。原工作区的[文件清点](../docs/FILE_INVENTORY.md)保留当时的目录和大小。恢复哪一部分取决于要重跑的实验。

## 可选的本机快捷方式

```bash
python3 maintenance/workspace.py links
python3 maintenance/workspace.py links --workspace
python3 maintenance/workspace.py check --local
```

第一条在仓库内为已有报告建立相对快捷方式。第二条还会在专用父目录创建 `README.md`、`GOAL.md` 和 `reports/`，并按当前克隆目录名生成桌面首页。脚本保留已有文件，只迁移它识别的旧版首页链接。第三条适用于已恢复两份本机 PDF 和桌面导航的完整工作区，会核对两项原件的移动记录和全部快捷方式。只有第一份研究 PDF 随 Git 分发。

Windows 上这些快捷方式是文件副本。改动 `HANDOFF.md`、`GOAL.md`、`WINDOWS.md` 或 `deliverables/` 后，运行 `python maintenance/workspace.py links --workspace --refresh` 重写父目录的副本，再运行 `check --local`。

`python research.py reproduce` 会改写 `deliverables/decision_table.csv` 和两个美股缺窗账本，与已入库版本的差异在 1e-12 以内，属浮点噪声。复算后用 `git diff --stat` 确认，再用 `git restore` 还原这三个文件。

`python3 maintenance/workspace.py inventory` 会按当前机器的文件元数据重新写入 `docs/FILE_INVENTORY.md` 和本地的 `maintenance/inventory.json`。日常检查使用 `check` 即可。

## 2026-11-23 整理记录

原工作区的行情、研究代码和缓存保留原目录结构。整理前的目标和首页保存在[文本归档](../archive/before_organization_20261123/README.md)中。[移动清单](organization_moves.json)记录了用户交接说明、分类报告原件的新旧路径、字节数与 SHA-256。
