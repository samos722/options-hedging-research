# 卖出个股 call 的组合对冲研究

这个项目比较 50–100 个不同股票标的的卖出 call 如何对冲。基准是每日尾盘逐股调回 delta 中性。目标是在卖方整本账的十日 ES95 预算内，提高扣除交易和资金费用后的 P&L。美国使用上市期权合约，深市目前使用真实股票行情与模型 call。[研究目标](GOAL.md)

**接着上一次研究做**：打开本仓库根目录，让 Codex 读交接文档。当前任务是核对美股 2025-05-14 的缺失组合，现有策略结论、验收数字和拿不到数据时的处理都在同一页。[研究交接](HANDOFF.md)

## 在 Mac 从 GitHub 开始

需要私有仓库读取权限和 Python 3.12。首次使用在终端运行下面一组命令。日常换机在已有克隆里运行第二组。GitHub 版含离线复算所需的逐窗账本。

```bash
git clone https://github.com/victorji2002/options-hedging-research.git
cd options-hedging-research
python3.12 -m venv .venv
.venv/bin/python -m pip install -r maintenance/requirements-research.txt
.venv/bin/python research.py check
```

```bash
git status --short --branch
git pull --ff-only origin main
.venv/bin/python research.py status
```

| 命令（使用上述环境的 Python） | 能得到什么 |
|---|---|
| `python research.py status` | 从账本读取当前收益、ES95 和每个尚缺的已形成窗口，只需标准库 |
| `python research.py check` | 离线核对报告、决策表的基础账、佣金重算和缺窗风险界 |
| `python research.py reproduce` | 重建已登记的费率汇总、缺窗风险界和组合决策表，再复核现金账 |
| `python research.py run us_fixed_book --help` | 查看自有美国存量组合的输入和计算入口 |

逐笔行情、授权源记录和部分历史报告随完整工作区交接。需要重新验证原始市场记录时，从 U 盘的 `options_hedging/cms/` 把对应的 `outputs/data_validation_20261123/` 或 `data*/` 放到克隆里的同名位置。若从 U 盘整体复制，可直接打开里面的 `cms`，然后运行 `python research.py check --local`。WRDS 凭据在新机器单独配置。[Windows 命令](WINDOWS.md) · [各实验的数据要求](maintenance/README.md)

## 文件放在哪里

| 位置 | 内容和用途 |
|---|---|
| [HANDOFF.md](HANDOFF.md)、[GOAL.md](GOAL.md) | 当前进度、下一项任务、验收标准和长期目标 |
| [studies/](studies/README.md) | 按日期和问题分开的研究。新实验放在这里 |
| [studies/hedging_20261123/](studies/hedging_20261123/README.md) | 已有中美研究。代码按市场和主题分组，`protocols/` 存事前方案，`results/` 存解释，`delta_bands/` 和研究目录中的表保存逐窗结果。参与旧缓存签名的模块和协议保留原路径 |
| [deliverables/](deliverables/README.md) | 面向读者的组合决策表、报告入口和 PDF |
| [src/](src/README.md)、[report/](report/README.md) | 早期引擎和分阶段实验；旧报告生成器、图表代码及本地导出 |
| [docs/](docs/README.md)、[archive/](archive/README.md)、`external/` | 研究日志、文献和参考实现、原始交接材料。带日期的旧交接供追溯 |
| `data/`、`data_ext*/`、`outputs/` | 本地行情、授权下载、缓存和大型输出。按原目录恢复 |
| [maintenance/](maintenance/README.md) | 环境依赖、工作区验证、数据清理记录和 U 盘校验工具 |

## 新研究与 Git

1. 在 `studies/YYYYMMDD_主题/` 建新的研究目录。例如这次追查 5 月缺窗，可建 `studies/20261123_us_missing_contracts/`。在该目录的 `README.md` 写问题与运行方法，`protocol.md` 写固定样本、候选、风险预算和验收口径。先提交方案，再查看新窗口的策略分数。
2. 同一目录保存研究代码、独立检查、小型可共享汇总和 `results.md`。原始授权数据及大缓存放 `outputs/<研究目录名>/`，记录提取条件和摘要哈希。更新 [studies 索引](studies/README.md) 和 [HANDOFF.md](HANDOFF.md)。改变可用结论时再更新 [组合决策](deliverables/portfolio_decisions.md)。
3. **日常同步目标是私有仓库 `victorji2002/options-hedging-research` 的 `origin/main`**。在干净的 `main` 上先 `git pull --ff-only origin main`，用 `git add -- <本次研究的文件>` 分次提交，检查 `git diff --cached --stat`，验证后 `git push origin main`。另一台电脑拉取同一分支。已有本地修改时先查看并保留它们。实验分支上的工作合入 `main` 后才会随上述命令同步。
