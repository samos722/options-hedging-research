# 卖出个股 call 的组合对冲研究

这个项目比较 50–100 个不同股票标的的卖出 call 如何对冲。基准是每日尾盘逐股调回 delta 中性。目标是在卖方整本账的尾部约束内，提高扣除交易和资金费用后的 P&L。深市使用真实股票行情与模型 call。[研究目标](GOAL.md)

接续 A 股研究时，先读交接文档。每月 500 本、每年 6,000 本，各取最差 300 本比较策略与每日的平均净 P&L，每份期权 300 万元。2025 年按已结清 5,500 本的最差 275 本纳入选规则。入选规则是样本内研究候选，报告附每类一页对比、交易成本归因和逐本配对诊断。[研究交接](HANDOFF.md) · [十类组合结果](studies/20261123_cn_book_risk/results.md) · [结果 PDF](deliverables/04_cn_annual_portfolios.pdf) · [2026-11-24 核查](studies/20261124_audit/results.md)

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
| `python research.py status` | 从账本读取美股当前收益、ES95、每个尚缺的已形成窗口，以及 A 股十类的入选规则、节费与持仓差拆分，只需标准库 |
| `python research.py check` | 离线核对报告、决策表的基础账、佣金重算和缺窗风险界 |
| `python research.py reproduce` | 重建已登记的费率汇总、缺窗风险界和组合决策表，再复核现金账 |
| `python research.py run us_fixed_book --help` | 查看自有美国存量组合的输入和计算入口 |

逐笔行情、授权源记录和部分历史报告随完整工作区交接。需要重新验证原始市场记录时，从 U 盘的 `options_hedging/cms/` 把对应的 `outputs/data_validation_20261123/` 或 `data*/` 放到克隆里的同名位置。若从 U 盘整体复制，可直接打开里面的 `cms`，然后运行 `python research.py check --local`。WRDS 凭据在新机器单独配置。[Windows 命令](WINDOWS.md) · [各实验的数据要求](maintenance/README.md)

<a id="wrds"></a>

## 在新电脑连接 WRDS

在线研究使用本人的 WRDS 账号和只读 PostgreSQL 连接。先完成上面的 Python 环境安装。离线的 `check` 和 `reproduce` 可直接使用 Git 中的账本。

1. 在新电脑的用户目录配置密码文件。Mac 使用 `~/.pgpass`，文件权限设为 `600`（`chmod 600 ~/.pgpass`）。Windows 使用 `%APPDATA%\postgresql\pgpass.conf`，如有需要先建立 `postgresql` 目录。两端也可以用环境变量 `PGPASSFILE` 指向自己的文件。[PostgreSQL 密码文件说明](https://www.postgresql.org/docs/current/libpq-pgpass.html)
2. 用本机文本编辑器将下面这行的两个占位符替换为自己的用户名和密码，保存到上述文件。项目取第一条含 WRDS 主机的记录。密码中的冒号写成 `\:`，反斜杠写成 `\\`。凭据只保存在个人配置中。[WRDS 官方连接参数](https://github.com/wharton/wrds/blob/main/wrds/sql.py)

   ```text
   wrds-pgdata.wharton.upenn.edu:9737:wrds:YOUR_WRDS_USERNAME:YOUR_WRDS_PASSWORD
   ```

3. 在仓库根目录运行：Mac 用 `.venv/bin/python research.py wrds-check`，Windows PowerShell 用 `.\.venv\Scripts\python.exe research.py wrds-check`。若 WRDS 发出 Duo 登录请求，在手机上确认。成功会显示 `WRDS connected (read-only).`。该命令核对数据库和事务只读状态；各数据表的可读范围取决于账号订阅。[WRDS 多因素认证](https://wrds-www.wharton.upenn.edu/pages/about/log-in-to-wrds-using-two-factor-authentication/)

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
