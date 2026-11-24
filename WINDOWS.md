# 在 Windows 上继续研究

从 U 盘把整个 `options_hedging` 文件夹复制到本机较短的目录，例如 `C:\research\options_hedging`。用编辑器打开其中的 `cms` 文件夹。这是带 Git 历史的项目根目录。实际行情与经授权下载的缓存随 U 盘携带，GitHub 保存研究代码、汇总账和结论。 [当前研究结果](studies/hedging_20261123/results/us/us_calendar_fee_results.md) · [按组合查策略](deliverables/portfolio_decisions.md)

在 Windows Codex 打开复制后的 `cms`，发送“读 HANDOFF.md，确认当前结果，然后继续下一项研究”。交接记录了已完成的美股 77／70 个窗口、深市结论及下一份要查的缺账。[研究交接](HANDOFF.md) · [新增研究与提交位置](README.md)

| 要做的事 | 位置 |
|---|---|
| 阅读目标与结果 | [目标](GOAL.md)、[报告入口](deliverables/README.md)、[决策表](deliverables/decision_table.csv) |
| 修改及复跑当前中美研究 | [研究目录](studies/hedging_20261123/README.md)，美股存量账从 [us_fixed_book.md](studies/hedging_20261123/results/us/us_fixed_book.md) 开始 |
| 找实际数据及取证记录 | `outputs/data_validation_20261123/` 为本地源缓存，各研究协议注明数据类型与访问范围 |
| 找历史研究和用户给的参考资料 | `docs/`、`archive/`、`external/`、`report/`，老项目代码在 `src/` |
| 核对清理过的输入 | [清理逐项清单](maintenance/windows_cleanup.csv)，含处置原因、原始长度、SHA-256 及可恢复的目标路径 |

**先验证副本。** 在 `cms` 目录的 PowerShell 中运行以下命令。第一条启用 UTF-8，第二条只用 Python 标准库检查报告、导航和派生账。随盘根目录的 `SHA256SUMS.txt` 可用 `python maintenance/verify_transfer.py` 验证全部交接文件，完整读取大型行情需要时间。该清单是 2026-11-23 19:43 的快照，之后改动或新增的文件不在其中。Git 日志与当前状态可以直接查看。

```powershell
$env:PYTHONUTF8 = "1"
py -3.12 maintenance/workspace.py check --local
git log -1 --oneline
git status --short --branch
```

**复算最新结果。** 已有兼容环境可直接使用。新环境可以在 `cms` 下运行以下命令，`.venv` 仅创建在当前 Windows 机器上。每一步均使用同一解释器。没有 `py` 启动器时，可用 `uv venv --python 3.12 .venv` 和 `uv pip install --python .venv\Scripts\python.exe -r maintenance/requirements-research.txt` 代替前两行。生成 A 股 PDF 另需 `reportlab`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r maintenance/requirements-research.txt
.\.venv\Scripts\python.exe research.py check --local
.\.venv\Scripts\python.exe research.py status
.\.venv\Scripts\python.exe research.py reproduce
```

上述三项可用已交接账本离线运行。若重新拉取 WRDS，使用本人的授权账号，libpq 在 Windows 的默认凭据文件是 `%APPDATA%\postgresql\pgpass.conf`，也可指定 `PGPASSFILE`。凭据应在目标机器配置。重做历史 PDF 取证需将 Poppler 的 `pdftotext` 加入 PATH；读取现成报告和复算上述汇总均可直接进行。

**历史缺口。** 在原工作区发现 4,127 个非空文件，每个字节均为 NUL。旧 U 盘相应位置也没有可恢复的版本。另有一份零字节个股北向持股表。清理清单记录了这些原件及指向其的失效路径。老实验涉及的 `src/final_gamma215.py`、`src/final_rulefam.py`、`src/p3_step23.py` 也属于这一批，依赖这三个旧模块的实验仍需要有效原件。另有 107 个早期模块在首次入库前就已缺失，`src/` 和 `report/` 的 330 个脚本里有 226 个因此无法导入。[缺失模块清单](studies/20261124_audit/legacy_missing_modules.csv)可读的价格、参数、负结果、用户资料及有签名的源缓存保留在原目录。当前研究入口使用单独核验的输入。[来源审计](studies/hedging_20261123/results/portfolio/data_quality.md)
