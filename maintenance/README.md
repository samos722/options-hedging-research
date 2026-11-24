# 维护

| 文件 | 用途 |
|---|---|
| [Windows 环境说明](WINDOWS.md) | 建立 Python 环境、检查本地工作区和查阅数据缺损记录 |
| [桌面工作区入口模板](WORKSPACE.md) | 用于生成 Git 仓库上一级目录的 README |
| `requirements-research.txt` | 研究环境的依赖。生成 PDF 另需 `reportlab` |
| `workspace.py` | `check` 核对全部已入库文档的相对链接；`check --local` 另外要求上一级目录的导航副本是最新的；`links` 重写这些副本 |
| [windows_cleanup.csv](windows_cleanup.csv) | 原工作区 4,127 个全 NUL 文件及相关失效指针的逐项记录 |

上一级目录里的 `README.md`、`AGENTS.md`、`HANDOFF.md`、`GOAL.md`、`WINDOWS.md` 和 `reports/` 是仓库内对应文件的副本，链接已按上一级目录改写。Windows 上它们是普通文件，仓库内的原件改动后要运行 `python maintenance/workspace.py links`。`reports/` 里已不在 `deliverables/` 的文件只提示、不删除。

## 2026-11-24 清理

清理前的完整仓库在标签 `pre-prune-20261124`，已推送到远端。取回旧文件：

```text
git checkout pre-prune-20261124 -- <路径>
```

移出工作区的内容：

| 内容 | 已跟踪文件数 | 原因 |
|---|---:|---|
| `src/`、`report/`、`run_all.py` | 342 | 早期代码。330 个脚本里 226 个引用了仓库中不存在的模块，无法运行 |
| `studies/hedging_20261123/` 的大部分 | 1,721 | 美股和十日窗口研究，2026-11-23 一天内生成。当前只做 A 股年度研究 |
| 三项 A 股小研究（年度尾部 WW、场内期权日行情、期权数据覆盖） | 19 | 已被后续研究取代，或只是数据采集记录 |
| 旧交付物和归档说明 | 10 | 对应上面已移出的研究 |
| `docs/` 里的旧实验报告和日志、十日研究的三份理论文档、旧规则单 | 29 | 对应的代码已无法运行，结论压成了一页摘要 |

`studies/hedging_20261123/` 只留下 A 股引擎实际导入的四个模块。本地未入库的行情和缓存没有动。
