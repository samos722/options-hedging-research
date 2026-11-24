# 在 Windows 上继续研究

用编辑器打开 `cms` 文件夹，它是带 Git 历史的项目根目录。行情和缓存在 `cms` 下的 `data/`、`data_ext*/`、`outputs/`，不入库。[当前进度与下一步](../HANDOFF.md) · [研究索引](../studies/README.md)

## 建环境

系统自带的 `python` 可能只是应用商店的占位程序。装了 `py` 启动器时：

```powershell
$env:PYTHONUTF8 = "1"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r maintenance/requirements-research.txt reportlab
```

没有 `py` 时用 uv：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r maintenance/requirements-research.txt reportlab
```

## 确认状态

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe research.py check --local
git status --short --branch
```

`check --local` 核对全部文档链接、已入库的表格和上一级目录里的导航副本。改动 `HANDOFF.md`、`docs/GOAL.md`、`maintenance/WINDOWS.md` 或 `deliverables/` 后，先运行 `.\.venv\Scripts\python.exe maintenance/workspace.py links` 重写副本。

## 数据缺损

原工作区有 4,127 个非空文件每个字节都是 NUL，已删除并逐项登记，涉及 ETF 日线、分钟线和部分个股行情。当前研究使用的输入另行核对过。[缺损清单](windows_cleanup.csv) · [输入核对](../studies/20261124_audit/results.md)

WRDS 没有在这台机器上配置。需要补数据时，在 `%APPDATA%\postgresql\pgpass.conf` 里按 PostgreSQL 密码文件的格式写入自己的 WRDS 账号，凭据只保存在本机。
