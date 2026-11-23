# 目录整理记录与维护

2026-11-23，依据用户本次请求细化目标并整理目录。

## 做了什么

1. 对全目录清点文件名、类型、大小，重点阅读目标、交接、当前研究、实验登记与关键代码依赖；没有逐字阅读约72 GB二进制与行情数据。
2. 在原 `cms/.git` 建立本地分支 `codex/organize-hedging-goal-20261123`。整理前快照提交为 `ce572ef`，保留现有源码、文档、notebook和本轮小型结果；当时共465个受跟踪文件。
3. 重写 `GOAL.md`，区分本次用户确认、历史复现设定和待确认业务条件；旧目标与旧首页逐字保存在 `archive/before_organization_20261123/`。
4. 将工作区根目录的PDF和交接说明原件移至 `archive/imports/20261123/`；记录[旧路径、新路径、大小与SHA-256](organization_moves.json)。两个同名PDF的内容不同，未去重。
5. 新增工作区首页、报告快捷目录、文档／代码索引和当前状态说明。代码、行情、外部依赖、缓存与原报告生成路径保持原位。

数据、缓存、外部仓库、文献原件和大型历史导出未纳入Git；它们仍留在本机。原远端配置保留，未联网推送；本次本地快照不是72 GB项目的完整备份。恢复全项目还需要保留这些本地数据。

## 命令

在 `cms/` 内运行：

```bash
python3 maintenance/workspace.py links
python3 maintenance/workspace.py check
python3 maintenance/workspace.py inventory
```

- `links` 创建相对快捷链接；遇到非预期的已有文件会停止，不覆盖。
- `check` 检查所有快捷链接、导入原件的校验值和当前导航链接。
- `inventory` 更新 `docs/FILE_INVENTORY.md` 和本地 `maintenance/inventory.json`，仅读取元数据，不跟随目录符号链接，不读取文件内容或调用回测。

根目录的 `README.md`、`GOAL.md`、`reports/` 是指向仓库内内容的链接；它们可由 `links` 重建。所有PDF入口也可重建。

## 回看和恢复

通过 `git show ce572ef:GOAL.md`、`git show ce572ef:README.md` 查看整理前文本，或直接读取归档副本。原件的移动可按JSON中的路径逐项逆向操作；恢复前先确认旧路径未被其他文件占用。无需删除或重算任何行情与缓存。

此次仅验证文档、目录和版本管理；没有重跑旧回测，没有将旧研究升级为实盘结论。保留的历史页面内部相对链接仍按原位置解释。
