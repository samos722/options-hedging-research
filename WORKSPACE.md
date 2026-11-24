# 本地工作区与仓库入口

GitHub 克隆的顶层就是项目根目录，可直接打开[项目首页](README.md)、[八类组合的决策](deliverables/portfolio_decisions.md)或[研究目标](GOAL.md)。复现实验时从[研究索引](studies/hedging_20261123/README.md)选取相应日期、样本和执行时钟。[当前证据与限制](docs/CURRENT_STATE.md)

Windows 用户可先读[迁移与离线复算说明](WINDOWS.md)。

原桌面工作区把仓库放在子目录 `cms/`。上一级的 `README.md`、`GOAL.md`、`WINDOWS.md` 和 `reports/` 是本机阅读快捷方式。在独立克隆中，报告可直接从[报告目录](deliverables/README.md)打开。

如需还原这种两层布局，请先进入克隆目录，再运行 `python3 maintenance/workspace.py links --workspace`。该选项会在上一级创建快捷方式，适合放在项目专用父目录中。[维护说明](maintenance/README.md)
