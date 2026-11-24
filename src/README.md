# 早期引擎与实验

本目录属于早期股票、个股 call 和雪球研究。当前组合实验从仓库根目录的 `research.py` 进入。[研究交接](../HANDOFF.md)

| 位置 | 内容 |
|---|---|
| 本目录中的 `backtest.py`、`pricing.py` 及共用模块 | 原回测、估值和多个旧实验依赖的代码 |
| `portfolio_books/`、`historical_rules/` | 旧组合账及编号规则实验 |
| `phase3_early/`、`phase3_late/`、`phase3_models/` | 第三阶段的编号试验和模型 |
| `stock_experiments/`、`data_tools/`、`replications/` | 个股实验、历史数据工具与论文复现 |

从仓库根目录使用原来的 `python -m src.模块名`。历史日志和 Git 保留各研究步骤；`src/` 和 `report/` 的 330 个脚本里有 226 个引用了仓库中不存在的模块，共 107 个，包括 `config`、`stock_pipeline` 和 `grid711`。这些脚本目前无法运行，只能作为方法记录阅读；根目录的 `run_all.py` 同样如此。[缺失模块清单](../studies/20261124_audit/legacy_missing_modules.csv)[历史研究日志](../docs/第三阶段_研究日志.md) · [清理记录](../maintenance/windows_cleanup.csv)
