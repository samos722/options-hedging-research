# 文件清点

生成时间：2026-11-23T19:38:47-06:00。通过 `maintenance/workspace.py inventory` 生成。

按全目录元数据清点；排除Git内部、Python缓存、环境、node_modules和Finder元数据。符号链接单列，不重复计算目标。

| 目录 | 普通文件数 | 大小（GiB） | 符号链接 | 主要扩展名 |
|---|---:|---:|---:|---|
| `(root files)` | 10 | 0.000 | 0 | .md: 7, .py: 2, no extension: 1 |
| `archive` | 5 | 0.011 | 0 | .md: 4, .pdf: 1 |
| `data` | 7,526 | 6.428 | 0 | .csv: 6814, .parquet: 609, .npz: 103 |
| `data_ext` | 1,068 | 0.194 | 0 | .csv: 1068 |
| `data_ext2` | 250 | 0.022 | 1068 | .csv: 250 |
| `data_ext3` | 67 | 0.007 | 195 | .csv: 67 |
| `deliverables` | 5 | 0.002 | 2 | .md: 2, .pdf: 1, .csv: 1, .txt: 1 |
| `docs` | 219 | 0.523 | 0 | .pdf: 186, .md: 33 |
| `external` | 309 | 0.008 | 0 | .py: 178, .h5: 48, .ipynb: 27, .rst: 11 |
| `maintenance` | 7 | 0.001 | 0 | .md: 2, .py: 2, .json: 1, .txt: 1 |
| `outputs` | 79,028 | 69.030 | 6875 | .json: 31496, .parquet: 22368, .csv: 15631, .npz: 5056 |
| `report` | 170 | 1.622 | 0 | .py: 123, .pdf: 35, .ipynb: 4, .md: 2 |
| `src` | 208 | 0.002 | 0 | .py: 207, .md: 1 |
| `studies` | 1,730 | 0.038 | 0 | .csv: 841, .py: 354, .gz: 276, .md: 241 |

合计：90,602 个普通文件，77.89 GiB。清单自身不计入。

完整逐文件路径和大小保存在本地 `maintenance/inventory.json`，不纳入Git。

大小不代表研究资格：`data_ext2/`、`data_ext3/`及含退市股票的目录属于历史存留；整理不将它们自动纳入当前样本。

`data/`含个股日线、分钟线、ETF日线等，但目录存在不证明覆盖完整、时间戳可用或等同于真实业务数据。

[返回项目首页](../README.md) · [整理记录](../maintenance/README.md)
