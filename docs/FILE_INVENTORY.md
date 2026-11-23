# 文件清点

生成时间：2026-11-23T02:40:20-06:00。通过 `maintenance/workspace.py inventory` 生成。

按全目录元数据清点；排除Git内部、Python缓存、环境、node_modules和Finder元数据。符号链接单列，不重复计算目标。

| 目录 | 普通文件数 | 大小（GiB） | 符号链接 | 主要扩展名 |
|---|---:|---:|---:|---|
| `(root files)` | 6 | 0.000 | 0 | .md: 4, no extension: 1, .py: 1 |
| `archive` | 5 | 0.011 | 0 | .md: 4, .pdf: 1 |
| `data` | 10,168 | 6.960 | 0 | .csv: 9101, .parquet: 963, .npz: 104 |
| `data_ext` | 2,133 | 0.386 | 0 | .csv: 2133 |
| `data_ext2` | 2,587 | 0.040 | 0 | .csv: 2587 |
| `data_ext3` | 1,479 | 0.019 | 0 | .csv: 1479 |
| `deliverables` | 1 | 0.000 | 3 | .md: 1 |
| `docs` | 219 | 0.523 | 0 | .pdf: 186, .md: 33 |
| `external` | 309 | 0.008 | 0 | .py: 178, .h5: 48, .ipynb: 27, .rst: 11 |
| `maintenance` | 3 | 0.000 | 0 | .md: 1, .json: 1, .py: 1 |
| `outputs` | 16,769 | 62.669 | 0 | .csv: 7171, .npz: 5032, .log: 1626, .parquet: 879 |
| `report` | 169 | 1.721 | 0 | .py: 122, .pdf: 36, .ipynb: 4, .js: 2 |
| `src` | 210 | 0.002 | 0 | .py: 209, .md: 1 |
| `studies` | 93 | 0.001 | 0 | .csv: 47, .md: 25, .py: 18, no extension: 1 |

合计：34,151 个普通文件，72.34 GiB。清单自身不计入。

完整逐文件路径和大小保存在本地 `maintenance/inventory.json`，不纳入Git。

大小不代表研究资格：`data_ext2/`、`data_ext3/`及含退市股票的目录属于历史存留；整理不将它们自动纳入当前样本。

`data/`含个股日线、分钟线、ETF日线等，但目录存在不证明覆盖完整、时间戳可用或等同于真实业务数据。

[返回项目首页](../README.md) · [整理记录](../maintenance/README.md)
