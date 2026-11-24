# A 股个股整手与周末收盘执行

接续 06 报告和审计。对同一批原始账本，以未复权股价将普通股票指令取整到 100 股，对四个固定候选做历史重放，测量日常指令占成交额的比例。[方案](protocol.md) · [结果](results.md) · [报告与十页附录](../../deliverables/07_cn_lots_and_liquidity.pdf)

在本目录用仓库 Python 3.12 环境依次运行 execution.py、summarize.py、verify.py、publish.py。计算需要项目的本地原始数据；PDF 生成使用 Windows 等线。月账放在 outputs/20261124_cn_execution/verified。该目录上一级的同名月份是补充日线前的覆盖排查缓存，正式统计只读 verified。每月四条连续股数控制均对账后写入，支持断点续算，已完成月份会跳过。若更换原始数据需使用新的缓存版本。

- [未复权与末段行情](quotes.py)读取本地 stocks_raw、pre289/raw、minute5。只使用有效且有成交的价格，不跨缺日报价填充。已有原始日线优先。
- [补充来源](supplement.py)按仓库已存 SHA-256 验证 CSMAR 2013–2015、2017–2025 原始日线与已存 2026 日线。2016 年缺口用固定数据集版本的 Tushare 未复权收盘补入，从脚本中的地址下载并核对 SHA-256。成交额统一为人民币元。仅提取当前深市名册股票。补齐的是未复权报价字段，原有 2016 CSMAR 全深市面板仍缺。[2016 数据快照](https://huggingface.co/datasets/zzlmgg/Quant_DataLake/blob/18256032931a7189f113019cea967ed07c68b604/00_Source_Data/tushare/stock/quotes/daily/year%3D2016/daily_2016.parquet)
- [来源重叠表](quote_checks.csv)中的 year=0 代表上述 CSMAR 年份；overlap 是两源都有日线的股票日期；within_1cent 允许 0.011 元数值容差；added 是补到本地报价矩阵的有效格数，含非持有区间。末段成交额采用收盘前最后五分钟条，核验口径见结果。
- [年度结果](annual.csv)包含连续与整手两套账、两种尾部、平均净增、交易节费与含融资的其余损益。[覆盖](coverage.csv)按组月列实际相同账本数，[容量](capacity.csv)按组年列原计数与百分比，[汇总](summary.csv)按每本等权。
