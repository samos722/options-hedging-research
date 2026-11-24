# A 股组合动态对冲推荐（上一轮）

[最新含 2025 推荐、交易成本归因及逐组合附录](../20261123_cn_book_risk/results.md)

在原费率下重测九类组合，比较每日、原七种替代及十三种新增办法。当前总表包含这九类与此前已核验的低波动 100 股。按用户指定，“消费 50”和“其他行业 50”整类退出推荐；分散组合沿用每行业十只的原始账。[当前结果](results.md) · [十类决策表](decision_table.csv) · [最新推荐 PDF](../../deliverables/04_cn_annual_portfolios.pdf)

## 复算

在完整桌面项目中，本目录依赖 Python 3.12 和仓库的 `maintenance/requirements-research.txt`。PDF 另用 ReportLab 和中文 TrueType 字体。依次执行下列命令。

```text
python compare.py develop
python compare.py later
python compare.py recent
python verify.py
python publish.py
```

每本含 50、60 或 100 份模型看涨期权，每份 300 万元名义本金。加入低波动研究的规则时，相关性优先组按名册的一半确定，每日交易优先组取四分之一并向上取整。所有 bp 按本组实际名义本金换算。[预先登记的规则](protocol.md) · [原七种方法](../20261123_cn_portfolio_recommendations/protocol.md)

2013–2024 输入来自本地 `outputs/20261123_cn_portfolio_recommendations/months/`；原现金流对照来自该目录同级的 `books/`。2025 年按原股票池重建各月名册，7 月用 6 月和 8 月逐股重叠行情续接，11 月用已缓存的全市场日行情、复权因子与 ST 标记补足周年日。缺少合并行情文件的股票，用本地复权 OHLC 收盘和原始成交额按报价日连接，继续通过同一组接点校验。沪深 300 趋势、波动与一年期 LPR 采用前一市场收盘时可得值。[行情与利率来源](../20261123_cn_lowvol_rotation/README.md) · [逐月覆盖](coverage2025.csv)

逐本中间账留在本地 `outputs/20261123_cn_portfolio_rotation/`。每组每月对每日、周末固定带、周末 WW 的股票成交次数与人民币净损益进行逐本核对，主窗原八项策略的年度金额与首轮独立账本对齐。另用不同的现金账程序抽核新条带与风险轮换，并对入选方法独立重排最差 300 本和 2025 阶段最差 275 本。[开发期](development.csv) · [冻结选择](frozen.csv) · [后续年度](later.csv) · [全部排名](ranking.csv) · [2025 逐月与合并](interim2025.csv)
