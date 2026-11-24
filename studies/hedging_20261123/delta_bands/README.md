# 不交易带与隔日调仓的配对数据

[固定外带下的调仓量](../results/portfolio/reset_depth_results.md)给出两地决策、全部成本、有限情景回补可达性及整账尾部。

美国逐年使用真实上市个股 call，深市两年使用真实股票行情和模型个股 call。所有汇总中的收益、节费与损失均为相对期初名义的 bp。各个参照均从相同初始资产和现金独立记账。排序计算整本账的最差 5% 净损失后再作差，正 ES 差表示候选承担更多尾部损失。[美国规则和登记时点](../protocols/us/us_band_protocol.md) [深市结果和费用口径](../results/china/china_band_results.md)

| 文件名中的标记 | 内容 |
|---|---|
| 美国 `windows`、`orders`、`summary` | 逐窗卖方现金账户、每日订单数量与风控决策、组内相对每日账的指标。真实成交采用历史行情模拟。 |
| 美国 `comparisons`、深市 `paired`、`bounds` | 相对逐股每日、隔日及逐股带等参照的配对收益和绝对 ES；用同一日历位置重抽所有方法，并报告近似联合区间。[美国算法](../us_bands/us_band_summary.py) [深市算法](../china_portfolios/china_band_summary.py) |
| 美国 `attribution`、`factors` | 从实际成交后的持仓差计算日方差和下一日分红后损益，`common_dates` 保留 50／100 只两组风险历史完整且可估值的相同日期。[方差与已实现损益归因](../us_bands/us_band_attribution.py) |
| 美国 `impact`、`fee_paths`、`fee_intervals`、`fee_bounds` | 固定订单在非线性冲击下的净收益；机械规则在不同佣金及最低票费倍数下逐窗融资、收益与尾部预算边界。费率区间是样本点估计，五个预设倍数另有日历区间。[佣金与融资](../us_bands/us_band_fees.py) |
| 美国 `quotes`、`mark_bounds`、`signals` | 共同期权终点估值在双边报价内调整时的 ES 范围、分别删去同一交易日起始窗的尾部敏感性，以及更换 delta 估计后相对同信号和原每日账的表现。[期权估值范围](../us_bands/us_band_qualification.py) [信号配对](../us_bands/us_band_signals.py) |
| 深市 `windows`、`decisions`、`checks`、`hand_ledger` | 每日与候选的十日损益、逐日门控、人民币逐笔资金复核和阈值实例。[核验方法](../china_portfolios/china_band_checks.py) |

`band02`、`band05`、`band10` 分别代表每一股票的 delta 偏离超过 0.02、0.05、0.10 才调回中心。例：现货库存折合 delta 为 0.50，0.05 带在目标位于 [0.45, 0.55] 内保持库存。超过上边界时按当期目标、整手和可交易容量买入，卖出判定在下边界相同。表中每个比较的 `reference` 指明相对哪一本账计算。

## 如何复算

在上一级研究目录运行，环境依赖见[研究入口](../README.md)。已发布的逐窗账足以复算 ES、成本、风险区间、特征对照与两年的选择。美国五年的账只发布组合级派生结果。重新取行情、形成历史持仓并模拟委托需本地获授权的数据缓存或 WRDS 权限。

```sh
python us_band_checks.py 2020 2021 2022 2024 2025
python us_band_traits.py --published 2020 2021 2025
python china_band_summary.py
python us_band_borrow_summary.py
python band_selection.py us china
python us_band_recovery_2021_summary.py
python us_band_recovery_2021_full.py
python decision_table.py
```

美国原始回放顺序为 `us_band.py YEAR`、`us_band_summary.py YEAR`、`us_band_fees.py YEAR`、`us_band_qualification.py YEAR`、`us_band_checks.py YEAR --tape`。另外运行 `us_band_signals.py YEAR` 可以切换四种盘中 delta；`us_band_traits.py YEAR` 生成同一母名单内按波动或现金 gamma 分组的子账。运行 `us_band_borrow.py`、`us_band_borrow_summary.py`、`us_band_borrow_checks.py` 可复核 ETF 借券情景。各项数据覆盖及字段口径见[美国设计](../protocols/us/us_band_protocol.md)、[借券结果](../results/us/us_band_borrow_results.md)及[国内前瞻规则登记](../protocols/china/china_band_forward_protocol.md)。

2021 年从获授权行情复算补充账时，依次运行 `us_band_close_2021.py`、`us_band_recovery_2021.py`、`us_band_contract_2021_checks.py`、`us_band_recovery_2021_checks.py`，再运行上方两个汇总。`full_calendar` 给出全日历上各规则的净收益范围、绝对 ES、三窗与六窗区块的联合界限及逐一删期检验；`full_impact` 为相同订单加入冲击后的结果。`full_selection` 使用 2020 年冻结的两套选择器和四档预算。`windows` 保留 49 本完整绝对账各自的实际覆盖状态，另一本 GE 由零股权益界限单列。[完整日历与数据源](../results/us/us_band_recovery_2021_results.md) [合约逐项核验](../results/us/us_band_contract_2021_results.md)

嵌套规模实验的 50／75／100 只由同一母账的固定名单产生。已发布输入可离线运行 `us_nested_summary.py` 重建 24 期归因、差值及区块界限，运行 `us_nested_figure.py` 重画规模图。原始逐股回放、独立现金核对与零股界限分别用 `us_nested_study.py`、`us_nested_checks.py`、`us_nested_ge.py`，需核验过的本地行情缓存。[嵌套规模结果](../results/us/us_nested_results.md) [25 期全年账](../results/us/us_nested_ge_results.md)

美国逐笔实验的 windows 给同账独立终值与成本，decisions 给每日预报与松弛界，bounds 给同步区块的单侧同时界，mark_bounds 给相同期权估价修订下的可达 ES 差。跨市场 ticket_floor 表将最低收费补差与融资影响分开。[选单与复现](../us_tail_fee_results.md) · [最低费归因](../ticket_floor_results.md)
