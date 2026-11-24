# A 股十类组合的整本风险调仓

每类组合比较 25 条规则，沿用原始费率、起息日名册和 300 万元单份期权名义。2025 年已经结清的 5,500 本参与选择。推荐报告含十页附录，每类各一页；完整年度与不足全年的 2025 年均有单独账本统计。[推荐及归因](results.md) · [逐组合 PDF](../../deliverables/04_cn_annual_portfolios.pdf) · [研究登记](protocol.md)

## 复算

在含原始本地行情缓存的仓库安装 maintenance/requirements-research.txt，然后依次运行本目录的 replay_books.py、summarize.py、verify.py。最后运行 publish.py 生成报告，需要 pandas、reportlab 和可嵌入的中文正体、粗体字体。默认字体为 Windows 等线，其他系统可传 --font 和 --bold。replay_books.py 支持 --start YYYYMM、--end YYYYMM 和 --threads，每月全部结清并校验后才写缓存，可断点续跑。

- [深市股票行情与月度输入](../20261123_cn_portfolio_recommendations/inputs.py)含实际股票价格路径、涨跌停方向、波动率、成交额、固定行业分类和起息前 60 日历史。沿用研究库存和还原的年度合约，交易为模型成交。
- [2025 起息月份与宏观源](../20261123_cn_lowvol_rotation/sources.py)沿用已核验的 7 月路径和 11 月周年行情、一年期 LPR 与沪深 300 指数。期权收支为模型平值个股看涨的权利金与实际标的结算价形成的到期支付。
- 新增三种有方向的敞口预算和一种随整本回撤切换的规则。每笔成交按原费率和冲击函数扣款，涨跌停或停牌不能成交。资金成本沿用原账按相邻有效报价之间的持仓计提，每次按 2% / 252。
- [逐年结果](annual.csv)含 3,250 行。gain_cny、saved_cny、other_cny 为整本相较每日的平均净改善、交易费节省和其余损益。tail_ 前缀对应分别选出的最差 5%。tail_same_books_saved_cny 用候选最差账作共同样本，tail_cost_mix_cny 是不同尾样本带来的每日成本差，二者合计为 tail_saved_cny。common_tail_books 为两组最差账交集。
- [排名](ranking.csv)与[推荐表](decision_table.csv)中的 recent_ 字段对应 2025 年，bp 分母为整本名义本金。全期尾均值按每年尾样本数加权。成本占比按有符号的净改善计算，分母为零时留空。各组抽样复用了行情，775,000 本不代表独立市场事件。
- 每份月账重新核对旧九组 21 条规则的逐本净 P&L 和成交笔数。四条新规则另走现金与库存复算，并检查回撤所用的终值与最终交割账一致。每组每日对照及单行业分组预算等于整本预算均有程序断言。
