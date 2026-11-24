# A 股逐类组合的年度对冲推荐

随机 50／100 只、六行业分散、五个单一行业、成交额高低和波动率高低组合，以同账每日 Delta 为基准。此目录的 CSV 保存原七种替代的比较。当前推荐表已合入低波动组的 LPR 切换结果。[逐组合推荐](results.md) · [两页 PDF](../../deliverables/04_cn_annual_portfolios.pdf) · [低波动新增账](../20261123_cn_lowvol_rotation/results.md)

## 复算

在完整桌面仓库中，使用 Python 3.12 以及项目已有的 NumPy、pandas、SciPy、Numba 依赖。从本目录依次执行以下命令。生成 PDF 另需 ReportLab 和支持中文的 TrueType 字体，可传入 `--font` 与 `--bold`。

```text
python inputs.py
python evaluate.py
python verify.py
python make_pdf.py
```

`inputs.py` 从 `final_book283`、`final_book292` 的逐股行情与日期数据及 `final_book314` 的行业分类重建 134 个原有起息月。2016 年初四个月来自 `dl9_call290_h1617`，2018–2020 年各年 1 月、7 月取自 `dl9_call_RA_train` 中标记 real 的行情，延长部分用已对齐的实际报价日、波动率、成交额和限价方向补足。提前起息或挂起导致当月首个市场交易日无报价的标的不能入选。每月输入与逐本金额存放在本机 `outputs/20261123_cn_portfolio_recommendations/`。

其中 10,752 条合约及候选相位现金账已经与既有独立实现逐项相符。原 252 报价日情景在可对照数据上，每日净 P&L 和 WW 相对每日净差的最大重放误差分别为每份合约 0.031 bp 以内、0.006 bp 以内。用单独的最低 300 项算法核实 4,576 行年度尾部与均值，再独立重复全部排序。[逐月审计](audit.csv) · [完整年份和缺口](coverage.csv)

`annual.csv` 表示逐组、逐年、逐规则和成交情景的绝对及相对人民币净收益。每月 500 本不重复抽取的是每本账内的股票，不同账之间可以持有同股。`candidate_scores.csv` 列出各规则通过年数、平均净增、最弱年尾部及成交次数。`recommendations.csv` 同时列出回顾性选择和 2024 年初只看已结清资料时的选择。
