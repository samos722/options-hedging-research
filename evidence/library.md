# 历史报告与文献导航

> [数据与复算](README.md) · [答辩原件](../deliverables/defense_call_snowball_1205.pptx) · [答辩表格](defense.csv) · [项目首页](../README.md)
> 以下为原工作区复核记录。文中 cms 对应仓库根目录，外层实验现放在 supplement，早期报告见发布附件 08，第三方文献仅保留目录。

[返回复核报告](review.md) · [75 个研究目录](studies.md)

目录共 250 份 PDF。前 64 份为项目报告，其余为 177 份论文、讲义等资料及 9 本书或不同版本。已提取可读文字，重点核对与本次问题有关的章节。下表的页数和可检索性来自自动检查。可提取文字不代表图表和公式都完整，版本也不等于独立实验。

## 按问题定位原文

| 问题 | 文件与页码 | 读法 |
|---|---|---|
| 单份 Call 的“不追” | [卖出个股call对冲规则研究](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股call对冲规则研究.pdf</code>，第 1 页 | 看节费和敞口的贡献，不能将九批都赢外推为十类组合逐年过关。 |
| 旧版雪球 | [卖出个股雪球对冲规则研究](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股雪球对冲规则研究.pdf</code>，第 1、7–10 页 | 看敲入、敲出、未触发的不同结局，以及终止日平仓。 |
| 停几天、止损线 | [带教的两个问题_止损线和t+几](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/带教的两个问题_止损线和t+几.pdf</code>，第 1、10–16 页 | 均值减 1.5 倍标准差与整账尾部规则可能给出不同答案。 |
| 盘中 Call | [卖出个股call对冲_每30分钟_v2](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股call对冲_每30分钟_v2.pdf</code>，第 1、18 页 | 盘中抢在封板之前买到股票与周末降低交易频率是两种机制。 |
| 盘中雪球 | [卖出个股雪球对冲_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股雪球对冲_每30分钟.pdf</code>，第 1、17、19 页 | 开盘回吐、少数强势月份和额外成交成本都要单列。 |
| 波动率与费用 | [波动率和手续费_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/波动率和手续费_每30分钟.pdf</code>，第 1、3–5 页 | 只看历史波动率无法确定换手，Gamma 也会随波动率变化。 |
| 按股票特征定制 | [按股票特征定的对冲规则_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/按股票特征定的对冲规则_每30分钟.pdf</code>，第 1、3–4、14 页 | 区分检查本身有无价值和哪种条带更好。 |
| 方法总比较 | [雪球对冲方法比较_详细报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲方法比较_详细报告.pdf</code>，第 1、47、61–63 页 | 165 个方法；看去漂移、种子稳定性、模型局限。 |
| 网络究竟学到什么 | [雪球对冲_神经网络详细报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_神经网络详细报告.pdf</code>，第 1、44–45 页 | 训练漂移、系统性偏离和损益来源要拆开。 |
| 四种方法的盘中比较 | [雪球对冲_四种方法对比_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_四种方法对比_每30分钟.pdf</code>，第 27 页 | 网络集成和公式带相差很小，注意得分、额外盘中成本和期限曲线的前视说明。 |
| 整本账早期分组 | [call_分类账_推荐规则报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>archive/imports/20261123/call_分类账_推荐规则报告.pdf</code>，第 1–3 页 | 旧阶段分段和配对风险预算与现在不同。 |

## 研究依据和适用边界

以下是结合本地原文的阅读线索。论文提供理论或研究方法，不能直接验证这批 A 股账本的盈利。

- Lo_Wang_1995_Option_Pricing_Predictable_Returns（本地文献）。可预测收益会影响期权模型的经验实施。不能直接推出哪天对冲最好。
- Whalley_Wilmott_1999_The_Best_Hedging_Strategy（本地文献）。比例成本下的带边调整提供了简单对照。
- Bucci_Benzaquen_Lillo_Bouchaud_2019_Crossover_Linear_to_Square_Root_Impact（本地文献）。小单线性与大单平方根冲击的转换。原市场数据不能校准深市收盘竞价。
- Guo_Chang_2021_Options_Discrete_Dividends_Daily_Price_Limits_EFMA（本地文献）。有价格限制的股票期权估值，仍需单独模拟订单能否成交。
- Cui_Li_Zhang_2024_Pricing_Hedging_Autocallables_Markov_Chain（本地文献）。自动赎回结构的障碍与对冲调整，可帮助理解敲入附近的模型误差。
- 国泰君安期货_2022_期货复制雪球（本地文献）。指数雪球的期货复制案例，工具和本项目不同。
- Buehler_Murray_Pakkanen_Wood_2022_Deep_Hedging_Remove_the_Drift（本地文献）。去漂移训练可以帮助识别网络是否借方向暴露获利。
- Imaki_Imajo_Ito_Minami_Nakagawa_2021_No_Transaction_Band_Network（本地文献）。把不交易带写进网络结构，可与直接输出仓位对照。
- Ruf_Wang_2022_Hedging_Linear_Regressions_Neural_Networks（本地文献）。简单回归也可能取得类似对冲误差改善，应保留低复杂度基准。

## 旧演示文件

- [对冲规则研究](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/对冲规则研究.pptx</code>
- [雪球对冲方法比较_汇报初稿](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲方法比较_汇报初稿.pptx</code>

## 历史导出

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| [711只_手续费_逐年稳健性](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/711只_手续费_逐年稳健性.pdf</code> | 15 | 有文本 |
| [711只_手续费_逐年稳健性_v11](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/711只_手续费_逐年稳健性_v11.pdf</code> | 63 | 有文本 |
| [T+几_容忍天数](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/T+几_容忍天数.pdf</code> | 11 | 有文本 |
| [一页总结_第三阶段_加冲击成本](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/一页总结_第三阶段_加冲击成本.pdf</code> | 1 | 有文本 |
| [一页总结_给带教](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/一页总结_给带教.pdf</code> | 1 | 有文本 |
| [卖出call_对冲规则对比_前沿与评价指标](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出call_对冲规则对比_前沿与评价指标.pdf</code> | 30 | 有文本 |
| [卖出call对冲_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出call对冲_每30分钟.pdf</code> | 16 | 有文本 |
| [卖出个股call对冲_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股call对冲_每30分钟.pdf</code> | 16 | 有文本 |
| [卖出个股call对冲_每30分钟_v2](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股call对冲_每30分钟_v2.pdf</code> | 22 | 有文本 |
| [卖出个股call对冲规则研究](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股call对冲规则研究.pdf</code> | 8 | 有文本 |
| [卖出个股雪球对冲_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股雪球对冲_每30分钟.pdf</code> | 20 | 有文本 |
| [卖出个股雪球对冲规则研究](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/卖出个股雪球对冲规则研究.pdf</code> | 10 | 有文本 |
| [宏观条件_行业市场新闻](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/宏观条件_行业市场新闻.pdf</code> | 8 | 有文本 |
| [对冲效果按市值和行业拆开_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/对冲效果按市值和行业拆开_每30分钟.pdf</code> | 19 | 有文本 |
| [对冲规则推介_为什么比每日对冲好](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/对冲规则推介_为什么比每日对冲好.pdf</code> | 12 | 有文本 |
| [带教的两个问题_止损线和t+几](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/带教的两个问题_止损线和t+几.pdf</code> | 17 | 有文本 |
| [按股票特征定的对冲规则_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/按股票特征定的对冲规则_每30分钟.pdf</code> | 20 | 有文本 |
| [波动率和手续费_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/波动率和手续费_每30分钟.pdf</code> | 13 | 有文本 |
| [第三阶段_新成本口径下的对冲规则](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/第三阶段_新成本口径下的对冲规则.pdf</code> | 10 | 有文本 |
| [雪球对冲_四种方法对比](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_四种方法对比.pdf</code> | 19 | 有文本 |
| [雪球对冲_四种方法对比_每30分钟](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_四种方法对比_每30分钟.pdf</code> | 28 | 有文本 |
| [雪球对冲_四种方法对比_每30分钟_v10重训前](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_四种方法对比_每30分钟_v10重训前.pdf</code> | 27 | 有文本 |
| [雪球对冲_四种方法对比_每30分钟_草稿](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_四种方法对比_每30分钟_草稿.pdf</code> | 26 | 有文本 |
| [雪球对冲_神经网络详细报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲_神经网络详细报告.pdf</code> | 52 | 有文本 |
| [雪球对冲方法比较_最终报告_初稿](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲方法比较_最终报告_初稿.pdf</code> | 11 | 有文本 |
| [雪球对冲方法比较_详细报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/exports/雪球对冲方法比较_详细报告.pdf</code> | 66 | 有文本 |

## 旧版迭代

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| [711只_手续费_逐年稳健性_v10](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v10.pdf</code> | 43 | 有文本 |
| [711只_手续费_逐年稳健性_v2](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v2.pdf</code> | 21 | 有文本 |
| [711只_手续费_逐年稳健性_v3](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v3.pdf</code> | 24 | 有文本 |
| [711只_手续费_逐年稳健性_v4](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v4.pdf</code> | 26 | 有文本 |
| [711只_手续费_逐年稳健性_v5](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-01.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v5.pdf</code> | 28 | 有文本 |
| [711只_手续费_逐年稳健性_v6](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v6.pdf</code> | 32 | 有文本 |
| [711只_手续费_逐年稳健性_v7](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v7.pdf</code> | 34 | 有文本 |
| [711只_手续费_逐年稳健性_v8](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v8.pdf</code> | 35 | 有文本 |
| [711只_手续费_逐年稳健性_v9](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>report/historical_editions/711只_手续费_逐年稳健性_v9.pdf</code> | 40 | 有文本 |

## 正式报告

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| [04_cn_annual_portfolios](../deliverables/04_cn_annual_portfolios.pdf) | 14 | 有文本 |
| [06_cn_tail_constrained_rules](../deliverables/06_cn_tail_constrained_rules.pdf) | 15 | 有文本 |
| [07_cn_lots_and_liquidity](../deliverables/07_cn_lots_and_liquidity.pdf) | 12 | 有文本 |
| [08_cn_strict_annual](../deliverables/08_cn_strict_annual.pdf) | 12 | 有文本 |
| [09_cn_electronics_rotation](../deliverables/09_cn_electronics_rotation.pdf) | 4 | 有文本 |
| [10_cn_portfolio_uplift](../deliverables/10_cn_portfolio_uplift.pdf) | 15 | 有文本 |
| [11_cn_book_triggers](../deliverables/11_cn_book_triggers.pdf) | 12 | 有文本 |
| [12_cn_winner_attribution](../deliverables/12_cn_winner_attribution.pdf) | 14 | 有文本 |
| [13_cn_2014_2017](../deliverables/13_cn_2014_2017.pdf) | 14 | 有文本 |
| [14_cn_fee_objective](../deliverables/14_cn_fee_objective.pdf) | 14 | 有文本 |
| [15_cn_fee_annual_pnl](../deliverables/15_cn_fee_annual_pnl.pdf) | 18 | 有文本 |
| [15_low_turnover_inventory_brief](../deliverables/15_low_turnover_inventory_brief.pdf) | 6 | 有文本 |
| [15_low_turnover_trader_brief](../deliverables/15_low_turnover_trader_brief.pdf) | 4 | 有文本 |
| [16_low_turnover_monthly](../deliverables/16_low_turnover_monthly.pdf) | 6 | 有文本 |
| [17_friday_limit_retry](../deliverables/17_friday_limit_retry.pdf) | 3 | 有文本 |
| [18_friday_ww_edge](../deliverables/18_friday_ww_edge.pdf) | 3 | 有文本 |
| [19_cn_monthly_gates](../deliverables/19_cn_monthly_gates.pdf) | 11 | 有文本 |
| [20_cn_963_intraday](../deliverables/20_cn_963_intraday.pdf) | 71 | 有文本 |
| [21_cn_stagger_band_etf](../deliverables/21_cn_stagger_band_etf.pdf) | 8 | 有文本 |
| [22_cn_tail_frontier](../deliverables/22_cn_tail_frontier.pdf) | 8 | 有文本 |
| [23_cn_full_library](../deliverables/23_cn_full_library.pdf) | 53 | 有文本 |
| [26_cn_portfolio_picks](../deliverables/26_cn_portfolio_picks.pdf) | 11 | 有文本 |
| [27_cn_book_cases](../deliverables/27_cn_book_cases.pdf) | 12 | 有文本 |
| [28_cn_mechanisms](../deliverables/28_cn_mechanisms.pdf) | 6 | 有文本 |
| [29_cn_random100_grid](../deliverables/29_cn_random100_grid.pdf) | 9 | 有文本 |
| [31_cn_random100_frequency](../deliverables/31_cn_random100_frequency.pdf) | 2 | 有文本 |
| [31_cn_random100_stock_only](../deliverables/31_cn_random100_stock_only.pdf) | 2 | 有文本 |
| [40_cn_factorial288](../deliverables/40_cn_factorial288.pdf) | 13 | 有文本 |

## 导入存档

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| [call_分类账_推荐规则报告](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1) （08-archive-02.zip）<code>archive/imports/20261123/call_分类账_推荐规则报告.pdf</code> | 24 | 有文本 |

## 论文、讲义和其他参考材料

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| Ahmad_Wilmott_2005_Which_Free_Lunch_Delta_Hedging_Volatility_Arbitrage（本地文献） | 16 | 有文本 |
| Ahnouch_etal_2025_Structured_Notes_Path_Dependence_Greeks_ML_EFMA（本地文献） | 33 | 有文本 |
| Albanese_Tompaidis_2008_Small_TC_Asymptotics_Dynamic_Hedging（本地文献） | 25 | 有文本 |
| Almgren_2013_Option_Hedging_with_Market_Impact_abstract（本地文献） | 1 | 有文本 |
| Almgren_2013_Option_Hedging_with_Market_Impact_slides（本地文献） | 54 | 有文本 |
| Almgren_2016_PIMS_Lecture4_Execution_and_Option_Hedging_slides（本地文献） | 41 | 有文本 |
| Almgren_Chriss_2000_Optimal_Execution_Portfolio_Transactions（本地文献） | 42 | 有文本 |
| Almgren_Thum_Hauptmann_Li_2005_Direct_Estimation_of_Equity_Market_Impact（本地文献） | 26 | 有文本 |
| Altarovici_MuhleKarbe_Soner_2015_Asymptotics_Fixed_TC（本地文献） | 52 | 有文本 |
| Arzel_Lehdili_2026_Structural_Priors_NTB_Networks（本地文献） | 43 | 有文本 |
| Auh_Cho_2019_Uncoordinated_Hedging_and_Price_Chain_Reaction_Korea_ELS（本地文献） | 50 | 有文本 |
| Bailey_Borwein_Lopez_de_Prado_Zhu_2014_Pseudo_Mathematics_Financial_Charlatanism（本地文献） | 34 | 有文本 |
| Bailey_Borwein_Lopez_de_Prado_Zhu_2017_Probability_Backtest_Overfitting（本地文献） | 34 | 有文本 |
| Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio（本地文献） | 22 | 有文本 |
| Bakshi_Kapadia_2003_Delta_Hedged_Gains_Volatility_Risk_Premium（本地文献） | 40 | 有文本 |
| Baldacci_Bergault_Gueant_2021_Algorithmic_Market_Making_Options（本地文献） | 20 | 有文本 |
| Baldacci_Derchu_Manziuk_2020_Options_Market_Making_High_Dimension（本地文献） | 17 | 有文本 |
| Baltussen_Da_Lammers_Martens_2021_Hedging_Demand_Intraday_Momentum（本地文献） | 27 | 有文本 |
| Baltussen_Da_Soebhag_2025_End_of_Day_Reversal（本地文献） | 55 | 有文本 |
| Bank_Soner_Voss_2017_Hedging_with_Temporary_Price_Impact（本地文献） | 35 | 有文本 |
| Barzykin_Bergault_Gueant_2023_Algorithmic_Market_Making_Dealer_Markets_Hedging_Impact（本地文献） | 39 | 有文本 |
| Bennett_2014_Trading_Volatility_book（本地文献） | 317 | 有文本 |
| Bergault_Gueant_2021_Size_Matters_OTC_Market_Makers_Dimensionality_Reduction（本地文献） | 42 | 有文本 |
| Bertsimas_Kogan_Lo_2000_When_Is_Time_Continuous（本地文献） | 32 | 有文本 |
| Bogousslavsky_Muravyev_2023_Who_Trades_at_the_Close（本地文献） | 61 | 有文本 |
| Bosetti_Kandel_Rindi_2006_WP_How_to_Close_a_Stock_Market_Closing_Call_Auction（本地文献） | 39 | 有文本 |
| Bouchaud_2010_Price_Impact_Encyclopedia_Entry（本地文献） | 11 | 有文本 |
| Bouchaud_2018_Market_Impact_Short_Review_FIPS_slides（本地文献） | 21 | 有文本 |
| Bracha_Sakowski_Michankow_2025_DRL_ATM_SP500_Options_Hedging（本地文献） | 36 | 有文本 |
| Brokmann_etal_2015_Slow_Decay_of_Impact_in_Equity_Markets（本地文献） | 6 | 有文本 |
| Brugiere_Turinici_2025_Model_Free_Deep_Hedging_Light_Data（本地文献） | 27 | 有文本 |
| Bucci_Benzaquen_Lillo_Bouchaud_2019_Crossover_Linear_to_Square_Root_Impact（本地文献） | 5 | 有文本 |
| Bucci_Benzaquen_Lillo_Bouchaud_2020_Slow_Decay_of_Impact_ANcerno（本地文献） | 12 | 有文本 |
| Bucci_etal_2018_Co-impact_Crowding_Effects_Institutional_Trading（本地文献） | 30 | 有文本 |
| Buehler_2018_Deep_Hedging_Swissquote_Geneva_slides（本地文献） | 35 | 有文本 |
| Buehler_Gonon_Teichmann_Wood_2019_Deep_Hedging（本地文献） | 32 | 有文本 |
| Buehler_Horvath_Lyons_PerezArribas_Wood_2020_Data_Driven_Market_Simulator（本地文献） | 27 | 有文本 |
| Buehler_Mohan_Wood_2019_Deep_Hedging_Theory_to_Practice_Imperial_slides（本地文献） | 45 | 有文本 |
| Buehler_Murray_Pakkanen_Wood_2022_Deep_Hedging_Remove_the_Drift（本地文献） | 20 | 有文本 |
| Cao_etal_2021_Deep_Hedging_of_Derivatives_Using_RL（本地文献） | 21 | 有文本 |
| Cetin_Jarrow_Protter_Warachka_2006_Pricing_Options_Illiquidity_Theory_Empirical（本地文献） | 62 | 有文本 |
| Cetin_Soner_Touzi_2010_Option_Hedging_Small_Investors_Liquidity_Costs（本地文献） | 23 | 有文本 |
| Chen_2010_Option_Pricing_Hedging_TC_Stanford_PhD_Thesis（本地文献） | 108 | 有文本 |
| Chen_Gao_He_Jiang_Xiong_2019_Daily_Price_Limits_Destructive_Behavior（本地文献） | 16 | 有文本 |
| Chen_Li_2021_Data_Driven_Hedging_Stock_Index_Options_Deep_Learning（本地文献） | 9 | 有文本 |
| Clewlow_Hodges_1997_Optimal_Delta_Hedging_Under_Transaction_Costs（本地文献） | 25 | 文字很少，需翻页查看 |
| Comerton-Forde_Putnins_2007_WP_Measuring_Closing_Price_Manipulation（本地文献） | 48 | 有文本 |
| Cont_Tankov_Voltchkova_2007_Hedging_with_Options_Models_with_Jumps（本地文献） | 21 | 有文本 |
| Cont_Vuletic_2025_Data_Driven_Hedging_Generative_Models（本地文献） | 32 | 有文本 |
| Cornalba_Bouchaud_Potters_2002_Option_Pricing_Hedging_Temporal_Correlations（本地文献） | 16 | 有文本 |
| Corsi_2009_HAR_Realized_Volatility（本地文献） | 23 | 有文本 |
| Cui_Li_Zhang_2024_Pricing_Hedging_Autocallables_Markov_Chain（本地文献） | 45 | 有文本 |
| Davis_2006_Optimal_Hedging_with_Basis_Risk（本地文献） | 19 | 有文本 |
| Davis_Panas_Zariphopoulou_1993_European_Option_Pricing_TC（本地文献） | 24 | 有文本 |
| Derksen_Kleijn_deVilder_2019_Clearing_Price_Distributions_Call_Auctions（本地文献） | 36 | 有文本 |
| Derksen_Kleijn_deVilder_2020_Heavy_Tailed_Distributions_Closing_Auctions（本地文献） | 28 | 有文本 |
| Dongwu_Gao_2022_RPV_Intraday_Reversal_Overnight_Momentum（本地文献） | 26 | 有文本 |
| Dongwu_Wei_2018_Ideal_Reversal_Factor_Fine_Structure（本地文献） | 13 | 有文本 |
| Donier_Bonart_Mastromatteo_Bouchaud_2015_Minimal_Model_Nonlinear_Market_Impact（本地文献） | 20 | 有文本 |
| Dupret_Hainaut_Motte_2026_Deep_Kernel_Hedging（本地文献） | 40 | 有文本 |
| Durin_Rosenbaum_Szymanski_2023_Two_Square_Root_Laws_of_Market_Impact（本地文献） | 44 | 有文本 |
| Ekren_MuhleKarbe_2019_Portfolio_Choice_Small_Temporary_Transient_Impact（本地文献） | 45 | 有文本 |
| Francois_Gauthier_Godin_PerezMendoza_2024_Deep_vs_Delta_Hedging_Statistical_Arbitrage（本地文献） | 15 | 有文本 |
| Francois_Gauthier_Godin_PerezMendoza_2025_Deep_Hedging_with_Options_IV_Surface（本地文献） | 59 | 有文本 |
| Frazzini_Israel_Moskowitz_2012_Trading_Costs_of_Asset_Pricing_Anomalies（本地文献） | 67 | 有文本 |
| Frazzini_Israel_Moskowitz_2018_Trading_Costs（本地文献） | 88 | 有文本 |
| Frey_1998_Perfect_Option_Hedging_for_a_Large_Trader（本地文献） | 30 | 有文本 |
| Frey_Stremme_1997_Market_Volatility_Feedback_Dynamic_Hedging_WP（本地文献） | 26 | 有文本 |
| Gao_Han_Li_Xiong_2019_WP_Overnight_Momentum_Late_Informed_Trading_China（本地文献） | 44 | 有文本 |
| Garleanu_Pedersen_2013_Dynamic_Trading_Predictable_Returns_TC_NBER（本地文献） | 47 | 有文本 |
| Goyal_Jegadeesh_Wu_2026_Price_Impact_Closing_Opening_Auctions_JFQA（本地文献） | 36 | 有文本 |
| Guasoni_Weber_2015_Nonlinear_Price_Impact_Portfolio_Choice_slides（本地文献） | 135 | 有文本 |
| Gueant_2016_Financial_Mathematics_of_Market_Liquidity_TOC（本地文献） | 7 | 有文本 |
| Gueant_Pu_2017_Option_Pricing_Hedging_Execution_Costs_Market_Impact_arXiv（本地文献） | 35 | 有文本 |
| Guo_Chang_2021_Options_Discrete_Dividends_Daily_Price_Limits_EFMA（本地文献） | 46 | 有文本 |
| Haitong_2024_Stock_Factor_Series_95_Impact_Cost_Prediction（本地文献） | 19 | 有文本 |
| Han_Zhao_Chen_Guo_2022_Shanghai_Closing_Call_Auction_Market_Quality（本地文献） | 51 | 有文本 |
| Hansen_2005_Test_Superior_Predictive_Ability（本地文献） | 16 | 有文本 |
| Hansen_Lunde_Nason_2011_Model_Confidence_Set（本地文献） | 45 | 有文本 |
| Harvey_Liu_2015_Backtesting（本地文献） | 17 | 有文本 |
| Harvey_Liu_Zhu_2016_Cross_Section_Expected_Returns（本地文献） | 64 | 有文本 |
| He_Sutter_Gonon_2025_Distributional_Adversarial_Deep_Hedging（本地文献） | 33 | 有文本 |
| Hillion_Suominen_2004_Manipulation_of_Closing_Prices（本地文献） | 25 | 有文本 |
| Hodges_Clewlow_1993_Optimal_Delta_Hedging_TC_FORC_Preprint_93-36（本地文献） | 34 | 文字很少，需翻页查看 |
| Hull_2017_Optimal_Delta_Hedging_NYU_slides（本地文献） | 20 | 有文本 |
| Hull_White_2017_Optimal_Delta_Hedging_for_Options（本地文献） | 34 | 有文本 |
| Imaki_Imajo_Ito_Minami_Nakagawa_2021_No_Transaction_Band_Network（本地文献） | 19 | 有文本 |
| Kallsen_MuhleKarbe_2015_Option_Pricing_Hedging_Small_Transaction_Costs（本地文献） | 20 | 有文本 |
| Kamal_Derman_1999_When_You_Cannot_Hedge_Continuously（本地文献） | 6 | 有文本 |
| Kennedy_Forsyth_Vetzal_2009_Dynamic_Hedging_Jump_Diffusion_TC（本地文献） | 27 | 有文本 |
| Khandani_Lo_2007_What_Happened_to_the_Quants_Aug2007（本地文献） | 58 | 有文本 |
| Kissell_2015_Trading_Cost_Models_Multiple_Asset_Classes_Northfield_slides（本地文献） | 36 | 有文本 |
| Kolm_Ritter_2019_Dynamic_Replication_Hedging_RL（本地文献） | 16 | 有文本 |
| Kumar_2026_Deep_Hedging_Realistic_Frictions_Bitcoin_Options（本地文献） | 14 | 有文本 |
| Kyle_Obizhaeva_2016_Market_Microstructure_Invariance_Empirical_Hypotheses（本地文献） | 68 | 有文本 |
| Kyle_Obizhaeva_2018_The_Market_Impact_Puzzle（本地文献） | 19 | 有文本 |
| Li_Wang_Li_2018_Closing_Price_Manipulation_Liquidity_China_JFR（本地文献） | 18 | 有文本 |
| Liu_2004_Optimal_Consumption_Investment_TC_Multiple_Risky_Assets（本地文献） | 50 | 有文本 |
| Liu_MuhleKarbe_Weber_2017_Rebalancing_Linear_Quadratic_Costs（本地文献） | 30 | 有文本 |
| Liu_Yong_2005_Option_Pricing_Illiquid_Underlying_Asset_Market（本地文献） | 32 | 有文本 |
| Lo_Wang_1995_Option_Pricing_Predictable_Returns（本地文献） | 55 | 有文本 |
| Loeper_2018_Option_Pricing_Linear_Market_Impact_Nonlinear_BS_arXiv（本地文献） | 46 | 有文本 |
| Lou_Polk_Skouras_2019_Tug_of_War_Overnight_Intraday（本地文献） | 22 | 有文本 |
| Ludkovski_Saporito_2022_KrigHedge_GP_Delta_Hedging（本地文献） | 37 | 有文本 |
| Luoma_2010_Option_Hedging_TC_Lund_MSc_Thesis（本地文献） | 33 | 有文本 |
| Ma_2025_Deep_Hedging_to_Manage_Tail_Risk（本地文献） | 59 | 有文本 |
| Martin_2012_Optimal_Multifactor_Trading_Proportional_TC（本地文献） | 30 | 有文本 |
| Mastromatteo_Toth_Bouchaud_2014_Agent_Based_Latent_Liquidity_Concave_Impact（本地文献） | 20 | 有文本 |
| Merton_1976_Option_Pricing_Discontinuous_Returns（本地文献） | 20 | 有文本 |
| Mikkila_Kanniainen_2023_Empirical_Deep_Hedging_slides（本地文献） | 32 | 有文本 |
| Monoyios_2004_Utility_Based_Strategies_Hedging_Basis_Risk（本地文献） | 11 | 有文本 |
| Moreau_MuhleKarbe_Soner_2017_Trading_with_Small_Price_Impact（本地文献） | 46 | 有文本 |
| Moro_etal_2009_Market_Impact_Trading_Profile_Hidden_Orders_SFI_WP（本地文献） | 10 | 有文本 |
| MuhleKarbe_Reppen_Soner_2017_Primer_Portfolio_Choice_Small_TC（本地文献） | 30 | 有文本 |
| Nanyonga_Davison_2025_Hedging_Portfolio_Options_One_Asset_TC（本地文献） | 14 | 有文本 |
| Neagu_Godin_Simard_Kosseim_2024_Deep_Hedging_with_Market_Impact（本地文献） | 13 | 有文本 |
| Nian_Coleman_Li_2018_Learning_MV_Discrete_Hedging_from_Market（本地文献） | 22 | 有文本 |
| Patton_2011_Volatility_Forecast_Comparison_Imperfect_Proxies（本地文献） | 11 | 有文本 |
| Pearson_Poteshman_White_2006_WP_Option_Trading_Impact_on_Stock_Prices（本地文献） | 47 | 有文本 |
| Pickard_Lawryshyn_2023_DRL_Option_Hedging_Review（本地文献） | 19 | 有文本 |
| Pochart_Bouchaud_2004_Min_Local_Expected_Shortfall_Hedging（本地文献） | 23 | 有文本 |
| Poddar_2026_Uncertainty_Aware_Deep_Hedging（本地文献） | 16 | 有文本 |
| Politis_Romano_1994_Stationary_Bootstrap（本地文献） | 11 | 文字很少，需翻页查看 |
| Possamai_Soner_Touzi_2015_Homogenization_Small_TC_Multidimensional（本地文献） | 44 | 有文本 |
| Possamai_Soner_Touzi_2015_Small_TC_Multidimensional（本地文献） | 44 | 有文本 |
| Potters_Bouchaud_Sestovic_2001_Hedged_Monte_Carlo（本地文献） | 5 | 有文本 |
| Qi_2023_Effectiveness_of_Price_Limits_ChiNext（本地文献） | 14 | 有文本 |
| Qiao_Dam_2020_Overnight_Return_Puzzle_T1_Rule_China（本地文献） | 14 | 有文本 |
| Qiao_Wan_2024_Enhancing_BS_Delta_Hedging_Deep_Learning（本地文献） | 36 | 有文本 |
| Ren_Zhou_2011_Analysis_of_Trade_Packages_Chinese_Stock_Market_SZSE（本地文献） | 23 | 有文本 |
| Rogers_Singh_2007_Cost_of_Illiquidity_Effects_on_Hedging_preprint（本地文献） | 18 | 有文本 |
| Romano_Wolf_2003_Stepwise_Multiple_Testing_WP_UPF712（本地文献） | 36 | 有文本 |
| Romano_Wolf_2005_Stepwise_Multiple_Testing_Data_Snooping（本地文献） | 46 | 有文本 |
| Romano_Wolf_2016_Efficient_Adjusted_P_Values_Stepdown（本地文献） | 7 | 有文本 |
| Ruf_Wang_2020_Neural_Networks_Option_Pricing_Hedging_Review（本地文献） | 32 | 有文本 |
| Ruf_Wang_2022_Hedging_Linear_Regressions_Neural_Networks（本地文献） | 29 | 有文本 |
| Said_2019_How_Option_Hedging_Shapes_Market_Impact（本地文献） | 48 | 有文本 |
| Said_2022_Market_Impact_Empirical_Evidence_Theory_Practice（本地文献） | 39 | 有文本 |
| Sakuma_2026_Robust_HVA_Deep_Hedging_Frictions（本地文献） | 16 | 有文本 |
| Salek_Challet_MuniToke_2023_Price_Impact_Equity_Auctions_Zero_Then_Linear（本地文献） | 32 | 有文本 |
| Sato_Kanazawa_2024_Strict_Universality_Square_Root_Law_TSE（本地文献） | 34 | 有文本 |
| Schneider_etal_2026_Adversarial_Deep_Hedging_Nonstationary（本地文献） | 59 | 有文本 |
| Seasholes_Wu_2007_Predictable_Behavior_Profits_Attention（本地文献） | 22 | 有文本 |
| Sharma_etal_2024_Distributional_RL_Hedging_Structured_Products（本地文献） | 8 | 有文本 |
| Sharma_etal_2024_Hedging_Pricing_Structured_Products_Multiple_Underlyings（本地文献） | 7 | 有文本 |
| SRP_OIC_2015_Structured_Products_and_Listed_Equity_Options_in_Europe_Part1（本地文献） | 59 | 有文本 |
| Tankov_2010_Pricing_and_Hedging_Gap_Risk（本地文献） | 21 | 有文本 |
| Toth_etal_2011_Anomalous_Price_Impact_Critical_Nature_of_Liquidity（本地文献） | 16 | 有文本 |
| Wang_2021_Statistical_Hedging_Neural_Networks_PhD_Thesis（本地文献） | 170 | 有文本 |
| Weber_2020_Nonlinear_Price_Impact_Research_Highlight（本地文献） | 1 | 有文本 |
| Whalley_2006_Optimal_Partial_Hedging_Small_Transaction_Costs（本地文献） | 41 | 有文本 |
| Whalley_Wilmott_1999_The_Best_Hedging_Strategy（本地文献） | 5 | 有文本 |
| White_2000_Reality_Check_Data_Snooping（本地文献） | 30 | 有文本 |
| Zakamouline_2003_European_Option_Pricing_Hedging_Fixed_Proportional_TC_WP（本地文献） | 43 | 有文本 |
| Zakamouline_2005_Optimal_Hedging_of_Options_with_Transaction_Costs（本地文献） | 29 | 有文本 |
| Zakamouline_2008_Hedging_Option_Portfolios_Several_Assets_TC_Nonlinear_PDE（本地文献） | 22 | 有文本 |
| Zarinelli_Treccani_Farmer_Lillo_2015_Beyond_the_Square_Root（本地文献） | 38 | 有文本 |
| Zernikov_2026_What_Does_Deep_Hedging_Actually_Learn（本地文献） | 34 | 有文本 |
| Zhou_2012_Universal_Price_Impact_Functions_Individual_Trades_SZSE（本地文献） | 24 | 有文本 |
| 东证期货_2022_期权策略专题五_基于择时的波动率做空以及Delta动态对冲（本地文献） | 28 | 有文本 |
| 中信建投期货_邓璎函_约2014_期权的Delta对冲策略对比分析（本地文献） | 11 | 有文本 |
| 中国期货业协会_2025_期货风险管理公司衍生品交易业务管理规则（本地文献） | 15 | 有文本 |
| 中国证券业协会刊物_2022_证券行业场外衍生品市场发展情况与政策建议_节选（本地文献） | 5 | 有文本 |
| 中国证监会_2026_衍生品交易监督管理办法试行_立法说明（本地文献） | 4 | 有文本 |
| 中国证监会_2026_衍生品交易监督管理办法试行_第234号令（本地文献） | 14 | 有文本 |
| 中粮期货_对外经贸大学_约2018_场外衍生产品估值与风险分析（本地文献） | 34 | 有文本 |
| 北航经管案例_2024_优化雪球产品跨越剧跌行情_教学案例（本地文献） | 11 | 有文本 |
| 国泰君安期货_2022_期货复制雪球（本地文献） | 7 | 有文本 |
| 国联证券_2024_雪球敲入对市场影响研究（本地文献） | 12 | 有文本 |
| 国金证券_2024_近期市场环境下的低波FOF组合优化_雪球对冲与贴水（本地文献） | 9 | 有文本 |
| 基于深度强化学习的障碍期权对冲策略-王英（本地文献） | 62 | 有文本 |
| 李滨_陈春秀_2025_复杂结构场外衍生品对冲交易风险特征与多维管控（本地文献） | 12 | 有文本 |
| 深交所_2016_Trading_Rules_of_Shenzhen_Stock_Exchange_slides（本地文献） | 25 | 有文本 |
| 深交所综合研究所_陈炜_约2005_中小企业板收盘集合竞价制度研究（本地文献） | 57 | 有文本 |
| 理论数学_2025_雪球期权的定价机制与动态解码（本地文献） | 15 | 有文本 |
| 金融市场研究_2022_罗东原_证券公司场外衍生品业务发展现状及展望（本地文献） | 8 | 有文本 |
| 金融市场研究_2025_复杂结构场外衍生品对冲交易风险特征与多维管控（本地文献） | 12 | 有文本 |

## 书籍与译本

| 入口 | 页数 | 文字抽取 |
|---|---:|---|
| Bouzoubaa_Osseiran_奇异期权与混合产品_中译本_2014（本地文献） | 437 | 文字很少，需翻页查看 |
| deWeert_2008_Exotic_Options_Trading（本地文献） | 205 | 有文本 |
| deWeert_奇异期权交易_中译本_2015（本地文献） | 148 | 文字很少，需翻页查看 |
| Kabanov_Liptser_Stoyanov_2006_Shiryaev_Festschrift（本地文献） | 659 | 有文本 |
| Natenberg_2015_Option_Volatility_and_Pricing_2e（本地文献） | 588 | 有文本 |
| Passarelli_2012_Trading_Options_Greeks_2e（本地文献） | 345 | 有文本 |
| Sinclair_2010_Option_Trading（本地文献） | 321 | 有文本 |
| Taleb_1997_Dynamic_Hedging（本地文献） | 515 | 文字很少，需翻页查看 |
| Taleb_动态对冲_管理普通期权与奇异期权_中译本（本地文献） | 460 | 文字很少，需翻页查看 |
