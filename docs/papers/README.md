# 对冲策略相关文献（2026-10-31 整理）

> 本仓库保存原工作区的阅读笔记和书目，PDF 仅保留在本地。参见[文献导航](../../evidence/library.md)。

书（de Weert、Sinclair、Taleb 等 8 本，2026-11-02 用户提供）另放在 [../books/README.md](../books/README.md)。

能免费拿到的都下载到本目录；付费期刊只列引用和链接。每条写了它讲什么、和本课题哪部分有关。摘要以外的内容我还没有逐篇细读，"主要结论"来自摘要和检索摘录，用之前请对照原文。

（2026-11-01 补记：Hull–White、Buehler 等、Cao 等、Pickard–Lawryshyn、Gârleanu–Pedersen、Baltussen 等、Bogousslavsky–Muravyev 这七条已对照全文核对，表中标"核对"的句子是据正文改过的；其余条目仍以摘要为准。）

对冲研究大致分五条线：

1. 有交易成本时怎么调；
2. 用什么 delta；
3. 数据驱动 / 机器学习；
4. 对冲后损益说明什么；
5. 对冲交易对价格的影响。

本课题的"收盘位置 > 0.8 的日子不追"落在第 1 条和第 5 条线的交叉处。

## 1. 有交易成本时，什么时候调、调多少（不交易带）

| 文件 | 引用 | 讲什么 | 和本课题 |
|---|---|---|---|
| `Zakamouline_2005_Optimal_Hedging_of_Options_with_Transaction_Costs.pdf` | Zakamouline, V. I. Optimal Hedging of Options with Transaction Costs. EFMA 2005 年会论文 | 基于效用的最优对冲（Hodges–Neuberger 路线）没有解析解；给出不交易带的近似公式，并做了与其他方法的比较 | 我们的 WW 带宽就是这条路线的渐近版本 |
| `Whalley_2006_Optimal_Partial_Hedging_Small_Transaction_Costs.pdf` | Whalley, A. E. (2006). Optimal partial hedging of options with small transaction costs. 工作论文 | 用渐近分析推导小交易成本下的最优对冲；对冲资产与标的不完全相关时的情形 | 不是 1997 年 Whalley–Wilmott 那篇（见下面的付费列表），但方法相同 |

付费、未下载（引用信息凭记忆整理，引用前请核对）：

- Leland, H. E. (1985). Option pricing and replication with transactions costs. *Journal of Finance* 40(5), 1283–1301。离散对冲 + 交易成本的开山之作：用调高的波动率定价。
- Hodges, S. D., & Neuberger, A. (1989). Optimal replication of contingent claims under transaction costs. *Review of Futures Markets* 8, 222–239。效用框架，最早推出不交易带。
- Davis, M. H. A., Panas, V. G., & Zariphopoulou, T. (1993). European option pricing with transaction costs. *SIAM Journal on Control and Optimization* 31(2), 470–493。把问题严格化为奇异随机控制。
- Whalley, A. E., & Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. *Mathematical Finance* 7(3), 307–324。小成本渐近下的带宽公式，半宽 ∝（成本 × Γ²）^(1/3)，也就是本项目 `ww_halfwidth` 用的形式。
- Barles, G., & Soner, H. M. (1998). Option pricing with transaction costs and a nonlinear Black–Scholes equation. *Finance and Stochastics* 2, 369–397。带的中心要做波动率调整，不一定在 BS delta。
- Martellini, L., & Priaulet, P. (2002). Competing methods for option hedging in the presence of transaction costs. *Journal of Derivatives* 9(3), 26–38。[链接](https://jod.pm-research.com/content/9/3/26)。用均值–方差框架比较时间触发、价格触发、多尺度、最优控制四类方法。（2026-11-01 更正：仍未拿到全文。检索到的摘要片段说，在比例成本、常数波动率下，"最优控制 / delta 触发"明显优于单尺度定期、多尺度和价格触发。原来写的"排序取决于仓位类型和风险偏好"出自 Zakamulin 2009 的摘要，不是这一篇。）

## 2. 用什么 delta

| 文件 | 引用 | 讲什么 | 和本课题 |
|---|---|---|---|
| `Hull_White_2017_Optimal_Delta_Hedging_for_Options.pdf` | Hull, J., & White, A. (2017). Optimal delta hedging for options. *Journal of Banking & Finance* 82, 180–190（作者接受稿） | 最小方差 delta = BS delta + vega × 预期隐含波动率对股价的导数。核对：这个导数拟合成 δ_BS 的二次函数再除以 S√T（δ_BS 当作 moneyness 的度量）；用 36 个月滚动估参数，在下一个月做样本外检验（2007-01 至 2015-08），显著性用 Newey–West（30 阶）。SSE 降幅：标普 500 的 call 25.7%、put 22.5%；道指 30 只成分股的 call 10.3%、put 2.5%（Table 3），平值个股 call 约 15% | 我们按它的形式查过量级（`src/mv_delta.py`）：个股上只用以前年份的系数，逐日误差约降 1.5% |
| `Hull_2017_Optimal_Delta_Hedging_NYU_slides.pdf` | Hull, J. (2017). NYU Stern 波动率会议报告幻灯片 | 同上，含各类期权的方差降幅图表 | 快速看结论用 |

## 3. 数据驱动 / 机器学习对冲

| 文件 | 引用 | 讲什么 | 和本课题 |
|---|---|---|---|
| `Buehler_Gonon_Teichmann_Wood_2019_Deep_Hedging.pdf` | Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8), 1271–1291（arXiv 1802.03042） | 用神经网络直接学对冲策略，目标是期末损益（含交易成本）的凸风险度量，如 CVaR。核对：本文件是 arXiv v1（2018-02），不是期刊版；数值实验全部是风险中性测度下的 Heston 模拟（30 天期权、每日调仓，在 10⁶ 条新路径上做样本外评价），没有用实证数据 | 评价标准与我们的 CVaR、确定性等价同一思路：先写明风险度量，再比规则 |
| `Imaki_Imajo_Ito_Minami_Nakagawa_2021_No_Transaction_Band_Network.pdf` | Imaki, S., Imajo, K., Ito, K., Minami, K., & Nakagawa, K. (2021). No-transaction band network: A neural network architecture for efficient deep hedging. arXiv 2103.01775 | 核对：普通 deep hedging 的网络输出下一期持仓 δ_{t+1} = NN(I_t, δ_t)，因为要以当前持仓为输入（action dependence）而难训练；改成网络只输出不交易带 [b_l, b_u] = NN(I_t)，持仓 = clamp(δ_t, b_l, b_u)。证明对足够光滑的效用和收益，不交易带策略都是最优的（推广 Davis 等 1993）。实验是 GBM 模拟，成本率 4.5e-5 到 6.7e-3，学出的带接近 Whalley–Wilmott 渐近解，训练比普通网络快、结果更好 | 第 19 步：用它在真实数据上学卖出 call 的对冲条带（2026-11-02 下载） |
| `Cao_etal_2021_Deep_Hedging_of_Derivatives_Using_RL.pdf` | Cao, J., Chen, J., Hull, J., & Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. *Journal of Financial Data Science* 3(1), 10–27 | 强化学习对冲，目标是"对冲成本均值 + k × 标准差"。核对：k = 1.5；数据是 GBM 和 SABR 模拟，交易成本 1%（比我们高两个数量级）；每日调仓时，目标函数比 delta 对冲改善 16.6%（1 个月期权）和 29.0%（3 个月期权） | 同上；k 和我们确定性等价里的 γ 作用类似，但这里乘的是标准差，不是方差 |
| `Pickard_Lawryshyn_2023_DRL_Option_Hedging_Review.pdf` | Pickard, R., & Lawryshyn, Y. (2023). Deep reinforcement learning for dynamic stock option hedging: A review. *Mathematics* 11(24), 4943 | 17 项深度强化学习对冲研究的综述：数据多用几何布朗运动模拟，奖励多为均值–方差，对照基准是 BS delta。核对：17 篇中只有 3 篇用实证数据训练，4 篇做了"模拟训练、实盘检验"，其中一篇在实盘上明显变差；还有一篇用随机 70/30 切分训练集和检验集 | 了解这类文献怎么设定实验、怎么评价 |

## 4. 对冲后的损益本身说明什么

| 文件 | 引用 | 讲什么 | 和本课题 |
|---|---|---|---|
| `Bakshi_Kapadia_2003_Delta_Hedged_Gains_Volatility_Risk_Premium.pdf` | Bakshi, G., & Kapadia, N. (2003). Delta-hedged gains and the negative market volatility risk premium. *Review of Financial Studies* 16(2), 527–566 | delta 对冲后损益的平均，反映的是波动率风险溢价 | 解释了我们每日对冲平均 −81bp：期权费按模型价收，没有波动率溢价。这和对冲规则无关，所以规则要在同一份合约上配对相减来比 |

## 5. 对冲交易对价格的影响（收盘价格压力）

| 文件 | 引用 | 讲什么 | 和本课题 |
|---|---|---|---|
| `Pearson_Poteshman_White_2006_WP_Option_Trading_Impact_on_Stock_Prices.pdf` | Pearson, N. D., Poteshman, A. M., & White, J. (2006). Does option trading have a pervasive impact on underlying stock prices? 工作论文早期版本 | 期权做市商的对冲调仓会影响股票波动，不经由信息渠道 | 正式发表版本是 Ni, Pearson, Poteshman & White (2021), *Review of Financial Studies* 34(4), 1952–1986，[SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2867461)。摘要称有期权的股票日绝对收益约 13% 可归于对冲调仓 |
| `Baltussen_Da_Lammers_Martens_2021_Hedging_Demand_Intraday_Momentum.pdf` | Baltussen, G., Da, Z., Lammers, S., & Martens, M. (2021). Hedging demand and market intraday momentum. *Journal of Financial Economics* 142, 377–403 | short gamma 的对冲要顺着行情交易，造成收盘前 30 分钟的日内动量，之后几天回吐；净 gamma 为负的日子更明显。核对：研究对象是 60 多个股指、债券、商品、外汇期货（市场层面），不是个股，也没有按个股分组。动量只在 NGE<0 的日子显著（β = 6.63，t = 4.78），NGE ≥ 0 时不显著。股指期货最后半小时收益在之后 1 天的回吐系数为 −0.145（t = −1.70），2 天为 −0.29（t = −3.16） | 收盘价被对冲需求推过头、之后回吐，正是我们"收盘位置 > 0.8 的次日回调"可能的机制 |
| `Bogousslavsky_Muravyev_2023_Who_Trades_at_the_Close.pdf` | Bogousslavsky, V., & Muravyev, D. (2023). Who trades at the close? Implications for price discovery and liquidity. *Journal of Financial Markets* 66（本文件是 2021 年 6 月工作论文版） | 收盘集合竞价的价格偏离大部分是暂时的：约 85% 到第二天早上回去，属于没有信息的价格压力。核对：这里的偏离指竞价收盘价相对 16:00 中间价的偏离，平均绝对值只有 8.1bp（半个价差是 7.6bp），68.5% 的收盘价就等于收盘前的买一或卖一价；收盘前最后 5 分钟的收益只回吐约 19%。样本是美股 2010–2018 | 同上，收盘价格压力会回吐的直接证据（美股） |
| `Garleanu_Pedersen_2013_Dynamic_Trading_Predictable_Returns_TC_NBER.pdf` | Gârleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance* 68(6)（本文件是 NBER 工作论文 15205） | 有可预测收益又有交易成本时，最优交易是向"目标仓位"部分靠拢，并提前考虑信号的衰减。核对："部分靠拢"是二次（冲击）成本下的结论，作者自己说明比例成本下的最优解不同（会出现不交易区间）；我们只算比例手续费。实证用的是商品期货，预测回归是全样本内估计（作者承认）；半衰期 2.4 天的 5 日信号在最优策略里权重被压低 | 本课题"必须做的对冲调仓，按可预测的回调安排时机"的一般理论框架 |

## 国内资料（雪球、场外衍生品对冲）

| 文件 | 来源 | 讲什么 |
|---|---|---|
| `金融市场研究_2025_复杂结构场外衍生品对冲交易风险特征与多维管控.pdf` | 李滨、陈春秀，《金融市场研究》2025 年 11 月（总第 162 期） | 证券公司视角：模型和参数偏差、障碍附近希腊值跳变、限亏雪球等结构对对冲的影响，以及风险管理做法 |
| `国联证券_2024_雪球敲入对市场影响研究.pdf` | 国联证券研究所金融工程专题，分析师陆豪，2024-01-22 | 雪球的敲入敲出与 delta 对冲行为；估算中证 500 / 1000 雪球存量，以及 2023-12 至 2024-01 集中敲入对市场的冲击。结论是正 gamma 的对冲会平抑波动 |

## 其他网页（不是论文，前面讨论场外个股期权条款时用到）

- [华润证券：当标的发生除权除息时，期权合约会如何调整？](https://www.crsec.com.cn/content/details1515310378502545409_1549317610911485953.html)：含一份场外期权确认书的期初价格调整示例。
- [浅析场外个股期权的价格：理论价值与券商报价（知乎）](https://zhuanlan.zhihu.com/p/33665742)

## 2026-11-01 补充（约 65 份，方法和结果部分大多读过）

综合整理和对照见 [../对冲策略文献综述.md](../对冲策略文献综述.md)。下面每条一句话；"只看摘要"的单独标出。

### A. 离散对冲与交易成本：理论和比较研究

- `Kamal_Derman_1999_When_You_Cannot_Hedge_Continuously.pdf`：Kamal（Derman 组），Goldman Sachs 1998 / Risk 1999。离散对冲误差 σ ≈ √(π/4)·vega·σ/√N，近似正态、均值约 0。
- `Bertsimas_Kogan_Lo_2000_When_Is_Time_Continuous.pdf`：JFE 55。误差 ∝ 1/√N；平值附近最大；均值回复改变误差分布；漂移只是二阶效应。
- `Clewlow_Hodges_1997_Optimal_Delta_Hedging_Under_Transaction_Costs.pdf`：JEDC 21（扫描件，页面旋转 270°，没有文字层）。用成本的均值–标准差比较 BS 定期、Leland、效用最优；每日对冲是 BS 定期族里最差的点之一（成本 1%）；long 头寸的最优带更宽。
- `Hodges_Clewlow_1993_Optimal_Delta_Hedging_TC_FORC_Preprint_93-36.pdf`：上一篇的早期预印本（扫描件，只看了标题页）。
- `Zakamouline_2003_European_Option_Pricing_Hedging_Fixed_Proportional_TC_WP.pdf`：JEDC 2006 的工作论文版。γ 要相对头寸规模理解；买方的不交易区比卖方宽。
- `Zakamouline_2008_Hedging_Option_Portfolios_Several_Assets_TC_Nonlinear_PDE.pdf`：IJCMS 3(4)。写明"扫描参数画前沿、同收益比风险"是公认的比较方法。
- `Albanese_Tompaidis_2008_Small_TC_Asymptotics_Dynamic_Hedging.pdf`：工作论文版（发表信息待核）。往返成本 0.1% 时最优约每天调 5 次，1% 时约两天一次。
- `Whalley_Wilmott_1999_The_Best_Hedging_Strategy.pdf`：牛津预印本（Risk 杂志文章）。WW 带宽公式，触发后调到带边；转述 Mohamed (1994)：WW 带比次优省约 20% 成本。
- `Chen_2010_Option_Pricing_Hedging_TC_Stanford_PhD_Thesis.pdf`：Stanford 博士论文（Lai 指导）。标普期货期权 43 个半年期滚动检验；"大波动后暂停对冲"是我们"强收不追"最接近的先例，但阈值和反转统计都在样本内。
- `Luoma_2010_Option_Hedging_TC_Lund_MSc_Thesis.pdf`：隆德大学硕士论文。给出 Martellini–Priaulet 的规则定义；固定带（调到带边）和 WW 最好。
- `Kennedy_Forsyth_Vetzal_2009_Dynamic_Hedging_Jump_Diffusion_TC.pdf`：跳扩散下只用标的做 delta 对冲"很差"，跳跃风险只能用期权对冲。
- `Ahmad_Wilmott_2005_Which_Free_Lunch_Delta_Hedging_Volatility_Arbitrage.pdf`：Wilmott Magazine（第三方镜像，授权不明，repo 公开前应删除）。按哪个波动率对冲，主要改变损益分布，不改变期望。

### B. 收益可预测时的对冲

- `Lo_Wang_1995_Option_Pricing_Predictable_Returns.pdf`：JF 50(1)（NBER 版）。可预测性不进 BS 公式，但会改变由日收益估出的 σ。
- `Cornalba_Bouchaud_Potters_2002_Option_Pricing_Hedging_Temporal_Correlations.pdf`：IJTAF 5(3)。delta 对冲消不掉收益自相关的影响；最优仓位 = 方差最小对冲 + 与条件漂移成正比的投机项。
- `Buehler_Murray_Pakkanen_Wood_2022_Deep_Hedging_Remove_the_Drift.pdf`：真实测度下的最优对冲 = 无漂移的对冲 + 统计套利项；测度稍有误设，含漂移的对冲就明显恶化。
- `Kallsen_MuhleKarbe_2015_Option_Pricing_Hedging_Small_Transaction_Costs.pdf`：MF。比例成本下不交易带的中心随信号偏移；逆向投资与对冲交易可以相互抵消、节省成本。
- `Martin_2012_Optimal_Multifactor_Trading_Proportional_TC.pdf`：比例成本下的"交易–不交易–交易"解，带宽 ∝ 成本^(1/3)、∝ 目标仓位波动的 2/3 次方。
- `Bank_Soner_Voss_2017_Hedging_with_Temporary_Price_Impact.pdf`：临时冲击成本下，最优策略追踪的不是当前目标仓位，而是目标的未来加权平均。
- `Almgren_2013_Option_Hedging_with_Market_Impact_slides.pdf`：Almgren（与 Tianhui Li 合作）报告幻灯片，有冲击成本时的期权对冲；正文 Almgren–Li (2016) 没拿到。

### C. 数据驱动对冲与评价协议

- `Ruf_Wang_2020_Neural_Networks_Option_Pricing_Hedging_Review.pdf`：神经网络定价对冲的文献综述，含数据泄漏的警告。
- `Ruf_Wang_2022_Hedging_Linear_Regressions_Neural_Networks.pdf`：JBES 40(4)。线性回归比 BS delta 再降 15–20% 的误差，神经网络不更好；滚动窗口、样本外不重复的评价协议。
- `Wang_2021_Statistical_Hedging_Neural_Networks_PhD_Thesis.pdf`：LSE 博士论文。第 3.6 节：同一天的样本同时进训练集和检验集，会让无效模型看起来改进 7–29%。
- `Kolm_Ritter_2019_Dynamic_Replication_Hedging_RL.pdf`：JFDS 1(1)（第三方托管的期刊版）。强化学习对冲；"任何复杂模型都应与更简单的基准比较"。

### D. 跳空与涨跌停

- `Merton_1976_Option_Pricing_Discontinuous_Returns.pdf`：JFE 3（第三方扫描版）。跳跃风险无法用股票组合消除。
- `Cont_Tankov_Voltchkova_2007_Hedging_with_Options_Models_with_Jumps.pdf`：跳跃模型下只用股票和加一只期权的残差方差对比。
- `Tankov_2010_Pricing_and_Hedging_Gap_Risk.pdf`：跳空期权的定价和对冲，必须在模型里加跳跃。
- `Chen_Gao_He_Jiang_Xiong_2019_Daily_Price_Limits_Destructive_Behavior.pdf`：J. Econometrics 208。深市 2012–2015，收于涨停次日隔夜 +2.44%（t 20.3）、第 2 日 +0.45%，之后反转。
- `Seasholes_Wu_2007_Predictable_Behavior_Profits_Attention.pdf`：沪市盘中触及涨停后次日收盘到收盘 +0.63%。
- `Qi_2023_Effectiveness_of_Price_Limits_ChiNext.pdf`：创业板改 20% 涨跌幅后，单日涨跌超过 10% 的次日转为反转。
- `Guo_Chang_2021_Options_Discrete_Dividends_Daily_Price_Limits_EFMA.pdf`：有涨跌停和离散分红时的期权定价（只看摘要）。

### E. 收盘价格、日内与隔夜

- `Baltussen_Da_Soebhag_2025_End_of_Day_Reversal.pdf`：工作论文。美股截面 1993–2019，尾盘最后半小时反转，隔夜回吐；控制 gamma 对冲后仍显著。
- `Qiao_Dam_2020_Overnight_Return_Puzzle_T1_Rule_China.pdf`：JFM 50。A 股 T+1 下的开盘折价；上证指数强收盘后次日隔夜是延续（t 12.7）。
- `Lou_Polk_Skouras_2019_Tug_of_War_Overnight_Intraday.pdf`：JFE 134。各类因子收益在隔夜和日内的分布不同（只看摘要）。
- `Gao_Han_Li_Xiong_2019_WP_Overnight_Momentum_Late_Informed_Trading_China.pdf`：A 股个股日内动量，主要来自隔夜部分（只看摘要）。
- `Han_Zhao_Chen_Guo_2022_Shanghai_Closing_Call_Auction_Market_Quality.pdf`：上交所 2018 年引入收盘集合竞价后，成交从收盘移到收盘前、收盘前波动变大（2026-11-02 已读全文，见 J 组）。
- `Li_Wang_Li_2018_Closing_Price_Manipulation_Liquidity_China_JFR.pdf`：《金融研究》。沪市尾市可疑操纵只占股票日的 0.234%。
- `Hillion_Suominen_2004_Manipulation_of_Closing_Prices.pdf`、`Comerton-Forde_Putnins_2007_WP_Measuring_Closing_Price_Manipulation.pdf`：收盘价操纵的模型和度量；有操纵时次日早上回吐更大（只看摘要）。
- `Dongwu_Wei_2018_Ideal_Reversal_Factor_Fine_Structure.pdf`、`Dongwu_Gao_2022_RPV_Intraday_Reversal_Overnight_Momentum.pdf`：东吴金工，用成交笔数切分反转因子、价量相关性因子（选股研究，只看首页）。
- `Khandani_Lo_2007_What_Happened_to_the_Quants_Aug2007.pdf`：美股日频反转收益从 1995 年约 1.38%/日降到 2007 年 0.13%/日，这类效应会衰减。

### F. 回测方法与多重检验（从 N 条规则里挑最好的）

- `White_2000_Reality_Check_Data_Snooping.pdf`：Reality Check，原假设是"最好的规则也不优于基准"。
- `Hansen_2005_Test_Superior_Predictive_Ability.pdf`：SPA，学生化并剔除明显差的规则，比 White 的检验功效高。
- `Romano_Wolf_2005_Stepwise_Multiple_Testing_Data_Snooping.pdf`、`Romano_Wolf_2003_Stepwise_Multiple_Testing_WP_UPF712.pdf`、`Romano_Wolf_2016_Efficient_Adjusted_P_Values_Stepdown.pdf`：StepM，逐步找出所有显著优于基准的规则，控制族错误率。
- `Harvey_Liu_2015_Backtesting.pdf`、`Harvey_Liu_Zhu_2016_Cross_Section_Expected_Returns.pdf`：按试验次数折扣 Sharpe；新因子要求 t > 3。
- `Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf`：考虑试验次数、偏度、峰度的 Sharpe。
- `Bailey_Borwein_Lopez_de_Prado_Zhu_2017_Probability_Backtest_Overfitting.pdf`（实为 2015 年工作论文版）、`Bailey_Borwein_Lopez_de_Prado_Zhu_2014_Pseudo_Mathematics_Financial_Charlatanism.pdf`：PBO / CSCV；5 年数据最多只能试约 45 个独立配置。
- `Hansen_Lunde_Nason_2011_Model_Confidence_Set.pdf`：给出与最优者无法区分的模型集合。
- `Politis_Romano_1994_Stationary_Bootstrap.pdf`：平稳 bootstrap（扫描件）。上面几种检验都用它按整日重抽。

### G. 交易台实务与结构化产品

- `Bennett_2014_Trading_Volatility_book.pdf`：Bennett《Trading Volatility》，作者网站免费提供的全书。读了 §2.1、§3.4–3.5：趋势市少调、震荡市多调；用预期波动率算 Greeks。
- `SRP_OIC_2015_Structured_Products_and_Listed_Equity_Options_in_Europe_Part1.pdf`：结构化产品的市场风险与交易账簿合并管理；多数银行只对冲 delta、gamma、vega。
- `Auh_Cho_2019_Uncoordinated_Hedging_and_Price_Chain_Reaction_Korea_ELS.pdf`：韩国单只股票 ELS 敲入时发行方被迫卖出，当日约 −5% 冲击，约 15 天回复。
- `Ahnouch_etal_2025_Structured_Notes_Path_Dependence_Greeks_ML_EFMA.pdf`：结构化产品的路径依赖和 vega / vanna / volga（相关性低）。

### H. 国内研报、协会与监管

- `中信建投期货_邓璎函_约2014_期权的Delta对冲策略对比分析.pdf`：上期所《期货与金融衍生品》。HN、WW、Zakamouline 带宽都比每周定时对冲好。
- `东证期货_2022_期权策略专题五_基于择时的波动率做空以及Delta动态对冲.pdf`：带宽对冲中股指那一腿的盈利"本质是股指的反转策略收益"。
- `中粮期货_对外经贸大学_约2018_场外衍生产品估值与风险分析.pdf`：中期协联合研究。交易成本按资金成本、佣金、冲击三项算；实务用 K 线、Delta 阈值、价格阈值触发；对冲效果用方差降低比衡量。
- `国金证券_2024_近期市场环境下的低波FOF组合优化_雪球对冲与贴水.pdf`：2024-01 雪球存量和对冲仓位，越临近收盘期货贴水加深越快。
- `中国期货业协会_2025_期货风险管理公司衍生品交易业务管理规则.pdf`：对冲专用账户、停牌后 20 个交易日内了结、每季度压力测试、限额。
- `中国证监会_2026_衍生品交易监督管理办法试行_第234号令.pdf`、`中国证监会_2026_衍生品交易监督管理办法试行_立法说明.pdf`：2026-11-16 施行；持仓集中度、逐日盯市、对冲专用账户。
- `金融市场研究_2022_罗东原_证券公司场外衍生品业务发展现状及展望.pdf`、`中国证券业协会刊物_2022_证券行业场外衍生品市场发展情况与政策建议_节选.pdf`（标题按内容拟）、`北航经管案例_2024_优化雪球产品跨越剧跌行情_教学案例.pdf`、`理论数学_2025_雪球期权的定价机制与动态解码.pdf`：行业背景，相关性低。

## 2026-11-02 补充：冲击成本（约 48 份）

综合整理见 [../冲击成本文献综述.md](../冲击成本文献综述.md)。

### I. 冲击模型与实证校准

- `Almgren_Thum_Hauptmann_Li_2005_Direct_Estimation_of_Equity_Market_Impact.pdf`：Risk 18。花旗美股订单（≥0.25% ADV），临时冲击指数 0.6、永久冲击线性；只适用到约 10% ADV。
- `Toth_etal_2011_Anomalous_Price_Impact_Critical_Nature_of_Liquidity.pdf`：PRX 1。期货元订单，平方根律，系数 Y 为 1 的量级。
- `Zarinelli_Treccani_Farmer_Lillo_2015_Beyond_the_Square_Root.pdf`：ANcerno 美股，Q/V 覆盖 10⁻⁵ 到 1；对数函数拟合更好，2×10⁻³ 以下近似线性。
- `Bucci_Benzaquen_Lillo_Bouchaud_2019_Crossover_Linear_to_Square_Root_Impact.pdf`：PRL 122。占日成交 10⁻³ 以下线性、以上平方根，是我们校准模型的主要依据。
- `Bucci_etal_2018_Co-impact_Crowding_Effects_Institutional_Trading.pdf`、`Bucci_Benzaquen_Lillo_Bouchaud_2020_Slow_Decay_of_Impact_ANcerno.pdf`、`Brokmann_etal_2015_Slow_Decay_of_Impact_in_Equity_Markets.pdf`：同向拥挤的冲击、冲击衰减（到收盘约剩 2/3）。
- `Sato_Kanazawa_2024_Strict_Universality_Square_Root_Law_TSE.pdf`：东京交易所全账户数据，指数 0.49，线性到平方根的拐点约 10⁻⁴。
- `Frazzini_Israel_Moskowitz_2018_Trading_Costs.pdf`、`Frazzini_Israel_Moskowitz_2012_Trading_Costs_of_Asset_Pricing_Anomalies.pdf`：AQR 实盘成交，平均成本约 10bp，平方根项 8.89bp/√(%ADV)。
- `Kyle_Obizhaeva_2016_Market_Microstructure_Invariance_Empirical_Hypotheses.pdf`（Econometrica 84）、`Kyle_Obizhaeva_2018_The_Market_Impact_Puzzle.pdf`：平方根版本 12.07bp·√(Q/1%V) + 2.08bp。
- `Kissell_2015_Trading_Cost_Models_Multiple_Asset_Classes_Northfield_slides.pdf`：I-Star 模型及包括"China"在内的参数表（未注明样本）。
- `Bouchaud_2010_Price_Impact_Encyclopedia_Entry.pdf`、`Bouchaud_2018_Market_Impact_Short_Review_FIPS_slides.pdf`、`Said_2022_Market_Impact_Empirical_Evidence_Theory_Practice.pdf`、`Durin_Rosenbaum_Szymanski_2023_Two_Square_Root_Laws_of_Market_Impact.pdf`：综述与讲义。
- `Donier_Bonart_Mastromatteo_Bouchaud_2015_Minimal_Model_Nonlinear_Market_Impact.pdf`、`Mastromatteo_Toth_Bouchaud_2014_Agent_Based_Latent_Liquidity_Concave_Impact.pdf`、`Moro_etal_2009_Market_Impact_Trading_Profile_Hidden_Orders_SFI_WP.pdf`：理论模型与早期实证（只看了摘要）。

### J. 集合竞价与 A 股交易成本

- `Salek_Challet_MuniToke_2023_Price_Impact_Equity_Auctions_Zero_Then_Linear.pdf`：巴黎交易所收盘竞价，小单常常完全不动价，超过阈值后线性。
- `Goyal_Jegadeesh_Wu_2026_Price_Impact_Closing_Opening_Auctions_JFQA.pdf`：美股收盘 / 开盘竞价，1% ADV 的不平衡冲击中位数 8.4bp，除 Nasdaq 微盘外竞价都比连续竞价便宜。
- `Derksen_Kleijn_deVilder_2019_Clearing_Price_Distributions_Call_Auctions.pdf`、`Derksen_Kleijn_deVilder_2020_Heavy_Tailed_Distributions_Closing_Auctions.pdf`：竞价成交价分布。
- `Bosetti_Kandel_Rindi_2006_WP_How_to_Close_a_Stock_Market_Closing_Call_Auction.pdf`：意大利引入收盘竞价，约 2.8% 的日成交转入竞价。
- `Zhou_2012_Universal_Price_Impact_Functions_Individual_Trades_SZSE.pdf`：深交所 2003 年订单簿，没吃穿一档的主动成交平均冲击 0.8bp，约九成不改变中间价。
- `Ren_Zhou_2011_Analysis_of_Trade_Packages_Chinese_Stock_Market_SZSE.pdf`：深交所拆单冲击呈幂律（标准化，无 bp 值）。
- `Haitong_2024_Stock_Factor_Series_95_Impact_Cost_Prediction.pdf`：海通金工，A 股冲击成本的线性回归预测。
- `深交所_2016_Trading_Rules_of_Shenzhen_Stock_Exchange_slides.pdf`：收盘竞价规则（14:57 后不能撤单，按最大成交量定价）。
- `深交所综合研究所_陈炜_约2005_中小企业板收盘集合竞价制度研究.pdf`：PDF 字体乱码，正文提不出来。
- 已有、这次读了全文：`Han_Zhao_Chen_Guo_2022_Shanghai_Closing_Call_Auction_Market_Quality.pdf`。深市收盘 3 分钟成交约占全天 1.7–1.8%，日内相对价差约 0.19–0.21%（2018 年匹配样本）。

### K. 期权对冲中的冲击成本

- `Rogers_Singh_2007_Cost_of_Illiquidity_Effects_on_Hedging_preprint.pdf`：Mathematical Finance 2010 的预印本。临时二次成本下，以固定速度拉回 BS delta；参数来自一位交易员的经验。
- `Gueant_Pu_2017_Option_Pricing_Hedging_Execution_Costs_Market_Impact_arXiv.pdf`：执行成本 η|ρ|^1.75 加永久冲击；按 Total 取整的示例参数。
- `Loeper_2018_Option_Pricing_Linear_Market_Impact_Nonlinear_BS_arXiv.pdf`：线性永久冲击下的非线性 BS 方程，卖出凸性期权时有效波动率放大。
- `Liu_Yong_2005_Option_Pricing_Illiquid_Underlying_Asset_Market.pdf`：JEDC 29，大交易者冲击让复制成本比 BS 高。
- `Cetin_Jarrow_Protter_Warachka_2006_Pricing_Options_Illiquidity_Theory_Empirical.pdf`：RFS 19。唯一用真实逐笔数据（TAQ 小单）估冲击参数、再算对冲成本的研究。
- `Cetin_Soner_Touzi_2010_Option_Hedging_Small_Investors_Liquidity_Costs.pdf`：供给曲线模型下的定价方程。
- `Frey_Stremme_1997_Market_Volatility_Feedback_Dynamic_Hedging_WP.pdf`、`Frey_1998_Perfect_Option_Hedging_for_a_Large_Trader.pdf`：对冲需求反过来推高波动的反馈效应。
- `Liu_MuhleKarbe_Weber_2017_Rebalancing_Linear_Quadratic_Costs.pdf`：*SIAM J. Control Optim.* 55(6): 3533–3563（2017；本地是 arXiv:1402.5306 的 2017-09 版）。价差加线性冲击时的最优解，是不交易区加有限速度靠向带边。
- `Moreau_MuhleKarbe_Soner_2017_Trading_with_Small_Price_Impact.pdf`：线性冲击下的渐近最优交易速度。
- `Ekren_MuhleKarbe_2019_Portfolio_Choice_Small_Temporary_Transient_Impact.pdf`：临时加瞬态冲击（只看了摘要）。
- `Said_2019_How_Option_Hedging_Shapes_Market_Impact.pdf`：小单冲击线性，平方根来自母单聚合。
- `Neagu_Godin_Simard_Kosseim_2024_Deep_Hedging_with_Market_Impact.pdf`：有冲击时的深度对冲（模拟）。
- `Almgren_2016_PIMS_Lecture4_Execution_and_Option_Hedging_slides.pdf`、`Almgren_2013_Option_Hedging_with_Market_Impact_abstract.pdf`（一页）：Almgren–Li 2016 的讲义和摘要，正式论文没拿到。
- `Guasoni_Weber_2015_Nonlinear_Price_Impact_Portfolio_Choice_slides.pdf`、`Weber_2020_Nonlinear_Price_Impact_Research_Highlight.pdf`（一页）：平方根冲击下，缺口小时调得慢、缺口大时调得快。
- `Gueant_2016_Financial_Mathematics_of_Market_Liquidity_TOC.pdf`：只有目录。

没拿到全文的：Almgren–Li 2016 正式版、Bouchaud 等 2018 年的书、Torre 1997（Barra 手册）、Bershova–Rakhlin 2013、Kissell 的书、Schönbucher–Wilmott 2000、Guasoni–Weber 2020、上交所《市场质量报告》原文。

网页（没有 PDF）：中证协《证券公司场外期权业务管理办法》（中证协发〔2020〕104 号，[链接](https://www.sac.net.cn/flfg/zlgz/202009/t20200928_14384.html)），第 9 条只有一级交易商能直接做个股对冲，第 17 条个股标的须在两融名单内，第 18 条风险警示股不得新开；Bergomi《Stochastic Volatility Modeling》第 1 章样章（[作者页](https://www.lorenzobergomi.com/contents-sample-chapters)）；Basel MAR32 损益归因检验（[链接](https://www.bis.org/basel_framework/chapter/MAR/32.htm)）。

## 2026-11-07 补充（最终方案用到的）

- `Davis_Panas_Zariphopoulou_1993_European_Option_Pricing_TC.pdf`：SIAM J. Control Optim. 31(2): 470–493。效用最优对冲的奇异控制问题，买入、卖出各有一个比例成本；Hodges–Neuberger 带的严格化。最终方案第二节第 1 条（买卖费率不同）。来源：Zariphopoulou 个人主页。
- `Buehler_Horvath_Lyons_PerezArribas_Wood_2020_Data_Driven_Market_Simulator.pdf`：arXiv:2006.14498。小样本下的数据驱动市场生成器（签名 + CVAE）。第 143 步。
- `Cui_Li_Zhang_2024_Pricing_Hedging_Autocallables_Markov_Chain.pdf`：*Review of Derivatives Research* 27: 259–303（开放获取，用户提供）。用连续时间马尔可夫链给 autocallable 定价；第 5 节讲对冲：韩国阶梯式敲入 ELS（3 年、半年观察敲出、敲入线 55% 连续观察），BS 下只用股票做 delta 对冲（Heston 下另加方差互换），障碍附近用修改收益 / 挪障碍后的 delta（敲入线 55 大多挪到 49.5–53），挪多少按对冲误差的 CVaR 用 SGD 优化；成本只有 Almgren–Chriss 二次冲击成本；BS、Heston 模拟路径；CVaR5 降 3%–9%、CVaR1 降 12%–30%。最终方案第二节第 5 条、第九节第 6 条。
- `Sharma_etal_2024_Distributional_RL_Hedging_Structured_Products.pdf`：arXiv:2407.10903。用分布式强化学习对冲含 autocallable 的组合，对冲工具里有期权。最终方案第二节第 5 条。
- `Qiao_Wan_2024_Enhancing_BS_Delta_Hedging_Deep_Learning.pdf`：Chunhui Qiao、Xiangwei Wan（上海交通大学安泰经济与管理学院），arXiv:2407.19367v2（2024-08），预印本，没有代码、数据不公开。网络学"最优对冲 − 隐含波动率 BS delta"的残差（式 2：δ_BS + f_NN(x)，输出层线性、不设界），目标是一步（日 / 周 / 月）对冲误差平方和最小，不算成本；S&P 500 指数期权 2010–2019（OptionMetrics），前 9 年训练、2019 年检验，去掉了 |delta| < 0.05 或 > 0.95 的深度实值、虚值期权。日频 Gain（SSE 降低比例）：看涨直接学 0.28、学残差 0.64，看跌 0.15 / 0.30；3 年数据学残差约等于 10 年数据直接学。11-10 用户让找"乔春艳的论文"，没找到这个名字，这一篇最接近（同姓、主题对口），待用户确认。
- `国泰君安期货_2022_期货复制雪球.pdf`：张雪慧、张银，国泰君安期货研究报告（2022-10-14，中国期货业协会网站）。中证 500 指数雪球（1 年、敲出 103% 每月观察、敲入 70%–80% 每日观察），PDE 算 delta，用 IC 期货每日按 delta 复制；2015-04 到 2022-08 累计 41%、最大回撤 30%。原话："实际场外对冲交易中，除了极端情况外，一般都会按照实际 Delta 值进行交易，故存在对冲比例超过 1 的持仓"（复制时他们把持仓限制在 1 以内）；"实际的场外对冲交易中存在风控允许范围内的 Delta 敞口"。跟我们 2 倍 cap 的讨论有关。
- `李滨_陈春秀_2025_复杂结构场外衍生品对冲交易风险特征与多维管控.pdf`：中泰证券风险控制委员会 / 风险管理部，《金融市场研究》2025 年 11 月（总第 162 期）106–117 页。从业者角度：障碍附近希腊值跳变，"若严格按模型对冲……对冲策略将失效；交易员依赖主观判断与趋势研判进行敞口管理"；已敲入合约在敲出线附近 delta 跳得更厉害；"仅一级交易商可直接进行个股期权对冲交易"；建议分"未敲入 / 已敲入 / 已敲出"三态细化对冲要求、在希腊值剧变区域设预警阈值、监控波动率 / 分红率 / 基差。可作报告背景和局限的引用。
- `基于深度强化学习的障碍期权对冲策略-王英.pdf`：贵州大学 2024 届应用统计硕士论文（导师胡支军；用户 11-10 从知网下载）。TD3 对冲 30 天的巴黎期权（向上敲出看涨、延迟 4 天）和敲出型双障碍期权，每天调仓，成本按成交额比例（表 4-1 里 0.01）。训练路径用 TimeGAN 学谷歌（GOOG）2004–2023 日收盘价（按价格水平做 max-min 标准化）生成；检验集也是生成的 1 万条路径，没有用真实路径检验。奖励照 Cao 等 2021 的会计损益，原样设到期奖励时策略退化成每步卖出一份股票，于是在到期奖励里加了"到期账户资产 × 权重 α"，α 在检验集上比了几档挑最好的。结果只跟"不对冲时的行权损失"、不同奖励设置比，没有跟 delta 对冲比。巴黎期权到期账户平均 −1.74、方差 3.55；行权样本里约 20% 到期账户为正。对我们：没有可直接用的；能印证的是"照 Cao 的会计损益奖励，强化学习容易学成退化的策略"（同我们 M3c），以及 GAN 生成器是我们没做的一类（覆盖表第 2 行）。

## 2026-11-10 补充：真实数据上的深度对冲（用户："有没有人真的发现了可以实际使用的deep hedging结果"）

总的看法：真实数据上报告"比 BS delta 好"的研究有，但都用场内指数期权的市场价（标普 500、Euro Stoxx 50、比特币期权）；好处不大、随行情变；多数不算手续费或不跟不交易带比。唯一一篇在真实数据上跟 WW 带比的（Kumar 2026），WW 带赢。没找到用真实数据在雪球 / autocallable 上做出可用结果的研究。

来源说明：Mikkilä–Kanniainen 幻灯片、两份 Buehler 幻灯片是我自己读的全文；Zernikov、Kumar、Chen–Li、Bracha 等、François 等两篇是子代理读的 arXiv 网页（部分是摘要转述），表格数字用前请对照 PDF。

11-12 对照本目录的 PDF 核过（PyMuPDF 抽全文，看摘要、结论和引用的表）：Ruf–Wang 2022（"15%–20%"、"In none of the datasets do ANNs outperform the linear regression models"）、Chen–Li（表 3、4 的 overall gain：call 0.308 / Hull–White 0.179，put 0.240 / 0.163；结论里个股期权那句）、Zernikov（94.2% 的状态低于 BS、手续费设为 0）、Kumar（摘要和结论）、Bracha 等（表 2：−0.40% / −0.63%，夏普 −0.417 / −0.418）、Mikkilä–Kanniainen 幻灯片的三个标准差、François 等 2025（4,134 个真实跨式、2020–2023 回测）、Nian–Coleman–Li 2018 的摘要和结论，都对得上。Pickard–Lawryshyn 第 909–924 行：用真实数据训练的是 [51, 53, 57] 三篇，做"模拟训练、真实检验"的是 [49, 54, 57, 59] 四篇；第 996–1010 行：[49] 用几何布朗运动、Heston 训的两个智能体在真实数据上"significantly worse"（比在跟训练一致的模拟数据上），加了域随机化也"no significant improvements"，跟第 49 行的说法一致。

- `Mikkila_Kanniainen_2023_Empirical_Deep_Hedging_slides.pdf`：Kanniainen 在 2023 年布达佩斯会议上的幻灯片（32 页，来源 valstat.elte.hu），讲 Mikkilä & Kanniainen (2023). Empirical deep hedging. *Quantitative Finance* 23(1), 111–122（论文本身付费，Taylor & Francis 和 SSRN 都拒绝访问，没拿到）。TD3；输入为 moneyness、剩余期限、当前持仓、隐含波动，不给希腊字母；奖励 PnL − ξ|PnL|（照 Cao 等 2021）。标普 500 指数期权日内数据（CBOE Livevol），每 60 分钟调一次，5 天一段；2006–2011 训练（12,298 段）、2012 验证、2013 检验（2,914 段）；手续费 1bp，原话是成本大了网络会"太容易"赢（靠少交易）。检验集（ξ = 1）：5 天损益标准差 BS delta 0.1515%、Heston 模拟训练 0.1502%、真实数据训练 0.1415%；均值 −0.0195% / −0.0095% / −0.0123%。只测一年，幻灯片里没有显著性检验，没跟带比。代码 github.com/oskarimikkila/Empirical-Deep-Hedging（3 次提交，有 GBM / Heston / Empirical 三套设定）。
- `Zernikov_2026_What_Does_Deep_Hedging_Actually_Learn.pdf`：Kirill Zernikov（New Economic School），arXiv:2605.21696（2026-05）。照 Mikkilä–Kanniainen 的 TD3，标普 500 指数期权（OptionsDX），每日调仓、21 天一段，2015–2023 逐年滚动检验（训练到 Y−2、验证 Y−1、检验 Y），手续费设为 0。网络学到的是"比 BS delta 少对冲一点"：94% 的状态低于 delta，平均少约 0.055，作者归因于股价和隐含波动负相关（Hull–White 2017 那一类）。下行方差 9 年里 7 年显著降低；普通方差多数年份没变、2023 年显著变大；2022 年（指数跌约 20%）奖励显著变差。把网络蒸馏成一个公式也同样脆弱。复现包 github.com/Kirill-ZG/Interpretable-Empirical-Deep-Hedging（没打开）。
- `Kumar_2026_Deep_Hedging_Realistic_Frictions_Bitcoin_Options.pdf`：Sheryan Kumar（VNIT Nagpur），arXiv:2608.29025（2026-08）。Deribit 比特币期权，2020–2024 每月第一天的快照（61 天），每小时调仓，5bp；2019-12 到 2022-12 训练、2023-01 到 08 验证、2023-09 到 2024-12 检验（11,546 段，来自 16 个交易日）。对比 BS delta、Leland、WW 带（λ = 60，"凭观察"取）和 LSTM / 前馈（CVaR95 损失加换手惩罚）。检验集上 WW 带最好：均值 −30.2（BS delta −38.8），CVaR −864（−885），成本 7.9（9.7）；LSTM v2 比 WW 均值差 17.1（p = 0.004）。网络每段交易约 20.4 次，跟 BS delta 一样，没学会"不交易"。单作者、检验天数少；Pith 上一份 AI 审稿认为摘要"所有指标都差"的说法在成本、换手上过头了。
- `Chen_Li_2021_Data_Driven_Hedging_Stock_Index_Options_Deep_Learning.pdf`：Jie Chen、Lingfei Li（香港中文大学），arXiv:2111.03477（2021-11），后发表于 *Operations Research Letters*（2023）。标普 500 期权（OptionMetrics）2010–2018 训练、2019 检验，一天的对冲误差，没有提手续费。对比 BS delta 和 Hull–White 2017：均方误差比 BS delta 少 31%（call）、24%（put），比 Hull–White 再好约 13、8 个百分点。结论里说个股期权数据少，深度学习"不太可能有显著优势"。
- `Bracha_Sakowski_Michankow_2025_DRL_ATM_SP500_Options_Hedging.pdf`：Zofia Bracha、Paweł Sakowski（华沙大学）、Jakub Michańków，arXiv:2510.09247（2025-10）。标普 500 平值 call（CBOE DataShop）2004–2024，TD3，30 分钟调仓，成本 0.1%，滚动检验。基准情形年化 −0.40%（delta −0.63%），夏普 −0.417 对 −0.418，几乎一样；摘要说"持续跑赢"。子代理发现文中几张表的基准情形数字对不上，用前要核。
- `Francois_Gauthier_Godin_PerezMendoza_2024_Deep_vs_Delta_Hedging_Statistical_Arbitrage.pdf`：Pascal François、Geneviève Gauthier、Frédéric Godin、Carlos Octavio Pérez Mendoza，arXiv:2407.14736，发表于 *Finance Research Letters* 73（2025）。在 GARCH 市场里检验：风险度量对坏结果的权重不够时，深度对冲和 delta 的差就是一个统计套利（押方向）；换成重视尾部的风险度量可以避免。接着 Horikawa & Nakagawa (2024)（*Finance Research Letters* 62，付费，没拿到）："深度对冲 = delta 对冲 + 统计套利"。跟我们第 150、156–158 步一致。
- `Francois_Gauthier_Godin_PerezMendoza_2025_Deep_Hedging_with_Options_IV_Surface.pdf`：同一组作者，arXiv:2504.06208（v3，2025-08）。用期权（加隐含波动曲面信息）做对冲，JIVR 模拟器（按 1996–2020 标普 500 校准）训练，2021–2023 真实数据回测；对比 Leland delta、delta-gamma（都加了不交易区）。需要期权作对冲工具，我们没有，只作参照。
- `Nian_Coleman_Li_2018_Learning_MV_Discrete_Hedging_from_Market.pdf`：Ke Nian、Thomas Coleman、Yuying Li（滑铁卢大学），*Quantitative Finance* 18(7), 1115–1128（2018）；作者主页的预印本（cs.uwaterloo.ca/~yuying）。直接从期权市场数据学最小方差离散对冲。它的后续 Nian–Coleman–Li (2021). Learning sequential option hedging models from market data. *Journal of Banking & Finance* 133, 106277（付费，没拿到）：用 BS delta 预训练的编码–解码 GRU，标普 500 期权上周、月对冲比数据驱动的最小方差方法好（只读到摘要）。
- `Sharma_etal_2024_Hedging_Pricing_Structured_Products_Multiple_Underlyings.pdf`：Anil Sharma 等（安永），arXiv:2411.01121（2024-11）。用分布式强化学习对冲三标的 autocallable，切比雪夫张量近似定价，全部是模拟；摘要报告左尾比 delta、delta-gamma 好。跟上面 `Sharma_etal_2024_Distributional_RL_Hedging_Structured_Products.pdf`（arXiv:2407.10903）是同一组人的两篇。
- `Buehler_2018_Deep_Hedging_Swissquote_Geneva_slides.pdf`：Hans Buehler（J.P. Morgan），2018-11-09 日内瓦 Swissquote 会议（来源 epfl.ch）。第 30 页"基于真实组合的 autocallable 组合"：0.1% 成本、局部波动模拟器、按月对冲，只给训练收敛图。结论页："So far it works for … Simulators based on classical pricing models (Black Scholes, local volatility, Heston)"；待解决的是真实测度下的行情模拟器、罕见事件、怎么选风险度量。11-10 补读图（页码按 PDF，不按幻灯片角标）：第 23 页，纯 BS 模拟器、30 天平值看涨、第 29 天，学出来的持仓随成本变平——成本 1e-10 时约 −0.07 到 1.07（基本就是 BS delta），0.001（10bp）时深度虚值约 0.10、深度实值约 0.83，0.01 时只在 0.25–0.6 之间，阴影（同一股价下不同路径）也变宽；第 27 页 Heston 远期起点期权同样，成本 0.01 的总持仓最高约 0.75。第 22 页（10bp、按风险厌恶分）样本少的两端也会超出 [0, 1]（约 −0.2 到 1.1）。数是从图上读的，约数。画法：固定某一天、按股价分箱画均值线加路径间的阴影带，比逐路径散点清楚。第 17 页：真实测度下有统计套利，Deep Hedging 会去吃它；他们这里的实验都用风险中性模型。
- `Buehler_Mohan_Wood_2019_Deep_Hedging_Theory_to_Practice_Imperial_slides.pdf`：Buehler、Baranidharan Mohan、Ben Wood（J.P. Morgan），2019-04-24 帝国理工报告（来源 maths.ox.ac.uk）。第 34 页的例子几乎就是雪球："Client is short a down-and-in put … Upper knockout barrier … Fixed coupons until KO"，0.1% 成本、按月对冲、局部波动模拟器。第 37 页把"统计套利"列为模型难题；第 39 页起是用 STOXX50 十年数据训练的生成器（GAMeD）。两份幻灯片里都没有说实盘使用，也没有实盘损益。

网页（没有 PDF）：
- Risk.net（2022-07-06，Rob Mannix）"JP Morgan quants are building deep hedging 2.0"（[链接](https://www.risk.net/derivatives/7951501/jp-morgan-quants-are-building-deep-hedging-20)），付费，能看到的部分说 JPM 有"so-called deep hedging engine"、在做能对冲任意期权组合的下一版，没有效果数字。
- 财联社转载的广发证券权益衍生品团队文章《人工智能在场外衍生品业务的应用和展望》（2024-08-14，[链接](https://www.cls.cn/detail/1763950)），说 JPM 2018 年起用"Flow Trader"对冲标普 500 和 Euro Stoxx、约 70% 的 Euro Stoxx 指数期权交易由机器完成（引其全球股票主管 Jason Sippel）。二手说法，脚注出处看不到；"机器完成"不等于深度对冲。

GitHub（没有下载）：hansbuehler/deephedging（Buehler 本人的教学实现，只有模拟）；oskarimikkila/Empirical-Deep-Hedging、Kirill-ZG/Interpretable-Empirical-Deep-Hedging（见上）；其余搜到的多是学生项目，只用模拟数据。

## 2026-11-12 补充：新找的论文（用户："你再去找一些新的论文呢？"）

找法：网页搜索（英文、中文各几组关键词：雪球 / autocallable / ELS、障碍期权、真实数据、不交易带、冲击成本、种子 / 稳健性），arXiv 用官方接口取摘要，期刊文章用 Crossref、RePEc、Semantic Scholar 取摘要。下面 7 篇 arXiv 下载了全文（本目录），要点对照了全文；没下载的 4 篇只读到摘要，已注明。

**产品接近（雪球类 / 障碍）**
- Park, S., Moon, K.-S., & Kim, H. (2025). Robust deep hedging of equity-linked securities under covariance uncertainty. *Finance Research Letters* 85, 108261（doi 10.1016/j.frl.2025.108261；付费，只读到 RePEc 上的摘要）。韩国阶梯式 ELS（同雪球一类），深度网络对冲，损失 = CVaR 和亏损概率的加权，考虑协方差不确定；在 BS 下训练，数值结果说比不考虑不确定的版本好、换到更真实的模型也稳。据搜索摘录，算例是 2021 年 1 月发行、挂 HSCEI / 标普 500 / Euro Stoxx 50 的三标的 ELS（这一句没在摘要里核到）。全是模拟。
- Chen, J., Fu, Y., Hull, J. C., Poulos, Z., Wang, Z., & Yuan, J. (2023). Hedging barrier options using reinforcement learning. SSRN 4566384，后刊于 *Journal of Investment Management*（付费；Rotman 主页的草稿链接 11-12 已 404，只读到 SSRN 摘要）。目标是 VaR / CVaR 时强化学习比传统对冲好；对标的过程的假设"相当稳健"；**不算手续费**，但交易比传统方法少，作者推断加了成本会更有利。

**真实数据**
- Zhang, J., & Huang, W. (2021). Option hedging using LSTM-RNN: an empirical analysis. *Quantitative Finance* 21(10), 1753–1772（北航；付费，只读到 Semantic Scholar 上的完整摘要）。Buehler 2019 的改版，摩擦有手续费、流动性约束、**交易限制**、资金成本；谱风险度量。真实期权市场：上证 50ETF、恒指、日经、标普 500、FTSE 100；基准是 Leland、Boyle–Vorst、**Whalley–Wilmott**。摘要原话：50ETF 只在平值、风险水平 < 15% 时赢基准；恒指只在手续费 < 1.5% 时赢；日经、标普 500 一直赢；FTSE 在不太深的实值时赢。
- `Dupret_Hainaut_Motte_2026_Deep_Kernel_Hedging.pdf`：arXiv:2609.34474v2（2026-10-15 版；预印本，没有期刊、没经过同行评审）。作者（11-12 查作者主页、ETH RiskLab 成员页）：Dupret 2020–2024 在鲁汶大学读博（导师 Hainaut），2024–2026 在 ETH RiskLab 做博士后，2026-09 起任阿姆斯特丹大学助理教授；Hainaut 是鲁汶大学精算学教授；通讯作者 Motte 是 Hainaut 的博士生。标普 500 指数日线 2010–2022 训练、2023–2026-05 检验，滚动窗口取重叠路径（训练约 3,262 − T 条），对冲一个按 BS（已实现波动）定价的平值看涨（不是市场上的期权价），平方损失，**不算手续费**。表 5（10 天）：均方误差 BS 3.12e−5、深度对冲 2.24e−5、深度核对冲 2.06e−5，十个种子取平均。注 4.2：先拟合 Heston / GARCH / GAN 再生成路径训练，他们自己的试验和 Mikkilä–Kanniainen 2023 表 6 都显示**不如直接用观测到的路径训练**。11-12 补查：全文没有出现 drift、arbitrage、martingale、risk-neutral，没有去漂移，也没查方向暴露；训练期 2010–2022、检验期 2023–2026 都是标普 500 大体上涨的年份，所以它在真实数据上的改进（40 天期均方误差 4.35e−5 对 BS 9.75e−5）有多少来自漂移，文中看不出来。第 2005–2016 行：深度核方法十个种子间的标准差比其余学习方法小，作者认为学出来的表示让不同训练次之间更稳。
- `He_Sutter_Gonon_2025_Distributional_Adversarial_Deep_Hedging.pdf`：arXiv:2508.14757v2。Wasserstein 球上的对抗训练。真实数据部分：用标普 500 里几家大公司 2008-09 到 2020-03 的日收盘价**拟合模型（GAD）再生成**训练路径，在 2020-03-09 起的真实路径上检验，每家公司只有一条路径（附录另有评价协议）。
- `Brugiere_Turinici_2025_Model_Free_Deep_Hedging_Light_Data.pdf`：arXiv:2505.22836。几何布朗运动下 256 条路径就够训出比 BS、Leland 好的网络；作者自己写明，用一年标普 500 日线去对冲期权"没有得到满意的结果"，主要因为波动的行情变了。

**不交易带 / 种子 / 稳健性（都只用模拟）**
- `Arzel_Lehdili_2026_Structural_Priors_NTB_Networks.pdf`：arXiv:2603.29994。在 Imaki 等的不交易带网络里把 WW 公式当带宽的先验，网络只学修正（WW-NTBN），软截断代替硬截断；几何布朗运动下收敛更快、更贴近随机控制的最优带、换成本率也稳。
- `Poddar_2026_Uncertainty_Aware_Deep_Hedging.pdf`：arXiv:2603.10137。Heston + 比例成本，5 个不同种子、各用独立路径训练的 LSTM 组成集成；**种子之间分歧小的时候**，网络在约 80% 的路径上赢 BS delta，**分歧大的时候不到 20%**；按分歧把网络和 BS delta 加权混合，CVaR 比 BS delta 好 35–80bp、比 WW 好 100–250bp。分歧主要随价内外程度变，不随波动变。
- `Sakuma_2026_Robust_HVA_Deep_Hedging_Frictions.pdf`：arXiv:2607.25258。三种流动性环境下比经典带和学出来的策略：没有一种处处最好；跟踪风险预算严时，高、中流动性选的是按 gamma 定宽的经典带，低流动性才选学出来的稀疏交易。
- `Schneider_etal_2026_Adversarial_Deep_Hedging_Nonstationary.pdf`：arXiv:2610.07162。非平稳行情下对训练路径重新加权 + 扰动的对抗训练（WRAP）；只在 Heston 和 GAD 模拟上试。
- Huang, E., & Lawryshyn, Y. (2025). Deep hedging under market frictions: A comparison of DRL models for options hedging with impact and transaction costs. *JRFM* 18(9), 497（开放获取，但 MDPI 拒绝脚本下载，只读到 Crossref 摘要）。DDPG / TD3 / SAC，加永久冲击、执行滑点和手续费，模拟路径；TD3、SAC 比 delta 对冲的期望损失少约 2/3、CVaR5 少一半以上。

## 2026-11-18 补充：非神经网络的"学带 / 定中心"方法（用户："没有人去用……非神经网络的一些什么回归的方法去学条带"，"都测一下"；第 214 步）

- `Cont_Vuletic_2025_Data_Driven_Hedging_Generative_Models.pdf`：Rama Cont、Milena Vuletić（牛津），*Annals of Operations Research*（2025，doi 10.1007/s10479-025-06867-3，开放获取，下载自 EDHEC 托管的期刊版）。条件生成模型（VolGAN）出一步情景，在情景上做局部风险最小化；手续费按 ℓ1 惩罚加进目标（式 19、20），就是 LASSO 回归；α 在 {0.01, …, 0.2} 上按 AIC 选（第 4.2 节）。只有一种对冲工具时，式 (20) 的解是围着条件最小方差比例、半宽 α·g0·c /(2·Var) 的不交易带（第 214 步登记里推了一遍）。
- `Pochart_Bouchaud_2004_Min_Local_Expected_Shortfall_Hedging.pdf`：Benoit Pochart、Jean-Philippe Bouchaud，*Quantitative Finance* 4(5), 607–618（arXiv cond-mat/0308570 版）。hedged Monte Carlo + 局部 expected shortfall；第 4 节按比例成本把 β·x·|φk − φk−1| 加进财富平衡（式 6），用 ∂φ/∂x·|Δx| 近似，对冲函数取两参数的 tanh 形状（只适用于普通 call）；表 5–8 是 BS 市场、σ 20%、一年、10 次调仓、K = 110 的结果。
- `Potters_Bouchaud_Sestovic_2001_Hedged_Monte_Carlo.pdf`：Marc Potters、J.-P. Bouchaud、Dragan Sestovic，*Physica A* 289（2001）（CFM 托管）。hedged Monte Carlo 的原文（二次局部风险、基函数回归）。
- `Ludkovski_Saporito_2022_KrigHedge_GP_Delta_Hedging.pdf`：Mike Ludkovski、Yuri Saporito，*Applied Mathematical Finance* 28(4), 330–360（arXiv 2010.08407v4）。高斯过程拟合带噪声的期权价格、求导得 delta 和可信区间；备注 5 提出"持仓跑出可信区间才调"的 sticky 对冲，只是一段备注，没有测。没找到官方代码。

## 2026-11-21 补充：组合对冲、基差风险、分批执行（用户："这种什么组合对冲啊，然后什么分批对冲啊……有学术论文在研究吗？"）

前三份是用户用芝加哥大学账号下载的期刊版。同主题已有的：`Zakamouline_2008_Hedging_Option_Portfolios_Several_Assets_TC_Nonlinear_PDE.pdf`、`Nanyonga_Davison_2025_Hedging_Portfolio_Options_One_Asset_TC.pdf`、`Kallsen_MuhleKarbe_2015_…`、`Garleanu_Pedersen_2013_…`、`Liu_MuhleKarbe_Weber_2017_…`、`Moreau_MuhleKarbe_Soner_2017_…`。

- `Liu_2004_Optimal_Consumption_Investment_TC_Multiple_Risky_Assets.pdf`：Hong Liu，*Journal of Finance* 59(1), 289–338（2004 年 2 月；下载时的文件名写成 2005，期刊页眉是 2004）。读了摘要和引言第一段。CARA 投资者、多只风险资产、固定 + 比例成本：资产收益不相关时，每只资产的持仓金额各自保持在两个常数之间，碰到边界就调到对应的目标，即各资产的不交易区间可以分开管。相关时怎么办，摘要没讲，正文没读。
- `Barzykin_Bergault_Gueant_2023_Algorithmic_Market_Making_Dealer_Markets_Hedging_Impact.pdf`：Alexander Barzykin（HSBC）、Philippe Bergault、Olivier Guéant，*Mathematical Finance* 33(1), 41–79（2023；2022 年在线，doi 10.1111/mafi.12367；开放获取，CC BY-NC-ND）。读了摘要。做市商的库存在一个区间内时只靠调报价在内部消化客户流，超出区间才去市场对冲（externalize）；客户流越大，内部消化的区间越宽；数值例子是 USDCNH。对应交易台"整本账先内部抵消、抵不掉再去市场对冲"的做法。
- `Davis_2006_Optimal_Hedging_with_Basis_Risk.pdf`：Mark H.A. Davis，载于 Kabanov, Liptser & Stoyanov (eds.)，*From Stochastic Calculus to Mathematical Finance: The Shiryaev Festschrift*，Springer 2006，第 169–187 页（doi 10.1007/978-3-540-30788-4_8）。从整本书里截出（PDF 第 204–222 页），整本在 `../books/`。读了摘要、引言和最后一页。用相关资产代替不能交易的标的去对冲，指数效用 + 凸对偶求最优对冲；高相关时用扰动展开给出对完全复制的修正。引言：交易员常拿指数期货当个股期权的代理（篮子和指数相关约 80%），因为个股本身的交易成本高一个数量级；但相关 70.7% 时一半方差来自独立部分，相关 98% 时 √(1−ρ²) 仍有 19.9%。最后一页：这种情况下对冲损益的标准差可以跟 BS 期权价值同量级，而离散调仓带来的误差一般只有权利金的 5%–10%。
- `MuhleKarbe_Reppen_Soner_2017_Primer_Portfolio_Choice_Small_TC.pdf`：Johannes Muhle-Karbe、Max Reppen、H. Mete Soner，*Annual Review of Financial Economics* 9（2017；本地是 arXiv:1612.01302 的 2017-05-23 版）。读了摘要、第 4 节开头和第 7 节。小交易成本渐近方法的综述：多只资产时修正方程不再有显式解，要数值算（第 7 节 policy iteration）；图 5 画了两只资产在不同相关系数下的渐近不交易区域。

**很多标的、很多期权的一本账**（用户 11-21："有没有论文讲的是就是这种很多很多期权，不同标的的？"；下面三篇是 arXiv 版，只读了摘要）：
- `Bergault_Gueant_2021_Size_Matters_OTC_Market_Makers_Dimensionality_Reduction.pdf`：Philippe Bergault、Olivier Guéant，*Mathematical Finance* 31(1), 279–322（2021，doi 10.1111/mafi.12286；本地是 arXiv:1907.01225）。场外做市商同时负责很多资产，多资产模型会碰上维数灾难；用因子模型降维，问题的有效维数取决于资产相关矩阵的秩，而不是资产个数。
- `Baldacci_Bergault_Gueant_2021_Algorithmic_Market_Making_Options.pdf`：Bastien Baldacci、Philippe Bergault、Olivier Guéant，*Quantitative Finance* 21(1), 85–97（2021；本地是 arXiv:1907.12433）。一本期权账，很多期权但**只有一个标的**；用组合的 vega 近似，把看上去高维的控制问题降成低维方程，大组合也能算。
- `Possamai_Soner_Touzi_2015_Homogenization_Small_TC_Multidimensional.pdf`：Dylan Possamaï、H. Mete Soner、Nizar Touzi，*Communications in PDE* 40(11), 2005–2046（2015；本地是 arXiv:1212.6275）。多只资产、小比例成本下的渐近展开；跟一维不同，修正方程没有显式解，只证明存在并给数值例子。
- 另外 `Buehler_Gonon_Teichmann_Wood_2019_Deep_Hedging.pdf` 第 5.4 节有个高维例子：5 个互相独立的 Heston 模型（10 种对冲工具），要对冲的是 5 个不同标的上的看涨期权之和，用来说明方法能扩到多个标的；只是模拟，标的独立。

- `Monoyios_2004_Utility_Based_Strategies_Hedging_Basis_Risk.pdf`：Michael Monoyios，*Quantitative Finance* 4(3), 245–255（2004，doi 10.1088/1469-7688/4/3/001；作者主页上的期刊排版版，11-21 用户在浏览器里下载）。读了摘要和结论。接着 Davis (2006)：用一个相关的可交易资产（ρ 接近 1）对冲不能交易的标的，指数效用，按 ε² = 1 − ρ² 展开价格和对冲比例；模拟比较"直接拿相关资产当代理"和最优对冲，最优对冲的误差分布更集中在非负盈利附近，中位数总是更高。实证例子：用指数期货对冲一篮子股票。

- `Almgren_Chriss_2000_Optimal_Execution_Portfolio_Transactions.pdf`：Robert Almgren、Neil Chriss，*Journal of Risk* 3(2), 5–39（2000/2001 冬季刊）。本地是 2000 年 12 月的工作论文版（42 页，用户 11-21 从 smallake.kr 转存的副本下载），跟期刊版可能有出入。读了摘要。执行一笔组合交易时，在价格波动风险和冲击成本（永久 + 临时）之间权衡：线性成本模型下显式构造"时间上怎么拆单"的有效前沿，再按二次效用或 VaR 选最优路径（Liquidity-adjusted VaR）。是"分批执行"的基础文献。

**还没下到的**：
- Hoggard, T., Whalley, A. E., & Wilmott, P. (1994). Hedging option portfolios in the presence of transaction costs. *Advances in Futures and Options Research* 7, 21–35。11-21 用户申请了馆际互借 / 扫描，到了再放进来；现在按 `Chen_2010_…` 第 3.1 节的转述用。
- 更正（11-21）：李滨、陈春秀（2025）早在 11-10 就下好了，有两份同一篇：`李滨_陈春秀_2025_复杂结构场外衍生品对冲交易风险特征与多维管控.pdf`、`金融市场研究_2025_复杂结构场外衍生品对冲交易风险特征与多维管控.pdf`，见上面"国内资料"和 2026-11-10 那一节。

## 说明

- 本目录未纳入 git 版本管理（没有 commit）。repo 目前在 GitHub 上不公开；如果以后改成公开，期刊排版版的 PDF 不应一起推上去。
- 下载时间 2026-10-31（前 14 份）和 2026-11-01（其余）；之后各节补充的写在该节标题里（2026-11-10 补了 11 份：7 篇 arXiv、1 篇作者主页预印本、3 份会议幻灯片）。工作论文版本和正式发表版本可能有差别，引用时以发表版为准。
