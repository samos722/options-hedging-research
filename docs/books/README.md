# 书（2026-11-02 用户提供，本地保存，不提交）

> 本仓库保存原工作区的阅读笔记和书目，PDF 仅保留在本地。参见[文献导航](../../evidence/library.md)。

这里是去重后的副本，PDF 已加进 `.gitignore`（版权材料，只留在本地）。
页码是 PDF 的页码，不是书上印的页码。"核对"表示我读过那几页原文，其余只看了目录。

## 和本课题直接相关

| 文件 | 书 | 相关章节 | 和本课题 |
|---|---|---|---|
| `deWeert_2008_Exotic_Options_Trading.pdf`（中译本 `deWeert_奇异期权交易_中译本_2015.pdf`，扫描版） | Frans de Weert, *Exotic Options Trading*, Wiley 2008 | **第 10 章 障碍期权**（PDF 73–86）：10.1–10.5 讲 down-and-in put，**核对**；第 16 章 Autocallables（109–114）；第 3–4 章 gamma 收益与 theta、delta cash / gamma cash | 雪球卖方持有的就是 100/75 的 down-and-in put。书里说：接近障碍时 \|delta\| 会大于 1，交易员会积累过多股票，敲入那一刻要卖掉多出来的部分，而股价正在下跌、自己的卖单还会往下压，所以几乎一定卖在障碍下面。业内做法是 **barrier shift**：按更低的障碍（如 70% → 67%）定价和管理风险，留出卖股票的缓冲。平移幅度随 5 个因素变大：单子大小、行权价与障碍的距离、波动率、障碍越低、剩余期限越短。我们现在用"障碍附近对冲目标 cap 在 2 倍 delta"处理同一个问题；A 股跌停卖不出，问题更严重 |
| `Sinclair_2010_Option_Trading.pdf` | Euan Sinclair, *Option Trading: Pricing and Volatility Strategies and Techniques*, Wiley 2010 | **第 11 章 Volatility Trading**（PDF 213–236）：按固定时间对冲 / 按 delta 带对冲 / 基于效用的 Hodges–Neuberger 带 / Whalley–Wilmott 渐近解 / Zakamouline 双渐近解，**核对**；对冲后损益的分布；第 9 章 交易与对冲的一般原则（edge、对冲、仓位） | 就是我们卖出 call 推荐规则用的方法链（WW → Zakamouline）。书里强调两点：WW 丢掉了 long / short gamma 的不对称，带的中心也回到了 BS delta；Zakamouline 把中心放在"修正波动率下的 delta"，保留了不对称。另一点：波动率和交易成本对带宽的作用方向相反，不能混为一谈 |
| `Taleb_1997_Dynamic_Hedging.pdf`（中译本 `Taleb_动态对冲_管理普通期权与奇异期权_中译本.pdf`，两本都是扫描版） | Nassim Taleb, *Dynamic Hedging: Managing Vanilla and Exotic Options*, Wiley 1997 | 第 4 章 流动性与流动性空洞（含"障碍期权与流动性真空""涨跌停与市场失灵"）；第 3 章 做市（含"做市与价格变动的自相关"）；第 7 章 delta（含"连续时间的 delta 不一定是对冲比例""delta 与障碍期权"）；第 8 章 gamma 与 shadow gamma；第 13 章 到期 pin risk、市场里的"障碍"；第 19–20 章 障碍期权（敲入、敲出、障碍期权的对冲）。目录**核对**，正文没读 | 交易员视角，公式少。和我们的涨跌停推迟（"流动性空洞"）、雪球敲入线附近的对冲、"往回走 / 接着走"（价格变动的自相关）对得上 |

## 有参考价值

| 文件 | 书 | 相关章节 | 和本课题 |
|---|---|---|---|
| `../papers/Bennett_2014_Trading_Volatility_book.pdf`（用户给的 `Trading-Volatility.pdf` 和它是同一个文件） | Colin Bennett, *Trading Volatility*, 2014 | 2.1 用期权交易波动率（delta 对冲损益、路径依赖）；3.4 结构化产品的恶性循环（发行方对冲 autocallable 对标的波动的影响）；3.5 放宽 BS 假设；第 5 章 轻型奇异期权；附录 A.9 实用（shadow）greeks | 3.4 讲的是雪球这类产品的对冲盘怎样反过来影响标的，和 2024 年初雪球集中敲入的背景有关 |
| `Bouzoubaa_Osseiran_奇异期权与混合产品_中译本_2014.pdf`（扫描版） | Bouzoubaa & Osseiran, *Exotic Options and Hybrids: A Guide to Structuring, Pricing and Trading*, Wiley 2010；李佳彬、黄钟文译，上海财大 2014 | 按序言：第 3–7 章 普通期权及其风险；第 10–11 章 障碍期权和数字期权；之后是更复杂的结构和混合产品 | 偏产品结构和定价，讲对冲规则的不多。查雪球 / autocallable 结构和风险时用 |
| `Kabanov_Liptser_Stoyanov_2006_Shiryaev_Festschrift.pdf`（2026-11-21 用户用学校账号从 Springer 下载） | Kabanov, Liptser & Stoyanov (eds.), *From Stochastic Calculus to Mathematical Finance: The Shiryaev Festschrift*, Springer 2006 | 只用到 Davis, "Optimal Hedging with Basis Risk"（书页 169–187，PDF 204–222），已截出放在 `../papers/Davis_2006_Optimal_Hedging_with_Basis_Risk.pdf` | 用指数期货等相关资产代替个股去对冲时，对冲不掉的风险有多大 |

## 入门（对本课题没有新东西）

| 文件 | 书 | 相关章节 |
|---|---|---|
| `Natenberg_2015_Option_Volatility_and_Pricing_2e.pdf` | Sheldon Natenberg, *Option Volatility and Pricing*, 2nd ed., 2015 | 第 8 章 动态对冲；第 23 章 模型与现实（无摩擦、连续交易等假设） |
| `Passarelli_2012_Trading_Options_Greeks_2e.pdf` | Dan Passarelli, *Trading Options Greeks*, 2nd ed., 2012 | 第 13 章 gamma scalping；第 16 章 做市商怎样管理 delta 中性仓位 |

## 重复的文件（没有再复制）

- `Trading-Volatility.pdf` = `docs/papers/Bennett_2014_Trading_Volatility_book.pdf`（md5 相同）。
- `奇异期权交易.pdf` 和 `奇异期权交易frans.pdf` 是同一本英文 de Weert（205 页），只留了一份。

## 由这些书想到、还没做的研究（记在 [研究方法与要求.md](../研究方法与要求.md) 第六节）

1. **雪球敲入线的 barrier shift**（de Weert 第 10 章、Taleb 第 19–20 章）：按更低的障碍算对冲目标，替代或补充现在的"2 倍 delta 上限"。它会改动障碍附近的对冲目标，和"2 倍 delta 先别动"冲突，要先问。
2. **雪球上的 Zakamouline 带**（Sinclair 第 11 章）：雪球卖方大部分时间 long gamma，Zakamouline 的带中心会往另一侧偏，和 call 上的不一样。查表本来就有 vol 维度，可以直接取修正波动率下的 delta。不改要求，可以做。
