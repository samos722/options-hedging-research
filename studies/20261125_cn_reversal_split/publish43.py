# Write results.md from the tables of this study.

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
RULE = {"R20-500": "周三和周末查 0.05 带", "R21-287": "15 日错峰加周末 WW"}
MONTHS = 154


def f(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    key = ["group", "sid"]
    p = pd.read_csv(HERE / "parts.csv").set_index(key)
    st = pd.read_csv(HERE / "stability.csv").set_index(key + ["part"])
    tail = pd.read_csv(HERE / "tail.csv").set_index(key)
    hedge = pd.read_csv(HERE / "without_market.csv").set_index(key)
    monthly = pd.read_csv(HERE / "monthly.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    direct = pd.read_csv(HERE / "direct_check.csv")
    identity = float((HERE / "identity.txt").read_text())
    days = pd.read_csv(HERE / "market_days.csv").set_index("year")
    stats = pd.read_csv(HERE / "market_stats.csv", header=None, index_col=0)[1]

    def first(sid):
        return p.index.get_level_values(1) == sid
    cells = list(p.index)
    share = p.specific / p.stock
    other = (p.market + p.common) / p.stock
    months = pd.Series({c: st.months_positive[(*c, "specific")] for c in cells})
    mk_months = pd.Series({c: st.months_positive[(*c, "market")] for c in cells})
    sd_m = pd.Series({c: st.month_std[(*c, "market")] for c in cells})
    sd_s = pd.Series({c: st.month_std[(*c, "specific")] for c in cells})
    need = int(np.ceil(0.9 * MONTHS))
    rule_a = (share >= 0.6) & (months >= need)
    rule_b = other >= 0.4
    lowest = tail[["market", "common", "specific"]].idxmin(axis=1)
    small = p.market_0 + p.market_1 + p.market_2
    timing = p.market - p.drift
    out = []
    w = out.append
    w("# 43 · 股票仓差损益拆成大盘、组合共同和个股三部分\n")
    w("## 结论\n")
    w(f"- **平均收益主要来自个股层。** 十个组合、两条固定规则共 20 格，股票仓差损益 {span(p.stock)} bp，其中个股部分 {span(p.specific)} bp，占 {share.min():.0%} 到 {share.max():.0%}；"
      f"大盘部分 {span(p.market)} bp，组合共同部分 {span(p.common)} bp。占比超过 100% 的是组合共同部分为负的低成交额组合。")
    w(f"- **尾部主要来自大盘层。** 同一本账规则减每日的差额最差 5% 里，大盘部分为 {span(tail.market)} bp，{int((lowest == 'market').sum())} 格都是三部分里最低的；个股部分只有 {span(tail.specific)} bp。")
    w(f"- **个股部分稳，大盘部分不稳。** 按起息月看，个股部分在 {months.min()} 到 {months.max()} 个月为正（共 {MONTHS} 个），大盘部分只在 {mk_months.min()} 到 {mk_months.max()} 个月为正。"
      f"月间标准差大盘是个股的 {(sd_m / sd_s).min():.1f} 到 {(sd_m / sd_s).max():.1f} 倍，没有事前估计的两倍那么悬殊。")
    w(f"- **大盘部分的正均值主要来自大盘单日涨跌 4% 以上的日子，同时被趋势行情拖累。** 4% 以上一档贡献 {span(p.market_3)} bp，其余三档合计 {span(small)} bp，{int((small < 0).sum())} 格为负。"
      f"规则在大盘一路上涨的批次里持续少持，这一项平均为 {span(p.drift)} bp。")
    w(f"- **个股相对大盘超额涨跌 9% 以上的日子仍然是亏的**，{span(p.excess_3)} bp，与 30、32 号按个股涨跌幅分档的结果方向一致。")
    w(f"- **事后补充（不在方案内）：** 如果把大盘部分整块去掉，平均净增少 {(hedge.gain - hedge.no_market_gain).min():.1f} 到 {(hedge.gain - hedge.no_market_gain).max():.1f} bp，"
      f"同账差额最差 5% 从 {span(hedge.paired_es)} bp 收到 {span(hedge.no_market_es)} bp。这是不计成本、不计跟踪误差的上限，名册等权指数本身不能交易。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。每组 77,000 本，2013 年 1 月至 2025 年 11 月共 154 个起息月。两条规则对十个组合都固定使用，没有按组挑选。\n")
    w("## 怎么拆的\n")
    w("每天收盘后，规则持仓减每日对冲持仓的市值记为仓差。仓差乘到下一个有效收盘的涨跌幅，全期合计就是股票仓差损益。把涨跌幅拆成三项，损益随之拆成三部分，逐本相加恒等于原数。\n")
    w("| 部分 | 用的涨跌幅 | 含义 |")
    w("|---|---|---|")
    w("| 大盘 | 名册全部股票当日等权涨跌幅 | 整本净仓差乘大盘次日涨跌 |")
    w("| 组合共同 | 本账成分股等权涨跌幅减大盘 | 行业或风格组合整体偏离大盘的部分 |")
    w("| 个股 | 个股涨跌幅减本账篮子 | 能靠 50 到 100 只股票分散的部分 |\n")
    w("所有股票对大盘和对篮子的 beta 都取 1，没有做估计。\n")
    w("## 平均值\n")
    w("| 组合 | 规则 | 净增 | 节费 | 股票仓差 | 大盘 | 组合共同 | 个股 | 个股占仓差 | 个股为正的起息月 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = p.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.gain)} | {f(r.saved)} | {f(r.stock)} | {f(r.market)} | {f(r.common)} | {f(r.specific)} | {share[c]:.0%} | {months[c]} |")
    w(f"\nR20-500 是{RULE['R20-500']}，R21-287 是 {RULE['R21-287']}。净增等于节费、融资差和股票仓差之和，融资差在 {span(p.fin, 2)} bp 之间，表中未列。\n")
    w(f"- **个股部分在全部 20 格都占六成以上**，最低是{CN[share.idxmin()[0]]} 的 {share.idxmin()[1]}（{share.min():.0%}）。")
    neg = p.common[p.common < 0]
    w(f"- **组合共同部分有正有负。** 信息技术和高成交额为正（{span(p.common[p.index.get_level_values(0).isin(['C08', 'large'])])} bp）；"
      f"低成交额和原材料为负（{span(p.common[p.index.get_level_values(0).isin(['small', 'C02'])])} bp）。20 格里 {len(neg)} 格为负。按我的理解，负值表示这类股票相对大盘的整体强弱是延续的，放慢对冲在这一层吃亏。")
    w("- **随机 50 和随机 100 的大盘部分几乎相同**，因为逐股规则下大盘部分只取决于每只股票自己的仓差，与分在哪本账无关。\n")
    w("## 稳定性\n")
    w("按 154 个起息月的月均值统计。标准差是月与月之间的，最差月是该部分月均值最低的起息月。\n")
    w("| 组合 | 规则 | 大盘：为正月数 | 月间标准差 | 最差起息月 | 个股：为正月数 | 月间标准差 | 最差起息月 | 个股为正的起息年 |")
    w("|---|---|---:|---:|---|---:|---:|---|---:|")
    for c in cells:
        a, b = st.loc[(*c, "market")], st.loc[(*c, "specific")]
        w(f"| {CN[c[0]]} | {c[1]} | {int(a.months_positive)} | {a.month_std:.1f} | {int(a.worst_month)}（{f(a.worst_month_bp, 1)}） | {int(b.months_positive)} | {b.month_std:.1f} | "
          f"{int(b.worst_month)}（{f(b.worst_month_bp, 1)}） | {int(b.years_positive)} / 13 |")
    a = st.xs("market", level="part")
    a5, a2 = a.xs("R20-500", level="sid"), a.xs("R21-287", level="sid")
    early = int(a2.worst_month.between(201401, 201506).sum())
    late = "、".join(f"{CN[g]} 在 {int(v)}" for g, v in a2.worst_month.items() if not 201401 <= v <= 201506)
    w(f"\n- **大盘部分的最差月集中在 2014 年到 2015 年上半年起息的批次。** R20-500 有 {int((a5.worst_month == a5.worst_month.mode()[0]).sum())} 组的最差月是 {int(a5.worst_month.mode()[0])}，"
      f"十组在 {span(a5.worst_month_bp, 0)} bp 之间；R21-287 有 {early} 组落在这段时间{'（' + late + '）' if late else ''}，十组在 {span(a2.worst_month_bp, 0)} bp 之间。")
    b = st.xs("specific", level="part")
    w(f"- **个股部分最差的起息月在 {span(b.worst_month_bp, 0)} bp 之间**，按起息年看 {int((b.years_positive == 13).sum())} 格 13 年全为正。\n")
    w("## 同账差额最差 5%\n")
    w("每组每条规则取规则净损益减每日最低的 3,850 本，看这些账本里各部分的均值。节费和融资差在这些账本里仍是正的，亏的是股票仓差。\n")
    w("| 组合 | 规则 | 差额均值 | 节费加融资 | 大盘 | 组合共同 | 个股 | 涉及起息月 | 最集中的起息年 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for c in cells:
        r = tail.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.gain)} | {f(r.saved + r.fin)} | {f(r.market)} | {f(r.common)} | {f(r.specific)} | {int(r.months)} | {int(r.top_year)}（{r.top_year_share:.0%}） |")
    assert ((tail.saved + tail.fin) > 0).all() and (tail.market < 0).all() and (lowest == "market").all()
    w(f"\n- **20 格里大盘部分都是负的，并且都是三部分中最低的。** 个股部分在 {int((tail.specific > 0).sum())} 格里甚至是正的。")
    t5, t2 = tail[first("R20-500")].droplevel(1), tail[first("R21-287")].droplevel(1)
    w(f"- **R20-500 的尾部是 R21-287 的 {(t5.gain / t2.gain).min():.1f} 到 {(t5.gain / t2.gain).max():.1f} 倍**，其中大盘部分是 {(t5.market / t2.market).min():.1f} 到 {(t5.market / t2.market).max():.1f} 倍。"
      f"R20-500 有 {int((t5.top_year == 2014).sum())} 组的尾部账本最集中在 2014 起息年，这些批次的存续期覆盖 2015 年上半年的单边上涨。\n")
    w("## 大盘部分从哪里来\n")
    w("大盘部分按当日大盘涨跌幅的绝对值分四档。方向项是整本平均净仓差乘存续期大盘累计涨跌幅，年内配合是大盘部分减方向项。\n")
    w("| 组合 | 规则 | 1% 以下 | 1–2% | 2–4% | 4% 以上 | 平均净仓差（名义 bp） | 方向项 | 年内配合 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = p.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.market_0)} | {f(r.market_1)} | {f(r.market_2)} | {f(r.market_3)} | {f(r.mean_gap, 1)} | {f(r.drift)} | {f(timing[c])} |")
    corr = []
    for c in cells:
        v = monthly[(monthly.group == c[0]) & (monthly.sid == c[1])]
        total = v.drift / v.mean_gap
        corr.append(np.corrcoef(v.mean_gap, total)[0, 1])
    corr = pd.Series(corr)
    w(f"\n- **方向项是负的，{span(p.drift)} bp，比事前估计的大得多。** 两条规则平均都比每日少持（净仓差 {span(p.mean_gap)} bp 名义）。"
      f"按起息月看，平均净仓差与存续期大盘累计涨跌的相关系数在 {span(corr, 2)} 之间：大盘一路涨的批次里规则持续少持，一路跌的批次里持续多持，两头都亏。这是放慢对冲在趋势行情里的固有成本。")
    w(f"- **扣掉方向项后，年内配合为 {span(timing)} bp，但这不是大盘的逐日反转。** 名册等权指数日涨跌幅的一阶自相关是 {f(stats.autocorrelation, 2)}，大涨 4% 以上的次日平均 {f(100 * stats.next_after_rise_4, 2)}%，"
      f"大跌 4% 以上的次日平均 {f(100 * stats.next_after_fall_4, 2)}%。年内配合为正靠的是 4% 以上那一档。我的推断是净仓差在一段行情里累积，遇到大幅反向的一天才赚回来；这一点没有单独验证。")
    p5, p2 = p[first("R20-500")].droplevel(1), p[first("R21-287")].droplevel(1)
    w(f"- **R20-500 的方向项是 R21-287 的 {(p5.drift / p2.drift).min():.1f} 到 {(p5.drift / p2.drift).max():.1f} 倍，4% 以上一档是 {(p5.market_3 / p2.market_3).min():.1f} 到 {(p5.market_3 / p2.market_3).max():.1f} 倍。**"
      f"它没有按期强制回 Delta 的一步，平均净仓差是 R21-287 的 {(p5.mean_gap / p2.mean_gap).min():.1f} 到 {(p5.mean_gap / p2.mean_gap).max():.1f} 倍，赚和亏都更多。")
    top = days.big.sort_values(ascending=False).head(3)
    w(f"- **大盘单日涨跌 4% 以上的日子很少而且扎堆。** 2013 年以来共 {int(days.big.sum())} 天，其中 {'、'.join(f'{y} 年 {int(v)} 天' for y, v in top.items())}。\n")
    w("## 个股超出大盘的部分\n")
    w("个股涨跌幅减同期大盘后，按超额的绝对值分四档。四档之和等于组合共同部分加个股部分。\n")
    w("| 组合 | 规则 | 2% 以下 | 2–5% | 5–9% | 9% 以上 |")
    w("|---|---|---:|---:|---:|---:|")
    for c in cells:
        r = p.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.excess_0)} | {f(r.excess_1)} | {f(r.excess_2)} | {f(r.excess_3)} |")
    w(f"\n收益来自超额 5% 以内的日子（两档合计 {span(p.excess_0 + p.excess_1)} bp）；超额 9% 以上的日子在 {span(p.excess_3)} bp 之间。\n")
    w("## 事后补充：把大盘部分去掉会怎样\n")
    w("这一节不在方案内，是看到上面结果后加的。把每本账的大盘部分从净增里减掉，相当于假设有一个零成本、与名册等权指数完全一致的工具每天对冲整本净仓差。再减掉组合共同部分，相当于工具换成本账自己的等权篮子。尾部按减完后的差额重新排序。\n")
    w("| 组合 | 规则 | 原净增 | 原最差 5% | 去掉大盘：净增 | 最差 5% | 再去掉组合共同：净增 | 最差 5% |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = hedge.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.gain)} | {f(r.paired_es)} | {f(r.no_market_gain)} | {f(r.no_market_es)} | {f(r.no_basket_gain)} | {f(r.no_basket_es)} |")
    w("\n这只是上限：没有计工具的交易成本和融资，等权指数不可交易，真实 ETF 与它有偏差，逐年门槛也没有重算。\n")
    w("## 事前预期对照\n")
    hit = int(((share >= 0.6) & (months >= 140)).sum())
    w(f"- **个股部分占六成以上且 140 个以上起息月为正，预期至少 16 格：** 实际 {hit} 格。占比 {int((share >= 0.6).sum())} 格过六成，月数不足的是{('、'.join(CN[c[0]] + ' ' + c[1] for c in cells if months[c] < 140)) or '无'}。")
    inside = int(((p.market >= -10) & (p.market <= 20)).sum())
    w(f"- **大盘部分均值在 −10 到 +20 bp：** {inside} 格成立。**月间标准差是个股的 2 倍以上：** 不成立，实际 {(sd_m / sd_s).min():.1f} 到 {(sd_m / sd_s).max():.1f} 倍。")
    w(f"- **最差 5% 里大盘部分为负且最低：** {int(((tail.market < 0) & (lowest == 'market')).sum())} 格成立。")
    base = p.common.abs().xs("r50").combine(p.common.abs().xs("r100"), max)
    six = [c for c in cells if c[0] in ("highvol", "lowvol", "C03", "C08", "C02", "C04")]
    bigger = [c for c in six if abs(p.common[c]) > base[c[1]]]
    w(f"- **行业四组和高低波动两组的组合共同部分绝对值大于随机两组：** 12 格里 {len(bigger)} 格成立，成立的是{'、'.join(CN[c[0]] + ' ' + c[1] for c in bigger)}。没有预料到的是低成交额为负、高成交额为正。")
    w(f"- **方向项绝对值小于 5 bp：** 不成立，{int((p.drift.abs() < 5).sum())} 格小于 5 bp，实际 {span(p.drift)} bp。")
    w(f"- **个股超额 9% 以上一档为负：** {int((p.excess_3 < 0).sum())} 格成立。**大盘 4% 以上一档为负：** 不成立，{int((p.market_3 > 0).sum())} 格为正。\n")
    w("## 按事前写定的规则下结论\n")
    miss = [c for c in cells if not rule_a[c]]
    assert all(share[c] >= 0.6 for c in miss)
    w(f"- **“个股部分占六成以上，且九成以上起息月（{need} 个）为正”：** {int(rule_a.sum())} 格满足。没满足的 {len(miss)} 格占比都过了六成，只是为正的月数不够："
      f"{'、'.join(f'{CN[c[0]]} {c[1]} 差 {need - months[c]} 个' for c in miss)}。结论是反转收益主要在个股层，可以靠分散获得。")
    w(f"- **“大盘加组合共同占四成以上”：** {int(rule_b.sum())} 格满足，最高是{CN[other.idxmax()[0]]} 的 {other.idxmax()[1]}（{other.max():.0%}）。")
    w("- **尾部来自大盘层**，20 格一致。均值和尾部来自不同的层。\n")
    w("## 我的看法\n")
    w("1. **“依赖反转”这句话可以说得更准。** 平均收益依赖的是个股相对篮子的短期反转，这一层在九成左右的起息月为正，50 到 100 只股票确实把它分散开了。真正不稳的是整本净仓差对着大盘的那一块。")
    w("2. **风险控制应该对着整本净仓差，而不是逐只股票。** 40 号的净 beta 限额也是对着这一块，但它用补个股仓位的办法去消净额，按我的推断，这把同一批股票的个股部分一起消掉了，所以在已有周末检查时平均少 28 bp。事后补充那张表说明，如果只消大盘部分而不动个股仓差，这两条规则的均值只少 {(hedge.gain - hedge.no_market_gain).min():.1f} 到 {(hedge.gain - hedge.no_market_gain).max():.1f} bp。这需要指数类工具，而你已经决定不加 ETF；这里只把量级摆出来，不构成重新加 ETF 的建议。")
    more = p2.specific - p5.specific
    assert (more > 0).all()
    w(f"3. **R21-287 比 R20-500 更可取。** 它的个股部分在十组都略高（多 {more.min():.1f} 到 {more.max():.1f} bp），而 R20-500 最差 5% 里的大盘部分是它的 {(t5.market / t2.market).min():.1f} 到 {(t5.market / t2.market).max():.1f} 倍，"
      f"方向项是它的 {(p5.drift / p2.drift).min():.1f} 到 {(p5.drift / p2.drift).max():.1f} 倍。35 号里 R20-500 在 2017–2025 的 90 个组年过 87 个，是因为它最差的 2014 起息年不在那个窗口里。")
    w(f"4. **大盘部分的正均值不该当作可以指望的收益。** 它来自大盘单日涨跌 4% 以上的少数日子，这些日子有 {top.sum() / days.big.sum():.0%} 在 {'、'.join(str(y) for y in sorted(top.index))} 三年，样本内只有两三轮这样的行情。\n")
    w("## 对账\n")
    w(f"- **与 25 号修正缓存逐本比较：** 每日和两条规则，十组各 77,000 本，净损益最大相差 {rec.net_gap_cny.max():.1e} 元，交易成本最大相差 {rec.cost_gap_cny.max():.1e} 元。")
    w(f"- **仓差乘涨跌幅的合计与引擎股票损益之差逐合约比较：** 最大相差 {identity:.1e} 元。")
    w(f"- **直接循环重算：** {direct.month.nunique()} 个起息月（每个起息年一个）、每组前 {int(direct.books.iloc[0])} 本，逐股逐日重算四项，与矩阵算法最大相差 {direct.gap_cny.max():.1e} 元。\n")
    w("## 没有做的\n")
    w("- 样本内描述，没有做显著性检验；起息月之间存续期重叠，为正月数和月间标准差只作描述。")
    w("- beta 取 1。个股高于篮子的弹性被记在个股部分，没有做敏感性分析。")
    w("- 没有在打乱日序的路径上做三分拆，所以个股部分有多少是反转、多少是别的顺序效应，没有再分。")
    w("- 事后补充一节没有计任何工具成本，也没有重算逐年门槛。")
    w("- 只有这两条规则；沪市股票和 2025 年 12 月以后的批次不在样本内。\n")
    w("[平均值](parts.csv) · [稳定性](stability.csv) · [最差 5%](tail.csv) · [逐月](monthly.csv) · [逐年](yearly.csv) · [去掉大盘部分](without_market.csv) · [大盘大幅波动日](market_days.csv) · [大盘次日统计](market_stats.csv) · [缓存对账](reconciliation.csv) · [直接循环](direct_check.csv)\n")
    w("在仓库研究环境依次运行本目录 split43.py、check43.py、summary43.py、publish43.py。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
