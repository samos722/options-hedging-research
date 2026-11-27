# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
TESTED = (5, 10, 15, 20)


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def rng(x, d=2):
    return f"{x.min():.{d}f} 到 {x.max():.{d}f}"


def main():
    c = pd.read_csv(HERE / "curves.csv")
    e = pd.read_csv(HERE / "eras.csv")
    v = pd.read_csv(HERE / "validation.csv")
    o = pd.read_csv(HERE / "optimum.csv")
    lim = pd.read_csv(HERE / "limits_check.csv")
    reg, tra = c[c.variant == "registered"], c[c.variant == "tradable"]
    vr, vt = v[v.variant == "registered"], v[v.variant == "tradable"]
    best = o[(o.variant == "tradable") & (o.basis == "net_path_bp")].set_index("group")
    first = o[(o.variant == "tradable") & (o.basis == "net_first_bp")].set_index("group")
    plain = o[(o.variant == "registered") & (o.basis == "net_first_bp")].set_index("group")

    def at(t, k, column):
        return t[t.k == k].set_index("group")[column].reindex(list(CN))

    gap_path, gap_first = (vt.path_own_bp - vt.real_stock_bp).abs(), (vt.first_own_bp - vt.real_stock_bp).abs()
    gap_plain = (vr.path_own_bp - vr.real_stock_bp).abs()
    gap_fee = (vt.fee_own_bp - vt.real_linear_saved_bp).abs()
    real = vt.set_index(["group", "k"])
    means = lim.groupby("k")[["engine_bp", "path_limit_aware_bp", "engine_no_limits_bp", "path_all_days_bp"]].mean()
    out = []
    w = out.append
    w("# 51 · 方差比与理论上的最优对冲间隔\n")
    w("## 结论\n")
    w(f"- **按事前登记的算法（全部报价日），理论给出的答案是“每日对冲最优”，与回测相反。** 十个组合的个股方差比都大于 1：5 日 {rng(at(reg, 5, 'vr_total'))}，10 日 {rng(at(reg, 10, 'vr_total'))}。"
      f"照这个算，放慢对冲在 10 日要亏 {rng(-at(reg, 10, 'net_path_bp'), 0)} bp，而回测是赚的。")
    w(f"- **原因是涨跌停。** 涨跌停当天每日对冲同样买不进、卖不出，而登记的算法假设它能成交。把引擎里的涨跌停限制关掉重放五个起息月，放慢对冲的股票损益差是 "
      f"{'、'.join(f(means.engine_no_limits_bp[k], 0) for k in TESTED)} bp（5、10、15、20 日），与登记算法的预测 {'、'.join(f(means.path_all_days_bp[k], 0) for k in TESTED)} bp 一致；"
      f"开着限制是 {'、'.join(f(means.engine_bp[k], 0) for k in TESTED)} bp。")
    w(f"- **事后补充：把涨跌停日当作不可成交，方差比就都小于 1，理论与回测对上了。** 10 日的方差比十组在 {rng(at(tra, 10, 'vr_total'), 3)} 之间。"
      f"预测的股票损益差与回测在 40 格里最大相差 {gap_path.max():.1f} bp，费税节省最大相差 {gap_fee.max():.2f} bp。")
    w(f"- **十个组合的最优间隔没有实质差别。** 按事前写的九成规则，十组落在 {int(best.k_90.min())} 到 {int(best.k_90.max())} 日；预测净收益的最高点在 {int(best.k_max.min())} 到 {int(best.k_max.max())} 日，"
      f"最高点的净收益是 {span(best.max_bp)} bp。各组曲线的形状几乎一样。")
    w("- **收益曲线有内部最高点，不是越慢越好。** 10 到 15 日之后预测净收益开始回落，因为大盘部分是延续的，间隔越长它占的比重越大。")
    g10, g15 = at(vt, 10, "real_gain_bp"), at(vt, 15, "real_gain_bp")
    e5, e10, e15, e20 = (at(vt, k, "real_paired_es_bp") for k in TESTED)
    w(f"- **回测里 10 日的尾部好于 15 日和 20 日。** 平均净增 10 日是 {span(g10)} bp，15 日是 {span(g15)} bp；同账差额最差 5% 在 10 日是 {span(e10, 0)} bp，15 日 {span(e15, 0)} bp，20 日 {span(e20, 0)} bp。"
      f"十组里有 {int((e10 > e15).sum())} 组 10 日的尾部好于 15 日；与 5 日相比各有胜负，10 日更好的有 {int((e10 > e5).sum())} 组。")
    n10 = e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="net_path_bp").reindex(list(CN))
    w(f"- **这个收益不稳定。** 10 日的预测净收益在 2013–2016 年起息的批次是 {span(n10['2013-2016'], 0)} bp，2017–2020 年 {span(n10['2017-2020'], 0)} bp，2021–2025 年 {span(n10['2021-2025'], 0)} bp。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。154 个起息月，每只股票的合约存续期为一个样本，间隔按该股票的报价日计。"
      "“涨跌停日不可成交”这个口径是看到登记口径的结果后加的，下面分开报告。\n")
    w("## 方差比\n")
    w("![十个组合的方差比](variance_ratio.png)\n")
    w("方差比是 k 日区间收益的平方和，除以逐日收益的平方和。等于 1 表示收益前后无关，小于 1 表示区间内有反转，大于 1 表示延续。\n")
    w("| 组合 | 全部报价日：5 日 | 10 日 | 20 日 | 涨跌停日不可成交：5 日 | 10 日 | 20 日 | 其中个股减大盘 10 日 | 其中大盘 10 日 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{at(reg, k, 'vr_total')[g]:.3f}" for k in (5, 10, 20)) + " | " + " | ".join(f"{at(tra, k, 'vr_total')[g]:.3f}" for k in (5, 10, 20))
          + f" | {at(tra, 10, 'vr_specific')[g]:.3f} | {at(tra, 10, 'vr_market')[g]:.3f} |")
    w(f"\n- **全部报价日：十组都大于 1。** 个股日收益按原始序列看是延续的。")
    w(f"- **涨跌停日不可成交：十组都小于 1，而且彼此很接近。** 10 日在 {rng(at(tra, 10, 'vr_total'), 3)} 之间。个股减大盘的部分更低（{rng(at(tra, 10, 'vr_specific'), 3)}），大盘部分大于 1（{rng(at(tra, 10, 'vr_market'), 3)}）。")
    w("- **做法。** 这个口径下，收在涨跌停的交易日不作为一个可以调仓的时点，它的涨跌并入下一个非涨跌停日；规则的排期仍按报价日计数，轮到的那天如果收在涨跌停就顺延。\n")
    w("## 理论预测的净收益和最优间隔\n")
    w("![预测与回测的净收益](net_gain.png)\n")
    w("涨跌停日不可成交的口径。预测净收益 = 预测的股票损益差 + 预测的费税节省，对 k 种起点取平均。两种预测：一种用每天的 Delta 逐日算（无摩擦的精确值），一种用 Gamma 的一阶公式 ½ × A ×（1 − 方差比）。\n")
    w("| 组合 | 5 日 | 10 日 | 15 日 | 20 日 | 30 日 | 最高点 | 最高点的间隔 | 九成间隔 | 一阶公式的九成间隔 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in CN:
        r = best.loc[g]
        w(f"| {CN[g]} | {f(r.at_5)} | {f(r.at_10)} | {f(r.at_15)} | {f(r.at_20)} | {f(r.at_30)} | {f(r.max_bp)} | {int(r.k_max)} | {int(r.k_90)} | {int(first.k_90[g])} |")
    w(f"\n前六列是逐日 Delta 路径的预测。九成间隔是事前写定的选法：预测净收益达到最高点九成的最小间隔。\n")
    w(f"- **九成间隔十组在 {int(best.k_90.min())} 到 {int(best.k_90.max())} 日，一阶公式给出 {int(first.k_90.min())} 到 {int(first.k_90.max())} 日。** 差别只有三四天，而 10 日和 15 日之间曲线本身是平的。")
    w(f"- **5 日太短。** 5 日的预测净收益只有 {span(best.at_5)} bp，不到最高点的一半。")
    w(f"- **登记口径下没有可选的间隔。** 全部报价日的算法里，十组预测净收益的最高点都在 1 日（即每日对冲）。按事前规则应当写“每日最优”，这与回测不符，所以登记口径的理论不成立。\n")
    w("## 用回测检验\n")
    w("44 号缓存里的“k 日错峰回 Delta、不开周末、不开限额”四条规则，十组各 77,000 本。预测用每只股票自己的错峰起点。\n")
    w("| 组合 | 5 日：预测 / 回测 | 10 日：预测 / 回测 | 15 日：预测 / 回测 | 20 日：预测 / 回测 |")
    w("|---|---:|---:|---:|---:|")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(real.path_own_bp[(g, k)])} / {f(real.real_stock_bp[(g, k)])}" for k in TESTED) + " |")
    w(f"\n表中是股票损益差，预测为逐日 Delta 路径、涨跌停日不可成交的口径。\n")
    w(f"- **逐日 Delta 路径的预测：40 格全部在 10 bp 以内，最大相差 {gap_path.max():.1f} bp。**")
    w(f"- **Gamma 一阶公式的预测：{int((gap_first <= 10).sum())} 格在 10 bp 以内，最大相差 {gap_first.max():.1f} bp。** 间隔越长一阶公式越不准。这只是全样本上的吻合，分时期看它并不准，见“分时期”一节。")
    w(f"- **登记口径（全部报价日）的预测：{int((gap_plain <= 10).sum())} 格在 10 bp 以内**，相差 {gap_plain.min():.0f} 到 {gap_plain.max():.0f} bp。")
    w(f"- **费税节省：预测与回测最大相差 {gap_fee.max():.2f} bp。** 冲击成本没有预测，回测里它另外省 {span(vt.real_impact_saved_bp)} bp。\n")
    w("回测的平均净增和同账差额最差 5%：\n")
    w("| 组合 | 净增：5 日 | 10 日 | 15 日 | 20 日 | 最差 5%：5 日 | 10 日 | 15 日 | 20 日 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f(real.real_gain_bp[(g, k)]) for k in TESTED) + " | " + " | ".join(f(real.real_paired_es_bp[(g, k)], 0) for k in TESTED) + " |")
    tail_best = pd.concat([e5, e10, e15, e20], axis=1, keys=TESTED).idxmax(axis=1)
    w(f"\n- **净增从 5 日到 10 日大幅上升，10 日到 15 日小幅上升，20 日不再上升。**")
    w(f"- **尾部最好的间隔：{'、'.join(f'{k} 日 {int((tail_best == k).sum())} 组' for k in TESTED if (tail_best == k).any())}。** 这些规则都没有配尾部保护，尾部落后在 {span(pd.concat([e5, e10, e15, e20]), 0)} bp 之间，比带周末检查的规则深得多。\n")
    w("## 分时期\n")
    w("涨跌停日不可成交的口径，间隔 10 日，按起息年分三段。\n")
    s10 = e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="vr_total").reindex(list(CN))
    w("| 组合 | 方差比：2013–2016 | 2017–2020 | 2021–2025 | 预测净收益：2013–2016 | 2017–2020 | 2021–2025 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{s10.loc[g, era]:.3f}" for era in s10.columns) + " | " + " | ".join(f(n10.loc[g, era]) for era in n10.columns) + " |")
    sp10 = e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="vr_specific").reindex(list(CN))
    base = e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="daily_gamma_loss_bp").reindex(list(CN))
    closer = int(((1 - s10["2021-2025"]) < (1 - s10["2013-2016"])).sum())
    closer_specific = int(((1 - sp10["2021-2025"]) < (1 - sp10["2013-2016"])).sum())
    w(f"\n- **方差比本身没有明显变弱。** 合计的方差比三段十组平均是 {s10['2013-2016'].mean():.3f}、{s10['2017-2020'].mean():.3f}、{s10['2021-2025'].mean():.3f}，"
      f"只有 {closer} 组在 2021–2025 年比 2013–2016 年更接近 1；个股减大盘的部分有 {closer_specific} 组更接近 1（十组平均 {sp10['2013-2016'].mean():.3f} 到 {sp10['2021-2025'].mean():.3f}）。")
    w(f"- **但预测净收益在 2016 年之后减半。** 十组平均从 {f(n10['2013-2016'].mean())} bp 降到 {f(n10['2017-2020'].mean())} 和 {f(n10['2021-2025'].mean())} bp。"
      f"2021–2025 年最低的是{CN[n10['2021-2025'].idxmin()]}，{f(n10['2021-2025'].min())} bp。每日对冲的 Gamma 损失三段平均是 {base['2013-2016'].mean():.0f}、{base['2017-2020'].mean():.0f}、{base['2021-2025'].mean():.0f} bp，没有减半。"
      "所以早期多出来的收益既不是方差比更低、也不是波动更大带来的。")
    fo, pa = (e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values=col).reindex(list(CN)).mean() for col in ("first_order_bp", "path_bp"))
    w(f"- **Gamma 一阶公式分时期看并不准。** 10 日的股票损益差，十组平均：2013–2016 年公式给 {f(fo['2013-2016'])} bp、逐日路径给 {f(pa['2013-2016'])} bp；"
      f"2017–2020 年是 {f(fo['2017-2020'])} 对 {f(pa['2017-2020'])} bp；2021–2025 年是 {f(fo['2021-2025'])} 对 {f(pa['2021-2025'])} bp。"
      "早期公式低估、后期高估，全样本上相互抵消才显得吻合。公式之外的部分来自哪里，我没有查明。\n")
    w("## 事前预期对照\n")
    w(f"- **个股减大盘的方差比小于 1，在 5 到 10 日降到 0.9 以下后变平：** 登记口径不成立（10 日为 {rng(at(reg, 10, 'vr_specific'), 3)}）。事后口径下小于 1，10 日为 {rng(at(tra, 10, 'vr_specific'), 3)}，之后仍在缓慢下降，没有变平。")
    w(f"- **大盘部分的方差比大于 1 并随间隔上升：** 两种口径都成立。")
    w(f"- **合计的方差比十组都小于 1：** 登记口径不成立，十组都大于 1；事后口径成立。")
    w(f"- **预测的股票损益差与回测在 40 格里至少 30 格相差不超过 10 bp：** 登记口径 {int((gap_plain <= 10).sum())} 格；事后口径逐日路径 {int((gap_path <= 10).sum())} 格、一阶公式 {int((gap_first <= 10).sum())} 格。")
    w(f"- **预测净收益到 30 日仍在上升，没有内部最高点：** 不成立。事后口径下十组都有内部最高点，在 {int(best.k_max.min())} 到 {int(best.k_max.max())} 日。九成间隔预期 8 到 15 日，实际 {int(best.k_90.min())} 到 {int(best.k_90.max())} 日。")
    hi, lo = best.max_bp[["small", "highvol"]], best.max_bp[["large", "lowvol"]]
    w(f"- **低成交额和高波动的最高净收益高于高成交额和低波动：** {'成立' if hi.min() > lo.max() else '不完全成立'}，前者 {span(hi)} bp，后者 {span(lo)} bp。")
    w(f"- **2021–2025 年的方差比更接近 1：** 合计 {closer} 组成立，个股减大盘的部分 {closer_specific} 组成立。\n")
    w("## 按事前写定的规则下结论\n")
    w("- **登记口径下，理论说每日对冲最优。** 这个结论与回测相反，所以不能用原始收益的方差比来定对冲频率。")
    w(f"- **事后口径下，按九成规则十组的最优间隔是{'、'.join(f'{CN[g]} {int(best.k_90[g])} 日' for g in CN)}。** 这个口径是事后加的，它被采用的理由是与回测一致，不是事前的理论推断。\n")
    w("## 我的看法\n")
    w("1. **能用来定间隔的是逐日 Delta 路径的预测，不是方差比公式。** 逐日路径的预测与回测在 40 格都对得上；½ × A ×（1 − 方差比）这个公式只在全样本平均上对得上，分时期会差二三十个 bp。"
      "逐日路径其实是一次不计摩擦的回放，所以严格说，这里定间隔靠的是“简化的回测”，方差比提供的是解释。")
    w("2. **“选方差比低的位置”这个思路成立，但方差比要在能成交的日子上量。** A 股的原始日收益是延续的，放慢对冲本来吃亏；之所以赚钱，是因为延续主要发生在涨跌停之后，而那几天每日对冲也动不了。这一点和 45 号的因子归因是同一件事的两个侧面。")
    w(f"3. **十个组合不需要各自的频率。** 最优间隔只差三四天，曲线在 10 到 15 日之间是平的，各组方差比也几乎重合。按组合分别定频率是在拟合噪声。建议十组共用一个间隔。")
    w("4. **我倾向 10 日而不是 15 日。** 15 日的平均净增高几个 bp，但 10 日的尾部十组都更好，而且 10 日已经拿到了最高点的九成。间隔的尾部代价要靠回测看，理论只给出了均值。")
    w("5. **频率这一步能给的收益有限，而且后期更少。** 最高点是四五十个 bp，其中十几个是省费；2016 年之后起息的批次只有早期的一半左右。把全样本均值当作可以指望的收益是偏乐观的。")
    w("6. **尾部保护比频率更值得花功夫。** 这里的四条规则没有任何保护，同账最差 5% 落后一两百 bp；40、44 号里带周末检查的入选规则落后 14 到 62 bp。频率定下来之后，结果好坏主要取决于保护规则。\n")
    w("## 对账与说明\n")
    w(f"- **涨跌停是否是原因，用引擎直接验证过。** 五个起息月、十组、四个间隔共 200 格：关掉涨跌停限制的引擎与登记算法的预测，平均相差 {f((lim.engine_no_limits_bp - lim.path_all_days_bp).mean())} bp；"
      f"开着限制的引擎与事后口径的预测，平均相差 {f((lim.engine_bp - lim.path_limit_aware_bp).mean())} bp，相关系数 {lim[['engine_bp', 'path_limit_aware_bp']].corr().iloc[0, 1]:.3f}。"
      f"单格最大相差 {(lim.engine_bp - lim.path_limit_aware_bp).abs().max():.0f} bp，出在 2015 年 9 月起息的批次：2016 年 1 月熔断日没有 14:30 报价，我的算法把这样的日子并入下一个报价日，引擎则照常计数但不交易，两边的错峰起点因此差一两天。这个差别有正有负，不影响均值。")
    w("- **第一遍实现有一个错误，已改正。** 我最初把“每日”一项按每天各自的 Gamma 加权，“区间”一项按区间起点的 Gamma 加权，两者相减混进了 Gamma 随时间衰减的影响。方案写的是区间内 Gamma 都取起点值，现在的结果按方案计算。改正前的数字没有采用。")
    w("- **预测没有用到的东西：** 整手取整、冲击成本、到期日之后因跌停卖不出的延迟平仓。\n")
    w("## 局限\n")
    w("- “涨跌停日不可成交”是事后口径，同一段样本。它与 45 号剔除涨跌停股票的因子口径相互印证，但两者都没有在独立数据上确认。")
    w("- 方差比是历史值。用它定间隔等于假设反转会延续；分时期看，方差比大体稳定，但换算成 bp 的收益在 2016 年之后只有早期的一半。")
    w("- 只含深市名册，样本内，没有显著性检验。")
    w("- 这里只定间隔，没有包括尾部保护；间隔与保护规则会相互影响，需要一起评估。\n")
    w("[曲线](curves.csv) · [分时期](eras.csv) · [与回测比较](validation.csv) · [最优间隔](optimum.csv) · [涨跌停验证](limits_check.csv)\n")
    w("在仓库研究环境依次运行本目录 ratio51.py、limits51.py、summary51.py、chart51.py、publish51.py。需要 44 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
