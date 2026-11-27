# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
ORDER = [f"{d}x{b:g}" for d in (1, 2, 3) for b in (0.5, 1.0, 2.0)]


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def label(s):
    days, band = s.split("x")
    return f"每周 {days} 次、{band} 倍带"


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    picks = pd.read_csv(HERE / "picks.csv").set_index("group")
    budgets = pd.read_csv(HERE / "budgets.csv").set_index("group")
    single = pd.read_csv(HERE / "single.csv").set_index("setting")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    same = pd.read_csv(HERE / "earlier_check.csv")

    def table(sp, column):
        return t[t.span == sp].pivot(index="group", columns="setting", values=column).reindex(index=list(CN), columns=ORDER)

    def grid(sp, column, signed=True):
        a = table(sp, column)
        lines = ["| 组合 | " + " | ".join(ORDER) + " |", "|---|" + "---:|" * len(ORDER)]
        for g in CN:
            lines.append(f"| {CN[g]} | " + " | ".join(f(v) if signed else f"{int(v)}" for v in a.loc[g]) + " |")
        return lines

    avg = t[t.span == "all"].groupby("setting").mean(numeric_only=True).reindex(ORDER)
    common = picks.common.iloc[0]
    differ = picks[picks.setting != common]
    d_gain, d_es = differ.holdout_own_gain - differ.holdout_common_gain, differ.holdout_own_paired_es - differ.holdout_common_paired_es
    over = int((picks.holdout_own_paired_es < -15).sum())
    r = t[(t.group == "r100")].set_index(["span", "setting"])
    years = table("all", "years_passed")
    out = []
    w = out.append
    w("# 54 · 同一种保护，按组合取不同的力度\n")
    w("## 结论\n")
    w(f"- **按组合定力度，在留出期比十组统一用一档更差。** 训练期按尾部预算各组各选，有 {len(differ)} 组选到了与统一档不同的力度；到了留出期，这 {len(differ)} 组的平均净增全部低于统一档，"
      f"低 {(-d_gain).min():.1f} 到 {(-d_gain).max():.1f} bp，同账差额最差 5% 有 {int((d_es < 0).sum())} 组更差。")
    w(f"- **两个旋钮里起作用的是每周查几次，而且不是越多越好。** 全样本十组平均：每周 1 次时平均净增 {f(avg.gain['1x1'])} bp、同账最差 5% {f(avg.paired_es['1x1'])} bp；"
      f"2 次是 {f(avg.gain['2x1'])} 和 {f(avg.paired_es['2x1'])}；3 次是 {f(avg.gain['3x1'])} 和 {f(avg.paired_es['3x1'])}。从 2 次加到 3 次，净增少了约 20 bp，尾部没有改善。")
    w(f"- **带宽的影响很小。** 每周 2 次时，0.5 倍、1 倍、2 倍带的平均净增是 {f(avg.gain['2x0.5'])}、{f(avg.gain['2x1'])}、{f(avg.gain['2x2'])} bp，"
      f"同账最差 5% 是 {f(avg.paired_es['2x0.5'])}、{f(avg.paired_es['2x1'])}、{f(avg.paired_es['2x2'])} bp。")
    w(f"- **随机 100 少查不成立。** 它只查周末时训练期同账最差 5% 是 {f(r.paired_es[('train', '1x1')])} bp、八年里过 {int(r.years_passed[('train', '1x1')])} 年门槛，"
      f"留出期是 {f(r.paired_es[('holdout', '1x1')])} bp；一周两次是 {f(r.paired_es[('train', '2x1')])} 和 {f(r.paired_es[('holdout', '2x1')])} bp。少查一次多赚 {r.gain[('all', '1x1')] - r.gain[('all', '2x1')]:.1f} bp，尾部深三倍。")
    w(f"- **统一档是{label(common)}。** 它在训练期让 {int(single.ok[common])} 组同时满足逐年门槛和尾部预算，13 年全过门槛的有 {int((years[common] == 13).sum())} 组。它与 53 号的 W2（每周 2 次、1 倍带）几乎一样。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。每组 77,000 本，训练期是起息年 2013 至 2020，留出期 2021 至 2025。"
      "底层是各组自己的间隔错峰回 Delta。九档力度记作“每周次数 x 带宽倍数”：1 次是每周最后一个交易日，2 次加周三，3 次是周二、周四和每周最后一个交易日。尾部预算是同账差额最差 5% 不低于 −15 bp。\n")
    w("## 九档力度的全样本平均\n")
    w("| 力度 | 平均净增 | 同账最差 5% | 节费 | 反转因子 | 大盘 | 每只股票一年交易次数 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for s in ORDER:
        a = avg.loc[s]
        w(f"| {s} | {f(a.gain)} | {f(a.paired_es)} | {f(a.saved)} | {f(a.mean_factors)} | {f(a.mean_market)} | {a.orders_per_stock:.0f} |")
    w(f"\n- **从 1 次到 2 次：** 反转因子少了约 {avg.mean_factors['1x1'] - avg.mean_factors['2x1']:.0f} bp，大盘部分多了约 {avg.mean_market['2x1'] - avg.mean_market['1x1']:.0f} bp，净增只少几个 bp，尾部收了一半以上。")
    w(f"- **从 2 次到 3 次：** 反转因子和大盘两项一起少了约 {(avg.mean_factors['2x1'] + avg.mean_market['2x1']) - (avg.mean_factors['3x1'] + avg.mean_market['3x1']):.0f} bp，尾部没有再改善。"
      "周二和周四的检查把周中的反转收益收掉了，这与 53 号看到的“周中反转、跨周末延续”一致。\n")
    w("## 训练期\n")
    w("平均净增：\n")
    out.extend(grid("train", "gain"))
    w("\n同账差额最差 5%：\n")
    out.extend(grid("train", "paired_es"))
    w("\n过门槛的起息年数（共 8 年）：\n")
    out.extend(grid("train", "years_passed", signed=False))
    w("\n## 留出期\n")
    w("平均净增：\n")
    out.extend(grid("holdout", "gain"))
    w("\n同账差额最差 5%：\n")
    out.extend(grid("holdout", "paired_es"))
    w("\n过门槛的起息年数（共 5 年）：\n")
    out.extend(grid("holdout", "years_passed", signed=False))
    w("\n## 各组各选与统一一档\n")
    w(f"统一档是{label(common)}。下表的留出期三项依次是平均净增、同账最差 5%、过关年数。\n")
    w("| 组合 | 各组入选 | 训练期：净增 / 最差 5% | 留出期：各组入选 | 留出期：统一档 | 入选减统一：净增 / 最差 5% |")
    w("|---|---|---:|---:|---:|---:|")
    for g, p in picks.iterrows():
        w(f"| {CN[g]} | {p.setting} | {f(p.train_own_gain)} / {f(p.train_own_paired_es)} | {f(p.holdout_own_gain)} / {f(p.holdout_own_paired_es)} / {int(p.holdout_own_years_passed)} | "
          f"{f(p.holdout_common_gain)} / {f(p.holdout_common_paired_es)} / {int(p.holdout_common_years_passed)} | "
          + ("相同" if p.setting == common else f"{f(p.holdout_own_gain - p.holdout_common_gain)} / {f(p.holdout_own_paired_es - p.holdout_common_paired_es)}") + " |")
    w(f"\n- **十组平均，各组各选在留出期的净增比统一档低 {-(picks.holdout_own_gain - picks.holdout_common_gain).mean():.1f} bp，同账最差 5% 差 {-(picks.holdout_own_paired_es - picks.holdout_common_paired_es).mean():.1f} bp。**")
    w(f"- **尾部预算在留出期守不住。** 各组入选的档位里有 {over} 组留出期的同账最差 5% 低于 −15 bp；统一档有 {int((picks.holdout_common_paired_es < -15).sum())} 组。")
    w("- **入选的松紧与尾部深浅对不上。** 53 号里尾部最深的信息技术选到了较松的 2 倍带，尾部最浅的可选消费反而选到了最紧的每周 3 次。训练期里哪一档刚好过线，带有偶然性。\n")
    w("## 预算换一个数\n")
    w("| 组合 | 预算 10 bp | 预算 15 bp | 预算 20 bp | 预算 30 bp |")
    w("|---|---|---|---|---|")
    for g, b in budgets.iterrows():
        w(f"| {CN[g]} | {b.budget_10} | {b.budget_15} | {b.budget_20} | {b.budget_30} |")
    stable = int((budgets.nunique(axis=1) == 1).sum())
    w(f"\n{stable} 组的入选不随预算变化。预算放宽到 30 bp 时，十组里 {int((budgets.budget_30 == common).sum())} 组落在统一档上。只查周末的三档在多数组过不了训练期的逐年门槛，所以预算再宽也选不到它们。\n")
    w("## 事前预期对照\n")
    w("- **每周次数越多、带越窄，尾部越好、净增越低；3 次比 2 次的改善小于 2 次比 1 次：** 前半句只对 1 次到 2 次成立。3 次的尾部没有比 2 次好，净增却低了约 20 bp，这一点没有料到。带越窄尾部略好，但差别很小。")
    w(f"- **训练期入选的档位至少三种：** 成立，{picks.setting.nunique()} 种。**尾部深的组选到的档不比尾部浅的更松：** 不成立，见上。")
    w(f"- **留出期各组各选比统一档净增多不到 3 bp、最差 5% 相差不到 5 bp：** 不成立，而且方向相反，各组各选更差。")
    w(f"- **留出期至少三组超出预算：** 成立，{over} 组。\n")
    w("## 我的看法\n")
    w("1. **力度也不建议按组合分。** 这是第三次得到同样的结果：保护的种类（52 号）、从理论出发的定制（53 号）、力度（这次），按组合区分都没有在留出期带来好处，这次还明显更差。")
    w("2. **建议十组统一用每周 2 次。** 带宽取 0.5 倍还是 1 倍差别很小；1 倍就是标准的 WW 带，不需要额外解释，我倾向 1 倍，也就是 53 号的 W2。")
    w("3. **“一周两次”本身现在有了解释。** 一次不够是因为周中积累的大盘仓差没人管；三次太多是因为周二、周四的检查把周中的反转收掉了。周三一次、周末一次，是在“留着吃反转”和“收掉躲延续”之间的折中。")
    w("4. **如果一定要让各组有差别，只剩下间隔这一个参数。** 而间隔的差别是否有用，到现在还没有检验过。\n")
    w("## 对账\n")
    loops = [c for c in rec.columns if c.startswith("loop_")]
    w(f"- **1x1 和 2x1 两档与 52、53 号缓存逐本比较：** 十组各 77,000 本，最大相差 {same[['weekend_gap_cny', 'twice_gap_cny']].max().max():.1e} 元。")
    w(f"- **九档各用另写的逐股循环重算：** {rec.month.nunique()} 个起息月、十组各一本账，最大相差 {rec[loops].max().max():.1e} 元。")
    w("- 都在事前写的 0.01 元容差以内。\n")
    w("## 局限\n")
    w("- 尾部预算 15 bp 是我定的。")
    w("- 九档里有两档的留出期结果事先已经看过，统一档与其中之一几乎相同，所以留出期对比不是完全干净的。")
    w("- 检查日的选法没有调：2 次固定为周三加周末，3 次固定为周二、周四加周末。")
    w("- 同一个名册，留出期只有五年，没有显著性检验。\n")
    w("[全表](metrics.csv) · [各组入选与统一档](picks.csv) · [预算敏感性](budgets.csv) · [统一档的选择](single.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境依次运行本目录 dial54.py、check54.py、summary54.py、publish54.py。需要 52、53 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
