# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(W="各组间隔，周末查 WW 带", D1="各组间隔，周末全部回 Delta", C1="无排期，周末全部回 Delta", W2="各组间隔，周三和周末查 WW 带", D2="各组间隔，周三和周末全部回 Delta",
            C2="无排期，周三和周末全部回 Delta")
SPAN = dict(train="训练期", holdout="留出期", all="全样本")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    avg = t.groupby(["span", "setting"]).mean(numeric_only=True)

    def table(sp, column):
        return t[t.span == sp].pivot(index="group", columns="setting", values=column).reindex(list(CN))

    def diff(a, b, sp):
        return avg.gain[(sp, a)] - avg.gain[(sp, b)], avg.paired_es[(sp, a)] - avg.paired_es[(sp, b)]

    def replaces(a, b):
        return all(diff(a, b, sp)[0] >= -1 and diff(a, b, sp)[1] >= -2 for sp in ("train", "holdout"))

    years, gain, es = table("all", "years_passed"), table("all", "gain"), table("all", "paired_es")
    g_h, e_h = table("holdout", "gain"), table("holdout", "paired_es")
    out = []
    w = out.append
    w("# 61 · 检查日直接全部回 Delta\n")
    w("## 结论\n")
    w(f"- **检查日直接全部回 Delta 是可以的，而且略好。** 各组间隔不变、周三和周末把没轮到的股票全部回 Delta（D2），全样本十组平均净增 {f(avg.gain[('all', 'D2')])} bp、同账差额最差 5% {f(avg.paired_es[('all', 'D2')])} bp；"
      f"查 WW 带的 W2 是 {f(avg.gain[('all', 'W2')])} 和 {f(avg.paired_es[('all', 'W2')])}。按事前写的标准，D2 {'取代' if replaces('D2', 'W2') else '不取代'} W2。")
    w(f"- **D2 是第一条十组都过“13 年每年都过”门槛的规则。** 13 年全过的组数：D2 {int((years.D2 == 13).sum())} 组，W2 {int((years.W2 == 13).sum())} 组。")
    w(f"- **更重要的发现：把各组的排期去掉，净增反而高出一截，尾部基本不变。** 不设任何间隔、只在周三和周末把全部股票回 Delta（C2），全样本十组平均净增 {f(avg.gain[('all', 'C2')])} bp、同账最差 5% {f(avg.paired_es[('all', 'C2')])} bp。"
      f"比 D2 多 {diff('C2', 'D2', 'all')[0]:.1f} bp，尾部差 {-diff('C2', 'D2', 'all')[1]:.1f} bp；留出期多 {diff('C2', 'D2', 'holdout')[0]:.1f} bp，尾部差 {-diff('C2', 'D2', 'holdout')[1]:.1f} bp。")
    w(f"- **排期带来的那些回 Delta 是有代价的。** 它们落在随机的星期几，每只股票一年多交易约 {avg.orders_per_stock[('all', 'D2')] - avg.orders_per_stock[('all', 'C2')]:.0f} 次，换来的是净增少 {diff('C2', 'D2', 'all')[0]:.1f} bp。"
      "这与 54 号（周二、周四加查有害）和另一会话的 57 号（周一检查最差）是同一件事：周三和周末之外的日子调仓是亏的。")
    w(f"- **按事前写的标准，C2 {'取代' if replaces('C2', 'D2') else '不取代'} D2。** 标准要求留出期尾部不差 2 bp 以上，实际差 {-diff('C2', 'D2', 'holdout')[1]:.1f} bp，超了一点；"
      f"另外 C2 有 {int((years.C2 < 13).sum())} 组（{'、'.join(CN[g] for g in years.index[years.C2 < 13])}）13 年里差一年。但它的净增在十组都更高，高 {span(gain.C2 - gain.D2)} bp。两者怎么取舍需要用户决定。")
    w(f"- **只在周末全部回 Delta 的 C1 净增最高（{f(avg.gain[('all', 'C1')])} bp），但尾部深得多（{f(avg.paired_es[('all', 'C1')])} bp）。** 周三那次检查的作用仍然成立。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。训练期是起息年 2013 至 2020，留出期 2021 至 2025。W 和 W2 取自 54 号缓存。“无排期”指不再有每 7 到 11 个报价日的错峰回 Delta，只剩按日历的检查，十组没有任何不同的参数。\n")
    w("## 十组平均\n")
    w("| 时期 | 设置 | 平均净增 | 同账最差 5% | 过门槛年数 | 节费 | 反转因子 | 大盘 | 每只股票一年交易次数 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sp in SPAN:
        for s in NAME:
            r = avg.loc[(sp, s)]
            w(f"| {SPAN[sp]} | {s} {NAME[s]} | {f(r.gain)} | {f(r.paired_es)} | {r.years_passed:.1f} | {f(r.saved)} | {f(r.mean_factors)} | {f(r.mean_market)} | {r.orders_per_stock:.0f} |")
    w(f"\n- **C2 比 D2 多出来的净增主要在大盘部分**（{f(avg.mean_market[('all', 'C2')])} 对 {f(avg.mean_market[('all', 'D2')])} bp），反转因子也略多。")
    w(f"- **全部回 Delta 比查 WW 带交易更多、省费更少**（D2 省 {f(avg.saved[('all', 'D2')])} bp，W2 省 {f(avg.saved[('all', 'W2')])} bp），但股票仓差那一头补回来了。\n")
    w("## 各组合\n")
    w("全样本，平均净增 / 同账最差 5% / 13 年过门槛年数：\n")
    cols = ["W2", "D2", "C2", "C1"]
    w("| 组合 | " + " | ".join(cols) + " |")
    w("|---|" + "---:|" * len(cols))
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(gain[s][g])} / {f(es[s][g])} / {int(years[s][g])}" for s in cols) + " |")
    w("\n留出期，平均净增 / 同账最差 5%：\n")
    w("| 组合 | W2 | D2 | C2 |")
    w("|---|---:|---:|---:|")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(g_h[s][g])} / {f(e_h[s][g])}" for s in ("W2", "D2", "C2")) + " |")
    w(f"\n- **C2 的净增在十组都高于 D2。** 全样本高 {span(gain.C2 - gain.D2)} bp，留出期高 {span(g_h.C2 - g_h.D2)} bp。")
    w(f"- **C2 的尾部有好有坏。** 留出期比 D2 差的有 {int((e_h.C2 < e_h.D2).sum())} 组，差得最多的是{CN[(e_h.C2 - e_h.D2).idxmin()]}（{f(e_h.C2[(e_h.C2 - e_h.D2).idxmin()])} 对 {f(e_h.D2[(e_h.C2 - e_h.D2).idxmin()])} bp）。\n")
    w("## 事前预期对照\n")
    d2 = diff("D2", "W2", "all")
    w(f"- **D2 的尾部比 W2 好 1 到 4 bp、净增相差 2 bp 以内、交易多一成到两成：** 尾部好 {d2[1]:.1f} bp，净增多 {d2[0]:.1f} bp，方向对；交易多了约三成（{avg.orders_per_stock[('all', 'D2')]:.0f} 对 {avg.orders_per_stock[('all', 'W2')]:.0f} 次），比预期多。")
    w(f"- **C2 与 D2 的净增相差 3 bp 以内：** 不成立，C2 高 {diff('C2', 'D2', 'all')[0]:.1f} bp。我原以为排期在一周查两次之后基本不起作用，没想到它是在拖累净增。")
    w(f"- **D1、C1 与 W 相近：** D1 相近；C1 不成立，净增高 {diff('C1', 'W', 'all')[0]:.1f} bp、尾部差 {-diff('C1', 'W', 'all')[1]:.1f} bp。")
    w(f"- **13 年全过的组数与 W2 相同或多一两组：** D2 多两组，成立。\n")
    w("## 我的看法\n")
    w("1. **回答“为什么不直接回 Delta”：可以，而且应该。** 它比查 WW 带更简单，结果不差，还让十组都过了逐年门槛。带宽这个参数可以去掉。")
    w("2. **“每个组合定一个对冲间隔”这一步，现在看是不需要的。** 51 号从方差比推出各组 7 到 11 日的间隔，但把间隔整个去掉之后净增更高、尾部相当。原因是按间隔轮到的日子落在随机的星期几，而周三和周末以外的日子调仓是亏的。")
    w("3. **现在有两条候选，需要你定。** D2 十组都过 13 年门槛，但带着间隔这个参数，净增低十几个 bp。C2 没有任何按组合的参数，一句话就能说完，净增高十几个 bp，但高成交额和可选消费各差一年，留出期尾部深 2.6 bp。如果“每年都过”是硬要求，取 D2；否则我倾向 C2。")
    w("4. **C2 的可解释性是最好的。** 规则是“每周三和每周最后一个交易日把所有股票对冲回 Delta，其余日子不动”。为什么是这两天，53 号和另一会话的 57 号都给出了同一个解释：周中反转、跨周末延续。")
    w("5. **需要提醒的是 C2 对星期几很敏感。** 它的收益来自日历规律，而日历规律在样本外会不会延续，比一般的反转更难说。留出期它仍然成立，但只有五年。\n")
    w("## 对账\n")
    w(f"- **两种无排期的设置与原库逐股引擎的日历规则逐本比较：** {rec.month.nunique()} 个起息月、十组全部账本，最大相差 {rec.gap_cny.max():.1e} 元，在 0.01 元容差以内。")
    w("- 带排期的两种设置用的是 54 号的回放函数，带宽取 0。\n")
    w("## 局限\n")
    w("- W2 的留出期结果事先看过。只测了周三加周末这一种日历。同一个名册，留出期五年，没有显著性检验。")
    w("- 51 号的方差比分析假设调仓日均匀分布在各个星期几，没有考虑日历规律；这次的结果说明那个假设丢掉了最重要的信息。\n")
    w("[全表](metrics.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境运行本目录 delta61.py，再运行 publish61.py。需要 52、54 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
