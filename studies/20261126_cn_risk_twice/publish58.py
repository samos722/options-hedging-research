# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(W="周末查 WW 带", R="周末按风险贡献选", W2="周三和周末查 WW 带", R2="周三和周末按风险贡献选")
SPAN = dict(train="训练期", holdout="留出期", all="全样本")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    avg = t.groupby(["span", "setting"]).mean(numeric_only=True)

    def table(sp, column):
        return t[t.span == sp].pivot(index="group", columns="setting", values=column).reindex(list(CN))

    d = {sp: (avg.gain[(sp, "R2")] - avg.gain[(sp, "W2")], avg.paired_es[(sp, "R2")] - avg.paired_es[(sp, "W2")]) for sp in SPAN}
    years = table("all", "years_passed")
    replace = d["train"][0] >= 2 and d["train"][1] >= -2 and d["holdout"][0] >= 0 and d["holdout"][1] >= -2
    es_h = table("holdout", "paired_es")
    out = []
    w = out.append
    w("# 58 · 周三和周末都按风险贡献选股\n")
    w("## 结论\n")
    w(f"- **一周两次按风险贡献选股（R2）与一周两次查 WW 带（W2）相当。** 全样本十组平均，R2 的平均净增是 {f(avg.gain[('all', 'R2')])} bp、同账差额最差 5% 是 {f(avg.paired_es[('all', 'R2')])} bp；"
      f"W2 是 {f(avg.gain[('all', 'W2')])} 和 {f(avg.paired_es[('all', 'W2')])}。R2 净增多 {d['all'][0]:.1f} bp，尾部差 {-d['all'][1]:.1f} bp。")
    w(f"- **按事前写的标准，R2 {'取代' if replace else '不取代'} W2。** 训练期净增多 {d['train'][0]:.1f} bp（标准是 2 bp 以上）、尾部{'好' if d['train'][1] >= 0 else '差'} {abs(d['train'][1]):.1f} bp；"
      f"留出期净增多 {d['holdout'][0]:.1f} bp、尾部差 {-d['holdout'][1]:.1f} bp（标准是不差 2 bp 以上）。")
    w(f"- **留出期里 R2 的尾部在 {int((es_h.R2 < es_h.W2).sum())} 组比 W2 差**，差得最多的是{CN[(es_h.R2 - es_h.W2).idxmin()]}（{f(es_h.R2[(es_h.R2 - es_h.W2).idxmin()])} 对 {f(es_h.W2[(es_h.R2 - es_h.W2).idxmin()])} bp）；"
      f"好得最多的是{CN[(es_h.R2 - es_h.W2).idxmax()]}（{f(es_h.R2[(es_h.R2 - es_h.W2).idxmax()])} 对 {f(es_h.W2[(es_h.R2 - es_h.W2).idxmax()])} bp）。")
    w(f"- **R2 交易更少，逐年门槛略好。** 每只股票一年交易 {avg.orders_per_stock[('all', 'R2')]:.0f} 次，W2 是 {avg.orders_per_stock[('all', 'W2')]:.0f} 次；"
      f"13 年全过门槛的有 {int((years.R2 == 13).sum())} 组，W2 是 {int((years.W2 == 13).sum())} 组。")
    w("- **“一周两次”带来的改善远大于“怎么选”带来的差别。** 无论查 WW 带还是按风险贡献选，从一周一次到两次，同账最差 5% 都从 −36 bp 左右收到 −15 bp 左右。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。底层是各组自己的间隔错峰回 Delta。训练期是起息年 2013 至 2020，留出期 2021 至 2025。W、R、W2 的结果取自 52、54 号缓存。\n")
    w("## 十组平均\n")
    w("| 时期 | 设置 | 平均净增 | 同账最差 5% | 过门槛年数 | 节费 | 反转因子 | 大盘 | 每只股票一年交易次数 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sp in SPAN:
        for s in NAME:
            r = avg.loc[(sp, s)]
            w(f"| {SPAN[sp]} | {s} {NAME[s]} | {f(r.gain)} | {f(r.paired_es)} | {r.years_passed:.1f} | {f(r.saved)} | {f(r.mean_factors)} | {f(r.mean_market)} | {r.orders_per_stock:.0f} |")
    w(f"\nR2 的节费比 W2 少约 {avg.saved[('all', 'W2')] - avg.saved[('all', 'R2')]:.1f} bp：它交易的次数少，但每次是整只回到 Delta，单笔更大。多出来的净增来自大盘部分。\n")
    w("## 各组合\n")
    w("全样本，平均净增 / 同账最差 5% / 13 年过门槛年数：\n")
    w("| 组合 | " + " | ".join(f"{s}" for s in NAME) + " |")
    w("|---|" + "---:|" * len(NAME))
    g_all, e_all = table("all", "gain"), table("all", "paired_es")
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(g_all[s][g])} / {f(e_all[s][g])} / {int(years[s][g])}" for s in NAME) + " |")
    w("\n留出期，平均净增 / 同账最差 5%：\n")
    w("| 组合 | W2 | R2 | R2 减 W2 |")
    w("|---|---:|---:|---:|")
    g_h = table("holdout", "gain")
    for g in CN:
        w(f"| {CN[g]} | {f(g_h.W2[g])} / {f(es_h.W2[g])} | {f(g_h.R2[g])} / {f(es_h.R2[g])} | {f(g_h.R2[g] - g_h.W2[g])} / {f(es_h.R2[g] - es_h.W2[g])} |")
    w("")
    w("## 事前预期对照\n")
    w(f"- **R2 净增比 W2 高 0 到 3 bp、尾部相差 3 bp 以内、达不到取代标准：** 成立。全样本净增高 {d['all'][0]:.1f} bp，尾部差 {-d['all'][1]:.1f} bp；留出期尾部差 {-d['holdout'][1]:.1f} bp，略超 3 bp。")
    w(f"- **R2 交易次数少于 W2：** 成立。**13 年全过的组数相同或多一组：** 成立，多一组（可选消费）。\n")
    w("## 我的看法\n")
    w("1. **按风险贡献选股不差，可以用。** 它和查 WW 带是同一档次的规则：净增高一个多 bp，尾部在留出期差三个多 bp，交易少一成，13 年全过的组多一组。没有哪一边明显更好。")
    w("2. **我仍然把查 WW 带作为主推荐，理由只有一个：简单。** 它只需要每只股票自己的带宽；按风险贡献选要在每个检查日算 60 日协方差并逐只重排。两者的差别小于留出期和训练期之间的波动。")
    w("3. **如果你想在规则里体现“看整本风险”，换成 R2 是站得住的。** 需要说明的是它在留出期的尾部略深，以及低波动、原材料、低成交额三组差得比较多。")
    w("4. **两者可以互相印证。** 一种不看协方差、一种看协方差，结果几乎一样，说明起作用的是“每周两次把仓差收一收”这件事本身，而不是具体怎么收。\n")
    w("## 对账\n")
    w(f"- **把检查日设回只有周末时，新代码与 52 号缓存里的 R 逐本一致：** {rec.month.nunique()} 个起息月、十组全部账本，最大相差 {rec.gap_cny.max():.1e} 元。\n")
    w("## 局限\n")
    w("- W2 的留出期结果事先看过。只测了“回 Delta、最多半本、60 日协方差”这一组参数。同一个名册，没有显著性检验。\n")
    w("[全表](metrics.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境运行本目录 risk58.py，再运行 publish58.py。需要 52、54 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
