# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(N="无保护", W="周末查 WW 带", R="周末按风险选股", B="净 beta 限额", L="涨跌停次日", G="大偏离", M="大盘状态", WL="周末查 WW 带加涨跌停次日")
ORDER = list(NAME)
PART = dict(market="大盘", factors="反转因子", limit="涨跌停股票", resid="残差")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    picks = pd.read_csv(HERE / "picks.csv").set_index("group")
    rec = pd.read_csv(HERE / "reconciliation.csv")

    def table(sp, column):
        return t[t.span == sp].pivot(index="group", columns="setting", values=column).reindex(index=list(CN), columns=ORDER)

    def grid(sp, column, d=1, signed=True):
        a = table(sp, column)
        lines = ["| 组合 | 间隔 | " + " | ".join(ORDER) + " |", "|---|---:|" + "---:|" * len(ORDER)]
        period = t.drop_duplicates("group").set_index("group").period
        for g in CN:
            lines.append(f"| {CN[g]} | {period[g]} | " + " | ".join(f(v, d) if signed else f"{int(v)}" for v in a.loc[g]) + " |")
        return lines

    gain, es = {s: table(s, "gain") for s in ("train", "holdout", "all")}, {s: table(s, "paired_es") for s in ("train", "holdout", "all")}
    avg = t[t.span == "all"].groupby("setting").mean(numeric_only=True).reindex(ORDER)
    week = picks.setting.isin(["W", "R"])
    out = []
    w = out.append
    w("# 52 · 各组合的尾部保护规则\n")
    w("## 结论\n")
    w(f"- **周末检查是八种设置里唯一又加收益又减尾部的，十个组合都是这样。** 训练期里，相对无保护，周末查 WW 带把平均净增改变 {span(gain['train'].W - gain['train'].N)} bp，"
      f"把同账差额最差 5% 从 {span(es['train'].N, 0)} bp 收到 {span(es['train'].W, 0)} bp。留出期是从 {span(es['holdout'].N, 0)} 收到 {span(es['holdout'].W, 0)} bp。")
    w(f"- **两种周末检查几乎等价。** 按风险选股相对查 WW 带，全样本平均净增相差 {span(gain['all'].R - gain['all'].W)} bp，同账最差 5% 相差 {span(es['all'].R - es['all'].W)} bp。")
    w(f"- **按事前写的标准，十组入选：{'、'.join(f'{CN[g]} {picks.setting[g]}' for g in CN)}。** {int(week.sum())} 组落在周末检查上；训练期八年全过门槛的有 {int(picks.qualified.sum())} 组。")
    w(f"- **留出期里入选规则站住了。** 2021 至 2025 年起息的批次，十组平均净增 {span(picks.holdout_gain)} bp，同账最差 5% {span(picks.holdout_paired_es, 0)} bp；"
      f"{int((picks.holdout_paired_es > picks.none_holdout_paired_es).sum())} 组的尾部好于同组无保护，{int((picks.holdout_gain > picks.none_holdout_gain).sum())} 组的净增高于无保护。"
      f"五个留出年全过门槛的有 {int((picks.holdout_years_passed == 5).sum())} 组。")
    w(f"- **专门对着某一层的保护都不如周末检查。** 全样本十组平均：净 beta 限额净增 {f(avg.gain.B)} bp、最差 5% {f(avg.paired_es.B, 0)} bp；大盘状态 {f(avg.gain.M)} 和 {f(avg.paired_es.M, 0)}；"
      f"大偏离 {f(avg.gain.G)} 和 {f(avg.paired_es.G, 0)}；周末查 WW 带是 {f(avg.gain.W)} 和 {f(avg.paired_es.W, 0)}。")
    w(f"- **涨跌停次日立即对冲适得其反。** 它把平均净增从 {f(avg.gain.N)} 降到 {f(avg.gain.L)} bp，同账最差 5% 从 {f(avg.paired_es.N, 0)} 恶化到 {f(avg.paired_es.L, 0)} bp。"
      "这是我在 45 号里提出的想法，回测说明它是错的。")
    w(f"- **各组用不同的保护，证据不足。** 入选规则的差别只在两种周末检查之间，而这两种几乎等价。工业 50 选了净 beta 限额，是因为两种周末检查在训练期各有一年没过门槛；"
      f"留出期里它的净增是 {f(picks.holdout_gain['C03'])} bp，而同组周末查 WW 带是 {f(gain['holdout'].W['C03'])} bp。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。每组 77,000 本，训练期是起息年 2013 至 2020，留出期是 2021 至 2025。"
      "底层规则是每只股票按自己的错峰起点、每 k 个报价日回 Delta，k 取 [51 号](../20261126_cn_variance_ratio/results.md) 的结果。\n")
    w("![八种设置的净增与尾部](frontier.png)\n")
    w("## 八种设置\n")
    w("| 代号 | 保护 | 做法 |")
    w("|---|---|---|")
    w("| N | 无 | 只有底层规则 |")
    w("| W | 周末查 WW 带 | 每周最后一个交易日，没轮到的股票偏离超过 1 倍 WW 带的，调到带边 |")
    w("| R | 周末按风险选股 | 周末对没轮到的股票试算回 Delta 的订单，按 60 日协方差逐只选整本方差降幅最大的，最多半本 |")
    w("| B | 净 beta 限额 | 每日按本账篮子 beta 加总缺口，超过名义 1.5% 时按比例补到 0.75% |")
    w("| L | 涨跌停次日 | 上一个报价日收在涨跌停的股票，当天直接回 Delta |")
    w("| G | 大偏离 | 每天检查，偏离超过 2 倍 WW 带的调到 2 倍带边 |")
    w("| M | 大盘状态 | 名册等权指数过去 5 日涨跌超过 2 倍的 60 日波动时，当天全部回 Delta |")
    w("| WL | W 加 L | 两种同时开 |\n")
    w("## 训练期全表\n")
    w("平均净增：\n")
    out.extend(grid("train", "gain"))
    w("\n同账差额最差 5%：\n")
    out.extend(grid("train", "paired_es"))
    w("\n过门槛的起息年数（共 8 年）：\n")
    out.extend(grid("train", "years_passed", signed=False))
    w(f"\n- **无保护在训练期没有一组八年全过**，最多 {int(table('train', 'years_passed').N.max())} 年。")
    w(f"- **周末检查的净增比无保护还高。** 它每只股票一年多交易约 {avg.orders_per_stock.W - avg.orders_per_stock.N:.0f} 次，节费少 {avg.saved.N - avg.saved.W:.1f} bp，但股票仓差损益多得更多。")
    w(f"- **大盘状态在训练期看着不错，留出期不行。** 训练期净增 {span(gain['train'].M)} bp，留出期只有 {span(gain['holdout'].M)} bp。\n")
    w("## 留出期全表\n")
    w("平均净增：\n")
    out.extend(grid("holdout", "gain"))
    w("\n同账差额最差 5%：\n")
    out.extend(grid("holdout", "paired_es"))
    w("\n过门槛的起息年数（共 5 年）：\n")
    out.extend(grid("holdout", "years_passed", signed=False))
    w(f"\n- **留出期里无保护明显变差。** 净增 {span(gain['holdout'].N)} bp，最差 5% {span(es['holdout'].N, 0)} bp；信息技术 50 的净增只剩 {f(gain['holdout'].N['C08'])} bp。")
    w(f"- **两种周末检查在留出期仍然最好。** 五年全过门槛的，查 WW 带有 {int((table('holdout', 'years_passed').W == 5).sum())} 组，按风险选股有 {int((table('holdout', 'years_passed').R == 5).sum())} 组。")
    w(f"- **大偏离在留出期净增接近零**（{span(gain['holdout'].G)} bp），等于退回每日对冲还多担了尾部。\n")
    w("## 十组入选和留出期检验\n")
    w("| 组合 | 间隔 | 入选 | 训练期过关年数 | 训练期净增 | 训练期最差 5% | 留出期净增 | 留出期最差 5% | 留出期过关年数 | 同组无保护留出期：净增 / 最差 5% | 13 年过关年数 |")
    w("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, r in picks.iterrows():
        w(f"| {CN[g]} | {int(r.period)} | {r.setting} {NAME[r.setting]} | {int(r.train_years_passed)} / 8 | {f(r.train_gain)} | {f(r.train_paired_es)} | {f(r.holdout_gain)} | {f(r.holdout_paired_es)} | "
          f"{int(r.holdout_years_passed)} / 5 | {f(r.none_holdout_gain)} / {f(r.none_holdout_paired_es)} | {int(r.all_years_passed)} |")
    lower = int((picks.holdout_ratio < picks.train_ratio).sum())
    w(f"\n- **选择标准：** 训练期逐年过门槛的设置里，取“平均净增 ÷ 同账最差 5% 的绝对值”最大的；没有八年全过的，取过关年数最多的再按比值取。")
    w(f"- **{int((~picks.qualified).sum())} 组没有任何设置八年全过**（{'、'.join(CN[g] for g in picks.index[~picks.qualified])}），入选的是过七年的。")
    w(f"- **留出期的比值在 {lower} 组低于训练期，{10 - lower} 组更高。** 没有出现普遍的大幅缩水。")
    w(f"- **按 13 年每年都过的标准，只有 {int((picks.all_years_passed == 13).sum())} 组的入选规则过关**（{'、'.join(CN[g] for g in picks.index[picks.all_years_passed == 13])}）。\n")
    w("## 每种保护改变了什么\n")
    w("全样本十组平均。上半部分是均值，下半部分是同账差额最差 5% 的账本里各项的均值。\n")
    w("| 设置 | 平均净增 | 节费 | 大盘 | 反转因子 | 涨跌停股票 | 残差 | 最差 5% | 其中大盘 | 其中涨跌停股票 | 其中残差 | 每只股票一年交易次数 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in ORDER:
        r = avg.loc[s]
        w(f"| {s} {NAME[s]} | {f(r.gain)} | {f(r.saved)} | {f(r.mean_market)} | {f(r.mean_factors)} | {f(r.mean_limit)} | {f(r.mean_resid)} | {f(r.paired_es)} | {f(r.tail_market)} | "
          f"{f(r.tail_limit)} | {f(r.tail_resid)} | {r.orders_per_stock:.0f} |")
    w(f"\n- **周末检查主要改的是大盘部分。** 无保护时大盘部分均值是 {f(avg.mean_market.N)} bp，周末查 WW 带之后是 {f(avg.mean_market.W)} bp；最差 5% 里的大盘部分从 {f(avg.tail_market.N, 0)} 收到 {f(avg.tail_market.W, 0)} bp。"
      f"代价是反转因子从 {f(avg.mean_factors.N)} 降到 {f(avg.mean_factors.W)} bp。每周把仓差收一次，放掉的是积累了一周以上的仓差；按这张表看，那部分对着大盘是亏的。")
    w(f"- **净 beta 限额把尾部里的大盘部分压得最低（{f(avg.tail_market.B, 0)} bp），但整体不如周末检查。** 它每只股票一年交易 {avg.orders_per_stock.B:.0f} 次，反转因子只剩 {f(avg.mean_factors.B)} bp，残差和涨跌停两项在尾部更差。")
    w(f"- **涨跌停次日规则没有改善涨跌停一项**（均值 {f(avg.mean_limit.N)} 到 {f(avg.mean_limit.L)} bp）。我的理解是：亏损发生在涨跌停之后的那一天，而规则要到那天收盘才能成交，已经晚了；之后它又把这些股票的反转收益消掉了。这个解释没有逐日验证。")
    w(f"- **大偏离规则把反转因子压到 {f(avg.mean_factors.G)} bp。** 每只股票一年交易 {avg.orders_per_stock.G:.0f} 次，已经接近每日对冲。\n")
    w("## 无保护时尾部亏在哪一层\n")
    w("训练期，无保护规则同账差额最差 5% 的账本里各项的均值。\n")
    w("| 组合 | 大盘 | 反转因子 | 涨跌停股票 | 残差 | 亏得最多的一项 | 入选的保护 |")
    w("|---|---:|---:|---:|---:|---|---|")
    for g, r in picks.iterrows():
        w(f"| {CN[g]} | {f(r.none_tail_market)} | {f(r.none_tail_factors)} | {f(r.none_tail_limit)} | {f(r.none_tail_resid)} | {PART[r.none_worst_part]} | {r.setting} {NAME[r.setting]} |")
    w(f"\n- **十组亏得最多的都是大盘**（{span(picks.none_tail_market, 0)} bp），其次是涨跌停股票（{span(picks.none_tail_limit, 0)} bp）。各组的尾部来源并没有本质不同。")
    w("- **“按尾部亏在哪一层来配保护”这个想法没有得到支持。** 这是我上一轮提的。专门对着大盘的净 beta 限额和大盘状态，专门对着涨跌停的次日规则，都不如不分层、每周把所有仓差收一次。\n")
    w("## 事前预期对照\n")
    w(f"- **无保护在训练期没有一组八年全过：** 成立。**周末查 WW 带或加涨跌停的组合在至少六组入选：** 不成立，{int(picks.setting.isin(['W', 'WL']).sum())} 组；算上按风险选股是 {int(week.sum())} 组。")
    w(f"- **净 beta 限额入选不超过两组：** 成立，{int((picks.setting == 'B').sum())} 组。**两种周末检查的净增相差不超过 5 bp：** 成立，全样本最大相差 {(gain['all'].R - gain['all'].W).abs().max():.1f} bp。")
    w(f"- **涨跌停次日把最差 5% 改善 5 到 25 bp、净增变化在 ±5 bp 以内：** 不成立。训练期最差 5% 变化 {span(es['train'].L - es['train'].N, 0)} bp，净增变化 {span(gain['train'].L - gain['train'].N, 0)} bp。")
    w(f"- **大盘状态把最差 5% 改善 20 bp 以上、净增少 5 到 20 bp：** 不成立。训练期最差 5% 变化 {span(es['train'].M - es['train'].N, 0)} bp，净增变化 {span(gain['train'].M - gain['train'].N, 0)} bp。")
    w(f"- **大偏离的影响最小：** 不成立，它对净增的影响最大（训练期变化 {span(gain['train'].G - gain['train'].N, 0)} bp）。")
    w(f"- **无保护的尾部多数组亏在大盘：** 成立，十组。**入选的保护在至少六组对着亏得最多的一项：** 不成立，只有选了净 beta 限额的 {int((picks.setting == 'B').sum())} 组算得上。")
    w(f"- **留出期比值低于训练期，但至少八组尾部好于无保护：** 前半句 {lower} 组成立，后半句 {int((picks.holdout_paired_es > picks.none_holdout_paired_es).sum())} 组成立。\n")
    w("## 我的看法\n")
    w("1. **最终规则可以写成两句话。** 每只股票按本组合的间隔错峰回 Delta；每周最后一个交易日把偏离超过 WW 带的股票调到带边。这就是“频率加尾部保护”，十组的差别只在间隔。")
    w("2. **两种周末检查里我建议用查 WW 带。** 按风险选股多一两个 bp，但要每周算一次 60 日协方差并逐只排序，说明和执行都更复杂。两者的差别小于留出期与训练期之间的波动。")
    w("3. **工业 50 不建议用净 beta 限额。** 它入选完全是因为训练期的门槛：两种周末检查各有一年没过，而它八年都过。但它在留出期的净增只有周末检查的四成左右。这是逐年门槛在个位数 bp 的差距上做选择的又一个例子。")
    w("4. **各组保护不同的想法，我按你的要求测了，结果是不支持。** 十组的尾部都亏在大盘，都是周末检查最有效。如果一定要各组不同，上面两张全表可以直接换标准重选，但我看不出这样做的依据。")
    w("5. **间隔按组不同是否必要，这里没法判断。** 这次每组只测了自己的间隔。51 号的结论是最优间隔只差三四天，要回答这个问题需要把十组都放在同一个间隔上再比一次。")
    w(f"6. **按“13 年每年都过”的标准，仍然只有 {int((picks.all_years_passed == 13).sum())} 组过关。** 其余各组差一两年。这个门槛保持还是放宽，需要你或带教定。\n")
    w("## 对账\n")
    cols = [c for c in rec.columns if c not in ("month", "group")]
    w(f"- **13 个起息月（每个起息年一个）、十组，全部 500 本。** 每日基准与 44 号缓存最大相差 {rec.daily.max():.1e} 元。")
    w(f"- **已有的三种设置与 44 号缓存：** 10 日错峰回 Delta 的无保护、净 beta 限额、周末按风险选股，最大相差 {rec[['old_N', 'old_B', 'old_R']].max().max():.1e} 元。")
    w(f"- **周末查 WW 带与 32 号的逐股引擎：** 最大相差 {rec.engine_W.max():.1e} 元。")
    w(f"- **三种新保护和组合：** 每组前 2 本用另写的逐股逐日循环重算，最大相差 {rec[['loop_L', 'loop_G', 'loop_M', 'loop_WL']].max().max():.1e} 元。")
    assert rec[cols].max().max() < 0.01
    w("- 以上都在事前写的 0.01 元容差以内。\n")
    w("## 局限\n")
    w("- 保护的参数没有调：2 倍 WW 带、5 日和 60 日窗口、1.5% 触发线都是事前写定的一组。结论只对这组参数成立，例如涨跌停规则换一种写法（当天收盘前而不是次日）结果可能不同，但那需要盘中数据。")
    w("- 选择标准是我定的。")
    w("- 间隔来自 51 号，那里的口径是事后定的。")
    w("- 留出期只有五个起息年，而且与训练期同属一个名册。只含深市，没有显著性检验。")
    w("- 大盘状态用的是名册等权指数，不是真正的宏观变量。没有测利率、政策一类的外部指标。\n")
    w("[全表](metrics.csv) · [十组入选](picks.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境依次运行本目录 guard52.py、check52.py、summary52.py、chart52.py、publish52.py。需要 44 号的本地缓存和 45 号的因子文件。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
