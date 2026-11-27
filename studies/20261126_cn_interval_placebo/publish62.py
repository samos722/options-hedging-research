# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
SPAN = dict(train="训练期", holdout="留出期", all="全样本")
GRID = ["5", "7", "8", "9", "10", "11", "15"]
NEAR = ["7", "8", "9", "10", "11"]


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def better(dg, de):
    """The registered test on a gain difference and a tail difference."""
    return (dg >= 1 and de >= -1) or (de >= 1 and dg >= -1)


def main():
    t = pd.read_csv(HERE / "metrics.csv", dtype={"interval": str})
    rec = pd.read_csv(HERE / "reconciliation.csv")
    own = t.drop_duplicates("group").set_index("group").own.astype(int).reindex(list(CN))
    cube = t.set_index(["span", "group", "interval"])
    give = dict(own=own.astype(str), common=pd.Series("9", own.index), mirror=(18 - own).astype(str))
    changed = list(own.index[own != 9])

    def take(way, sp, col, groups=None):
        return pd.Series({g: cube.at[(sp, g, give[way][g]), col] for g in (groups or CN)})

    def uniform(n, sp, col):
        return pd.Series({g: cube.at[(sp, g, n), col] for g in CN})

    def gap(way, sp):
        groups = changed if way == "mirror" else None
        return (take("own", sp, "gain", groups) - take(way, sp, "gain", groups)).mean(), (take("own", sp, "paired_es", groups) - take(way, sp, "paired_es", groups)).mean()

    gaps = {(way, sp): gap(way, sp) for way in ("common", "mirror") for sp in ("train", "holdout")}
    supported = all(better(*v) for v in gaps.values())
    neutral = all(abs(v[0]) < 1 and abs(v[1]) < 1 for v in gaps.values())
    reverse = {k: better(-v[0], -v[1]) for k, v in gaps.items()}
    verdict = "定制有实证支持" if supported else "定制不影响结果" if neutral else "不能说定制带来了改进"
    rank = pd.Series({g: int(pd.Series({n: cube.at[("train", g, n), "gain"] for n in NEAR}).rank(ascending=False)[str(own[g])]) for g in CN})
    best = pd.Series({g: pd.Series({n: cube.at[("train", g, n), "gain"] for n in NEAR}).idxmax() for g in CN})
    full = {way: int((take(way, "all", "years_passed") == 13).sum()) for way in give}
    curve = {n: {sp: (uniform(n, sp, "gain").mean(), uniform(n, sp, "paired_es").mean()) for sp in SPAN} for n in GRID + ["none"]}
    passes = {n: int((uniform(n, "all", "years_passed") == 13).sum()) for n in GRID + ["none"]}

    ladder = GRID + ["none"]
    rising = int(sum(all(cube.at[("all", g, a), "gain"] < cube.at[("all", g, b), "gain"] for a, b in zip(ladder, ladder[1:])) for g in CN))
    slope = (curve["11"]["all"][0] - curve["7"]["all"][0]) / 4
    mean_own, mean_mirror = own[changed].mean(), (18 - own[changed]).mean()
    thin = [g for g in CN if any(cube.at[("all", g, n), "years_passed"] < 13 for n in ladder)]
    c9, mi = gaps[("common", "train")], gaps[("common", "holdout")]
    m1, m2 = gaps[("mirror", "train")], gaps[("mirror", "holdout")]
    eleven = {sp: (curve["11"][sp][0] - take("own", sp, "gain").mean(), curve["11"][sp][1] - take("own", sp, "paired_es").mean()) for sp in SPAN}

    out = []
    w = out.append
    w("# 62 · 各组自己的间隔是不是真的更好\n")
    w("## 结论\n")
    w(f"- **按事前写定的标准：{verdict}。**")
    w(f"- **与十组统一 9 日相比，没有差别。** 自己的间隔减统一 9 日：训练期净增 {f(c9[0], 2)} bp、同账最差 5% {f(c9[1], 2)} bp；留出期 {f(mi[0], 2)} 和 {f(mi[1], 2)} bp，都在 1 bp 以内。")
    w(f"- **与反着给相比净增高一些，但原因是平均间隔更长，不是配得对。** 间隔改变的六组里，自己的间隔减反着给：训练期净增 {f(m1[0], 2)} bp、尾部 {f(m1[1], 2)} bp；留出期 {f(m2[0], 2)} 和 {f(m2[1], 2)} bp。"
      f"这六组自己的间隔平均 {mean_own:.1f} 日，反着给平均 {mean_mirror:.1f} 日，而间隔每长一日净增约多 {slope:.1f} bp，两者相乘大致就是这个差距。")
    w(f"- **每个组合都是间隔越长净增越高，不存在各组不同的最优间隔。** 从 5 日到 15 日再到不设间隔，全样本净增逐级上升的有 {rising} 组；7 到 11 日五个间隔里，训练期净增最高的在 {int((best == '11').sum())} 组都是最长的 11 日。")
    w(f"- **尾部对间隔不敏感。** 十组统一用 5 日时全样本净增 {f(curve['5']['all'][0])} bp、同账最差 5% {f(curve['5']['all'][1])} bp；15 日时 {f(curve['15']['all'][0])} 和 {f(curve['15']['all'][1])}；"
      f"不设间隔时 {f(curve['none']['all'][0])} 和 {f(curve['none']['all'][1])}。留出期尾部随间隔变长略深，从 {f(curve['5']['holdout'][1])} 到 {f(curve['none']['holdout'][1])} bp。")
    w(f"- **“十组 13 年全过”不是定制带来的。** 自己的间隔 {full['own']} 组全过，十组统一 11 日也是 {passes['11']} 组全过，统一 9 日 {full['common']} 组。"
      f"差别全在{'、'.join(CN[g] for g in thin)}这 {len(thin)} 组，它们过不过门槛随间隔来回变，没有单向的规律。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。规则固定为“每 N 个报价日错峰回 Delta，周三和每周最后一个交易日其余股票全部回 Delta”，只改 N。训练期是起息年 2013 至 2020，留出期 2021 至 2025。"
      "“反着给”是把间隔换成 18 减自己的间隔，间隔为 9 日的四组不变。\n")
    w("## 三种给法\n")
    w("十组平均：\n")
    w("| 给法 | 训练期净增 | 训练期同账最差 5% | 留出期净增 | 留出期同账最差 5% | 全样本净增 | 全样本同账最差 5% | 13 年全过的组数 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for way, label in (("own", "自己的间隔"), ("common", "统一 9 日"), ("mirror", "反着给")):
        cells = [f(take(way, sp, col).mean()) for sp in SPAN for col in ("gain", "paired_es")]
        w(f"| {label} | " + " | ".join(cells) + f" | {full[way]} |")
    w("")
    w("## 十组统一用同一个间隔\n")
    w("| 间隔 | 训练期净增 | 训练期同账最差 5% | 留出期净增 | 留出期同账最差 5% | 全样本净增 | 全样本同账最差 5% | 13 年全过的组数 | 每只股票一年交易次数 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in ladder:
        cells = [f(curve[n][sp][k]) for sp in SPAN for k in (0, 1)]
        w(f"| {'不设间隔' if n == 'none' else n + ' 日'} | " + " | ".join(cells) + f" | {passes[n]} | {uniform(n, 'all', 'orders_per_stock').mean():.0f} |")
    w(f"\n- **交易越少净增越高。** 从 5 日到不设间隔，每只股票一年少交易 {uniform('5', 'all', 'orders_per_stock').mean() - uniform('none', 'all', 'orders_per_stock').mean():.0f} 次，净增多 {curve['none']['all'][0] - curve['5']['all'][0]:.1f} bp。")
    w("- 少掉的交易都在周一、周二、周四，因为周三和周末无论间隔多长都是全部回 Delta。\n")
    w("## 各组合\n")
    w("训练期净增，7 到 11 日五个间隔；加粗的是该组自己的间隔：\n")
    w("| 组合 | 自己的间隔 | " + " | ".join(n + " 日" for n in NEAR) + " | 自己的排第几 |")
    w("|---|---:|" + "---:|" * len(NEAR) + "---:|")
    for g in CN:
        cells = [(f"**{f(cube.at[('train', g, n), 'gain'])}**" if n == str(own[g]) else f(cube.at[("train", g, n), "gain"])) for n in NEAR]
        w(f"| {CN[g]} | {own[g]} 日 | " + " | ".join(cells) + f" | {rank[g]} |")
    w(f"\n- **自己的间隔排第一的有 {int((rank == 1).sum())} 组，正好是自己的间隔等于 11 日的那几组。** 排名只反映间隔本身的长短。")
    w(f"- 信息技术 50 自己的间隔最短（7 日），在五个间隔里排最后；换成 11 日训练期净增多 {cube.at[('train', 'C08', '11'), 'gain'] - cube.at[('train', 'C08', '7'), 'gain']:.1f} bp。\n")
    w("全样本，净增 / 同账最差 5% / 13 年过门槛年数：\n")
    w("| 组合 | 自己的间隔 | 统一 9 日 | 统一 11 日 | 反着给 | 不设间隔 |")
    w("|---|---:|---:|---:|---:|---:|")
    for g in CN:
        cells = [f"{f(cube.at[('all', g, n), 'gain'])} / {f(cube.at[('all', g, n), 'paired_es'])} / {int(cube.at[('all', g, n), 'years_passed'])}"
                 for n in (give["own"][g], "9", "11", give["mirror"][g], "none")]
        w(f"| {CN[g]} | " + " | ".join(cells) + " |")
    w("")
    w("## 逐年门槛有多薄\n")
    w("13 年里最差一年的尾部余量（规则的最差 5% 减每日的最差 5%，大于 0 才算过），只列随间隔变化会过或不过的组：\n")
    w("| 组合 | " + " | ".join("不设间隔" if n == "none" else n + " 日" for n in ladder) + " |")
    w("|---|" + "---:|" * len(ladder))
    for g in thin:
        w(f"| {CN[g]} | " + " | ".join(f(cube.at[("all", g, n), "min_tail_margin"]) for n in ladder) + " |")
    w("\n- **余量的正负不随间隔单向变化。** 同一个组合，相邻两个间隔一个过一个不过，说明这几组能不能“每年都过”落在噪声范围里。")
    w("- 所以自己的间隔十组全过，有运气成分：这几组的间隔恰好落在过的一侧。\n")
    w("## 事前预期对照\n")
    w(f"- **自己的间隔与统一 9 日相差 1 bp 以内：** 成立，最大 {max(abs(x) for v in (c9, mi) for x in v):.2f} bp。")
    w(f"- **自己的间隔与反着给相差 1 bp 以内：** 不成立，净增高 {m1[0]:.1f} 到 {m2[0]:.1f} bp。我设计“反着给”时没有保持平均间隔不变，这个差距来自平均间隔，不能当作定制有效的证据。")
    w(f"- **5 日与 15 日的净增相差 5 到 12 bp：** 方向对，幅度更大，全样本相差 {curve['15']['all'][0] - curve['5']['all'][0]:.1f} bp。")
    w(f"- **7 到 11 日之间尾部相差 3 bp 以内：** 训练期成立；留出期相差 {max(curve[n]['holdout'][1] for n in NEAR) - min(curve[n]['holdout'][1] for n in NEAR):.1f} bp，略超。")
    w(f"- **统一 9 日时 13 年全过的不少于九组：** 不成立，是 {full['common']} 组。\n")
    w("## 我的看法\n")
    w("1. **间隔不是一个可以按组合定制的参数，而是十组同向的一个旋钮。** 拧长，净增高一些，留出期尾部略深；十组的方向和幅度都差不多。")
    w("2. **原因是周三和周末的全部回 Delta 已经把间隔架空了。** 任何股票最多三个交易日不对冲。间隔只决定周一、周二、周四多做多少笔，而这些笔平均是亏的。"
      "51 号的方差比推导假定两次对冲之间没有别的检查，这个前提在加了保护之后不再成立。")
    w("3. **各组自己的间隔可以保留，但只能讲成“有理论来源、不影响结果”。** 它与统一 9 日相差不到 1 bp。不能讲成定制带来了改进，也不宜拿“十组 13 年全过”当证据。")
    w(f"4. **如果要保留错峰并要求每年都过，十组统一 11 日是同样合格的候选。** 它也是十组全过，全样本净增比各组自己的间隔{'高' if eleven['all'][0] > 0 else '低'} {abs(eleven['all'][0]):.1f} bp、"
      f"尾部{'深' if eleven['all'][1] < 0 else '浅'} {abs(eleven['all'][1]):.1f} bp；留出期净增{'高' if eleven['holdout'][0] > 0 else '低'} {abs(eleven['holdout'][0]):.1f} bp、尾部{'深' if eleven['holdout'][1] < 0 else '浅'} {abs(eleven['holdout'][1]):.1f} bp。"
      "但它是看了结果之后才挑出来的，这一点要说明。")
    w("5. **到这里，按组合定制的路都试过了。** 保护的类型、强度、触发条件、带宽、按 Gamma 选股，以及这次的间隔，没有一种定制在对照下比十组共用更好。\n")
    w("## 对账\n")
    w(f"- **间隔取各组自己的值时，与 61 号缓存逐本比较：** {rec.month.nunique()} 个起息月、十组全部账本，最大相差 {rec.gap_cny.max():.1e} 元。\n")
    w("## 局限\n")
    w("- “反着给”没有保持平均间隔，对照不干净；与统一 9 日的比较不受影响。")
    w("- 61 号的留出期结果事先看过。错峰相位仍是原来的随机分配。同一个名册，留出期五年，没有显著性检验。")
    w("- 统一 11 日十组全过是事后看到的，没有事前登记。\n")
    w("[全表](metrics.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境运行本目录 interval62.py，再运行 publish62.py。需要 52、54、61 号的本地缓存。")
    return out, dict(t=t, cube=cube, own=own, gaps=gaps, verdict=verdict, reverse=reverse, rank=rank, best=best, full=full, curve=curve, passes=passes, rec=rec, take=take, uniform=uniform)


if __name__ == "__main__":
    lines, _ = main()
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
