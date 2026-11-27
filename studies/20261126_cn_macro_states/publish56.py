# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(RV="大盘波动", TREND="大盘趋势强度", CORR="股票同涨同跌程度", LIMIT="涨跌停比例", VIX="美股波动率指数", NQ="纳斯达克波动", FX="人民币汇率变动", EPU="政策不确定性", RAND="随机三分之一")
ORDER = list(NAME)
SPAN = dict(train="训练期", holdout="留出期", all="全样本")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    pooled = pd.read_csv(HERE / "pooled.csv").set_index(["span", "setting"])
    draws = pd.read_csv(HERE / "random_draws.csv")
    states = pd.read_csv(HERE / "states.csv", index_col=0, parse_dates=True)
    states = states[states.index.year <= 2025]
    ends = t[t.setting.isin(["W", "W2"])].groupby(["span", "setting"])[["gain", "paired_es", "years_passed"]].mean()
    first = t[t.setting == "RAND"].groupby("span")[["gain", "paired_es"]].mean().assign(seed=5601).reset_index()
    rnd = pd.concat([draws.groupby(["span", "seed"])[["gain", "paired_es"]].mean().reset_index(), first])
    wed = states[states.index.dayofweek == 2]
    share = wed[[f"high_{k}" for k in ORDER]].mean()
    good = [k for k in ORDER[:-1] if pooled.edge[("train", k)] >= 0.25 and pooled.edge[("train", k)] - pooled.edge[("train", "RAND")] >= 0.2 and pooled.edge[("holdout", k)] >= 0.1]
    bad = [k for k in ORDER[:-1] if pooled.gain[("all", k)] < ends.gain[("all", "W")] and pooled.paired_es[("all", k)] < ends.paired_es[("all", "W")]]

    def beats(k, sp):
        """How many of the nine random draws the variable beats on both gain and tail."""
        r = rnd[rnd.span == sp]
        return int(((pooled.gain[(sp, k)] > r.gain) & (pooled.paired_es[(sp, k)] > r.paired_es)).sum()), int((pooled.paired_es[(sp, k)] > r.paired_es).sum())

    def cell(g, sp, k, column):
        return t[(t.group == g) & (t.span == sp) & (t.setting == k)][column].iloc[0]

    out = []
    w = out.append
    w("# 56 · 用宏观状态决定周三查不查\n")
    w("## 结论\n")
    w(f"- **按事前写的标准有三个状态变量达线，都是 A 股市场内部的状态：{'、'.join(NAME[k] for k in good)}。但与随机挑周三相比，优势只在尾部，而且不大。** 只在状态高的那三分之一周三加查，全样本十组平均："
      + "；".join(f"{NAME[k]}净增 {f(pooled.gain[('all', k)])} bp、同账最差 5% {f(pooled.paired_es[('all', k)])} bp" for k in good)
      + f"。对比：周三从不查是 {f(ends.gain[('all', 'W')])} 和 {f(ends.paired_es[('all', 'W')])}，周三都查是 {f(ends.gain[('all', 'W2')])} 和 {f(ends.paired_es[('all', 'W2')])}。")
    best = max(good, key=lambda k: pooled.edge[("all", k)]) if good else "CORR"
    w(f"- **其中最好的是{NAME[best]}。** 它用三分之一的周三检查拿到了“周三都查”{pooled.captured[('all', best)]:.0%} 的尾部改善，只付出 {pooled.cost[('all', best)]:.0%} 的净增代价；"
      f"留出期是 {pooled.captured[('holdout', best)]:.0%} 和 {pooled.cost[('holdout', best)]:.0%}。")
    w(f"- **真正的外部宏观变量都没用，有的有害。** {'、'.join(NAME[k] for k in bad)}这几个，状态高的时候查周三，净增和尾部都比周三从不查还差。纳斯达克波动与随机挑周三差不多。")
    r_all = rnd[rnd.span == "all"]
    w(f"- **随机挑三分之一的周三，结果的摆动非常大。** 九次随机抽样的全样本同账最差 5% 在 {span(r_all.paired_es)} bp 之间，净增在 {span(r_all.gain)} bp 之间，最好的一次随机抽样和状态变量差不多。"
      f"{NAME[best]}在全样本上尾部好于全部 {beats(best, 'all')[1]} 次随机抽样，但只是处在随机范围好的一端；净增和尾部同时更好的只有 {beats(best, 'all')[0]} 次。"
      "这说明查哪几个周三影响很大，少数几周决定了尾部。")
    c8 = {k: (cell("C08", "all", k, "gain"), cell("C08", "all", k, "paired_es")) for k in ("W", "W2", "NQ", "VIX", "LIMIT", "CORR")}
    w(f"- **信息技术没有因为外围变量而特殊。** 它用纳斯达克波动做状态，全样本是 {f(c8['NQ'][0])} / {f(c8['NQ'][1])}（净增 / 最差 5%），用美股波动率指数是 {f(c8['VIX'][0])} / {f(c8['VIX'][1])}；"
      f"对它最好的反而是涨跌停比例，{f(c8['LIMIT'][0])} / {f(c8['LIMIT'][1])}，接近周三都查的尾部（{f(c8['W2'][1])}）而净增与从不查相同（{f(c8['W'][0])}）。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。底层是各组自己的间隔错峰回 Delta，每周最后一个交易日查 1 倍 WW 带。每个状态变量高于自己过去 500 个交易日的三分之二分位数时，当周周三也查一次。"
      "训练期是起息年 2013 至 2020，留出期 2021 至 2025。\n")
    w("## 八个状态变量\n")
    w("| 代号 | 变量 | 周三被查的比例 |")
    w("|---|---|---:|")
    for k in ORDER:
        w(f"| {k} | {NAME[k]} | {share['high_' + k]:.0%} |")
    c = states[[f"high_{k}" for k in ORDER]].corr()
    w(f"\n大盘波动与同涨同跌程度两个状态的相关系数是 {c.loc['high_RV', 'high_CORR']:.2f}，与涨跌停比例是 {c.loc['high_RV', 'high_LIMIT']:.2f}。这三个变量说的是同一类时期，不是三个独立的发现。\n")
    w("## 十组平均\n")
    w("“拿到”是相对周三从不查的尾部改善占“周三都查”改善的比例，“付出”是净增代价占“周三都查”代价的比例，按十组差额之和计算。\n")
    for sp in ("train", "holdout", "all"):
        w(f"{SPAN[sp]}：\n")
        w("| 设置 | 平均净增 | 同账最差 5% | 拿到的尾部改善 | 付出的净增代价 | 两者之差 |")
        w("|---|---:|---:|---:|---:|---:|")
        w(f"| 周三从不查 | {f(ends.gain[(sp, 'W')])} | {f(ends.paired_es[(sp, 'W')])} | 0% | 0% | — |")
        for k in ORDER:
            p = pooled.loc[(sp, k)]
            w(f"| {k} {NAME[k]} | {f(p.gain)} | {f(p.paired_es)} | {p.captured:.0%} | {p.cost:.0%} | {f(p.edge, 2)} |".replace("-", "−"))
        w(f"| 周三都查 | {f(ends.gain[(sp, 'W2')])} | {f(ends.paired_es[(sp, 'W2')])} | 100% | 100% | — |\n")
    w("- **训练期里“周三都查”的净增代价只有 "
      f"{ends.gain[('train', 'W')] - ends.gain[('train', 'W2')]:.1f} bp，分母小，所以“付出”这一列在训练期波动很大。** 看 bp 两列更稳妥。")
    w(f"- **{NAME['TREND']}、{NAME['VIX']}、{NAME['FX']}的“付出”超过 100%。** 意思是只在这些状态下查周三，比每个周三都查损失的净增还多。也就是说这些状态下的周三检查是有害的，其余周三的检查是有益的。\n")
    w("## 随机对照有多大的波动\n")
    w("方案里只有一次随机抽样。看到结果后补做了八次（种子 5602 到 5609），这一步不在方案内。十组平均：\n")
    w("| 时期 | 九次随机：净增范围 | 九次随机：最差 5% 范围 | " + " | ".join(f"{k}：净增 / 最差 5%" for k in ("CORR", "RV", "LIMIT")) + " |")
    w("|---|---:|---:|" + "---:|" * 3)
    for sp in ("train", "holdout", "all"):
        r = rnd[rnd.span == sp]
        w(f"| {SPAN[sp]} | {span(r.gain)} | {span(r.paired_es)} | " + " | ".join(f"{f(pooled.gain[(sp, k)])} / {f(pooled.paired_es[(sp, k)])}" for k in ("CORR", "RV", "LIMIT")) + " |")
    w("")
    for k in ("CORR", "RV", "LIMIT"):
        w(f"- **{NAME[k]}：** 尾部好于九次随机中的 " + "、".join(f"{SPAN[sp]} {beats(k, sp)[1]} 次" for sp in ("train", "holdout", "all"))
          + "；净增和尾部同时更好的有 " + "、".join(f"{SPAN[sp]} {beats(k, sp)[0]} 次" for sp in ("train", "holdout", "all")) + "。")
    w("")
    w("## 各组合\n")
    w("全样本，平均净增 / 同账最差 5%：\n")
    cols = ["W", "CORR", "RV", "LIMIT", "NQ", "VIX", "W2"]
    w("| 组合 | 周三从不查 | " + " | ".join(f"{k}" for k in cols[1:-1]) + " | 周三都查 |")
    w("|---|" + "---:|" * len(cols))
    for g in CN:
        w(f"| {CN[g]} | " + " | ".join(f"{f(cell(g, 'all', k, 'gain'))} / {f(cell(g, 'all', k, 'paired_es'))}" for k in cols) + " |")
    yrs = t[(t.span == "all")].pivot(index="group", columns="setting", values="years_passed")
    w(f"\n- **十组的方向一致。** 同涨同跌程度在十组里都把尾部收到了两个端点之间靠近“周三都查”的位置。")
    w(f"- **13 年每年都过门槛的组数：** 周三从不查 {int((yrs.W == 13).sum())} 组，同涨同跌程度 {int((yrs.CORR == 13).sum())} 组，大盘波动 {int((yrs.RV == 13).sum())} 组，涨跌停比例 {int((yrs.LIMIT == 13).sum())} 组，周三都查 {int((yrs.W2 == 13).sum())} 组。\n")
    w("## 按事前写定的标准判断\n")
    w(f"- **有用（训练期差值不低于 0.25 且比随机高 0.2，留出期不低于 0.1）：** {'、'.join(NAME[k] for k in good) if good else '没有'}满足。")
    w(f"- **这个标准不够严。** 第一次随机抽样自己的差值在训练期是 {f(pooled.edge[('train', 'RAND')], 2)}、留出期是 {f(pooled.edge[('holdout', 'RAND')], 2)}，摆动很大，所以另外补了八次随机抽样，见上一节。")
    nq = t[(t.setting == "NQ")].pivot(index="group", columns="span", values="paired_es") - t[(t.setting == "RAND")].pivot(index="group", columns="span", values="paired_es")
    w(f"- **纳斯达克波动对信息技术特别有用：** 不成立。相对同组的随机对照，它在信息技术上的同账最差 5% 是训练期 {f(nq.train['C08'])} bp、留出期 {f(nq.holdout['C08'])} bp；其余九组平均是 {f(nq.train.drop('C08').mean())} 和 {f(nq.holdout.drop('C08').mean())} bp。"
      "各组的比例口径在分母接近零时不稳定，这里改用 bp。\n")
    w("## 事前预期对照\n")
    w(f"- **随机对照的两个比例在 0.25 到 0.45 之间：** 不成立。全样本是 {pooled.captured[('all', 'RAND')]:.2f} 和 {pooled.cost[('all', 'RAND')]:.2f}，比查的周三比例高。检查次数与尾部改善不是成比例的，头三分之一的检查贡献最大。")
    w(f"- **大盘波动和同涨同跌程度的差值为正、在 0.1 到 0.3 之间、达不到有用的线：** 方向对，幅度低估了，两者都达线。")
    w(f"- **趋势强度的差值接近零或为负：** 成立，而且是明显为负。")
    w(f"- **美股波动率、汇率、政策不确定性与随机没有区别：** 不成立，它们比随机差得多。")
    w(f"- **纳斯达克波动对信息技术不比对其他组更有用：** 成立。")
    w(f"- **没有一个变量同时满足训练期和留出期的标准：** 不成立，{len(good)} 个满足。\n")
    w("## 我的看法\n")
    w("1. **宏观变量这条线第一次有了正面的结果，但有效的不是外部宏观，而是市场内部的状态。** 股票同涨同跌的时候、波动大的时候、涨跌停多的时候，周三那次检查才值得做。这和 43 号的结论接得上：尾部来自整本净仓差对着大盘的那一块，而股票同涨同跌时净仓差最分散不掉。"
      "但证据的强度有限：它们的尾部稳定地好于随机挑的周三，却没有明显超出随机抽样的范围。我会把它说成“方向合理、有初步证据”，不说成已经证实。")
    w("2. **外部变量为什么有害，我没有查明。** 美股波动率高、汇率波动大、政策不确定性高的时期，周三检查反而损失更多。一种可能是这些时期 A 股的周中反转更强，查了就把它收掉了；这只是猜测。")
    w(f"3. **要不要用状态开关取代“周三都查”，取决于你更看重哪一头。** 用同涨同跌程度做开关，全样本净增比周三都查高 {pooled.gain[('all', 'CORR')] - ends.gain[('all', 'W2')]:.1f} bp，同账最差 5% 差 {ends.paired_es[('all', 'W2')] - pooled.paired_es[('all', 'CORR')]:.1f} bp，"
      f"13 年全过门槛的组数从 {int((yrs.W2 == 13).sum())} 降到 {int((yrs.CORR == 13).sum())}。它在两个端点连线的上方，是更有效率的折中，但规则多了一个要每天计算的状态。")
    w("4. **我的建议是主规则仍用“周三都查”，把状态开关写成一个有证据的备选。** 主规则简单、尾部最好、过门槛的年数最多；状态开关的价值在于说明了保护什么时候最要紧，这对答辩讲清楚机制有帮助。")
    w("5. **按组合区分仍然没有依据。** 信息技术配外围变量的想法这次又测了一遍，没有成立。\n")
    w("## 对账\n")
    w("- 回放函数与 54 号是同一个，只是检查日不同；54 号已用逐股循环对过账，并与 52、53 号缓存逐本一致。两个端点直接取自 54 号缓存。")
    w("- 状态变量只用到前一交易日收盘和日期更早的美股数据，逐日计算分位数，没有用未来数据。\n")
    w("## 局限\n")
    w("- 每个变量只测了一种用法：高于自己过去三分之二分位数就查周三。分位数、窗口、20 日和 5 日这些参数都没有调。")
    w("- 三个有效的变量彼此相关，不能当作三个独立的证据。")
    w("- 两个端点的留出期结果事先看过。随机对照的补充抽样是事后加的。")
    w("- 没有测利率、信用、资金面等其他宏观变量；融资数据和 A 股波动率指数因为覆盖不了样本没有用。")
    w("- 同一个名册，留出期五年，没有显著性检验。\n")
    w("[十组平均](pooled.csv) · [全表](metrics.csv) · [各组的比例](effect.csv) · [状态变量逐日取值](states.csv) · [随机抽样](random_draws.csv)\n")
    w("在仓库研究环境依次运行本目录 states56.py、summary56.py、random56.py、publish56.py。需要 `data/overseas_sina/`、`data/us_fx197/` 下的文件和 52、54 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
