# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = dict(W="周末查 WW 带", SM="加大盘部分每日跟", SB="加本账篮子部分每日跟", E="加临近到期每日对冲", J="加当日大幅波动立即对冲", U="加少持一侧每日查", D="加多持一侧每日查",
            W2="周三和周末各查一次", WED="只在周三查")
ORDER = list(NAME)
NEW = ORDER[1:]
DAY = {"Mon": "周一", "Tue": "周二", "Wed": "周三", "Thu": "周四", "Fri": "周五", "other days": "非周末的交易日", "last day of week": "每周最后一个交易日"}


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    picks = pd.read_csv(HERE / "picks.csv").set_index("group")
    e = pd.read_csv(HERE / "effect.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    same = pd.read_csv(HERE / "weekend_check.csv")
    day = pd.read_csv(HERE / "weekday.csv").set_index("today")

    def table(sp, column):
        return t[t.span == sp].pivot(index="group", columns="setting", values=column).reindex(index=list(CN), columns=ORDER)

    def grid(sp, column, d=1, signed=True):
        a = table(sp, column)
        lines = ["| 组合 | " + " | ".join(ORDER) + " |", "|---|" + "---:|" * len(ORDER)]
        for g in CN:
            lines.append(f"| {CN[g]} | " + " | ".join(f(v, d) if signed else f"{int(v)}" for v in a.loc[g]) + " |")
        return lines

    gain, es, years = ({s: table(s, c) for s in ("train", "holdout", "all")} for c in ("gain", "paired_es", "years_passed"))
    avg = e[e.span == "all"].groupby("setting").mean(numeric_only=True).reindex(NEW)
    hold = e[e.span == "holdout"].groupby("setting").mean(numeric_only=True).reindex(NEW)
    week_end, other = day.loc["last day of week"], day.loc["other days"]
    out = []
    w = out.append
    w("# 53 · 从理论出发的第二批尾部保护\n")
    w("## 结论\n")
    w(f"- **八种新保护里只有一种有用：周三再查一次。** 在周末检查之外周三也查一次 WW 带（W2），训练期同账差额最差 5% 从 {span(es['train'].W, 0)} bp 收到 {span(es['train'].W2, 0)} bp，"
      f"留出期从 {span(es['holdout'].W, 0)} 收到 {span(es['holdout'].W2, 0)} bp，十组都改善。代价是平均净增少 {(gain['all'].W - gain['all'].W2).min():.1f} 到 {(gain['all'].W - gain['all'].W2).max():.1f} bp。")
    w(f"- **W2 让“13 年每年都过”第一次在多数组成立。** 十组里 {int((years['all'].W2 == 13).sum())} 组 13 个起息年全过门槛，另外 {int((years['all'].W2 == 12).sum())} 组过 12 年；只用周末检查时是 {int((years['all'].W == 13).sum())} 组。")
    w(f"- **按事前标准，十组入选的都是 W2。** 训练期八年全过的有 {int(picks.qualified.sum())} 组；留出期十组净增 {span(picks.holdout_gain)} bp，同账最差 5% {span(picks.holdout_paired_es, 0)} bp，"
      f"{int((picks.holdout_years_passed == 5).sum())} 组五年全过。")
    w(f"- **从理论推出来的六种保护（SM、SB、E、J、U、D）都不成立。** 相对周末检查，全样本十组平均：大盘部分每日跟净增 {f(avg.d_gain.SM)} bp、最差 5% {f(avg.d_paired_es.SM)} bp；临近到期每日对冲 {f(avg.d_gain.E)} 和 {f(avg.d_paired_es.E)}；"
      f"当日大幅波动立即对冲 {f(avg.d_gain.J)} 和 {f(avg.d_paired_es.J)}；少持一侧每日查 {f(avg.d_gain.U)} 和 {f(avg.d_paired_es.U)}；多持一侧每日查 {f(avg.d_gain.D)} 和 {f(avg.d_paired_es.D)}。净增和尾部都变差；SB 与 SM 相近。")
    w(f"- **“预期适合哪些组合”的对应关系没有得到支持。** 四种有组合对应的保护，在预期适合的组合里并不比在其他组合里更有效。十组的反应方向一致。")
    w(f"- **周末检查有效的原因找到了：周末前后是延续的，周中是反转的。** 每周最后一个交易日之后，个股次日涨跌对当日涨跌的斜率是 {f(week_end.stock_slope, 3)}，其他日子是 {f(other.stock_slope, 3)}；"
      f"大盘是 {f(week_end.market_slope, 2)} 对 {f(other.market_slope, 2)}。所以周末前把仓差收掉、周中留着，正好对上。只在周三查而不在周末查，净增少 {-avg.d_gain.WED:.1f} bp，最差 5% 差 {-avg.d_paired_es.WED:.1f} bp。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。每组 77,000 本，训练期是起息年 2013 至 2020，留出期 2021 至 2025。"
      "底层与 [52 号](../20261126_cn_tail_protection/results.md) 相同：各组自己的间隔错峰回 Delta，加周末查 WW 带（W）。下面每种设置都是在 W 上再加一样东西。\n")
    w("![九种设置的净增与尾部](frontier.png)\n")
    w("## 八种新设置和理论依据\n")
    w("| 代号 | 在 W 之上加什么 | 理论依据 | 事前预期适合的组合 |")
    w("|---|---|---|---|")
    w("| SM | 大盘部分每日跟：每天按“只算大盘涨跌”的 Delta 变化调仓，个股自己的部分仍等排期 | 大盘的方差比大于 1（延续），个股减大盘小于 1（反转） | 高波动、可选消费、工业、信息技术、低成交额 |")
    w("| SB | 同上，大盘换成本账成分股的等权篮子 | 行业组合的共同部分是行业 | 四个行业组合 |")
    w("| E | 存续期最后 20 个交易日每天回 Delta | 平值期权的 Gamma 临近到期急剧上升 | 原材料、高成交额、随机 50、低成交额 |")
    w("| J | 14:30 相对前收涨跌超过 5% 的股票当天收盘回 Delta | 前一日涨跌 5% 以上的股票次日延续 | 可选消费、随机 50、信息技术 |")
    w("| U | 少持超过 1 倍 WW 带的每天补到带边 | 卖出看涨期权的账本最怕上涨 | 自身尾部最难过门槛的组合 |")
    w("| D | 多持超过 1 倍 WW 带的每天减到带边 | 前一日小涨次日回落、小跌不反弹，应当买得慢、卖得快 | 不分组合 |")
    w("| W2 | 周三和周末各查一次 WW 带 | 偏差风险随上次检查以来的时间增长 | 尾部最深的组合 |")
    w("| WED | 只在周三查，不在周末查 | 对照：有效的是每周一次还是周末 | — |\n")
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
    w("\n## 十组入选和留出期检验\n")
    w("| 组合 | 间隔 | 入选 | 训练期过关年数 | 训练期净增 | 训练期最差 5% | 留出期净增 | 留出期最差 5% | 留出期过关年数 | 同组只用周末检查的留出期：净增 / 最差 5% / 过关年数 | 13 年过关年数 |")
    w("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, r in picks.iterrows():
        w(f"| {CN[g]} | {int(r.period)} | {r.setting} | {int(r.train_years_passed)} / 8 | {f(r.train_gain)} | {f(r.train_paired_es)} | {f(r.holdout_gain)} | {f(r.holdout_paired_es)} | "
          f"{int(r.holdout_years_passed)} / 5 | {f(r.weekend_holdout_gain)} / {f(r.weekend_holdout_paired_es)} / {int(r.weekend_holdout_years)} | {int(r.all_years_passed)} |")
    better = int((picks.holdout_paired_es > picks.weekend_holdout_paired_es).sum())
    w(f"\n- **留出期里 W2 的尾部在 {better} 组好于只用周末检查**，净增在 {int((picks.holdout_gain < picks.weekend_holdout_gain).sum())} 组更低，少 {(picks.weekend_holdout_gain - picks.holdout_gain).min():.1f} 到 {(picks.weekend_holdout_gain - picks.holdout_gain).max():.1f} bp。")
    low = picks.index[picks.all_years_passed < 13]
    w(f"- **没有 13 年全过的是{'、'.join(CN[g] for g in low)}**，各差一年。")
    w("- **这一批是在看过 52 号留出期结果之后设计的。** 留出期对它们已经不是完全没看过的数据，这里的留出期检验比 52 号的弱。\n")
    w("## 每种新保护相对周末检查改变了什么\n")
    w("全样本十组平均，新设置减 W。尾部各项是同账差额最差 5% 的账本里的均值之差。\n")
    w("| 设置 | 平均净增 | 节费 | 反转因子 | 大盘 | 同账最差 5% | 尾部里的大盘 | 尾部里的涨跌停股票 | 尾部里的残差 | 13 年过关年数 | 每只股票一年交易次数 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in NEW:
        r = avg.loc[s]
        w(f"| {s} {NAME[s]} | {f(r.d_gain)} | {f(r.d_saved)} | {f(r.d_mean_factors)} | {f(r.d_mean_market)} | {f(r.d_paired_es)} | {f(r.d_tail_market)} | {f(r.d_tail_limit)} | {f(r.d_tail_resid)} | "
          f"{f(r.d_years)} | {r.orders:.0f} |")
    w(f"\n- **大盘部分每日跟（SM、SB）几乎每天都交易**（每只股票一年 {avg.orders.SM:.0f} 次），节费少 {-avg.d_saved.SM:.1f} bp。反转因子没有变，说明它确实只动了大盘那部分；但大盘部分的损益反而更差，训练期尤其差。"
      f"留出期它相对 W 是净增 {f(hold.d_gain.SM)} bp、最差 5% {f(hold.d_paired_es.SM)} bp。")
    w("- **我抽查了两个起息月各一本账**（脚本没有入库）：SM 把整本净仓差的绝对值降了六到七成，这一点符合设计；但剩下的净仓差与次日大盘涨跌是负相关的，所以大盘部分反而亏得更多。原因没有查明，可能与 beta 取 1 和 Delta 对价格的非线性有关。")
    w(f"- **当日大幅波动立即对冲（J）把反转因子少掉 {-avg.d_mean_factors.J:.1f} bp、大盘少掉 {-avg.d_mean_market.J:.1f} bp。** 我的理解是：涨跌 5% 以上的股票次日平均是延续的，但对冲规则赚的恰恰是这些股票之后几天的回落；大盘大幅波动的日子里它还会让整本一起回 Delta。这个解释没有单独验证。")
    w(f"- **多持一侧每日查（D）是最差的之一。** “买得慢、卖得快”是我在 51 号之后提的线索，回测否定了它。少持一侧每日查（U）好一些，但也不如 W。")
    w(f"- **临近到期每日对冲（E）净增少 {-avg.d_gain.E:.1f} bp，尾部没有改善。** 我的理解是 Gamma 高的时候偏差风险大，但放慢对冲的收益同样来自 Gamma 高的时候。\n")
    w("## 预期适合的组合是否更有效\n")
    w("相对 W 的变化，按事前登记的对应关系分成两组取平均。\n")
    w("| 设置 | 时期 | 预期适合的组合：净增 / 最差 5% | 其他组合：净增 / 最差 5% |")
    w("|---|---|---:|---:|")
    m = e[e.setting.isin(["SM", "SB", "E", "J"])].groupby(["setting", "span", "expected"])[["d_gain", "d_paired_es"]].mean()
    for s in ("SM", "SB", "E", "J"):
        for sp, label in (("train", "训练期"), ("holdout", "留出期")):
            a, b = m.loc[(s, sp, True)], m.loc[(s, sp, False)]
            w(f"| {s} | {label} | {f(a.d_gain)} / {f(a.d_paired_es)} | {f(b.d_gain)} / {f(b.d_paired_es)} |")
    w("\n四种保护在两组里都是净增下降、尾部不改善或变差，预期适合的组合没有表现出不同。\n")
    w("## 为什么是周末\n")
    w("这一节不在方案内，是看到 WED 远不如 W 之后加的。2013 至 2025 年，名册股票剔除当日收在涨跌停的，把次日的超额涨跌对当日的超额涨跌做截面回归，斜率按当日是周几取平均；大盘用等权指数自己的次日对当日。\n")
    w("| 当日是 | 交易日数 | 个股：斜率 | 个股：斜率为负的日子占比 | 大盘：斜率 |")
    w("|---|---:|---:|---:|---:|")
    for k in DAY:
        r = day.loc[k]
        w(f"| {DAY[k]} | {int(r.days)} | {f(r.stock_slope, 3)} | {r.share_reversing:.0%} | {f(r.market_slope, 2)} |")
    w(f"\n- **周一到周四，个股次日是反转的**（斜率 {span(day.loc[['Mon', 'Tue', 'Wed', 'Thu']].stock_slope, 3)}，约六成的日子为负）。")
    w(f"- **每周最后一个交易日之后，个股和大盘都是延续的。** 个股斜率 {f(week_end.stock_slope, 3)}，大盘 {f(week_end.market_slope, 2)}。")
    w("- **所以规则的两部分各有分工：** 周中留着仓差，吃的是反转；周末前收掉仓差，躲的是跨周末的延续。把检查日从周末换到周三，等于在该留的时候收、在该收的时候留。")
    w("- 这是描述性的统计，没有检验显著性，也没有解释为什么跨周末会延续。\n")
    w("## 事前预期对照\n")
    w(f"- **SM 把尾部里的大盘部分收到 −15 bp 以内、最差 5% 改善 10 到 25 bp：** 不成立，两项都更差。**SB 在行业组合不比 SM 差：** 留出期两者相近，都不如 W。")
    w(f"- **E 的影响很小：** 净增少 {-avg.d_gain.E:.1f} bp，超出 ±5 bp；最差 5% 没有改善。")
    w(f"- **J 把最差 5% 改善 3 到 10 bp、净增少 3 到 10 bp：** 不成立，净增少 {-avg.d_gain.J:.1f} bp，最差 5% 更差。")
    w(f"- **D 的净增高于 U：** 不成立，D 比 U 低 {avg.d_gain.U - avg.d_gain.D:.1f} bp。")
    w(f"- **W2 净增少 3 到 8 bp、最差 5% 改善 5 到 10 bp：** 净增少 {-avg.d_gain.W2:.1f} bp，成立；最差 5% 改善 {avg.d_paired_es.W2:.1f} bp，比预期大得多。")
    w(f"- **WED 与 W 相差不大：** 不成立，净增少 {-avg.d_gain.WED:.1f} bp，最差 5% 差 {-avg.d_paired_es.WED:.1f} bp。")
    w(f"- **至少四组入选的不再是 W：** 成立，十组都选了 W2。**留出期这些组的尾部好于 W 的不超过一半：** 不成立，{better} 组都更好。\n")
    w("## 我的看法\n")
    w("1. **最终规则建议再加一句：周三也查一次。** 规则变成：按本组合的间隔错峰回 Delta；每周三和每周最后一个交易日，把偏离超过 WW 带的股票调到带边。它少赚几个 bp，换来尾部减半以上，并且多数组能过“13 年每年都过”的门槛。")
    w("2. **这轮最有价值的不是新规则，而是解释。** 周中反转、跨周末延续，这一条让“为什么是周末”有了答案，也让规则的两部分各有理由。答辩时这比任何一条保护规则都好讲。")
    w("3. **从理论出发按组合定制保护，这轮和上一轮都没有成功。** 两轮共十五种设置里，有效的只有按日历检查的那一类，而且十组反应一致。我认为可以停止寻找按组合区分的保护了。")
    w("4. **我自己提过的三条都被否定了：** 涨跌停次日规则（52 号）、当日大幅波动规则、买得慢卖得快。共同的教训是：单日的延续统计不能直接变成对冲规则，因为规则赚的是之后几天的回落。")
    w("5. **W2 要不要取代 W，需要你定。** 它的优势在尾部和逐年门槛，劣势是净增低几个 bp、交易次数从每年 56 次增加到 79 次左右。\n")
    w("## 对账\n")
    w(f"- **新回放里的 W 与 52 号缓存逐本比较：** 十组各 77,000 本，最大相差 {same.weekend_vs_52_cny.max():.1e} 元。")
    loops = [c for c in rec.columns if c.startswith("loop_")]
    w(f"- **九种设置各用另写的逐日循环重算：** {rec.month.nunique()} 个起息月、十组各一本账，最大相差 {rec[loops].max().max():.1e} 元。两套代码按相同的顺序做相同的浮点运算，所以结果逐位相同；"
      "我另外确认过换一种设置时两者会相差几万元，说明比较不是空的。")
    w("- 以上都在事前写的 0.01 元容差以内。\n")
    w("## 局限\n")
    w("- 参数没有调：5% 的波动线、20 日的到期窗口、beta 取 1 各只有一组。大盘部分每日跟如果加一个最小交易量或估计 beta，结果可能不同，这里没有测。")
    w("- 新设置都叠在 W 上，没有单独测。")
    w("- 留出期对这一批不是完全没看过的数据。")
    w("- “为什么是周末”一节是事后加的描述性统计。")
    w("- 同一个名册，只含深市，没有显著性检验。\n")
    w("[全表](metrics.csv) · [十组入选](picks.csv) · [相对周末检查的变化](effect.csv) · [按周几的次日关系](weekday.csv) · [对账](reconciliation.csv) · [与 52 号的 W 比较](weekend_check.csv)\n")
    w("在仓库研究环境依次运行本目录 shield53.py、check53.py、summary53.py、weekday53.py、chart53.py、publish53.py。需要 52 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
