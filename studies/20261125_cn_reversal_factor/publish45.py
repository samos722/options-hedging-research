# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAMES = ["lag1", "lag2_5", "lag6_10", "lag11_20"]
LABEL = dict(lag1="最近 1 日", lag2_5="第 2 至 5 日", lag6_10="第 6 至 10 日", lag11_20="第 11 至 20 日")
YEARS = [str(y) for y in range(2013, 2026)]


def f(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def pct(x):
    return f"{x:.0%}".replace("-", "−")


def main():
    key = ["group", "sid"]
    a = pd.read_csv(HERE / "attribution.csv").set_index(["variant"] + key)
    st = pd.read_csv(HERE / "stability.csv").set_index(["variant"] + key + ["part"])
    tail = pd.read_csv(HERE / "tail.csv").set_index(["variant"] + key)
    fy = pd.read_csv(HERE / "factor_years.csv").set_index(["variant", "factor"])
    rec = pd.read_csv(HERE / "reconciliation.csv")
    fc = pd.read_csv(HERE / "factor_check.csv")
    direct = pd.read_csv(HERE / "direct_check.csv")
    reg, post, mid = a.loc["registered"], a.loc["no_limit"], a.loc["half_past_two"]
    treg, tpost = tail.loc["registered"], tail.loc["no_limit"]
    cells = list(reg.index)
    left = fy.left_out_per_day.dropna().iloc[0]

    def rule(t, sid):
        return t[t.index.get_level_values("sid") == sid]

    def passes(t):
        return (t.share >= 0.6) & (t.resid.abs() <= 10)

    p5, p2 = rule(post, "R20-500"), rule(post, "R21-287")
    out = []
    w = out.append
    w("# 45 · 把股票仓差损益归因到反转因子\n")
    w("## 结论\n")
    w(f"- **按事前登记的因子，归因不成立。** 四个反转因子合计只解释“仓差损益减大盘部分”的 {pct(reg.share.min())} 到 {pct(reg.share.max())}，残差 {span(reg.resid)} bp。"
      f"20 格里 {int(passes(reg).sum())} 格达到事前写的线（解释六成以上且残差在 10 bp 以内）。")
    r1 = fy.loc[("registered", "lag1")]
    w(f"- **原因是名册上的一日收益是延续的，不是反转的。** 最近 1 日因子日均 {f(r1.mean_daily_bp)} bp（每 1 个标准差信号），2013 至 2025 的 13 个日历年里 {int(r1.years_positive)} 年为正。"
      f"规则在这个信号上是正暴露，所以这一项是负的，{span(reg.lag1)} bp。")
    n1, n2 = fy.loc[("no_limit", "lag1")], fy.loc[("no_limit", "lag2_5")]
    w(f"- **延续来自涨跌停。** 事后补充、不在方案内：把前一日收在涨跌停的股票（平均每天 {left:.0f} 只）从因子截面里拿出来单独记一项，"
      f"最近 1 日因子变成日均 {f(n1.mean_daily_bp)} bp、{int(n1.years_positive)} 年为正，第 2 至 5 日因子日均 {f(n2.mean_daily_bp)} bp、{int(n2.years_positive)} 年为正。")
    w(f"- **在这个事后口径下，R21-287 的仓差损益基本可以写成反转因子，R20-500 不完全可以。** R21-287 四个因子解释 {pct(p2.share.min())} 到 {pct(p2.share.max())}，残差 {span(p2.resid)} bp，"
      f"{int(passes(p2).sum())} 组达线；R20-500 解释 {pct(p5.share.min())} 到 {pct(p5.share.max())}，残差 {span(p5.resid)} bp，{int(passes(p5).sum())} 组达线。")
    w(f"- **收益来自最近 1 日和第 2 至 5 日两个因子**，分别是 {span(post.lag1)} 和 {span(post.lag2_5)} bp；第 6 至 10 日和第 11 至 20 日两个因子只有 {span(post.lag6_10)} 和 {span(post.lag11_20)} bp。")
    w(f"- **尾部不是反转因子亏出来的。** 同账差额最差 5% 的账本里，四个因子合计仍有 {span(tpost.factors)} bp；亏在大盘部分（{span(tpost.market)} bp）和前一日涨跌停的股票（{span(tpost.limit)} bp）。")
    w(f"- **事后口径一共试了两个，都列在这里。** 另一个是把信号改用 14:30 价格来算，没有帮助（解释 {pct(mid.share.min())} 到 {pct(mid.share.max())}）。事后口径是看了结果才加的，需要在没用过的数据上确认。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。规则、组合、账本与 43 号相同：固定 R20-500（周三和周末查 0.05 带）和 R21-287（15 日错峰加周末 WW），十组各 77,000 本。\n")
    w("## 怎么归因的\n")
    w("- **因子。** 每个交易日在名册股票的截面上，把四段互不重叠的过去涨跌幅（最近 1 日、第 2 至 5 日、第 6 至 10 日、第 11 至 20 日）各自标准化并取反，"
      "再把当日涨跌幅对它们做回归。回归系数就是四个反转因子当日的收益：信号高 1 个标准差的股票当日多涨多少。只用名册 963 只股票自己的价格。")
    w("- **暴露。** 每本账每天的仓差乘各股信号，加总得到这本账在四个因子上的暴露。")
    w("- **恒等式。** 股票仓差损益 = 大盘部分 + 四个因子的（暴露 × 因子收益）+ 残差。大盘部分与 43 号逐本相同。")
    w("- **事后口径多一项。** 前一日收在涨跌停的股票不进因子截面，它们的仓差乘超额涨跌幅单独记为“涨跌停”一项。\n")
    w("## 事前登记口径的结果\n")
    w("| 组合 | 规则 | 股票仓差 | 大盘 | 最近 1 日 | 第 2–5 日 | 第 6–10 日 | 第 11–20 日 | 残差 | 因子解释比例 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = reg.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.stock)} | {f(r.market)} | {f(r.lag1)} | {f(r.lag2_5)} | {f(r.lag6_10)} | {f(r.lag11_20)} | {f(r.resid)} | {pct(r.share)} |")
    w("\n解释比例是四个因子合计除以“股票仓差减大盘”。最近 1 日一项 20 格全是负的，把第 2 至 5 日的正贡献基本抵掉，收益都留在了残差里。\n")
    w("## 因子本身的表现\n")
    w("与规则无关，只看名册上因子的日收益。单位是 bp 每日、每 1 个标准差信号。年数按 2013 至 2025 的 13 个日历年。\n")
    w("| 口径 | 因子 | 日均收益 | 为正的交易日 | 为正的年数 | 最差年份 |")
    w("|---|---|---:|---:|---:|---|")
    for name, title in (("registered", "事前登记"), ("no_limit", "事后：剔除前一日涨跌停")):
        for k in NAMES:
            r = fy.loc[(name, k)]
            w(f"| {title} | {LABEL[k]} | {f(r.mean_daily_bp)} | {r.positive_days:.0%} | {int(r.years_positive)} / 13 | {int(r.worst_year)}（{f(r.worst_year_bp)}） |")
    nd = pd.read_csv(HERE / "next_day.csv").set_index("previous_excess")
    w("\n不经过因子模型也能看到同一件事。把名册股票按前一日相对截面均值的超额涨跌幅分档，看次日的平均超额涨跌幅（2013 至 2025 年）：\n")
    w("| 前一日超额 | 跌 9% 以上 | 跌 5–9% | 跌 2–5% | 跌 0–2% | 涨 0–2% | 涨 2–5% | 涨 5–9% | 涨 9% 以上 |")
    w("|---|" + "---:|" * len(nd))
    w("| 次日平均超额（bp） | " + " | ".join(f(v, 1) for v in nd.next_excess_bp) + " |")
    w("| 股票日数 | " + " | ".join(f"{int(v):,}" for v in nd.stock_days) + " |")
    w(f"\n前一日涨跌 5% 以上的股票次日是延续的，两端最明显。只有前一日小涨的股票次日略有回落；前一日小跌的股票几乎没有反弹。\n")
    w("事后口径下两个主要因子逐年的日均收益：\n")
    w("| 年份 | " + " | ".join(YEARS) + " |")
    w("|---|" + "---:|" * len(YEARS))
    for k in ("lag1", "lag2_5"):
        w(f"| {LABEL[k]} | " + " | ".join(f(fy.loc[("no_limit", k)][y], 1) for y in YEARS) + " |")
    early, late = n2[["2013", "2014", "2015", "2016"]].astype(float).mean(), n2[["2021", "2022", "2023", "2024", "2025"]].astype(float).mean()
    bad = [y for y in YEARS if float(n1[y]) < 0]
    w(f"\n- **最近 1 日因子在 {'、'.join(bad)} 年为负**，其余年份为正。")
    w(f"- **第 2 至 5 日因子 13 年全为正，但在变弱。** 2013 至 2016 年平均 {f(early)} bp，2021 至 2025 年平均 {f(late)} bp，后期是早期的 {late / early:.0%}。\n")
    w("## 事后口径的结果\n")
    w(f"这一节不在方案内。把前一日收在涨跌停的股票从因子截面里拿掉，平均每天 {left:.0f} 只。这些股票的仓差损益单列为“涨跌停”。\n")
    w("| 组合 | 规则 | 大盘 | 最近 1 日 | 第 2–5 日 | 第 6–10 日 | 第 11–20 日 | 涨跌停 | 残差 | 因子解释比例 | 逐月解释程度 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = post.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.market)} | {f(r.lag1)} | {f(r.lag2_5)} | {f(r.lag6_10)} | {f(r.lag11_20)} | {f(r.limit)} | {f(r.resid)} | {pct(r.share)} | {r.month_r2:.2f} |")
    months = pd.Series({c: st.months_positive[("no_limit", *c, "factors")] for c in cells})
    w(f"\n- **四个因子合计在 {months.min()} 到 {months.max()} 个起息月为正**（共 154 个）。")
    w(f"- **逐月解释程度在 {post.month_r2.min():.2f} 到 {post.month_r2.max():.2f} 之间。** 它是 1 减去残差月均值的方差占“股票仓差减大盘”月均值方差的比例。")
    w(f"- **涨跌停一项的均值不大（{span(post.limit)} bp）。** 它对结果的影响主要不在这一项本身，而在于这些股票留在截面里会把最近 1 日因子的收益拉成负的，进而让所有股票的归因都偏掉。")
    w(f"- **R20-500 有 {int((p5.resid > 10).sum())} 组的残差超过 10 bp。** 这部分收益不能用这四个线性因子解释，来源没有查明。\n")
    w("平均暴露，单位是名义 bp × 信号标准差。暴露为 100 相当于拿名义的 1% 买入一只信号为 1 个标准差的股票：\n")
    w("| 规则 | 最近 1 日 | 第 2–5 日 | 第 6–10 日 | 第 11–20 日 |")
    w("|---|---:|---:|---:|---:|")
    for sid, t in (("R20-500", p5), ("R21-287", p2)):
        w(f"| {sid} | " + " | ".join(f"{span(t['x_' + k], 0)}" for k in NAMES) + " |")
    w("\n两条规则的暴露都集中在最近 5 日以内。R21-287 在第 2 至 5 日上的暴露比 R20-500 大，与它每 15 日才强制回一次 Delta 一致。\n")
    w("## 同账差额最差 5%（事后口径）\n")
    w("每组每条规则取规则净损益减每日最低的 3,850 本。\n")
    w("| 组合 | 规则 | 差额均值 | 节费加融资 | 大盘 | 四个因子合计 | 涨跌停 | 残差 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = tpost.loc[c]
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.gain)} | {f(r.saved + r.fin)} | {f(r.market)} | {f(r.factors)} | {f(r.limit)} | {f(r.resid)} |")
    assert (tpost.factors > 0).all() and (tpost.market < 0).all() and (tpost.limit < 0).all()
    t5, t2 = rule(tpost, "R20-500"), rule(tpost, "R21-287")
    w(f"\n- **20 格里四个因子合计都是正的，大盘和涨跌停两项都是负的。**")
    w(f"- **涨跌停一项在尾部比在均值里大得多。** R20-500 为 {span(t5.limit)} bp，R21-287 为 {span(t2.limit)} bp。负值表示这些股票次日的走向与仓差相反，这与上面看到的涨跌停后延续一致；涨停和跌停我没有分开统计。这是大盘之外的第二个尾部来源。\n")
    w("## 把净增写成一行（事后口径）\n")
    w("| 组合 | 规则 | 净增 | 节费 | 融资差 | 大盘 | 反转因子 | 涨跌停 | 残差 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        r = post.loc[c]
        assert abs(r.gain - r.saved - r.fin - r.market - r.factors - r.limit - r.resid) < 1e-3
        w(f"| {CN[c[0]]} | {c[1]} | {f(r.gain)} | {f(r.saved)} | {f(r.fin)} | {f(r.market)} | {f(r.factors)} | {f(r.limit)} | {f(r.resid)} |")
    m2 = p2[["gain", "saved", "fin", "market", "factors", "limit", "resid"]].mean()
    w(f"\nR21-287 十组平均：净增 {f(m2.gain, 1)} = 节费 {f(m2.saved, 1)}、融资差 {f(m2.fin, 1)}、大盘 {f(m2.market, 1)}、反转因子 {f(m2.factors, 1)}、涨跌停 {f(m2.limit, 1)}、残差 {f(m2.resid, 1)}。\n")
    w("## 事前预期对照\n")
    w(f"- **20 格里至少 16 格解释六成以上且残差在 ±10 bp 以内：** 不成立，登记口径下 {int(passes(reg).sum())} 格。")
    top = reg[NAMES].idxmax(axis=1)
    r5, r2 = rule(reg, "R20-500").droplevel("sid"), rule(reg, "R21-287").droplevel("sid")
    w(f"- **最近 1 日和第 2 至 5 日贡献最大：** 一半成立。第 2 至 5 日在 {int((top == 'lag2_5').sum())} 格里最大，但最近 1 日在 {int((reg.lag1 < 0).sum())} 格里为负。"
      f"**R21-287 在后两个因子上的贡献大于 R20-500：** 第 6 至 10 日 {int((r2.lag6_10 > r5.lag6_10).sum())} 组成立，第 11 至 20 日 {int((r2.lag11_20 > r5.lag11_20).sum())} 组成立。")
    x = reg[["x_" + k for k in NAMES]]
    w(f"- **四个因子的平均暴露都为正：** 前三个 20 格全为正，第 11 至 20 日有 {int((x.x_lag11_20 < 0).sum())} 格为负。")
    r4 = fy.loc[("registered", "lag11_20")]
    w(f"- **最近 1 日因子至少 11 年为正：** 不成立，{int(r1.years_positive)} 年。**第 11 至 20 日因子接近零：** 日均 {f(r4.mean_daily_bp)} bp，{int(r4.years_positive)} 年为正。")
    w(f"- **逐月解释程度在 0.5 以上：** 登记口径下 {int((reg.month_r2 >= 0.5).sum())} 格成立，范围 {reg.month_r2.min():.2f} 到 {reg.month_r2.max():.2f}。")
    w(f"- **最差 5% 里四个因子合计仍为正：** 登记口径下 {int((treg.factors > 0).sum())} 格成立。\n")
    w("## 按事前写定的规则下结论\n")
    w("- **登记口径下四个因子解释不到六成，残差超过 10 bp。** 按事前约定，这部分收益不能叫作“反转因子收益”：用全截面的线性反转因子归不上。")
    w("- **事后口径不能替代上面这条结论。** 它说明的是归不上的原因，以及一个待确认的说法：收益来自没有触及涨跌停的股票在 1 到 5 日内的反转。")
    w(f"- **因子失效的年份。** 事后口径下最近 1 日因子在 {'、'.join(bad)} 年为负；第 2 至 5 日因子没有为负的年份，最弱的是 {int(n2.worst_year)} 年。\n")
    w("## 我的看法\n")
    w("1. **对“能不能把改善归到反转因子上”的回答是：能，但因子要剔除涨跌停股票。** 教科书式的全截面一日反转在这个名册上不存在，涨跌停让一日收益在截面上是延续的。")
    w(f"2. **R21-287 可以近似写成“节费加一个反转因子头寸”。** 十组平均净增 {f(m2.gain, 1)} bp 里，节费 {f(m2.saved, 1)}、大盘 {f(m2.market, 1)}、反转因子 {f(m2.factors, 1)}，其余合计 {f(m2.fin + m2.limit + m2.resid, 1)}。R20-500 十组平均还有 {f(p5.resid.mean(), 1)} bp 的残差说不清，这是又一个偏向 R21-287 的理由。")
    w(f"3. **反转因子在变弱是需要告诉带教的。** 第 2 至 5 日因子后期只有早期的 {late / early:.0%}。R21-287 的净增里这个因子占 {p2.lag2_5.mean() / p2.gain.mean():.0%}，R20-500 占 {p5.lag2_5.mean() / p5.gain.mean():.0%}，"
      "按近五年的水平估，这部分收益会比全样本均值低。这是我的外推，没有按年重算归因。")
    w("4. **涨跌停股票值得在规则里单独处理。** 它们是大盘之外的第二个尾部来源，而且方向明确。例如对前一日涨跌停的股票当天不等排期、直接回 Delta。这只是一个由归因得出的想法，没有测过。")
    w("5. **事后口径只算一个假设。** 它是数据定义的、不带可调参数，但毕竟是看了结果才加的。沪市股票或 2025 年 12 月以后的批次可以用来确认。\n")
    w("## 对账\n")
    w(f"- **与 43 号逐本比较：** 股票仓差损益最大相差 {rec.stock_gap_cny.max():.1e} 元，大盘部分最大相差 {rec.market_gap_cny.max():.1e} 元，十组各 77,000 本。")
    w(f"- **因子的第二套实现：** 用另一种写法重建三种口径的信号和因子收益，信号最大相差 {fc.signal_gap.max():.1e}，因子收益最大相差 {fc.return_gap.max():.1e}，被剔除的股票日有 {int(fc.left_out_differs.sum())} 处不同。")
    w(f"- **直接循环重算：** {direct.month.nunique()} 个起息月、每组前 {int(direct.books.iloc[0])} 本，逐股逐日用第二套因子重算四个因子部分和涨跌停一项，最大相差 {direct.gap_cny.max():.1e} 元。\n")
    w("## 没有做的\n")
    w("- 没有做显著性检验；起息月之间存续期重叠。")
    w("- 没有与公开的标准反转因子比较，那需要另外的数据。因子只含深市名册。")
    w("- 事后口径没有在独立样本上确认。R20-500 的残差来源没有查明。")
    w("- 没有按年重算归因，所以“因子变弱对净增的影响”只是外推。")
    w("- beta 取 1，没有重新选规则，没有重算逐年门槛。\n")
    w("[归因](attribution.csv) · [稳定性](stability.csv) · [最差 5%](tail.csv) · [因子逐年](factor_years.csv) · [前一日涨跌与次日](next_day.csv) ·[登记口径因子日收益](factor_returns_registered.csv) · "
      "[事后口径因子日收益](factor_returns_no_limit.csv) · [与 43 号对账](reconciliation.csv) · [因子复算](factor_check.csv) · [直接循环](direct_check.csv)\n")
    w("在仓库研究环境先跑 43 号的 split43.py，再依次运行本目录 factor45.py、check45.py、summary45.py、publish45.py。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
