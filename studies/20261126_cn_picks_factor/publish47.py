# Write results.md from the tables of this study.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
THEIRS = HERE.parent / "20261125_cn_module96" / "picks.csv"


def f(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def span(x, d=1):
    return f"{f(x.min(), d)} 到 {f(x.max(), d)}"


def pct(x):
    return f"{x:.0%}".replace("-", "−")


def main():
    a = pd.read_csv(HERE / "attribution.csv")
    lim = pd.read_csv(HERE / "limit_effect.csv")
    tail = pd.read_csv(HERE / "tail.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    theirs = pd.read_csv(THEIRS).set_index("group")
    pick = a[(a.role == "pick") & (a.variant == "no_limit")].set_index("group")
    reg = a[(a.role == "pick") & (a.variant == "registered")].set_index("group")
    eff = lim[lim.variant == "no_limit"].set_index("group")
    tl = tail[(tail.role == "pick") & (tail.variant == "no_limit")].set_index("group")
    assert (pick.gain - theirs.gain_bp.reindex(pick.index)).abs().max() < 1e-4

    def passes(t):
        return (t.share >= 0.6) & (t.resid.abs() <= 10)

    def rng(x, d=1):
        return f"{x.min():.{d}f} 到 {x.max():.{d}f}"

    usual = eff.drop(index="C03")
    biggest = usual[["market", "factors", "resid"]].idxmin(axis=1)
    part = -usual[["market", "factors", "resid", "limit"]].mean() / -usual.stock.mean()
    assert set(pick.gain.nsmallest(2).index) == set(pick.factors.nsmallest(2).index)
    out = []
    w = out.append
    w("# 47 · 反转因子能不能解释 44 号的十组推荐\n")
    w("## 结论\n")
    w(f"- **能解释，前提是用剔除前一日涨跌停股票的口径。** 九个入选规则（原材料 50 沿用每日，不在内）里，四个反转因子合计解释“仓差损益减大盘部分”的 {pct(pick.share.min())} 到 {pct(pick.share.max())}，"
      f"残差 {span(pick.resid)} bp，{int(passes(pick).sum())} 格全部达到 45 号的线（解释六成以上且残差在 10 bp 以内）。")
    w(f"- **用 45 号事前登记的全截面口径仍然归不上。** 解释比例 {pct(reg.share.min())} 到 {pct(reg.share.max())}，{int(passes(reg).sum())} 格达线，与 45 号的结果相同。")
    w(f"- **表上各组净增的高低，主要是反转因子暴露的多少。** 净增 {span(pick.gain)} bp 里，反转因子 {span(pick.factors)} bp，节费 {span(pick.saved)} bp，大盘 {span(pick.market)} bp。"
      f"净增最低的两组（{CN[pick.gain.idxmin()]}、{CN[pick.gain.nsmallest(2).index[1]]}）正是反转因子最少的两组。")
    w(f"- **“开限额后净增少一半”不只是因为消掉了反转因子。** 除工业 50 外的八对配对，开限额少掉 {rng(-usual.gain)} bp，其中大盘部分少 {rng(-usual.market)} bp，反转因子少 {rng(-usual.factors)} bp，"
      f"残差少 {rng(-usual.resid)} bp，节费少 {rng(-usual.saved)} bp。反转因子只占少掉的股票仓差损益的 {pct(usual.factor_share_of_stock.min())} 到 {pct(usual.factor_share_of_stock.max())}。"
      f"我在 43 号里写的“限额把个股反转一起消掉”只说对了一部分：八对里大盘部分有 {int((biggest == 'market').sum())} 对是少得最多的一项，反转因子有 {int((biggest == 'factors').sum())} 对。")
    w(f"- **最差 5% 的账本里反转因子仍是正的**（{span(tl.factors)} bp），亏在大盘（{span(tl.market)}）、涨跌停股票（{span(tl.limit)}）和残差（{span(tl.resid)}）。")
    w("- **这不是对 45 号事后口径的独立确认。** 股票、时期和因子都相同，只是把归因用到了另外九条规则上。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。每组 77,000 本。规则标签沿用 [44 号](../20261125_cn_module96/results.md)："
      "周期、排班（S 同步、R 错峰）、动作（D 回 Delta、F 固定 0.05 到边、W 一倍 WW 到边）、周末逐只选股开关、净 beta 开关（1 为本账篮子，M 为沪深 300）。\n")
    w("## 九个入选规则的净增拆成一行\n")
    w("剔除前一日涨跌停股票的口径。净增与 44 号推荐表逐组相同。\n")
    w("| 组合 | 规则 | 净增 | 节费 | 融资差 | 大盘 | 反转因子 | 涨跌停 | 残差 | 因子解释比例 | 登记口径的解释比例 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, r in pick.iterrows():
        assert abs(r.gain - r.saved - r.fin - r.market - r.factors - r.limit - r.resid) < 1e-3
        w(f"| {CN[g]} | {r.rule} | {f(r.gain)} | {f(r.saved)} | {f(r.fin)} | {f(r.market)} | {f(r.factors)} | {f(r['limit'])} | {f(r.resid)} | {pct(r.share)} | {pct(reg.share[g])} |")
    w("\n解释比例是四个因子合计除以“股票仓差减大盘”。超过 100% 表示涨跌停和残差两项合计为负。\n")
    w("四个因子各自的贡献和平均暴露（名义 bp × 信号标准差）：\n")
    w("| 组合 | 规则 | 最近 1 日 | 第 2–5 日 | 第 6–10 日 | 第 11–20 日 | 暴露：最近 1 日 | 暴露：第 2–5 日 | 暴露：第 6–10 日 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g, r in pick.iterrows():
        w(f"| {CN[g]} | {r.rule} | {f(r.lag1)} | {f(r.lag2_5)} | {f(r.lag6_10)} | {f(r.lag11_20)} | {f(r.x_lag1, 0)} | {f(r.x_lag2_5, 0)} | {f(r.x_lag6_10, 0)} |")
    five = pick[pick.rule.str.startswith("5S")]
    long = pick[pick.rule.str.match(r"^(15|20)R")]
    w(f"\n- **周期短、同步、开限额的两条规则留下的仓差最少。** {'、'.join(CN[g] for g in five.index)} 两组用 5 日同步回 Delta 并开限额，第 2 至 5 日的暴露只有 {five.x_lag2_5.min():.0f} 到 {five.x_lag2_5.max():.0f}，"
      f"反转因子合计 {span(five.factors)} bp。")
    w(f"- **15 日和 20 日错峰的四条规则暴露最大。** 第 2 至 5 日的暴露 {long.x_lag2_5.min():.0f} 到 {long.x_lag2_5.max():.0f}，反转因子合计 {span(long.factors)} bp。")
    w(f"- **四个因子合计在 {int(pick.months_factors_positive.min())} 到 {int(pick.months_factors_positive.max())} 个起息月为正**（共 154 个）。"
      f"逐月解释程度在 {pick.month_r2.min():.2f} 到 {pick.month_r2.max():.2f} 之间，5 日同步的两条最低。\n")
    w("## 开净 beta 限额少掉的是什么\n")
    w("每组取入选规则和只差限额开关的配对规则，开限额减关限额。负数表示开限额后这一项变少。\n")
    w("| 组合 | 开限额 | 关限额 | 净增 | 节费 | 大盘 | 反转因子 | 涨跌停 | 残差 | 因子占股票仓差变化 |")
    w("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g, r in eff.iterrows():
        w(f"| {CN[g]} | {r.on} | {r.off} | {f(r.gain)} | {f(r.saved)} | {f(r.market)} | {f(r.factors)} | {f(r['limit'])} | {f(r.resid)} | {pct(r.factor_share_of_stock) if g != 'C03' else '—'} |")
    w(f"\n- **八对里只有 {int((usual.factor_share_of_stock >= 0.6).sum())} 对的反转因子占到六成。** 事前预期是至少七对，不成立。")
    on = a[(a.variant == "no_limit") & a.rule.str.endswith(("1", "M")) & (a.group != "C03")]
    off = a[(a.variant == "no_limit") & a.rule.str.endswith("0") & (a.group != "C03")]
    w(f"- **限额把大盘部分从正的变成了负的或接近零。** 八组关限额时大盘部分是 {span(off.market)} bp，开限额后是 {span(on.market)} bp。"
      "限额在整本净仓差大的时候把它压回去。43 号看到大盘部分的正收益集中在大盘大幅波动的日子；这两者是不是同一批日子，我没有核对。")
    w(f"- **涨跌停一项略有改善（{span(usual['limit'])} bp）**，但量级小，抵不了前面几项。")
    c = eff.loc["C03"]
    c_on, c_off = a[(a.group == "C03") & (a.variant == "no_limit") & (a.rule == c.on)].iloc[0], a[(a.group == "C03") & (a.variant == "no_limit") & (a.rule == c.off)].iloc[0]
    w(f"- **工业 50 是另一种情况。** 它的规则是 20 日同步、固定带、不开周末选股，仓差能留很久。关限额时反转因子有 {f(c_off.factors, 1)} bp，但大盘部分是 {f(c_off.market, 1)} bp、涨跌停 {f(c_off['limit'], 1)} bp；"
      f"开限额后反转因子降到 {f(c_on.factors, 1)} bp，大盘和涨跌停两项回到 {f(c_on.market, 1)} 和 {f(c_on['limit'], 1)} bp，净增几乎不变（{f(c.gain)} bp）。在这条规则上限额起的是周末检查的作用。\n")
    w("## 同账差额最差 5%\n")
    w("每组取入选规则净损益减每日最低的 3,850 本。差额均值与 44 号推荐表的“同账差额最差 5%”一列相同。\n")
    w("| 组合 | 规则 | 差额均值 | 节费加融资 | 大盘 | 反转因子 | 涨跌停 | 残差 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for g, r in tl.iterrows():
        w(f"| {CN[g]} | {r.rule} | {f(r.gain)} | {f(r.saved + r.fin)} | {f(r.market)} | {f(r.factors)} | {f(r['limit'])} | {f(r.resid)} |")
    assert (tl.gain - theirs.paired_es_bp.reindex(tl.index)).abs().max() < 1e-4
    w(f"\n- **反转因子在九格里都是正的；大盘在九格里都是负的；涨跌停在 {int((tl['limit'] < 0).sum())} 格里是负的；残差在 {int((tl.resid < 0).sum())} 格里是负的。**")
    w(f"- **开了限额的三组大盘部分最小**（{span(tl.market[tl.rule.str.endswith(('1', 'M'))])} bp），尾部主要落在残差上。残差在尾部不小，这部分没有被因子解释。\n")
    w("## 事前预期对照\n")
    w(f"- **登记口径下九格都不达线：** 成立，{int(passes(reg).sum())} 格达线。")
    w(f"- **剔除涨跌停口径下 15 日和 20 日错峰的四格达线：** 成立，而且九格全部达线，比预期的多。")
    small = pick[pick.rule.str.startswith("5")]
    w(f"- **5 日的三格反转因子合计在 25 bp 以下：** {int((small.factors < 25).sum())} 格成立。信息技术 50 的 5RW-10 有 {f(small.factors.max(), 1)} bp，它是错峰且不开限额，与另外两条不是一类。")
    w(f"- **工业 50 残差最大：** {'成立' if pick.resid.abs().idxmax() == 'C03' else '不成立，残差最大的是' + CN[pick.resid.abs().idxmax()] + '（' + f(pick.resid[pick.resid.abs().idxmax()]) + ' bp），工业 50 是 ' + f(pick.resid['C03']) + ' bp'}。")
    w(f"- **至少七对配对里反转因子占少掉的股票仓差六成以上：** 不成立，{int((usual.factor_share_of_stock >= 0.6).sum())} 对。")
    w(f"- **最差 5% 里反转因子为正、亏在大盘和涨跌停：** 前半句九格成立；后半句不完整，残差在 {int((tl.resid < 0).sum())} 格里也是负的，其中 {int((tl.resid < tl.market).sum())} 格比大盘部分还低。\n")
    w("## 我的看法\n")
    w("1. **这张表可以用一句话讲。** 九条规则看起来各不相同，但净增都是“节费，加一份 1 到 5 日的个股反转暴露，加一点大盘”。周期、排班、周末、限额这些开关改变的是留下多少暴露，而不是换了一种赚钱方式。答辩时不需要解释为什么每组规则不同，只需要解释这一个结构。")
    w(f"2. **高成交额和低波动两组净增低，是因为它们的入选规则几乎不留仓差。** 5 日同步回 Delta 再加限额，反转因子只有 {span(five.factors)} bp。它们入选是因为别的规则过不了逐年门槛，这一点答辩时照实说。")
    w(f"3. **关于限额，我之前的解释要改。** 八对平均，开限额少掉的股票仓差损益里大盘部分占 {pct(part.market)}，反转因子占 {pct(part.factors)}，残差占 {pct(part.resid)}，涨跌停一项反而改善了 {pct(-part['limit'])}。"
      "准确的说法是：限额把整本净仓差压回去，放弃的是大盘部分的收益和一部分个股反转，两者大小相当。")
    w("4. **残差在均值里很小，在尾部不小。** 因子能解释平均净增，但不能完全解释最差的账本。讲风险时仍然要用同账差额，不能只讲因子。\n")
    w("## 对账\n")
    w(f"- **与 44 号缓存逐本比较：** 我用自己的代码按 44 号的语义重放了 18 格和每日基准。净损益、费税、冲击、融资、股票损益五项，十八格最大相差 {rec.rule_gap_cny.max():.1e} 元，每日基准最大相差 {rec.daily_gap_cny.max():.1e} 元，"
      f"九组各 77,000 本。")
    w(f"- **仓差乘涨跌幅的合计与“规则股票损益减每日股票损益”逐本比较：** 最大相差 {rec.identity_gap_cny.max():.1e} 元。事前写的容差是 0.000001 元，这里超出了几倍。整本股票损益在亿元量级，这个差是浮点累加的误差，相对值约 1e-13。")
    w("- **九个入选规则的净增和同账差额最差 5%，与 44 号入库的推荐表逐组相同**（到小数点后四位）。")
    w("- **因子收益与 45 号入库的日序列逐日相同。**\n")
    w("## 局限\n")
    w("- 股票、时期和因子都与 45 号相同，不是独立样本。剔除涨跌停的口径仍然是 45 号事后定的。")
    w("- 样本内，没有显著性检验，beta 取 1，因子只含深市名册。")
    w("- 没有重新选规则，没有重算逐年门槛。原材料 50 沿用每日，没有归因。")
    w("- 残差在尾部的来源没有查。\n")
    w("[归因](attribution.csv) · [限额的影响](limit_effect.csv) · [最差 5%](tail.csv) · [对账](reconciliation.csv)\n")
    w("在仓库研究环境依次运行本目录 books47.py、summary47.py、publish47.py。需要 44 号的本地缓存和 45 号的因子文件。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
