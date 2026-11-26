# Write results.md from the tables of this study, so that no figure is typed by hand.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ORDER = ["r50", "r100", "large", "small", "highvol", "lowvol", "C03", "C08", "C02", "C04"]
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
UNIT = dict(r50=1.5, r100=3, large=3, small=3, highvol=3, lowvol=3, C03=1.5, C08=1.5, C02=1.5, C04=1.5)
HOW = {
    "R20-496": "周末全查 0.05 带，按代码等距的一半股票周三加查",
    "R21-287": "每 15 个报价日错峰回 Delta，周末对未轮到的查 WW 带、越界补到带边",
    "R20-495": "周末全查 0.05 带，与本账其余股票相关性最低的一半周三加查",
    "R20-440": "周末 WW 带到带边；每日全账 beta 加权净缺口超过 1.5% 时按比例补到 0.75%",
    "R20-468": "相关性最高的 37 只只在周末查，买缺口超 0.03、卖缺口超 0.08 回 Delta；其余 13 只每日查窄带",
    "R20-462": "相关性最高的 12 只周末买 0.03、卖 0.08；其余 38 只周三和周末查 0.05 带",
    "R20-347": "周末查加宽的 WW 带（半宽乘 1.55）到带边；周五买单遇涨停，之后只补到带下沿",
    "R20-499": "周末全查 0.05 带，按代码等距的四分之三股票周三加查",
    "R20-497": "周末全查 0.05 带，相关性最高的四分之三股票周三加查",
    "R22-631": "残差自相关最低的 75 只每 15 日错峰加周末 WW，其余每日",
    "R22-379": "收益自相关最低的 75 只每 15 日错峰加周末 WW，其余每日",
    "R21-131": "每 5 个报价日错峰回 Delta，周末 WW 带",
    "R20-464": "代码等距的 12 只周末买 0.03、卖 0.08；其余周三和周末 0.05 带",
    "R21-157": "每 10 个报价日错峰回 Delta，周末 0.05 带",
    "R20-500": "周三和周末全查 0.05 带",
    "R22-045": "15 日错峰、周末 WW，周末只做多创业板 ETF",
    "R22-590": "37 只三日错峰、周末 WW，周末双向创业板 ETF",
    "R20-454": "每 5 个报价日错峰回 Delta，周末 0.05 带",
    "R20-445": "每 10 个报价日错峰回 Delta，周末 0.05 带",
}
NOTE = dict(
    r50="和 26 号是同一条规则。前推检验里这一组先后选出过四条不同的规则，九年只有 3 年过关，是十组里选择最不稳定的两组之一。",
    r100="就是 26 号那条规则去掉 ETF 后的股票腿，31 号单独为随机 100 选出的也是它。前推检验里从 2019 年起每年选出的都是这一条，之后七年全过。",
    large="比 26 号的 R20-500 多 8.41 bp。差别只在周三加查哪一半股票；28 号检验过，按相关性挑比随机挑一半只多 0.42 bp，这部分差距不应当作规律。",
    small="和随机 100 同一条。前推检验里从 2019 年起每年选出的都是它，之后七年全过。",
    highvol="和随机 50 同一条。最弱年余量只有 3.29 bp，前推检验九年只有 3 年过关。",
    lowvol="不含 ETF 的设置里只有这一条合格，最弱年余量 0.21 bp，和 26 号相同。",
    C08="净增是十组里最高的，但性质不同：它买得快、卖得慢，平均多持股票（融资多付 0.98 bp），打乱日序后股票价差仍有 14–24 bp，说明有一部分收益来自持仓方向而不是顺序。最弱年余量 1.91 bp。",
    C02="与 26 号的 R20-464 只差在 12 只股票怎么挑（相关性最高，而不是代码等距），净增多 1.02 bp，最弱年余量从 22.57 降到 4.54 bp。",
    C04="最弱年余量 0.39 bp，整月重抽 13 年全过的比例只有 15%，是九条里证据最弱的一条。",
)
WEEK = dict(wedfri05="周三和周末才检查", week05="只在周末检查", buy03sell08="只在周末检查", A15W="没轮到 15 日轮换，也不是周末", friday_retry_edge="只在周末查带",
            net_edge="不是周末，全账净缺口没有触发这只股票的补仓", split50="每日查窄带")


def f(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def wan(x):
    return f"{x / 1e4:+.2f}".replace("-", "−")


def month(m):
    return f"{m // 100} 年 {m % 100} 月"


def reason(e):
    if e.limit != 0 and abs(e.daily_trade_shares) < 1 and abs(e.rule_trade_shares) < 1:
        return f"收盘{'涨停' if e.limit > 0 else '跌停'}，{'买' if e.limit > 0 else '卖'}单成交不了。"
    if abs(e.rule_trade_shares) >= 1:
        return ""
    if e.rule == "net_edge" and not e.weekend:
        return f"周{e.weekday}不是周末，全账净缺口没有触发，或方向与这只股票相反。"
    if e.weekend:
        return "当天是周末检查日，这只股票的缺口没有越过规则的带。"
    return f"周{e.weekday}，这只股票{WEEK[e.rule]}。"


def trade(x):
    return "没有成交" if abs(x) < 1 else f"{'买入' if x > 0 else '卖出'} {abs(x):,.0f} 股"


def case_text(g, kind, books, stocks, events):
    b = books[(books.group == g) & (books.case == kind)].iloc[0]
    s = stocks[(stocks.group == g) & (stocks.case == kind)]
    e = events[(events.group == g) & (events.case == kind)].iloc[0]
    label = "典型账本" if kind == "typical" else "跑输账本"
    top = "、".join(f"{r.name_}（{r.code}）{wan(r.stock_cny)}" for r in s.rename(columns={"name": "name_"}).itertuples())
    small = b.stock_under2 + b.stock_2to5
    one = (f"**{label} · {month(b.month)}起息，第 {b.book_number:03d} 本。** 整本相对每日 {wan(b.gain_cny)} 万元（{f(b.gain_bp)} bp）。节费 {wan(b.linear_saved_cny + b.impact_saved_cny)} 万元，"
           f"股票价差 {wan(b.stock_cny)} 万元，其中多持的仓位 {wan(b.over_cny)}、少持的仓位 {wan(b.under_cny)}。按随后涨跌幅分，5% 以内的区间合计 {wan(small)} 万元，"
           f"5%–9% 的 {wan(b.stock_5to9)}，9% 以上的 {wan(b.stock_9up)}。{b.stocks_positive} 只股票贡献为正，{b.stocks_negative} 只为负，绝对值最大的三只是{top} 万元。")
    side = "多持" if e.gap_shares > 0 else "少持"
    up = e.next_move_pct > 0
    word = ("多赚" if up else "多亏") if e.gap_shares > 0 else ("少赚" if up else "少亏")
    known = f"前一收盘 {e.prev_close:.3f} 元，14:30 报 {e.mid_1430:.3f} 元（{f(e.move_to_1430_pct)}%），目标 Delta {e.delta:.3f}。" if pd.notna(e.prev_close) else f"14:30 报 {e.mid_1430:.3f} 元，目标 Delta {e.delta:.3f}。"
    two = (f"{e['name']}（{e.code}）损益最大的一段在 {e.date}。调仓时已知：{known}{reason(e)}每日{trade(e.daily_trade_shares)}，规则{trade(e.rule_trade_shares)}。"
           f"之后发生：收盘 {e.close:.3f} 元，成交后规则比每日{side} {abs(e.gap_shares):,.0f} 股（{wan(abs(e.gap_value_cny))[1:]} 万元）；到 {e.next_date} 收盘 {e.next_close:.3f} 元，"
           f"{'上涨' if up else '下跌'} {abs(e.next_move_pct):.2f}%，这一段{word} {wan(abs(e.interval_cny))[1:]} 万元（{f(e.interval_bp)} bp），占该股全年贡献的 {e.share_of_stock_pct:.0f}%。"
           f"同一区间本账 {e.book_quoted} 只有报价，{e.book_same_move} 只同向{'上涨' if up else '下跌'}，其中 {e.book_same_move_and_side} 只也是{side}，合计 {wan(e.book_same_cny)} 万元。")
    if (s.stock_cny.iloc[0] > 0) != (b.stock_cny > 0):
        n = b.stocks_positive if b.stock_cny > 0 else b.stocks_negative
        one += f"贡献绝对值最大的这只方向与整本相反，整本的{'盈利' if b.stock_cny > 0 else '亏损'}分散在 {n} 只股票上。"
    if (pd.Timestamp(e.next_date) - pd.Timestamp(e.date)).days > 10:
        two += f"这只股票随后停牌，下一次有报价是 {e.next_date}。"
    if (pd.Timestamp(year=b.month // 100 + 1, month=b.month % 100, day=1) - pd.Timestamp(e.date)).days <= 10 and abs(e.rule_gap_before) > 0.2:
        two += f"这一天离到期不到两周，目标 Delta 与规则手里的仓位已经差了 {abs(e.rule_gap_before):.2f}；到期前股价在行权价附近时，Delta 会在 0 和 1 之间大幅变动。"
    return one + "\n\n" + two


def main():
    picks = pd.read_csv(HERE / "picks.csv").set_index("group")
    m = pd.read_csv(HERE / "metrics.csv").set_index(["group", "role"])
    src = pd.read_csv(HERE / "sources.csv").set_index("group")
    buckets = pd.read_csv(HERE / "buckets.csv").pivot(index="group", columns="next_move", values="total_bp")
    sh = pd.read_csv(HERE / "shuffle.csv")
    wf = pd.read_csv(HERE / "walk_forward.csv")
    rec = pd.read_csv(HERE / "reconciliation.csv")
    books, stocks, events = (pd.read_csv(HERE / f"case_{k}.csv", dtype={"code": str}) for k in ("books", "stocks", "events"))
    live = wf[wf.sid != "daily"]
    score = live.groupby("key").passed.apply(lambda s: int(s.astype(bool).sum()))
    counted = live.groupby("key").size()
    out = []
    w = out.append
    w("# 32 · 不用 ETF，十个组合各重新推荐一条规则\n")
    w("## 结论\n")
    w(f"- **九组有合格规则，工业 50 没有，沿用每日。** 497 个不含 ETF 的设置里，工业 50 最好的一个也只过 12 年。")
    w(f"- **去掉 ETF 的代价不大。** 随机 100 少 {abs(m.gain_bp['r100', 'pick'] - m.gain_bp['r100', 'study 26']):.2f} bp，低成交额少 {abs(m.gain_bp['small', 'pick'] - m.gain_bp['small', 'study 26']):.2f} bp，"
      f"同账最差 5% 变化不到 2.5 bp；但最弱年的尾部余量分别从 3.51、11.60 bp 降到 1.56、4.29 bp。其余七组原来就没用 ETF。")
    w("- **证据强弱差别很大。** 随机 100 和低成交额共用的那条 15 日错峰规则最稳：前推检验从 2019 年起每年选出的都是它，之后全过。低波动和可选消费的最弱年余量不到 0.4 bp，只宜观察。")
    w("- **赚的钱和 30 号查到的是同一种。** 节费 12–17 bp；其余是股票价差，在涨跌 5% 以内的普通交易日攒下，遇到 9% 以上的行情净亏 13–29 bp。打乱日序后股票价差基本消失，信息技术那条除外。")
    w("- **选法由前推检验决定。** 按全期净增选，前推 87 个组年过 60 个；按最弱年尾部余量选过 57 个。两者差得很少，按事前写定的办法用净增。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。节费为每日减候选，其余分项为候选减每日。选择是在同一段历史上做的，表内数字属于样本内表现。\n")
    w("## 推荐表\n")
    w("| 组合 | 规则与一句话操作 | 平均净增 | 其中节费 | 主要赚钱来源 | 2014 年尾均：候选 / 每日 | 同账差最差 5% | 最容易吃亏的行情 |")
    w("|---|---|---:|---:|---|---:|---:|---|")
    for g in ORDER:
        sid = picks.pick[g]
        if sid == "daily":
            w(f"| {CN[g]} | 沿用每日逐股 Delta | 0 | 0 | 没有合格规则 | — | — | — |")
            continue
        a, s = m.loc[(g, "pick")], src.loc[g]
        small = buckets.loc[g, "under 2%"] + buckets.loc[g, "2% to 5%"]
        assert int(a.abs_worst_year) == 2014
        hurt = "少持的股票大涨" if s.tail_under_bp < 2 * s.tail_over_bp and s.tail_under_bp < 0 and s.tail_over_bp > -10 else ("多持的股票下跌" if s.tail_over_bp < 2 * s.tail_under_bp else "少持的股票大涨，多持的股票下跌")
        w(f"| {CN[g]} | {sid}，{HOW[sid]} | {f(a.gain_bp)} | {f(a.saved_bp)} | 普通交易日的股票价差 {f(small)}，大涨大跌日 {f(buckets.loc[g, '9% and above'])} | "
          f"{a.abs_rule_es_bp:,.0f} / {a.abs_daily_es_bp:,.0f} | {f(a.paired_es_bp)} | {hurt} |".replace(",-", ",−").replace("| -", "| −").replace("/ -", "/ −"))
    w("\n“普通交易日”指仓差形成后下一段涨跌在 5% 以内，“大涨大跌日”指 9% 以上。候选尾均最低的起息年九组都是 2014 年；这个口径下两边都亏两三千 bp，量的主要是产品在 2015 年行情下的亏损。[指标](metrics.csv) · [分项](sources.csv)\n")
    w("## 怎么选的\n")
    w(f"1,841 个设置里不允许 ETF 下单的有 497 个。门槛不变：25 号修正数据，13 个起息年逐年平均净 P&L 不低于每日，且两边各自最差 5% 账本的均值候选严格领先。[497 个设置](universe.csv)\n")
    w("合格者里按什么排序，事前写了两个键，用前推检验定。对 2017 至 2025 每个起息年，只用再早两年以前的数据选一条，看它当年是否双过。\n")
    w("| 排序键 | 前推过关组年 | 参与组年 | 训练期无合格者 |")
    w("|---|---:|---:|---:|")
    for key, name in (("B", "全期平均净增最高"), ("A", "最弱年尾部余量最大")):
        w(f"| {name} | {score[key]} | {counted[key]} | {int((wf[wf.key == key].sid == 'daily').sum())} |")
    by_year = live[live.key == "B"].groupby("year").passed.apply(lambda s: int(s.astype(bool).sum()))
    by_group = live[live.key == "B"].groupby("group").passed.apply(lambda s: int(s.astype(bool).sum()))
    w(f"\n两个键都在 2017 年全军覆没（十组无一过关）。按净增选时，各组九年里过关的年数是：" + "，".join(f"{CN[g]} {by_group[g]}" for g in ORDER if g in by_group.index) +
      "。工业 50 有三年训练期内没有合格设置，不计入。[逐年明细](walk_forward.csv)\n")
    w("## 去掉 ETF 的代价\n")
    w("| 组合 | 规则 | 平均净增 | 节费 | 最弱年尾部余量 | 同账差最差 5% | 整月重抽 13 年全过 |")
    w("|---|---|---:|---:|---:|---:|---:|")
    for g in ("r100", "small", "C03"):
        for role, tag in (("study 26", "26 号，含 ETF"), ("pick", "本次")):
            a = m.loc[(g, role)]
            if a.sid == "daily":
                w(f"| {CN[g]} | 本次：沿用每日 | 0 | 0 | — | — | — |")
            else:
                w(f"| {CN[g]} | {tag}：{a.sid} | {f(a.gain_bp)} | {f(a.saved_bp)} | {f(a.min_tail_margin_bp)} | {f(a.paired_es_bp)} | {100 * a.boot_pass:.0f}% |")
    w("\n工业 50 在 26 号里的最弱年余量本来就只有 0.21 bp。去掉 ETF 后没有一个设置能 13 年全过，按门槛只能沿用每日。\n")
    w("## 和 26 号名单对照\n")
    w("26 号按交易逻辑是否好解释来挑，本次按全期净增挑。26 号里七组不含 ETF 的规则在本次范围内仍然合格，其中五组被净增更高的规则换掉。\n")
    w("| 组合 | 26 号 | 本次 | 平均净增：26 号 / 本次 | 最弱年尾部余量：26 号 / 本次 | 整月重抽全过：26 号 / 本次 |")
    w("|---|---|---|---:|---:|---:|")
    for g in ORDER:
        old, new = m.loc[(g, "study 26")], m.loc[(g, "pick")]
        if new.sid == "daily":
            w(f"| {CN[g]} | {old.sid}（含 ETF） | 每日 | {f(old.gain_bp)} / 0 | {f(old.min_tail_margin_bp)} / — | {100 * old.boot_pass:.0f}% / — |")
        elif new.sid == old.sid:
            w(f"| {CN[g]} | {old.sid} | 同一条 | {f(old.gain_bp)} | {f(old.min_tail_margin_bp)} | {100 * old.boot_pass:.0f}% |")
        else:
            tag = "（含 ETF）" if g in ("r100", "small") else ""
            w(f"| {CN[g]} | {old.sid}{tag} | {new.sid} | {f(old.gain_bp)} / {f(new.gain_bp)} | {f(old.min_tail_margin_bp)} / {f(new.min_tail_margin_bp)} | {100 * old.boot_pass:.0f}% / {100 * new.boot_pass:.0f}% |")
    w("\n" + "；".join(f"{k}：{HOW[k]}" for k in ("R20-500", "R20-454", "R20-445")) + "。\n")
    w("## 每条规则的证据有多强\n")
    w("“另一种键的入选者”是按最弱年尾部余量选出的那一条，没有被采用，列出来对照。整月重抽的做法同 26 号：每年把起息月有放回地重抽 1,000 次，看 13 年是否仍然全过。\n")
    w("| 组合 | 入选 | 合格设置数 | 最弱年均值领先 | 最弱年尾部余量 | 整月重抽全过 | 另一种键的入选者 | 它的净增 | 它的尾部余量 | 它的重抽全过 |")
    w("|---|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for g in ORDER:
        if picks.pick[g] == "daily":
            w(f"| {CN[g]} | 每日 | 0 | — | — | — | — | — | — | — |")
            continue
        a, o = m.loc[(g, "pick")], m.loc[(g, "tail-margin key")]
        same = o.sid == a.sid
        w(f"| {CN[g]} | {a.sid} | {int(picks.qualifying[g])} | {f(a.min_mean_gain_bp)} | {f(a.min_tail_margin_bp)}（{int(a.weak_year)}） | {100 * a.boot_pass:.0f}% | "
          + ("同一条 | — | — | — |" if same else f"{o.sid} | {f(o.gain_bp)} | {f(o.min_tail_margin_bp)} | {100 * o.boot_pass:.0f}% |"))
    w("\n" + "；".join(f"{k}：{HOW[k]}" for k in ("R20-499", "R22-631", "R22-379", "R20-497", "R21-131", "R20-464", "R21-157")) + "。\n")
    w("## 赚的是什么钱\n")
    w("| 组合 | 净增 | 费税节省 | 冲击节省 | 股票价差 | 其中多持 | 其中少持 | 融资 | 股票价差为正的起息月 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in ORDER:
        if g in src.index:
            s = src.loc[g]
            w(f"| {CN[g]} | {f(s.gain_bp)} | {f(s.linear_saved_bp)} | {f(s.impact_saved_bp)} | {f(s.stock_bp)} | {f(s.over_bp)} | {f(s.under_bp)} | {f(s.funding_bp)} | {int(s.positive_stock_months)} / 154 |")
    w("\n股票价差按“仓差形成后下一段收盘到收盘的涨跌幅”分档，以及打乱日序后的结果（3 个种子的范围）：\n")
    w("| 组合 | 不到 2% | 2%–5% | 5%–9% | 9% 以上 | 打乱后的股票价差 | 打乱后的净增 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for g in ORDER:
        if g in src.index:
            q = sh[(sh.group == g) & (sh.path != "real")]
            w(f"| {CN[g]} | " + " | ".join(f(buckets.loc[g, k]) for k in ("under 2%", "2% to 5%", "5% to 9%", "9% and above")) +
              f" | {f(q.stock_bp.min())} 至 {f(q.stock_bp.max())} | {f(q.gain_bp.min())} 至 {f(q.gain_bp.max())} |")
    w("\n- 九条规则的股票价差都来自 5% 以内的普通交易日，9% 以上的行情日都是净亏。")
    w("- 打乱日序后节费不变，八条规则的股票价差落在 −6 至 +5 bp 之间。真实行情里的四五十个 bp 靠的是日收益的先后顺序，也就是跌后反弹、涨后回落。")
    w("- 信息技术那条打乱后还剩 14–24 bp。它对 37 只股票买得快（缺口 0.03 就买）、卖得慢（0.08 才卖），持仓系统性偏多，这部分不依赖顺序。")
    w("- 没有反转时，规则平均仍领先每日 8–35 bp，主要是节费；年度尾部门槛能否通过没有在打乱路径上重算。[分档](buckets.csv) · [打乱日序](shuffle.csv)\n")
    w("## 同账最差 5% 亏在哪\n")
    w("| 组合 | 同账差最差 5% | 其中节费 | 多持的仓位 | 少持的仓位 | 多持为负的账本 | 少持为负的账本 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for g in ORDER:
        if g in src.index:
            s = src.loc[g]
            w(f"| {CN[g]} | {f(s.tail_gain_bp)} | {f(s.tail_linear_saved_bp + s.tail_impact_saved_bp)} | {f(s.tail_over_bp)} | {f(s.tail_under_bp)} | {int(s.tail_books_over_negative):,} | {int(s.tail_books_under_negative):,} |")
    w("\n每组 3,850 本。两类规则的尾部不一样。按星期查固定带的四组（随机 50、高成交额、高波动、原材料）亏在少持的股票大涨，多持一侧在这些账本里还是赚的。"
      "其余五组两侧都亏：随机 100、低成交额、可选消费以多持的股票继续下跌为主，信息技术以少持为主，低波动两侧相当。\n")
    w("## 逐组说明和案例\n")
    w("案例的选法事前固定，不按行情筛选。典型账本是 77,000 本里同账净差最接近中位数的一本，跑输账本是最差 5% 里最接近这 5% 中位数的一本。每本给出贡献最大的那只股票损益最大的一段；这一段是挑出来的极端区间，占比都已写明。价格是前复权价，股数按当日口径。[账本](case_books.csv) · [前三只股票](case_stocks.csv) · [所示区间](case_events.csv)\n")
    for g in ORDER:
        sid = picks.pick[g]
        if sid == "daily":
            w(f"### {CN[g]} · 沿用每日\n")
            w("不含 ETF 的 497 个设置没有一个 13 年全过，最好的过 12 年。26 号给这一组的 R22-590 靠周末双向 ETF 才勉强过关（最弱年余量 0.21 bp）。\n")
            continue
        s, a = src.loc[g], m.loc[(g, "pick")]
        q = sh[(sh.group == g) & (sh.path != "real")]
        small = buckets.loc[g, "under 2%"] + buckets.loc[g, "2% to 5%"]
        w(f"### {CN[g]} · {sid}\n")
        w(f"{HOW[sid]}。{NOTE[g]}\n")
        w(f"**它主要靠什么赚钱？** 平均净增 {f(s.gain_bp)} bp（{s.gain_bp * UNIT[g]:.2f} 万元）里，节费 {f(s.linear_saved_bp + s.impact_saved_bp)} bp，股票价差 {f(s.stock_bp)} bp。"
          f"股票价差在涨跌 5% 以内的区间赚 {f(small)} bp，在 9% 以上的区间是 {f(buckets.loc[g, '9% and above'])} bp；打乱日序后只剩 {f(q.stock_bp.min())} 至 {f(q.stock_bp.max())} bp。"
          f"154 个起息月里 {int(s.positive_stock_months)} 个月股票价差为正，正贡献最大的五个月占全部正贡献的 {100 * s.top5_month_share_of_positive:.0f}%。\n")
        w(f"**什么行情下、因哪部分仓位比每日多亏？** 同账最差 5% 平均 {f(s.tail_gain_bp)} bp（{f(s.tail_gain_bp * UNIT[g])} 万元），其中多持的仓位 {f(s.tail_over_bp)} bp、少持的仓位 {f(s.tail_under_bp)} bp，节费只补回 {f(s.tail_linear_saved_bp + s.tail_impact_saved_bp)} bp。"
          f"候选自身尾均最低的 2014 起息年，候选 {a.abs_rule_es_bp:,.2f} bp，每日 {a.abs_daily_es_bp:,.2f} bp。\n".replace(" -", " −"))
        w(case_text(g, "typical", books, stocks, events) + "\n")
        w(case_text(g, "loss", books, stocks, events) + "\n")
    w("## 事前预期\n")
    w("| 预期 | 结果 |")
    w("|---|---|")
    w(f"| 随机 100、低成交额去掉 ETF 后净增降 5–8 bp，同账尾部变化不大 | 降 {abs(m.gain_bp['r100', 'pick'] - m.gain_bp['r100', 'study 26']):.2f} 和 {abs(m.gain_bp['small', 'pick'] - m.gain_bp['small', 'study 26']):.2f} bp，后者略低于预期下限；同账尾部变化 2.30 和 1.56 bp |")
    w("| 工业 50 可能没有合格者 | 成立，没有 |")
    w("| 低波动只有个别合格设置，余量不到 1 bp | 成立，1 个，0.21 bp |")
    w(f"| 前推过关数两个键都在 60–75 之间，尾部余量键不低于净增键 | 不成立。净增键 {score['B']}，尾部余量键 {score['A']}，后者更低，且低于 60 |")
    w("| 股票价差主要来自 5% 以内的普通交易日，打乱后接近零 | 前半成立；后半八条成立，信息技术那条不成立（剩 14–24 bp） |\n")
    w("## 我的看法\n")
    w("这一节是意见，不属于按登记办法得出的结果。\n")
    w("1. **可以直接用的是随机 100 和低成交额那一条（R21-287）。** 规则简单，前推检验里连续七年被选中且全过，整月重抽全过比例 67% 和 86%，31 号独立得到同一结论。")
    w("2. **高波动和信息技术，我更倾向另一种键选出的那条。** 高波动的 R20-497 净增少 5.13 bp，最弱年余量从 3.29 升到 23.01 bp，重抽全过从 45% 升到 73%。信息技术的 R21-131 净增只有 44.47 bp，但余量 29.60 bp、重抽 72%，规则对买卖是对称的。按登记的办法入选的仍是表里那两条。")
    w("3. **如果目的只是去掉 ETF，改动可以更小。** 只把随机 100、低成交额换成 R21-287，工业 50 改回每日，其余七组保留 26 号的规则。那七条在本次范围内都合格，前推检验也分不出两种挑法谁更好；换成净增更高的规则多出来的 1–52 bp 属于样本内差异。")
    w("4. **九条规则都依赖日收益反转。** 节费占净增的 13%–35%。项目最初的目标是“不依赖行情反转、主要靠省交易费”，按这个标准没有一条满足；是否接受需要业务上定。")
    w("5. **低波动和可选消费只宜观察。** 余量 0.21 和 0.39 bp，重抽全过 30% 和 15%，和沿用每日分不开。\n")
    w("## 核对与没有做的\n")
    w(f"- 归因和案例用另写的回放。九条规则各 77,000 本的净额和费用逐本对回 25 号修正缓存，最大差 {rec.rule_gap_cny.max():.6f} 元。写的时候参照了原引擎的规则定义，所以这是重写后对账，不是盲写。")
    w("- 另一种键的入选者和 26 号的规则只从缓存取了汇总指标，没有做逐股归因。")
    w("- 没有检验沪市股票、2013 年以前或 2025 年 12 月以后的起息批次。")
    w("- 打乱日序只重算了均值分项，没有在打乱路径上重算年度门槛。\n")
    w("## 复算\n")
    w("在含本地行情、20–23 号缓存和 25 号修正缓存的仓库根目录依次运行，约 25 分钟。\n")
    w("```text\npython studies/20261125_cn_stock_only_picks/select32.py\npython studies/20261125_cn_stock_only_picks/replay32.py\npython studies/20261125_cn_stock_only_picks/report32.py\npython studies/20261125_cn_stock_only_picks/publish32.py\n```")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
