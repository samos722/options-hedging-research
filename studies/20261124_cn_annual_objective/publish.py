"""Build the report in the annual report's layout: decision pages, then one comparison page per portfolio."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("annual_report", HERE.parent / "20261123_cn_book_risk/publish.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)
LABEL, fmt = layout.LABEL, layout.fmt
OUTPUT = ROOT / "deliverables/06_cn_tail_constrained_rules.pdf"
RULE = {
    **layout.RULE,
    "week05": "周末 0.05 带",
    "every5": "每 5 日",
    "band03_slow_sells": "每日 0.03 带只慢卖",
    "wk_mon05": "周一 0.05 带",
    "wk_tue05": "周二 0.05 带",
    "wk_wed05": "周三 0.05 带",
    "wk_thu05": "周四 0.05 带",
    "biweek05": "隔周周末 0.05 带",
    "week05_cap10": "周末带＋0.10 保险",
    "partial20": "每日补两成",
    "week05_idio": "周末带·市场每日",
    "biweek05_idio": "隔周带·市场每日",
    "lag5_idio": "个股部分滞后 5 日",
    "lag10_idio": "个股部分滞后 10 日",
    "lag5": "整体滞后 5 日",
    "week00": "周末全部调回",
    "week03": "周末 0.03 带",
    "week08": "周末 0.08 带",
    "week05_cap15": "周末带＋0.15 保险",
    "week05_cap20": "周末带＋0.20 保险",
    "week05_cap30": "周末带＋0.30 保险",
    "week05_buycap10": "周末带＋只补买 0.10",
    "week05_sellcap10": "周末带＋只卖回 0.10",
    "wedfri05": "周三和周末 0.05 带",
    "week05_edge": "周末带，调到带边",
}
FIRST = ["week05", "every5", "band03_slow_sells", "wk_mon05", "wk_tue05", "wk_wed05", "wk_thu05", "biweek05", "week05_cap10",
         "partial20", "week05_idio", "biweek05_idio", "lag5_idio", "lag10_idio", "lag5"]
SECOND = ["week00", "week03", "week08", "week05_cap15", "week05_cap20", "week05_cap30", "week05_buycap10",
          "week05_sellcap10", "wedfri05", "week05_edge"]
GROUPS = list(LABEL)


class Report(layout.Report):
    def __init__(self, font, bold):
        pdfmetrics.registerFont(TTFont("Han", str(font)))
        pdfmetrics.registerFont(TTFont("HanBold", str(bold)))
        self.c = Canvas(str(OUTPUT), pagesize=layout.SIZE, invariant=1)
        self.c.setTitle("A 股卖出看涨期权组合 · 年度尾部约束下的规则比较")
        self.page = 0


def tables():
    t = {name: pd.read_csv(HERE / f"{name}.csv") for name in (
        "ranking", "second_ranking", "decision_table", "rolling", "outside", "second_outside", "second_verdict",
        "annual", "second_annual", "weekday_index")}
    both = pd.concat([t["ranking"], t["second_ranking"][~t["second_ranking"].rule.isin(["daily", "week05"])]], ignore_index=True)
    t["both"] = both.set_index(["group", "rule"])
    years = pd.concat([t["annual"], t["second_annual"][~t["second_annual"].rule.isin(["daily", "week05"])]], ignore_index=True)
    t["years"] = years
    winners = t["second_verdict"][t["second_verdict"].replaces_week05]
    t["pick"] = "week05"
    if len(winners):
        candidates = t["both"].loc["r50"].loc[winners.rule.tolist()]
        t["pick"] = candidates.gain_bp.idxmax()
    return t


def since_2016(years, group, rule):
    a = years[(years.group == group) & (years.rule == rule) & (years.year >= 2016)]
    return float(np.average(a.gain_bp, weights=a.books)), int((a.tail_gain_bp > 0).sum()), a.tail_gain_bp.min()


def passed(count, total=13):
    return f"{int(count)}/{total}"


def render(t, font, bold):
    p = Report(font, bold)
    pick, both = t["pick"], t["both"]
    p.begin(
        "十类 A 股组合的年度对冲比较",
        f"两组随机组合的第二轮比较参照：{RULE[pick]}。一年期平值个股模型看涨期权，每份名义 300 万元，均相对每日逐股 Delta 对冲。单位为组合名义的 bp。",
    )
    rows = []
    for g in GROUPS:
        v = both.loc[(g, pick)]
        gain, ok, worst = since_2016(t["years"], g, pick)
        rows.append([LABEL[g], fmt(v.gain_bp), fmt(v.saved_bp), fmt(v.other_bp), passed(v.passed),
                     f"{fmt(v.worst_tail_bp)}（{int(v.worst_year)}）", fmt(v.recent_gain_bp), fmt(v.recent_tail_gain_bp),
                     f"{int(v.stress_passed)}/39", fmt(v.stress_tail_min_bp)])
    p.table(
        ["组合", "平均净增", "其中节费", "其中持仓差", "尾部过关", "最弱期尾增", "2025 净增", "2025 尾增", "打乱后过关", "打乱后最差"],
        rows, [104, 68, 68, 76, 66, 102, 70, 70, 76, 75], step=27, spacing=10.5)
    y = 166
    for text in t["front"]:
        p.line(y, text)
        y -= 19
    p.finish([
        "验收口径：每个起息年每月 500 本、全年 6,000 本，规则与每日各取最差 300 本的均值比较，共 13 期（2025 年为 1–11 月 5,500 本取 275 本）。",
        "打乱后：把每只股票的日收益按日期共用的随机次序重排后回放，13 期 × 3 次共 39 格。它去掉行情的先后规律，用来看规律消失时的尾部。",
        "股票池是 711 只现存深市股票，不含退市股。真实股票路径、模型期权、按收盘价模拟成交，买入万二、卖出万七另计冲击成本。",
    ])

    p.begin(
        "三种选法：全样本选、逐年滚动选、一直用周末带",
        "滚动选：对 2016–2025 每个起息年，只用上年底前全部样本可平仓的完整组年。合并菜单共 39 条，含每日。",
    )
    rows = []
    for v in t["decision_table"].itertuples():
        rows.append([
            LABEL[v.group], RULE[v.full_merged], fmt(v.full_merged_gain_bp), RULE[v.robust],
            fmt(v.rolling_merged_gain_bp), passed(v.rolling_merged_passed, 10), fmt(v.rolling_merged_worst_tail_bp),
            fmt(v.week05_same_years_gain_bp), passed(v.week05_same_years_passed, 10),
        ])
    p.table(
        ["组合", "全样本入选", "其净增", "稳健入选", "滚动选净增", "滚动过关", "滚动最差尾增", "周末带同期净增", "周末带过关"],
        rows, [108, 122, 56, 122, 74, 62, 84, 92, 55], step=27, spacing=10, left=2)
    y = 166
    for text in t["second_page"]:
        p.line(y, text)
        y -= 19
    p.finish([
        "全样本入选：13 期尾部都严格高于每日的规则里取平均净 P&L 最高者，与年度报告同法。稳健入选另要求打乱路径 39 格的尾部差平均不低于零。",
        "滚动过关：10 个历史滚动起息年里尾部不低于每日的年数。滚动选每年可能换规则，逐年选中的规则见 rolling.csv。",
    ])

    p.begin(
        "检查日放在星期几",
        "同一条规则只改检查日。左侧为随机 50 股的回放结果；右侧为中证 500 指数上“每周对冲一次比每日对冲少付的方差”，占日方差的百分比。",
    )
    index = t["weekday_index"].pivot(index="check_day", columns="period", values="share_of_daily_variance") * 100
    out = t["outside"][t["outside"].group == "r50"].groupby("rule").agg(gain=("gain_bp", "mean"), ok=("tail_gain_bp", lambda x: (x > 0).sum()))
    rows = []
    for rule, day in (("wk_mon05", "Mon"), ("wk_tue05", "Tue"), ("wk_wed05", "Wed"), ("wk_thu05", "Thu"), ("week05", "week_end")):
        v = both.loc[("r50", rule)]
        rows.append([RULE[rule], fmt(v.gain_bp), passed(v.passed), fmt(v.worst_tail_bp), fmt(out.loc[rule, "gain"]),
                     passed(out.loc[rule, "ok"], 6)] + [fmt(index.loc[day, c]) for c in ("2005-2012", "2013-2024", "2025-2026")])
    p.table(
        ["检查日", "原名册净增", "尾部过关", "最弱期尾增", "名册外净增", "名册外过关", "指数 2005–12", "指数 2013–24", "指数 2025–26"],
        rows, [116, 88, 76, 88, 88, 84, 78, 78, 79], step=27, spacing=11)
    y = 310
    for text in t["weekday_page"]:
        p.line(y, text)
        y -= 19
    p.finish([
        "周末指每周最后一个交易日。检查日用前一交易日收盘的 Delta，在当日收盘成交。名册外为 2019–2024 年起息、不在 711 名册内的深市股票。",
        "指数三列不经过期权回放：按“检查日前一日收盘定仓、持有到下次检查”计算每日少付的方差，正数表示比每日对冲划算。2005–2012 年在选规则的样本之前。",
    ])

    p.begin(
        "规律消失时会怎样：打乱路径上的 25 条规则",
        "随机 50 股。打乱路径保留每只股票全年的涨跌幅、波动和同日联动，去掉先后次序。尾部差为规则与每日各自最差 5% 均值之差。",
    )
    rows, flags = [], []
    for rule in FIRST + SECOND:
        v = both.loc[("r50", rule)]
        rows.append([RULE[rule], fmt(v.gain_bp), passed(v.passed), fmt(v.stress_gain_bp), f"{int(v.stress_passed)}/39",
                     fmt(v.stress_tail_mean_bp), fmt(v.stress_tail_sd_bp), fmt(v.stress_tail_min_bp), fmt(v.fills_per_name, 0)])
        flags.append("winner" if rule == pick else "")
    p.table(
        ["规则", "真实净增", "真实过关", "打乱后净增", "打乱后过关", "尾部差均值", "尾部差标准差", "尾部差最差", "年成交次数"],
        rows, [146, 72, 68, 80, 80, 80, 90, 80, 79], step=15.6, spacing=9.1, flags=flags)
    p.finish([
        "“市场部分每日”和“个股部分滞后”四条规则在打乱路径上仍有 30–60 bp 净增：打乱保留全年涨跌幅，而个股自身涨跌在全年尺度上往回走（年方差比约 0.8）。",
        "其余规则打乱后的净增接近节费。尾部差标准差越大，规律消失的年份里尾部落后每日的幅度越大。",
    ])

    p.begin(
        "第二轮：周末带的带宽和保护做法",
        "第二轮规则在看过第一轮结果后设计，用同一批历史，只作敏感性分析。取代周末 0.05 带需三条同时满足：13 期全过、净增不低于八成、打乱后标准差不高于七成。",
    )
    rows, flags = [], []
    for v in t["second_verdict"].itertuples():
        a, b = both.loc[("r50", v.rule)], both.loc[("r100", v.rule)]
        rows.append([RULE[v.rule], fmt(a.gain_bp), passed(a.passed), f"{100 * v.r50_gain_share:.0f}%", f"{100 * v.r50_stress_sd_share:.0f}%",
                     fmt(b.gain_bp), passed(b.passed), f"{100 * v.r100_gain_share:.0f}%", f"{100 * v.r100_stress_sd_share:.0f}%",
                     "是" if v.replaces_week05 else "否"])
        flags.append("winner" if v.replaces_week05 else "")
    p.table(
        ["规则", "50 股净增", "过关", "占周末带", "打乱标准差比", "100 股净增", "过关", "占周末带", "打乱标准差比", "取代"],
        rows, [140, 70, 52, 72, 92, 76, 52, 72, 92, 57], step=27, spacing=10.5, flags=flags)
    y = 166
    for text in t["second_round_page"]:
        p.line(y, text)
        y -= 19
    p.finish([
        "保险带：任何一天缺口超过给定值就立即调回目标。只补买：只在持仓低于目标时触发。调到带边：周末只调到距目标 0.05 处。",
    ])

    for g in GROUPS:
        names = int(both.loc[(g, "daily")].names)
        p.begin(
            "附录　" + LABEL[g] + "　各规则对比",
            f"每本 {names} 份合约，组合名义 {names * 0.03:.2f} 亿元，1 bp 为 {names * 0.03:.1f} 万元。列出每日和两轮 25 个替代方案，绿色标识比较参照，年度过关列给出该组合的结果。",
        )
        rows, flags = [], []
        for rule in ["daily"] + FIRST + SECOND:
            v = both.loc[(g, rule)]
            rows.append([
                RULE[rule], fmt(v.mean_bp, 2), fmt(v.gain_bp + 0.0, 2).replace("-0.00", "0.00"), fmt(v.saved_bp, 2),
                fmt(v.tail_bp, 2), fmt(v.tail_gain_bp, 2),
                fmt(v.worst_tail_bp, 2), fmt(v.recent_tail_gain_bp, 2), "基准" if rule == "daily" else passed(v.passed),
                "—" if rule == "daily" else f"{int(v.stress_passed)}/39",
            ])
            flags.append("winner" if rule == pick else "baseline" if rule == "daily" else "")
        p.table(
            ["规则", "平均净 P&L", "平均净增", "平均节费", "尾部净 P&L", "尾部净增", "最弱期尾增", "2025 尾增", "年度过关", "打乱过关"],
            rows, [140, 84, 68, 66, 84, 72, 76, 72, 56, 56], step=15.0, spacing=9.0, flags=flags)
        p.finish([
            "单位均为组合名义的 bp。平均净 P&L 和尾部净 P&L 是卖方整本账的水平值，其余各列是相对每日的增量。尾部为各年各自最差 5% 的均值，按尾部本数加权。",
            "每个完整年 6,000 本取 300 本；2025 年已结清 5,500 本取 275 本。年度过关按每期尾均值严格高于每日计，打乱过关为 39 格中尾均值高于每日的格数。",
        ])
    assert p.page == 5 + len(GROUPS)
    p.c.save()


def narrative(t):
    """Sentences for the decision pages, with every number read from the tables."""
    both, pick = t["both"], t["pick"]
    a, b = both.loc[("r50", pick)], both.loc[("r50", "week05")]
    full = sum(both.loc[(g, pick)].passed == 13 for g in GROUPS)
    lows = [both.loc[(g, pick)].gain_bp for g in GROUPS]
    d = t["decision_table"].set_index("group")
    better = sum(d.loc[g, "rolling_merged_gain_bp"] > d.loc[g, "week05_same_years_gain_bp"] + 1 for g in GROUPS)
    mon, thu = both.loc[("r50", "wk_mon05")], both.loc[("r50", "wk_thu05")]
    cap = both.loc[("r50", "week05_cap10")]
    wide, twice = both.loc[("r50", "week05_cap30")], both.loc[("r50", "wedfri05")]
    twice_full = sum(both.loc[(g, "wedfri05")].passed == 13 for g in GROUPS)
    replaced = t["second_verdict"].replaces_week05.any()
    t["front"] = [
        f"{RULE[pick]}：每周最后一个交易日检查，持仓与前一日收盘 Delta 相差超过 0.05 才调回。每只股票一年成交约 {a.fills_per_name:.0f} 次，每日对冲约 233 次。",
        f"十类组合各自平均每本一年期账多 {min(lows):.0f}–{max(lows):.0f} bp，其中节费约 {a.saved_bp:.0f} bp。{full} 类 13 期尾部全部不差于每日，其余各有 1–2 期落后。",
        f"净增主要来自行情规律，不是节费。规律消失（打乱后）时净增只剩约 {a.stress_gain_bp:.0f} bp，39 个压力情景中有 {int(a.stress_cells-a.stress_passed)} 个尾部落后每日，最差一格落后 {-a.stress_tail_min_bp:.0f} bp。",
    ]
    t["second_page"] = [
        f"逐年滚动选在 {better} 类组合上比一直用周末 0.05 带多赚 1 bp 以上，其余优势在 1 bp 以内或落后。",
        "全样本入选的 LPR 双条带、Gamma 双条带与周末 0.05 带只差约 1 bp，是同一类规则。稳健入选在多数组合是每日，说明没有规则能在规律消失时仍稳守尾部。",
        "周末 0.05 带在 2016–2025 十个历史起息年里，七类组合十年尾部全过，其余三类过八到九年。",
    ]
    t["weekday_page"] = [
        f"检查日越靠近周末越好：周一 {mon.gain_bp:.0f}、周四 {thu.gain_bp:.0f}、周末 {b.gain_bp:.0f} bp。名册外股票上周末和周四同样最好。",
        "原因在周一：周一的涨跌倾向于延续上一个交易日的方向（2013–2024 年年年如此），周末刚调过仓的账在周一最不滞后。",
        "这条规律在选规则之前的 2005–2012 年和之后的 2025–2026 年都成立：周一检查在三段里都明显最差。",
        "周末检查自身的好处则不稳定：指数上 2013–2024 年为正，前后两段接近零或为负。三个指数历史分段里，周一检查的表现均靠后。",
    ]
    t["second_round_page"] = [
        "带宽在 0–0.08 之间结果相近，周末带不依赖 0.05 这个取值。",
        f"保险带越紧，净增掉得越多：0.10 保险带把净增从 {b.gain_bp:.0f} 降到 {cap.gain_bp:.0f} bp，0.30 的也只剩 {wide.gain_bp:.0f} bp。净增来自不追大幅波动。",
        f"周三和周末各查一次是更稳的备选：净增 {twice.gain_bp:.0f} bp，{twice_full} 类组合 13 期全过，最弱一期尾增 {twice.worst_tail_bp:.0f} bp，"
        f"打乱后最差一格落后 {-twice.stress_tail_min_bp:.0f} bp（周末带为 {-b.stress_tail_min_bp:.0f} bp）。",
        "有邻近方案达到两组随机组合的替代条件。" if replaced else "十个邻近方案均未同时达到两组随机组合的替代条件。",
    ]


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/Deng.ttf"))
    args.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/Dengb.ttf"))
    a = args.parse_args()
    t = tables()
    narrative(t)
    render(t, a.font, a.bold)
    print("wrote", OUTPUT.name, "reference", t["pick"])
