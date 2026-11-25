"""Publish report 21 with a complete foldout for each book and an executable rule directory."""

from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from hybrid_ledger import HERE, OUT, PREV, GROUP, GROUPS, N, STOCKS, SETTINGS, OVERLAYS, key
from trader_pdf import Page, NORMAL, GREEN, INK, GREY, RED

PDF = "21_cn_stagger_band_etf.pdf"
NAMES = {"r100": "随机 100", "C03": "工业 50"}
BANDS = {"W": "WW 到边", "F": "对称 0.05", "U": "买 0.04／卖 0.10"}
CLOCK = {"none": "无", "day": "每日重设", "weekend": "仅周末持有", "hold": "周末重设后持有"}
FUNDS = {"none": "无", "159915": "创业板", "510300": "沪深 300"}


def inputs(name):
    return pd.read_csv(HERE / (name + ".csv"))


def money(v):
    return f"{v / 10000:+,.2f}"


def signed(v):
    return f"{v:+.2f}"


def pct(x):
    return f"{x:.1%}"


def tags(name):
    a, s, c, q, k = name.split("_")
    return [a[0], int(a[1:-1]), BANDS[a[-1]], int(s), c, int(q), k]


def describe(name):
    mode, n, h, share, c, q, clock = tags(name)
    who = "全本股票" if share == 100 else "按股票代码从小到大编号，偶数位走慢规则，奇数位每日调回 Delta。慢组"
    schedules = (
        f"各自每 {n} 个有效收盘报价日按建账相位错开，轮到即调回 Delta；每周最后一个交易日对未轮到的股票查{h}。"
        if mode == "A"
        else f"各自每 {n} 个有效收盘报价日按建账相位错开，只在轮到时查{h}。"
    )
    return (
        who
        + schedules
        + (
            "股票腿单独对冲。"
            if c == "none"
            else f"{FUNDS[c]} ETF（{c}）覆盖 beta 加权计划敞口差的 {q}%，{CLOCK[clock]}。"
        )
    )


class Report(Page):
    number = 21

    def start(self, key, title, sub, size=NORMAL):
        self.W, self.H = size
        self.c.setPageSize(size)
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title, key, 0)
        self.t(30, 28, f"A 股期权对冲研究   /   {self.number}", 11, col=GREEN, b=True)
        self.t(30, 65, title, 25, b=True)
        self.t(30, 89, sub, 12, col=GREY)
        self.line(30, 102, self.W - 30, 102)

    def end(self):
        self.line(30, self.H - 30, self.W - 30, self.H - 30)
        for x, key, title in [
            (30, "summary", "结论"),
            (115, "terms", "执行规则"),
            (225, "g_r100", "随机 100 附录"),
            (354, "g_C03", "工业 50 附录"),
        ]:
            self.t(x, self.H - 13, title, 10, col=GREEN)
            self.link(key, x, self.H - 25, 100, 20)
        self.t(self.W - 30, self.H - 13, str(self.c.getPageNumber()), 10, right=True, col=GREY)
        self.c.showPage()


def table(p, top, heads, rows, xs, step=27, size=12):
    p.box(29, top - 17, p.W - 58, 25)
    for x, h in zip(xs, heads):
        p.t(x, top, h, size, b=True)
    for i, row in enumerate(rows, 1):
        for x, val in zip(xs, row):
            p.t(x, top + i * step, val, size)
        p.line(29, top + i * step + 7, p.W - 29, top + i * step + 7)


def main():
    a, s, w, tail, cal, bridge, legs = [
        inputs(x)
        for x in [
            "annual",
            "all_rules",
            "decisions",
            "old_tail",
            "old_tail_calendar",
            "clock_bridge",
            "winning_legs",
        ]
    ]
    w = w.groupby("group", sort=False).first()
    verified = inputs("tail_verification").set_index("group")
    cat = pd.DataFrame(
        [
            dict(rule=key(i, f, *ov), instruction=describe(key(i, f, *ov)))
            for i, f in SETTINGS
            for ov in OVERLAYS
        ]
    )
    cat.insert(0, "setting_id", np.arange(1, len(cat) + 1))
    cat.to_csv(HERE / "instructions.csv", index=False, lineterminator="\n")
    target = HERE.parents[1] / "deliverables" / PDF
    tmp = target.with_suffix(".new.pdf")
    p = Report(tmp)
    p.c.setTitle("随机 100 与工业 50 的年度尾部、错峰条带与 ETF")
    p.start(
        "summary",
        "两组都找到了逐年双过的规则，工业过线很薄",
        "2013–2025 起息年  |  963 只固定深市名册  |  每组 77,000 本  |  每日逐股 Delta 为基准  |  原费率与融资",
    )
    p.t(30, 140, "624 个设置中，随机 100 有 21 个双过，工业 50 只有 1 个", 19, b=True)
    p.para(
        30,
        169,
        "每年单独比两项：本年所有账的平均净 P&L 至少持平，每侧各自最差 5% 的整账平均净 P&L 严格胜出。下表为达标设置中全期平均净 P&L 最高者。",
        890,
        13,
        21,
    )
    vals = []
    for g in GROUP:
        r = w.loc[g]
        u = GROUPS[g] * N / 10000
        vals.append(
            [
                NAMES[g],
                money(r.gain_bp * u),
                money(r.saved_bp * u),
                pct(r.saved_bp / r.gain_bp),
                money(r.holding_bp * u),
                f"{r.min_tail_gain_bp:+.3f}",
                pct(r.bootstrap_rate),
            ]
        )
    table(
        p,
        232,
        ["组合", "净增万元／本", "节费万元", "节费占比", "持仓含融资万元", "最弱尾差 bp", "整月重抽"],
        vals,
        [32, 153, 307, 420, 525, 700, 844],
        36,
    )
    for i, g in enumerate(GROUP):
        y = 356 + i * 109
        r = w.loc[g]
        p.t(30, y, NAMES[g] + " 的执行方法", 16, b=True, col=GREEN)
        p.para(30, y + 26, describe(r.rule), 890, 14, 22)
    p.para(
        30,
        578,
        "工业 50 最弱年每本尾均只比每日高 167.46 元，按分取整后仍通过。随机 100 最弱年高 22,232 元。两组都经过全样本选优，整月重抽仍全过的比例分别为 47.6%（工业）和 61.0%（随机 100）。",
        895,
        13,
        21,
    )
    p.end()

    p.start(
        "old",
        "旧候选为什么分别输在上涨与下跌？",
        "先锁定候选最差的 300 本，在相同账本上拆持仓与节费，再加每日基准重选尾部的差额。单位为每本 bp。",
    )
    hs = [
        "起息年／组合",
        "少持的股价损益",
        "多持的股价损益",
        "融资差¹",
        "ETF 价差",
        "净节费²",
        "配对差",
        "换样差",
        "尾均差",
    ]
    vals = []
    for v in tail.itertuples():
        vals.append(
            [
                str(v.year) + " " + NAMES[v.group],
                signed(v.under_down + v.under_up),
                signed(v.over_down + v.over_up),
                signed(v.stock_funding + v.etf_funding),
                signed(v.etf_move),
                signed(v.stock_saved + v.etf_saved),
                signed(v.paired_bp),
                signed(v.selection_bp),
                signed(v.tail_bp),
            ]
        )
    table(p, 141, hs, vals, [32, 150, 292, 422, 506, 593, 678, 766, 849], 32, 11.5)
    p.t(
        30,
        244,
        "¹ 股与 ETF 的融资差合计。  ² 股票、ETF 费税与冲击的净节省。换样差＝每日在候选尾部的均值减每日自身尾均。",
        11,
        col=GREY,
    )
    p.para(
        30,
        286,
        "随机 100 的旧候选每 15 个报价日错峰，周末叠加创业板 ETF。300 本尾账有 277 本在 2014 年 7 月起息。股价继续涨时少持造成损失，创业板 ETF 价差补回 83.00 bp，股票和 ETF 合计交易成本却多付 8.51 bp。两边尾部交集为 248 本。",
        891,
        14,
        22,
    )
    p.para(
        30,
        370,
        "工业 50 的旧候选只在周末查买 0.04／卖 0.10 带。300 本尾账里 273 本起于 2017 年 11–12 月。卖出一侧的宽带允许跌后继续多持，实际多持期遇跌的亏损超过遇涨的收益 168.16 bp；节费 11.34 bp。两边尾部交集为 169 本。",
        891,
        14,
        22,
    )
    p.t(30, 464, "固定尾部账的相对损益，亏差最大的三个持仓月份", 16, b=True)
    for j, g in enumerate(GROUP):
        ix = cal[cal.group.eq(g)].nsmallest(3, "paired_bp")
        p.t(30 + j * 461, 496, NAMES[g], 13, col=GREEN, b=True)
        for i, row in enumerate(ix.itertuples()):
            yy = 526 + i * 28
            left = 30 + j * 461
            p.t(left, yy, row.calendar_month, 12)
            p.box(left + 86, yy - 10, abs(row.paired_bp) * 4.4, 10, "#ba7159")
            p.t(left + 95 + abs(row.paired_bp) * 4.4, yy, signed(row.paired_bp), 11)
    p.t(
        30,
        628,
        "持仓月份按实际交易日归集。每份合约持有约一年，因此 2014、2017 起息账的主要损失可落在次年。",
        11,
        col=GREY,
    )
    p.end()

    p.start(
        "clock",
        "随机 100 的旧赢家为什么由 13/13 变成 12/13？",
        "同一条股票规则：起息时按与其余股票的绝对相关性排序，前 75 只用周末买 0.03／卖 0.08 带，余下 25 只保留 LPR 双带。",
    )
    b = bridge[bridge.year.eq(2017)].set_index("clock")
    labels = [
        ("old_report", "旧名册与旧时钟"),
        ("prior_spot", "新账本，仅存续期改用前收股价"),
        ("current_1430", "新账本，当日 14:30 股价"),
    ]
    vals = []
    for k, label in labels:
        v = b.loc[k]
        vals.append(
            [label, signed(v.gain_bp), signed(v.tail_gain_bp), money(v.daily_tail_cny), money(v.tail_cny)]
        )
    table(
        p,
        150,
        ["2017 起息年的同规则比较", "平均差 bp", "尾差 bp", "每日尾均万元", "候选尾均万元"],
        vals,
        [32, 398, 539, 672, 825],
        35,
        13,
    )
    p.t(30, 309, "固定新账本与成交价格，单换一个输入就使尾差改变 33.66 bp", 18, b=True)
    p.para(
        30,
        341,
        "三行各有 6,000 本。中间一行与最后一行使用完全相同的成分、建账权利金、到期收益、波动率、剩余期限及交易成本模型。两边仅在起息后把算 Delta／WW 的价格一起替换成前一有效收盘，仍在当日收盘成交。",
        895,
        14,
        23,
    )
    p.para(
        30,
        431,
        "旧口径原来只领先 3.41 bp。固定新账本，尾差由前收的 −7.65 bp 变为 14:30 的 −41.31 bp；候选和每日的尾部都会随交易时点改变。旧表与中间一行还差 11.05 bp，这一部分同时包含抽样、名册及其余起息和估值差异。",
        895,
        14,
        23,
    )
    p.para(
        30,
        540,
        "这条旧赢家在新口径只输 2017。上一页输在 2014 的是另一条规则，即每 15 日错峰＋周末创业板 ETF。本轮赢家在同一错峰和 ETF 设置上增加周末 WW 条带，2014 的尾差回到 +55.87 bp。",
        895,
        14,
        23,
    )
    p.end()

    p.start(
        "year",
        "13 个起息年的均值与尾部检查",
        "所列为各组入选规则相对每日对冲的差额，单位 bp。每组每年使用同一批账，尾均在两边各自重排。",
    )
    vals = []
    for y in range(2013, 2026):
        rr = [a[(a.group.eq(g)) & (a.rule.eq(w.loc[g, "rule"])) & (a.year.eq(y))].iloc[0] for g in GROUP]
        vals.append(
            [
                y,
                int(rr[0].books),
                int(rr[0].tail_books),
                *[v for r in rr for v in (signed(r.gain_bp), f"{r.tail_gain_bp:+.3f}", signed(r.saved_bp))],
            ]
        )
    table(
        p,
        144,
        [
            "起息年",
            "账数",
            "尾部本数",
            "随机均值差",
            "随机尾差",
            "随机节费",
            "工业均值差",
            "工业尾差",
            "工业节费",
        ],
        vals,
        [32, 132, 211, 320, 440, 540, 650, 763, 865],
        25.5,
    )
    p.para(
        30,
        521,
        "每月 500 本。2016 年 1 月首日提前收市，2025 年已结清至 11 月，这两年各 5,500 本，尾部各取 275 本。其余每年 6,000 本，取 300 本。",
        890,
        13,
        20,
    )
    p.para(
        30,
        585,
        "按同月 500 本为整体、每年内有放回重抽 1,000 次；固定规则后每次重新取最差 5%。两组分别有 138/154、137/154 个实际起息月同时通过均值和尾部。年度过关仍有逐月亏差。",
        890,
        13,
        20,
    )
    p.end()

    p.start(
        "legs",
        "固定股票持仓以后，创业板 ETF 多赚了多少？",
        "配对比较同一批账、完全相同的逐股买卖。ETF 腿的增量已经扣除自己的交易成本、冲击与融资。",
    )
    data = []
    for g in GROUP:
        r = w.loc[g]
        base = r.rule.split("_159915")[0] + "_none_0_none"
        stock = s[s.group.eq(g) & s.rule.eq(base)].iloc[0]
        both = legs[legs.group.eq(g) & legs.rule.eq(r.rule)]
        inc = np.average(both.etf_net_bp, weights=both.books)
        cost = np.average(both.etf_cost_bp, weights=both.books)
        data.append(
            [
                NAMES[g],
                signed(stock.gain_bp),
                signed(inc),
                signed(cost),
                signed(r.gain_bp),
                f"{int(stock.joint_years)}/13",
                f"{int(r.joint_years)}/13",
            ]
        )
    table(
        p,
        157,
        ["组合", "股票腿均值差", "ETF 净增", "ETF 新增成本", "合计均值差", "股票腿双过", "叠加后双过"],
        data,
        [32, 175, 320, 449, 601, 738, 850],
        40,
    )
    p.t(30, 304, "随机 100 单靠错峰和 WW 已能过关", 18, b=True)
    p.para(
        30,
        337,
        "同一股票腿单独运行，全期平均增 65.83 bp，节费 13.68 bp。加 ETF 后再增 5.06 bp，却将最弱的 2017 年尾差从 +1.5661 bp 降至 +0.7411 bp。交易台若优先考虑尾部裕度和借券条件，可直接比较这两种已过关的做法。",
        894,
        14,
        23,
    )
    p.t(30, 451, "工业 50 是 ETF 把最弱年推过门槛", 18, b=True)
    p.para(
        30,
        484,
        "工业纯股票腿原有 12 年双过，2017 年尾差为 −0.5866 bp。加周末 ETF 在这一年的尾差上补回 0.5978 bp，最终为 +0.0112 bp。两套独立实现已复算这 6,000 本，逐本按分取整后尾部仍只领先 167.46 元／本。",
        894,
        14,
        23,
    )
    p.t(
        30,
        616,
        "全期均值和成本均以整本名义金额的 bp 计。上述差额属于在给定交易与借券假设下的历史回放。",
        12,
        col=GREY,
    )
    p.end()
    p.start(
        "terms",
        "每条组合规则如何下单",
        "两组附录逐行列出日程、周期、条带、慢股票份额、ETF、覆盖比例与调仓时点。按以下约定可还原每一行。",
    )
    entries = [
        (
            "慢股票与错峰",
            "全本或按建账代码排序的偶数位股票走慢规则，其余每日。各慢股按固定种子分配相位，自身有效收盘报价日计数加相位对周期取余为零时轮到。普通委托需要当日 14:30 信号，受限方向拒单；周期单受阻下次重算。",
        ),
        (
            "A 与 B 两种检查日程",
            "A：轮到直接追至 Delta；每周最后一个交易日对没轮到的慢股额外查带。B：只在该股轮到时查带；待补的周期单若已回带则取消。开仓调至目标，到期清仓优先。",
        ),
        (
            "三种带与目标",
            "固定带用目标 Delta 减实持比例。F 买卖均 0.05，U 买 0.04／卖 0.10，绝对缺口严格越带就回到目标。W 为基础 WW，h＝(1.5×0.00045×S×Γ²/300) 的立方根，S 以执行价归一化；仅把仓位夹入目标 ±h。",
        ),
        (
            "ETF 敞口与费用",
            "以每日减慢策略的逐股计划持仓金额乘股票对所选 ETF 的起息前 60 日 beta（限于 0.25 至 2），合计后乘覆盖比例。正值买、负值可借券卖空。14:30 按百份定单，收盘成交。每日重设、仅周末持有（其余日清零）、或周末重设后持至下周。到期清仓。",
        ),
        (
            "现金账与适用边界",
            "股票以百股取整。费用沿用买万二、卖万七和原平方根冲击；多头年化融资 2%，ETF 空头 8%。每份模型看涨期权名义 300 万元。固定存续名册、模拟收盘成交与可借券假设均会影响外推。",
        ),
    ]
    y = 140
    for title, body in entries:
        p.t(30, y, title, 15, b=True, col=GREEN)
        y = p.para(30, y + 23, body, 890, 12.8, 19) + 20
    p.end()
    for g in GROUP:
        r = w.loc[g]
        v = a[a.group.eq(g) & a.rule.eq(r.rule)].sort_values("year")
        p.start(
            "g_" + g,
            NAMES[g] + "  /  每条固定设置与每日的完整对照",
            "每本单位为万元；年数依次为均值通过／尾部通过／同时通过。ID 后各参数与执行规则页共同定义一条完整指令。",
            (2820, 3730),
        )
        p.t(32, 140, describe(r.rule), 18, b=True)
        hd = [
            "起息年",
            "每日均值",
            "策略均值",
            "每日尾均",
            "策略尾均",
            "尾差",
            "同批尾账节费",
            "同批尾账持仓含融资",
            "基准换样差",
        ]
        xs = [35, 260, 515, 780, 1040, 1335, 1620, 1920, 2360]
        vals = []
        l = legs[legs.group.eq(g) & legs.rule.eq(r.rule)].set_index("year")
        factor = GROUPS[g] * N / 10000
        for x in v.itertuples():
            q = l.loc[x.year]
            vals.append(
                [
                    x.year,
                    *[
                        money(n)
                        for n in [
                            x.daily_mean_cny,
                            x.mean_cny,
                            x.daily_tail_cny,
                            x.tail_cny,
                            x.tail_cny - x.daily_tail_cny,
                            q.same_books_cost_bp * factor,
                            q.same_books_holding_bp * factor,
                            q.selection_bp * factor,
                        ]
                    ],
                ]
            )
        table(p, 184, hd, vals, xs, 19, 13)
        p.t(
            31,
            472,
            "2025 年与 2016 年各 5,500 本。下表均值按实际账数加权，尾均为各年最差 5% 的均值按实有尾部本数加权；双过者排在前。ETF 时钟：日＝每日重设，末＝仅周末持有，持＝周末重设后持有。",
            15,
        )
        selected = s[s.group.eq(g)]
        rows = [
            [
                "每日",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
                money(r.daily_mean_cny),
                money(r.daily_tail_cny),
                "+0.00",
                "+0.00",
                "13/0/0",
            ]
        ]
        for val in selected.itertuples():
            mode, n, h, share, code, frac, clock = tags(val.rule)
            rows.append(
                [
                    str(cat.index[cat.rule.eq(val.rule)][0] + 1),
                    mode,
                    n,
                    h,
                    f"{share}%",
                    code if code != "none" else "—",
                    f"{frac}%",
                    {"day": "日", "weekend": "末", "hold": "持", "none": "—"}[clock],
                    money(val.mean_cny),
                    money(val.tail_cny),
                    money(val.gain_bp * factor),
                    money(val.saved_bp * factor),
                    f"{val.mean_years}/{val.tail_years}/{val.joint_years}",
                ]
            )
        for block in range(3):
            off = 32 + block * 923
            cols = [0, 56, 105, 148, 277, 331, 410, 463, 506, 598, 698, 776, 851]
            p.box(off - 3, 492, 902, 25)
            for dx, h in zip(
                cols,
                [
                    "ID",
                    "日程",
                    "周期",
                    "带",
                    "慢股",
                    "ETF",
                    "覆盖",
                    "时钟",
                    "均值万元",
                    "尾均万元",
                    "净增",
                    "节费",
                    "通过年",
                ],
            ):
                p.t(off + dx, 509, h, 12, b=True)
            for i, items in enumerate(rows[209 * block : 209 * (block + 1)]):
                y = 534 + 15 * i
                if items[-1] == "13/13/13":
                    p.box(off - 3, y - 11, 902, 14, "#e0f1e9")
                for dx, val in zip(cols, items):
                    p.t(off + dx, y, str(val), 11.8)
        p.end()
    p.c.save()
    tmp.replace(target)


if __name__ == "__main__":
    main()
