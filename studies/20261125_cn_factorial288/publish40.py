"""Readable Chinese report from the complete screen. Share the same figures with Markdown and PDF."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from run40 import HERE, OUT, SIZE

sys.path.insert(0, str(HERE.parent / "20261125_cn_book_cases"))
from render_pdf import (
    BOLD,
    GREEN,
    INK,
    LEFT,
    LIGHT,
    MUTED,
    PALE,
    REGULAR,
    RUST,
    Sheet,
    draw_block,
    prepare_block,
    wrap,
)

REGISTRY = HERE.parent / "20261124_cn_1430_data/stock_listings.csv"
DIRECTION = {
    "more_up": "多持后上涨",
    "more_down": "多持后下跌",
    "less_up": "少持后上涨",
    "less_down": "少持后下跌",
}


def signed(n, digits=2):
    return f"{n:+,.{digits}f}" if abs(n) > 0.5 * 10**-digits else f"{0:.{digits}f}"


def order(n):
    if abs(n) < 0.5:
        return "未成交"
    return f"{'买入' if n > 0 else '卖出'} {abs(n):,.0f} 股"


def episode(c, names):
    stock = f"{names.get(c.code, '')}（{c.code}）"
    return (
        f"{c.month // 100} 年 {c.month % 100} 月起息，第 {c.book:03d} 本。全账净差 {signed(c.net_book_cny / 1e4)} 万元，"
        f"其中股票仓差 {signed(c.stock_book_cny / 1e4)} 万元。{stock} 全期贡献 {signed(c.stock_name_cny / 1e4)} 万元。"
        f"前三只同方向贡献占该方向股票损益的 {c.top3_same_sign_share:.0%}。"
    )


def trade(c):
    side = "多持" if c.relative_shares > 0 else "少持"
    reason = {
        0: "当日没有轮到这只股票，也没有额外检查",
        1: "当日轮到这只股票",
        2: "当日重试此前受阻的常规调仓",
        3: "该股进入周三加查名单",
        4: "当日执行周末 WW 加查",
        5: "当日到期平仓",
        6: "当日执行开仓",
    }.get(c.reason, "")
    if c.reason in (1, 2, 3, 4) and c.band > 0:
        reason += f"，适用半带宽 {c.band:.3f}"
    if abs(c.overlay_change) > 1e-10:
        reason += f"，整本限额另使该股计划仓位调整 {signed(c.overlay_change, 3)} Delta"
    if abs(c.blocked_shares) > 0.5:
        reason += f"，{abs(c.blocked_shares):,.0f} 股订单因涨跌停受阻"
    return (
        f"{c.date} 拟单时，前收 {c.prior_close_qfq:.3f} 元、14:30 报 {c.mid_qfq:.3f} 元，Delta 为 {c.delta:.3f}。"
        f"目标减规则原仓位为 {signed(c.pretrade_delta_gap, 3)} Delta。{reason}。"
        f"收盘每日{order(c.daily_trade_shares)}，规则{order(c.rule_trade_shares)}，成交后规则{side}约 {abs(c.relative_shares):,.0f} 股。"
        f"随后至 {c.next_date}，复权收盘价从 {c.close_qfq:.3f} 到 {c.next_qfq:.3f} 元（{signed(c.next_pct)}%），"
        f"该段仓差贡献 {signed(c.interval_cny / 1e4)} 万元。另有 {c.aligned_peers}/{c.quoted_peers} 只同期报价的持股也处于同方向仓差、同方向涨跌，"
        f"合计贡献 {signed(c.aligned_peer_cny / 1e4)} 万元。"
    )


def data(folder):
    def read(name, **kw):
        return pd.read_csv(folder / f"{name}.csv", **kw)

    picks = read("picks")
    screen = read("screen")
    moves = read("direction_months")
    stocks = read("selected_stocks", dtype={"code": str})
    cases = read("cases", dtype={"code": str})
    factors = read("factors")
    months = read("selected_months")
    annual = read("annual")
    reg = pd.read_csv(REGISTRY)
    names = dict(zip(reg.code.str.split(".").str[0], reg.name))
    num = int((picks.qualified > 0).sum())
    span = months.month.nunique()
    intro = (
        f"10 个组合逐组在 216 条正式候选中选择，另有 72 条等量随机名单对照。"
        f"{num} 个组合有通过全部年度门槛的选择，{10 - num} 个沿用每日。每组 {span * 500:,} 本，收益和亏差均按整本名义计算。"
    )
    headers = [
        "组合",
        "规则与操作",
        "平均净增",
        "其中节费",
        "股票仓差",
        "最差年各自尾均\n规则 / 每日",
        "同账差额\n最差 5%",
        "同账下尾最大的股票拖累",
    ]
    groups = []
    table = []
    for r in picks.itertuples():
        g = r.group
        subsets = moves[moves.group == g]
        a = months[months.group == g]
        t = stocks[stocks.group == g]
        if r.qualified:
            tail = subsets[subsets.subset == "paired_tail"]
            all_rows = subsets[subsets.subset == "all"]
            adverse = tail[list(DIRECTION)].sum() / (sum(tail.books) * SIZE[g] * 300)
            more_tail = adverse.more_up + adverse.more_down
            less_tail = adverse.less_up + adverse.less_down
            bad = "more_down" if more_tail < less_tail else "less_up"
            risk = DIRECTION[bad]
            by_month = all_rows.set_index("month")
            more = by_month.more_up + by_month.more_down
            less = by_month.less_up + by_month.less_down
            largest = "多持" if more.sum() > less.sum() else "少持"
            side = more if largest == "多持" else less
            side_bp = side.sum() / (r.books * SIZE[g] * 300)
            positive = t[t.stock_cny > 0]
            winners = "、".join(positive.head(5).code)
            top_share = positive.head(5).stock_cny.sum() / positive.stock_cny.sum()
            positive_months = a[a.stock_bp > 0].stock_bp
            mshare = positive_months.nlargest(5).sum() / positive_months.sum()
            passages = [
                (
                    "它主要靠什么赚钱？",
                    [
                        f"每本平均净增 {signed(r.gain_bp)} bp，股票仓差贡献 {signed(r.stock_bp)} bp。把涨跌两侧都算进去，{largest}仓位净贡献 {signed(side_bp)} bp，在 {int((side > 0).sum())}/{span} 个起息月为正。",
                        f"费税节省 {signed(r.linear_saved_bp)} bp，冲击节省 {signed(r.impact_saved_bp)} bp，融资差 {signed(r.financing_bp)} bp。ETF 为 0。全期平均净 P&L 为规则 {signed(r.mean_net_bp)} bp、每日 {signed(r.daily_mean_net_bp)} bp。股票仓差在 {int((a.stock_bp > 0).sum())}/{span} 个月为正，贡献最大的五个月占所有正月份股票贡献的 {mshare:.1%}。正贡献股票前五占比 {top_share:.1%}（{winners}）。",
                    ],
                    GREEN,
                ),
                (
                    "什么行情下会比每日多亏？",
                    [
                        f"全期同账差额最差 5% 平均 {signed(r.paired_es_bp)} bp。其中多持仓位合计 {signed(more_tail)} bp，少持仓位合计 {signed(less_tail)} bp。较弱的一侧在{risk}时产生 {signed(adverse[bad])} bp 的毛亏差，部分由反向行情抵消。"
                        f"规则自身尾均最低为 {r.worst_year} 起息年，规则 {signed(r.own_es_bp)} bp、每日 {signed(r.daily_es_bp)} bp。年度尾均余量最薄的是 {r.weak_year} 年，领先 {r.min_tail_margin_bp:.{4 if r.min_tail_margin_bp < 0.01 else 2}f} bp。"
                    ],
                    RUST,
                ),
            ]
            for c in cases[cases.group == g].itertuples():
                title = "代表性盈利账" if c.kind == "gain" else "同账差额下尾中的一笔实际亏差"
                passages.append((title, [episode(c, names), trade(c)], GREEN if c.kind == "gain" else RUST))
            alt = factors[factors.group == g]
            compare = []
            for axis, title in (("schedule", "排期"), ("weekend", "周末 WW"), ("beta", "整本限额")):
                f = alt[alt.axis == axis].iloc[0]
                compare.append(
                    f"只切换{title}，入选方案相对另一档的平均净差为 {signed(f.gain_vs_alternative_bp)} bp，同账对每日尾均变化为 {signed(f.change_in_paired_daily_es_bp)} bp"
                )
            random = alt[(alt.axis == "wed") & (alt.alternative_setting == "随机半数")]
            grid = screen[(screen.group == g) & (screen.id == r.id)].iloc[0]
            if len(random) and ("相关" in grid.operation):
                f = random.iloc[0]
                compare.append(
                    f"按相关性挑减去同账等量随机挑，平均净损益差为 {signed(f.gain_vs_alternative_bp)} bp，各自整账尾均差为 {signed(f.own_es_change_bp)} bp"
                )
            passages.append(("一次只改一个因子", ["。".join(compare) + "。"], GREEN))
        else:
            risk = "沿用每日，同账差额为零"
            near = (
                screen[(screen.group == g) & screen.candidate]
                .sort_values(["years_passed", "gain_bp"], ascending=False)
                .iloc[0]
            )
            fail = annual[(annual.group == g) & (annual.id == near.id) & (~annual.passed)]
            failtext = "、".join(
                f"{x.year} 年（均值差 {signed(x.mean_gain_bp)} bp、各自尾差 {signed(x.margin_bp)} bp）"
                for x in fail.itertuples()
            )
            controls = screen[(screen.group == g) & (~screen.candidate) & (screen.years_passed == 13)]
            control_note = ""
            if len(controls):
                top = controls.sort_values("gain_bp", ascending=False).iloc[0]
                control_note = f"随机名单对照有 {len(controls)}/72 条过关。{top.id} 全期净增 {signed(top.gain_bp)} bp，按事前登记仅作对照。"
            passages = [
                (
                    "为什么沿用每日？",
                    [
                        f"正式候选 0/216 通过全部年度门槛。过关年数最多为 {r.best_years} 年，其中均值最高的 {near.id} 用{near.operation}，全期平均 {signed(near.gain_bp)} bp。失守于 {failtext}。{control_note}"
                    ],
                    RUST,
                ),
                (
                    "账本收益与尾部",
                    [
                        f"推荐与基准逐笔相同，每一本的净差、费税差、融资差和股票仓差均为 0。整账最差年份是 {r.worst_year} 年，双方各自最差 5% 的平均净损益均为 {signed(r.own_es_bp)} bp。"
                    ],
                    GREEN,
                ),
            ]
        groups.append((r, passages))
        table.append(
            [
                r.name,
                f"{r.id}\n{r.operation}",
                signed(r.gain_bp),
                signed(r.saved_bp),
                signed(r.stock_bp),
                f"{r.worst_year} 年\n{r.own_es_bp:,.1f} / {r.daily_es_bp:,.1f}",
                signed(r.paired_es_bp),
                risk,
            ]
        )
    timing = read("timing")
    corr = read("correlation_pairs")
    return intro, headers, table, groups, timing[timing.group == "r100"], corr


NOTES = [
    (
        "样本与筛选",
        [
            "每份一年期平值看涨期权名义 300 万元。2013 年 1 月至 2025 年 11 月共 154 个起息月，沿用原项目对 2016 年 1 月的缺行情排除。每月每组 500 本，50 股组合 1 bp 为 1.5 万元，100 股组合为 3 万元。每日与候选共享同一成分、期权净额、价格、融资、收盘整手及涨跌停执行约束。",
            "每一年的平均净 P&L 至少持平每日，候选和每日各取自己的最差 5% 后候选严格领先。13 年全部通过，再按 77,000 本平均净增挑一条。允许多组共用。选规和展示使用同一段历史，结果是样本内比较。",
        ],
        GREEN,
    ),
    (
        "288 条规则如何执行",
        [
            "每只股票每 5、10 或 15 个有效报价日常规检查一次。同步共用起始相位 0，错峰采用既有逐股相位。常规动作三档为直接回 Delta、固定 0.05 带或一倍 WW 带。两种带都在越界时调到最近带边，WW 带宽随个股 Gamma 等输入变化。周三可让本账低相关、高相关或固定随机的一半股票加查常规动作，也可以不查。周末开关指当周最后一个交易日对未轮到的股票加查 WW。",
            "先处理到期和开仓，再依次处理常规轮到日（含受阻重试）、周三名单、周末 WW。最后算整本 beta 净缺口。开限额时超过整本名义 1.5% 就计划压回 0.75%，实际受整手与限价影响。相关性是个股对本账其余股票等权篮子的绝对相关，beta 相对于含自身的等权篮子。两者均用起息前 60 个交易日，在账内冻结。随机半数用一个预先固定的无放回方案。",
        ],
        GREEN,
    ),
    (
        "怎样读尾部和股票案例",
        [
            "各自年度尾均分别排序，完整起息年各取 300 本，2016、2025 年各取 275 本。同账尾均先用同一本的候选净损益减每日，再从全期取最低的 3,850 本。两种统计回答不同的问题。四种方向项按收盘后实际仓差和到下个有效收盘的股价变化相乘，计入下一段实现损益。",
            "盈利案例从股票贡献为正且接近长期均值的月份中，取接近月均水平的正收益账。亏差案例取同账差额最差 5% 的中间位置。盈利账选择主要仓位方向上贡献大的股票，亏差账选全期拖累最大的股票，再展示该股仓差贡献较大的一个区间。单段涨跌幅可能高于一般交易日。14:30 和前收为拟单时已见数据。股数按当日单位折算，损益用统一复权尺度计算，简称取自项目名册。",
        ],
        RUST,
    ),
]


def timing_page(c, timing, corr):
    p = Sheet(c, 700, 935)
    c.bookmarkPage("matched")
    c.addOutlineEntry("周期、周末与相关性对照", "matched")
    p.text(LEFT, 28, "A 股期权对冲研究  /  40", 11, GREEN, BOLD)
    p.text(LEFT, 57, "周期、周末与相关性怎么影响结果", 23, INK, BOLD)
    y = 113
    if len(timing):
        r = timing.iloc[0]
        p.text(LEFT, y, "随机 100 · 同一本账上改变排期和周末检查", 15, GREEN, BOLD)
        p.text(
            LEFT,
            y + 29,
            f"常规动作 {r.action}，周三名单 {r.wed}，整本限额{'开' if r.beta else '关'}。数值均相对每日，单位为整本名义 bp。",
            11.8,
            MUTED,
        )
        y += 62
        cols = [105, 152, 122, 119, 105]
        labels = ["排期", "平均净增  关 / 开", "其中节费  关 / 开", "同账尾均  关 / 开", "过关年数  关 / 开"]

        def row(values, is_head=False):
            nonlocal y
            p.rect(LEFT, y, 620, 29, PALE if is_head else "#FFFFFF")
            x = LEFT
            for j, (v, width) in enumerate(zip(values, cols)):
                p.text(
                    x + 4 if j == 0 else x + width - 4,
                    y + 8,
                    v,
                    10.5,
                    INK,
                    BOLD if is_head else REGULAR,
                    "left" if j == 0 else "right",
                )
                x += width
            y += 29
            p.rule(LEFT, y, 620)

        row(labels, True)
        for (period, s), sub in timing.groupby(["period", "stagger"], sort=True):
            o = sub.set_index("weekend")
            vals = [f"{period} 日{'错峰' if s else '同步'}"]
            for axis in ("gain_bp", "saved_bp", "paired_es_bp"):
                vals.append(" / ".join(signed(o.loc[v, axis], 1) for v in (0, 1)))
            vals.append(f"{o.loc[0, 'passed_years']} / {o.loc[1, 'passed_years']}")
            row(vals)
        y += 28
        p.text(LEFT, y, "错峰排期的平均净增（bp）", 13, GREEN, BOLD)
        y += 27
        sub = timing[timing.stagger == 1]
        lo = min(0.0, sub.gain_bp.min())
        hi = max(0.0, sub.gain_bp.max())
        x0 = LEFT + 96
        scale = 390 / (hi - lo if hi > lo else 1.0)
        origin = x0 - lo * scale
        for period, subp in sub.groupby("period"):
            p.text(LEFT, y + 9, f"{period} 日", 11, INK, BOLD)
            for j, r in enumerate(subp.sort_values("weekend").itertuples()):
                val = r.gain_bp
                p.rect(
                    min(origin, origin + val * scale),
                    y + j * 13,
                    max(0.5, abs(val) * scale),
                    9,
                    GREEN if j else "#93AAB4",
                )
                p.text(x0 + 409, y + j * 13 - 1, f"{'开' if j else '关'}   {signed(val, 1)}", 9.5, MUTED)
            y += 37
        y += 22
    p.text(LEFT, y, "信息技术和原材料 · 排名减等量随机", 15, GREEN, BOLD)
    y += 33
    note = "同一排期、动作、周末及限额下，只换周三名单。每种排名的 72 对设置共用行情和随机名单，取配对差额的中位数。尾均指各自整账最差 5% 的均值。"
    y = p.lines(LEFT, y, wrap(note, 620, 12), 12, 18) + 10
    for g, name in (("C08", "信息技术 50"), ("C02", "原材料 50")):
        for side, a in corr[corr.group == g].groupby("side", sort=True):
            line = (
                f"{name} · {side}　平均净差 {signed(a.ranked_gain_over_random_bp.median())} bp，"
                f"尾均差 {signed(a.own_es_change_bp.median())} bp。{int((a.ranked_gain_over_random_bp > 0).sum())}/{len(a)} 对的均值领先随机。"
            )
            y = p.lines(LEFT, y, wrap(line, 620, 11.3), 11.3, 16.4) + 9
    assert y < 880
    p.end()


def pdf(target, intro, headers, table, groups, timing, corr, notes):
    for font, name in [(REGULAR, "Deng.ttf"), (BOLD, "Dengb.ttf")]:
        pdfmetrics.registerFont(TTFont(font, str(Path("C:/Windows/Fonts") / name)))
    c = Canvas(str(target), invariant=True, pageCompression=1)
    c.setTitle("288 条纯股票对冲规则 | 十组合回测")
    c.setAuthor("Options Hedge Study")
    widths = [83, 208, 68, 68, 72, 157, 81, 143]
    w = sum(widths) + 2 * LEFT
    p = Sheet(c, w, 757)
    c.bookmarkPage("overview")
    c.addOutlineEntry("十组合推荐", "overview")
    p.text(LEFT, 26, "A 股期权对冲研究  /  40", 11, GREEN, BOLD)
    p.text(LEFT, 51, "288 条规则，十个组合怎么选", 26, INK, BOLD)
    y = p.lines(LEFT, 92, wrap(intro, w - 2 * LEFT, 12.8), 12.8, 18) + 18
    for idx, row in enumerate([headers, *table]):
        font = BOLD if not idx else REGULAR
        size = 10.6 if not idx else 11.2
        lines = [wrap(str(s), col - 12, size, font) for s, col in zip(row, widths)]
        h = max(33, 13.7 * max(map(len, lines)) + 10)
        p.rect(LEFT, y, w - 2 * LEFT, h, PALE if not idx else (LIGHT if idx % 2 else "#FFFFFF"))
        x = LEFT
        for j, (cell, col) in enumerate(zip(lines, widths)):
            right = j in (2, 3, 4, 5, 6)
            p.lines(
                x + col - 6 if right else x + 6,
                y + (h - 13.7 * len(cell)) / 2 + 1,
                cell,
                size,
                13.7,
                GREEN if idx and j == 2 else INK,
                BOLD if not idx or j == 0 else REGULAR,
                "right" if right else "left",
            )
            x += col
        if idx:
            p.link(f"g{idx}", LEFT, y, w - 2 * LEFT, h)
        y += h
        p.rule(LEFT, y, w - 2 * LEFT)
    assert y < p.h - 74, (y, "overview exceeds height")
    p.text(
        LEFT,
        y + 14,
        "金额按整本名义计 bp。50 股组合每 bp 为 1.5 万元，100 股组合每 bp 为 3 万元。点击组合可查实际股票、日期和仓差。",
        10,
        MUTED,
    )
    tightest = min((r for r, _ in groups if r.qualified), key=lambda r: r.min_tail_margin_bp)
    p.text(
        LEFT,
        y + 34,
        f"年度门槛最薄的是{tightest.name}。{tightest.weak_year} 年各自尾均仅领先 {tightest.min_tail_margin_bp:.4f} bp。",
        10.8,
        RUST,
        BOLD,
    )
    p.end(False)
    timing_page(c, timing, corr)
    for idx, (r, sections) in enumerate(groups, 1):
        p = Sheet(c, 700, 935)
        c.bookmarkPage(f"g{idx}")
        c.addOutlineEntry(r.name, f"g{idx}")
        p.text(LEFT, 26, f"A 股期权对冲研究  /  40    ·    {r.id}", 10, GREEN, BOLD)
        p.text(LEFT, 49, r.name, 26, INK, BOLD)
        p.text(LEFT, 94, r.operation, 13, INK)
        p.text(
            LEFT,
            118,
            f"正式候选过关 {r.qualified}/216     平均净增 {signed(r.gain_bp)} bp     同账尾均 {signed(r.paired_es_bp)} bp",
            11.8,
            MUTED,
        )
        y = 146
        for size, lead in [(12.3, 17.8), (11.9, 16.7), (11.4, 16.2), (11.0, 15.4)]:
            parts = [prepare_block(*sec, 620, size, lead) for sec in sections]
            if y + sum(q[3] for q in parts) < 880:
                break
        for part in parts:
            if y + part[3] > 884:
                p.end()
                p = Sheet(c, 700, 935)
                p.text(LEFT, 30, r.name + " · 续页", 18, INK, BOLD)
                y = 73
            y = draw_block(p, part, y, size, lead)
        p.end()
    p = Sheet(c, 700, 935)
    c.bookmarkPage("methods")
    c.addOutlineEntry("规则与计算口径", "methods")
    p.text(LEFT, 28, "A 股期权对冲研究  /  40", 11, GREEN, BOLD)
    p.text(LEFT, 59, "规则与计算口径", 24, INK, BOLD)
    y = 107
    for section in notes:
        part = prepare_block(*section, 620, 12.6, 18.5)
        y = draw_block(p, part, y, 12.6, 18.5)
    assert y < 880
    p.end()
    c.save()


def publish(folder, target):
    report = data(folder)
    intro, headers, table, groups, timing, corr = report
    notes = list(NOTES)
    if folder == HERE:
        review = pd.read_csv(folder / "validation.csv")
        assert len(review) == 60 and review.reference_books.sum() == 30000
        notes.append(
            (
                "账本复核",
                [
                    f"每日和六条重合规则在原 154 个月逐本对照。另从六个起息月、每月十组各取一本，以独立时序引擎重建 288 格及每日的五项现金分项，最大误差 {review.max_component_error_cny.max():.7f} 元。将普通轮次关闭，另在 {int(review.reference_books.sum()):,} 本上复原旧版净 beta 规则，最大误差 {review.reference_r20440_max_cny.max():.7f} 元。"
                ],
                GREEN,
            )
        )
    lines = [
        "# 40 · 288 条纯股票对冲规则的十组合回测",
        intro,
        "表中损益按整本名义计 bp。50 股组合 1 bp = 1.5 万元，100 股组合 1 bp = 3 万元。",
        "\n".join(
            "| " + " | ".join(str(v).replace("\n", " ") for v in row) + " |"
            for row in [headers, ["---"] * len(headers), *table]
        ),
    ]
    for r, sections in groups:
        lines.extend([f"## {r.name} · {r.id}", f"{r.operation}。正式候选通过 {r.qualified}/216。"])
        for heading, paras, _ in sections:
            lines.append(f"**{heading}** " + " ".join(paras))
    lines.extend(
        [
            "## 口径与复算",
            *[p for _, paras, _ in notes for p in paras],
            "[方案](protocol.md) · [288 格定义](grid.csv) · [十组推荐](picks.csv) · [全量筛选](screen.csv) · [逐年尾均](annual.csv) · [单因子同账对照](factors.csv) · [周末与频率](timing.csv) · [排名与等量随机](correlation_pairs.csv) · [逐月分项](selected_months.csv) · [个股贡献](selected_stocks.csv) · [两侧仓差按行情拆分](direction_months.csv) · [实际交易](cases.csv) · [独立回放抽核](validation.csv) · [PDF](../../deliverables/40_cn_factorial288.pdf)",
            "在仓库研究环境依次运行本目录 run40.py、summary40.py、attribution40.py、publish40.py。run40.py 的整本限额使用 CuPy 13.6、CUDA 12 NVRTC，在本机 RTX 4070 上以双精度计算。audit40.py 接受起息年月参数，可以逐组独立核对给定月份一份抽样账的全菜单和每日。",
        ]
    )
    (folder / "results.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pdf(target, *report, notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    arg = parser.parse_args()
    folder = OUT / "preview" if arg.preview else HERE
    dest = folder / "preview.pdf" if arg.preview else HERE.parents[1] / "deliverables/40_cn_factorial288.pdf"
    publish(folder, dest)
