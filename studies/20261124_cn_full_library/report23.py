"""Publish the common ranking, executable rule directory and ten portfolio foldouts."""

from math import ceil
import numpy as np
import pandas as pd

from library23 import HERE, GROUPS, old
from cohorts import NAMES as GROUP_NAMES
from rank23 import BASE
from publish_tail import Report, table, GREEN, GREY
from trader_pdf import SHORT
from rulebook import setting

PDF = "23_cn_full_library.pdf"
ROOT = HERE.parents[1]


def bp(x):
    return f"{x:+.2f}"


def percentage(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def short(r):
    name = r.rule
    if r.stage == 20:
        return SHORT.get(name) or setting(name)[0]
    if r.stage == 21:
        mode, share, code, frac, clock = name.split("_")
        band = {"W": "WW", "U": "买.04/卖.10", "F": ".05"}[mode[-1]]
        etf = (
            "纯股"
            if code == "none"
            else f"{code}×{frac}%" + {"day": "每日", "weekend": "周末", "hold": "周末续持"}[clock]
        )
        return f"{share}% 股 · {mode[0]}{mode[1:-1]}日{band} · {etf}"
    selection, n, guard, overlay = name.split("-")
    who = {"all": "全部", "even": "偶数位"}.get(selection) or (
        "原始" if selection.startswith("raw") else "残差"
    ) + selection[3:] + "%"
    etf = (
        "纯股"
        if overlay == "none"
        else overlay[:6] + {"full": "双向", "long": "只多", "short": "只空"}[overlay.split("_")[1]]
    )
    extra = {"base": "", "down": "加查跌", "both": "加查涨跌"}[guard]
    return f"{who} · {n}日WW{extra} · {etf}"


def terms_key(sid):
    stage, i = sid.split("-")
    return f"dir_{stage}_{(int(i) - 1) // 60}"


class Paper(Report):
    number = 23

    def end(self):
        self.line(30, self.H - 30, self.W - 30, self.H - 30)
        for x, key, title in [
            (30, "summary", "统一排名"),
            (141, "money", "金额与归因"),
            (293, "terms", "交易口径"),
            (420, "dir_R20_0", "操作目录"),
        ]:
            self.t(x, self.H - 12, title, 10, col=GREEN)
            self.link(key, x, self.H - 27, 100, 22)
        self.t(self.W - 30, self.H - 12, self.c.getPageNumber(), 10, right=True, col=GREY)
        self.c.showPage()


def note(p, y, head, body):
    p.t(30, y, head, 16, col=GREEN, b=True)
    return p.para(30, y + 23, body, 890, 13, 21)


def read(n):
    return pd.read_csv(HERE / n)


def main():
    cat = read("catalog.csv").set_index("sid", drop=False)
    a = read("annual.csv.gz").set_index(["group", "sid", "year"]).sort_index()
    s = read("all_rules.csv").set_index(["group", "sid"]).sort_index()
    d = read("decisions.csv").merge(read("stability.csv"), on="group", validate="1:1").set_index("group")
    v = read("verification.csv").set_index("group")
    target = ROOT / "deliverables" / PDF
    tmp = target.with_suffix(".new.pdf")
    p = Paper(tmp)
    p.c.setTitle("十组 A 股期权组合的统一对冲规则排名")
    p.start(
        "summary",
        f"十组统一选优，{int(d.changed.sum())} 组更换历史候选",
        "963 只深市固定名册  /  2013–2025 起息  /  每组 77,000 本  /  14:30 Delta、收盘成交  /  原费用",
    )
    p.para(
        30,
        133,
        "十组都用同一份 1,841 项菜单。每一年平均净 PnL 至少持平每日、两边各自最差 5% 的平均净 PnL 严格高于每日，才参与全期平均净 PnL 排名。点击组合名可跳到该组全表。",
        890,
        14,
        21,
    )
    vals = []
    for g, r in d.iterrows():
        vals.append(
            [
                GROUP_NAMES[g],
                r.previous,
                r.winner,
                "更换" if r.changed else "沿用",
                f"{int(r.distinct_passing)} / {int(r.passing)}",
                bp(r.gain_bp),
                bp(r.increment_gain_bp),
                bp(r.increment_saved_bp),
            ]
        )
    xs = [31, 137, 245, 353, 439, 536, 672, 813]
    table(
        p,
        204,
        ["组合", "原规则", "现规则", "变动", "通过数", "对每日净增", "对原额外净增", "其中额外节费"],
        vals,
        xs,
        30,
        13,
    )
    for k, g in enumerate(d.index, 1):
        p.link("g_" + g, 30, 204 + k * 30 - 15, 88, 20)
    p.para(
        30,
        551,
        "表内差额为每本名义的 bp。通过数依次为合并历史结果相同项后的数量 / 原菜单通过标签数，每日基准尾差为零。八组原规则来自 20 号，随机 100 与工业来自 22 号。每本由 50 或 100 份合约组成，每份名义 300 万元。",
        895,
        13,
        21,
    )
    p.end()

    p.start(
        "changes",
        "两个换规组合，赚的是不同的钱",
        "与各自的原推荐逐本比较。金额为每本平均人民币万元，均已扣除原模型交易成本及融资。",
    )
    rf, sm = d.loc["r50"], d.loc["small"]
    note(
        p,
        143,
        "随机 50｜每 15 个报价日查 0.05 带，叠加周末沪深 300 ETF",
        "原规则每周查带，代码等距的一半股票周三加查。新规则逐股错峰，每只股票轮到时，若持仓偏离 14:30 Delta 超过 0.05，收盘调回目标。周末用 510300 双向覆盖相对每日的 beta 净缺口，非周末 ETF 目标为零。",
    )
    note(
        p,
        275,
        "随机 50 的增量来自持仓，成本抵消一部分收益",
        f"每本持仓含融资多贡献 {rf.increment_holding_cny / 1e4:.2f} 万元，成本增加 {-rf.increment_saved_cny / 1e4:.2f} 万元，合计净增 {rf.increment_gain_cny / 1e4:.2f} 万元。2024 起息年贡献全期新旧均值增量的 77.1%，去掉该年只剩 +4.94 bp。最弱年尾差从 {rf.previous_min_tail_bp:.2f} 降至 {rf.min_tail_bp:.2f} bp，整月重抽全过率从 {rf.prior_boot:.1%} 到 {rf.winner_boot:.1%}。",
    )
    note(
        p,
        390,
        "低成交额 100｜同样每 15 日错峰，但轮到直接回 Delta",
        "原规则每日更新市场成分、周末校准个股。新规则轮到就调至完整 Delta，没轮到的股票在周末额外查 WW 带，越界只回到带边。周末按 beta 加总后若少持股票就买创业板 ETF（159915），若多持则 ETF 目标为零。",
    )
    note(
        p,
        522,
        "低成交额同时改善均值和最弱年尾差",
        f"每本多 {sm.increment_gain_cny / 1e4:.2f} 万元，节费 {sm.increment_saved_cny / 1e4:.2f} 万元（{sm.increment_fee_share:.1%}），持仓含融资多 {sm.increment_holding_cny / 1e4:.2f} 万元。最弱年尾差从 {sm.previous_min_tail_bp:.2f} 升至 {sm.min_tail_bp:.2f} bp，整月重抽全过率从 {sm.prior_boot:.1%} 升至 {sm.winner_boot:.1%}。",
    )
    p.end()

    p.start(
        "money",
        "换规则后，每本多赚多少、额外省了多少？",
        "每本平均人民币万元。节费含线性费税和成交冲击。额外节费为原规则成本减新规则成本，负数表示成本增加。",
    )
    vals = []
    for g, r in d.iterrows():
        den = GROUPS[g] * old.N / 10000 / 10000
        vals.append(
            [
                GROUP_NAMES[g],
                bp(r.gain_bp * den),
                bp(r.saved_bp * den),
                bp(r.increment_gain_bp * den),
                bp(r.increment_saved_bp * den),
                bp(r.increment_linear_saved_bp * den),
                bp(r.increment_impact_saved_bp * den),
                bp(r.increment_holding_bp * den),
            ]
        )
    table(
        p,
        151,
        ["组合", "对每日净增", "对每日节费", "对原净增", "对原节费", "其中费税", "其中冲击", "持仓含融资差"],
        vals,
        [31, 138, 263, 386, 491, 595, 705, 810],
        34,
        13,
    )
    note(
        p,
        554,
        "读法",
        "对原净增 = 对原节费 + 持仓含融资差。每本 100 只股票的 1 bp 为 3 万元，50 只为 1.5 万元。两种差额的基准不同。全期平均为各起息年按实有账数加权，可能表现为相对少亏。",
    )
    p.end()

    p.start(
        "chart",
        "额外改善主要来自少交易，还是持仓变化？",
        "相对上一版规则，每本名义 bp。蓝绿色线从零到额外节费；橙色线从节费接到新旧净 PnL 差额，包含融资。",
    )
    low = min(0.0, d.increment_saved_bp.min(), d.increment_gain_bp.min())
    high = max(1.0, d.increment_saved_bp.max(), d.increment_gain_bp.max())
    padding = (high - low) * 0.055

    def coord(value):
        return 150 + 540 * (value - low + padding) / (high - low + 2 * padding)

    p.t(716, 151, "净差 bp", 12, b=True)
    p.t(816, 151, "节费占增量", 12, b=True)
    for value in np.linspace(low, high, 5):
        x = coord(value)
        p.line(x, 161, x, 525)
        p.t(x - 12, 546, f"{value:.1f}", 11, col=GREY)
    p.line(coord(0), 162, coord(0), 525, GREY)
    for i, (g, r) in enumerate(d.iterrows()):
        y = 181 + i * 36
        x0, xf, xn = coord(0), coord(r.increment_saved_bp), coord(r.increment_gain_bp)
        p.t(31, y + 4, GROUP_NAMES[g], 13)
        p.line(x0, y - 3, xf, y - 3, GREEN, 4)
        p.line(xf, y - 3, xf, y + 3, "#a45b27", 1)
        p.line(xf, y + 3, xn, y + 3, "#a45b27", 4)
        p.box(xn - 2.5, y + 0.5, 5, 5, "#21394b")
        p.t(716, y + 4, bp(r.increment_gain_bp), 13)
        p.t(816, y + 4, percentage(r.increment_fee_share), 13)
    p.para(
        30,
        591,
        "橙线向右表示新规则的持仓含融资贡献更高，向左表示贡献降低。节费占增量可为负数或超过 100%；沿用规则时没有增量，比例留空。",
        889,
        13,
        20,
    )
    p.end()

    p.start(
        "risk",
        "最弱年份、起息月份与整月重抽",
        "最弱年尾差与月双过均对同一年或月的每日策略。整月重抽在年内成批抽取 500 本，配对新旧与每日，重复 1,000 次。",
    )
    vals = []
    for g, r in d.iterrows():
        vals.append(
            [
                GROUP_NAMES[g],
                str(int(r.weak_year)),
                f"{r.min_tail_bp:+.3f}",
                f"{v.loc[g, 'tail_win_cny']:,.0f}",
                bp(r.min_mean_bp),
                f"{r.prior_joint_months} → {r.joint_months}",
                f"{r.prior_boot:.1%} → {r.winner_boot:.1%}",
            ]
        )
    table(
        p,
        150,
        ["组合", "最弱起息年", "尾差 bp", "尾差 元/本", "最弱均差 bp", "月双过 / 154", "重抽 13 年双过"],
        vals,
        [31, 133, 265, 405, 552, 679, 797],
        34,
        12,
    )
    note(
        p,
        552,
        "证据边界",
        "重抽固定赢家并保留同月的全部账，没有重新选规则。相邻批次共享行情，固定现存名册和现行行业有回看偏差；菜单也经过多轮历史试验。年度双过允许个别起息月或单本落后。",
    )
    p.end()

    p.start(
        "early",
        "只看前七年选规则，随后五年表现如何？",
        "只在 2013–2019 的年度双过候选里选均值最高者，隔开 2020 以分开一年期合约。历史年份在历次研究中曾被看过。",
    )
    vals = []
    for g, r in d.iterrows():
        vals.append(
            [
                GROUP_NAMES[g],
                r.early_rule,
                r.winner,
                f"{int(r.later_joint_years)}/5",
                bp(r.later_gain_bp),
                bp(r.later_min_tail_bp),
                percentage(r.paired_gain_positive),
            ]
        )
    table(
        p,
        150,
        ["组合", "前七年入选", "全期入选", "后五年双过", "后五年均差 bp", "最弱尾差 bp", "重抽净增胜原¹"],
        vals,
        [31, 151, 291, 424, 550, 703, 830],
        34,
        12,
    )
    p.para(
        30,
        545,
        "¹ 末列用全期固定的新旧规则，在相同的月权重下重算平均净 PnL 增量，展示其严格为正的频率；沿用原规则时留空。时间切分和重抽均用于压力检验，不参与主排名。",
        892,
        13,
        21,
    )
    p.end()

    for j in range(0, 10, 5):
        groups = list(GROUPS)[j : j + 5]
        p.start(
            f"rules_{j}",
            "五组入选规则怎样调仓",
            "每本固定采用一条完整规则。编号对应逐条操作目录和该组合的完整附录。",
        )
        for i, g in enumerate(groups):
            r = d.loc[g]
            entry = cat.loc[r.winner]
            y = 135 + i * 101
            p.t(30, y, f"{GROUP_NAMES[g]}    {r.winner}    {short(entry)}", 15, col=GREEN, b=True)
            p.link(terms_key(r.winner), 30, y - 16, 880, 20)
            p.para(30, y + 23, entry.instruction, 892, 13, 18)
            p.t(30, y + 68, "原规则   " + r.previous + "    " + short(cat.loc[r.previous]), 11, col=GREY)
            p.line(30, y + 78, 929, y + 78)
        p.end()

    p.start(
        "terms",
        "成交、条带、ETF 与样本口径",
        "沿用 20–22 号取价、成本和结算设置。所有比较在同一个起息月、同一套股票、同一本账上进行。",
    )
    note(
        p,
        143,
        "每日基准和年度尾部",
        "卖出一年期平值模型看涨，当日 14:30 定执行价及权利金。每日逐股调到当日 14:30 Delta，策略按各自规则下单；收盘成交，100 股整手、余股清仓，涨跌停依方向拒单。2016 和 2025 各 5,500 本、尾部 275 本，其余年 6,000 本、尾部 300 本。",
    )
    note(
        p,
        247,
        "费用与报价来源",
        "买万二、卖万七，另计原平方根冲击。股票及 ETF 多头融资年化 2%，ETF 空头 8%，假定能借券。股票用已核对的前复权 14:30 与收盘面板、TuShare 预热及成交额、CSMAR 限价或回推边界；ETF 使用项目分钟库、新浪、通达信及复权总回报。",
    )
    note(
        p,
        353,
        "错峰和条带",
        "报价日按本股有效收盘计数。固定错峰相位在建账时确定。固定带越界按说明回到 Delta 或带边。基础 WW 半宽为 (1.5 × 0.00045 × 归一化股价 × Gamma² / 300) 的立方根，越界只调到最近带边。周末指一周最后一个交易日。",
    )
    note(
        p,
        454,
        "ETF 目标和方向",
        "按 14:30 计划，以每日减慢策略的逐股持仓金额差乘起息前 60 日股票对 ETF 的 beta（限于 0.25–2）后求和，再乘覆盖比例。只做多将负目标设零，只做空反向处理。仅周末持有时平日目标为零；周末重设后持有则等下一周末再调整。",
    )
    p.para(
        30,
        567,
        "R22 中“续跌需卖”要求 14:30 较上次有效收盘的对数跌幅至少为起息前 60 日日波动，且前一次收盘也下跌并需卖出；双向加查同时接受对称上涨需买情形。R22 的残差自相关按起息前 60 日收益剔除合格名册等权市场收益后，以一日滞后相关升序排列。",
        892,
        12,
        19,
    )
    p.end()

    p.start(
        "guide",
        "规则目录和十组附录的查法",
        "R20、R21、R22 分别对应三次登记的研究菜单。下一部分列出 1,841 条操作说明，最后为十张可放大的逐组全表。",
    )
    note(
        p,
        142,
        "比较全部规则",
        "每组的全表按固定 ID 排序。绿色底纹为 13 年双过，赢家加粗。均值和尾均为净 PnL 的人民币万元，尾均先逐年取最差 5% 再按尾部本数加权。点击编号可前往对应操作说明。",
    )
    note(
        p,
        243,
        "R20 的相关性、替换和市场状态",
        "R20 的相关性通常按起息前 60 日与其余持仓合计收益的绝对相关排名。部分替换的其余仓位，随机 50/100 和高成交额用 LPR 双带，低成交额用周末 WW，高波动用周末 0.05 到边，低波动用周末回目标。工业用 Gamma 双带，信息技术用双袖各半，原材料用周三及周末 0.05，可选消费用周末 0.05。",
    )
    note(
        p,
        361,
        "R20 的宏观与 Gamma 标记",
        "市场承压为前一沪深 300 收盘低于 60 日均线或 20 日波动高于 60 日。LPR 宽松取一年期 LPR 下调后不足 90 日；EPU 用滞后两个月的月值。高 Gamma 的标记使用 20 号原阈值。更细的计算、期权结算及限制见 20 号口径和仓库的可执行设置。",
    )
    p.t(30, 492, "直接打开组合附录", 16, b=True, col=GREEN)
    for i, g in enumerate(GROUPS):
        x = 30 + (i % 5) * 178
        y = 529 + (i // 5) * 37
        p.t(x, y, GROUP_NAMES[g], 15, col=GREEN)
        p.link("g_" + g, x, y - 17, 150, 22)
    p.end()

    for stage, group in cat.groupby("stage", sort=True):
        for j in range(0, len(group), 60):
            sub = group.iloc[j : j + 60]
            key = terms_key(sub.iloc[0].sid)
            p.start(
                key,
                f"规则操作目录    {sub.iloc[0].sid} 至 {sub.iloc[-1].sid}",
                "列内从上往下阅读。说明中的 R 加三个数字指 R20 的同号设置。周末 ETF、残差选股及额外查带条件见交易口径。",
                size=(1740, 1550),
            )
            for i, row in enumerate(sub.itertuples(index=False)):
                x = 30 + (i // 30) * 850
                y = 132 + (i % 30) * 45.3
                p.t(x, y, row.sid, 12, b=True, col=GREEN)
                phrase = row.instruction
                end = p.para(x + 85, y, phrase, 742, 12, 14)
                if end > y + 43:
                    raise ValueError(("instruction overflow", row.sid, end - y))
                p.line(x, y + 31, x + 824, y + 31)
            p.end()
    for g, n in GROUPS.items():
        r = d.loc[g]
        p.start(
            "g_" + g,
            GROUP_NAMES[g] + "｜全库 1,841 项",
            f"每本 {n} 只，每只名义 300 万元。行内均值、尾均为万元；净增、节费为相对每日的 bp。绿底为 13 年双过，入选规则加粗。编号可点击放大查操作目录。",
            size=(2830, 5030),
        )
        p.t(
            30,
            142,
            f"入选  {r.winner}  {short(cat.loc[r.winner])}     |     原规则  {r.previous}  {short(cat.loc[r.previous])}     |     全期双过 {int(r.passing)} 项",
            18,
            b=True,
        )
        # Above the full grid, show the candidate and its predecessor on all issuance years.
        hd = [
            "起息年",
            "本数",
            "每日均值 万",
            "原均差 bp",
            "新均差 bp",
            "新减原 bp",
            "额外节费 bp",
            "每日尾均 万",
            "原尾差 bp",
            "新尾差 bp",
        ]
        lines = []
        for y in range(2013, 2026):
            ref = a.loc[g, BASE, y]
            new = a.loc[g, r.winner, y]
            prev = a.loc[g, r.previous, y]
            lines.append(
                [
                    y,
                    int(new.books),
                    bp(ref.mean_cny / 10000),
                    bp(prev.gain_bp),
                    bp(new.gain_bp),
                    bp(new.gain_bp - prev.gain_bp),
                    bp(new.saved_bp - prev.saved_bp),
                    bp(ref.tail_cny / 10000),
                    bp(prev.tail_gain_bp),
                    bp(new.tail_gain_bp),
                ]
            )
        table(p, 189, hd, lines, [31, 169, 322, 533, 735, 938, 1141, 1395, 1631, 1833], 22, 15)
        p.t(30, 518, "全库逐条结果    /    每日基准也占一行；跨轮重复项保留相应编号。", 16, b=True, col=GREEN)
        items = s.loc[g].sort_index()
        per_col = ceil(len(items) / 6)
        for i, (sid, row) in enumerate(items.iterrows()):
            col, offset = divmod(i, per_col)
            x = 30 + col * 464
            if offset == 0:
                for dx, h in zip(
                    [0, 79, 148, 231, 303, 374],
                    ["编号", "均值 万", "尾均 万", "净增 bp", "节费 bp", "双过年"],
                ):
                    p.t(x + dx, 549, h, 13, b=True)
            y = 575 + offset * 14.25
            if row.joint_years == 13:
                p.box(x - 3, y - 11.7, 445, 14, "#e0f1e9")
            vals = [
                sid,
                bp(row.mean_cny / 10000),
                bp(row.tail_cny / 10000),
                bp(row.gain_bp),
                bp(row.saved_bp),
                str(int(row.joint_years)),
            ]
            for dx, val in zip([0, 79, 148, 231, 303, 374], vals):
                p.t(x + dx, y, val, 11.4, b=(sid == r.winner))
            p.link(terms_key(sid), x - 1, y - 11, 73, 13)
        p.end()
    p.c.save()
    tmp.replace(target)


if __name__ == "__main__":
    main()
