"""Write the trader-facing report and its one foldout per portfolio."""

import numpy as np
import pandas as pd
from families22 import HERE, GRID, NAMES, SELECT, SPECS
from publish_tail import Report, table, GREEN, GREY

PDF = "22_cn_tail_frontier.pdf"
GROUP = {"r100": "随机 100", "C03": "工业 50"}
DIRECTIONS = {"full": "双向", "long": "只做多", "short": "只做空"}
GUARDS = {"base": "只在周末额外查带", "down": "周末及续跌需卖时查带", "both": "周末及同向涨跌时查带"}


def desc(rule):
    selection, n, h, etf = rule.split("-")
    who = {"all": "全部股票", "even": "按股票代码升序的偶数位股票"}.get(selection)
    if who is None:
        measure = "个股收益" if selection[:3] == "raw" else "剔除当期合格名册等权收益后的残差"
        who = f"本账按{measure}的一阶自相关从低到高选 {selection[3:]}%（向下取整）"
    overlay = "无 ETF" if etf == "none" else etf[:6] + " 周末" + DIRECTIONS[etf.split("_")[1]]
    return f"{who}每 {n} 个自身报价日错峰回到 Delta，{GUARDS[h]}，越界调到最近 WW 带边。其余股票每日回到 Delta。{overlay}。"


def short_select(s):
    return {"all": "全本", "even": "偶数位"}.get(s) or ("原始" if s.startswith("raw") else "残差") + s[3:] + "%"


def load(name):
    return pd.read_csv(HERE / (name + ".csv"))


def pct(x):
    return f"{x:.1%}"


def bp(x):
    return f"{x:+.2f}"


class Paper(Report):
    number = 22


def paragraph(p, y, heading, body):
    p.t(30, y, heading, 16, b=True, col=GREEN)
    return p.para(30, y + 25, body, 895, 14, 23)


def panel(p, x, y, w, h, rows, g):
    mx = max(rows.tail_gain_bp.max(), rows.gain_bp.max()) * 1.12
    p.t(x, y - 16, GROUP[g], 16, b=True)

    def xy(i, v):
        return x + 38 + i * (w - 45) / 12, y + h - h * v / mx

    for value in range(0, int(mx) + 1, 25):
        _, yy = xy(0, value)
        p.line(x + 34, yy, x + w, yy)
        p.t(x + 27, yy + 4, str(value), 10, right=True, col=GREY)
    for col, color in [("gain_bp", GREEN), ("tail_gain_bp", "#aa562e")]:
        points = [xy(i, v) for i, v in enumerate(rows[col])]
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            p.line(x1, y1, x2, y2, color, 1.65)
        for xx, yy in points:
            p.box(xx - 1.8, yy - 1.8, 3.6, 3.6, color)
    for i in (0, 4, 8, 12):
        xx, _ = xy(i, 0)
        p.t(xx - 10, y + h + 16, str(2013 + i), 10, col=GREY)


def main():
    d, a, s, l, c = [load(x) for x in ("decisions", "annual", "all_rules", "winning_legs", "counts")]
    c = c.set_index("group")
    picks = d.set_index(["group", "role"])
    links = pd.DataFrame(
        {"id": np.arange(1, len(NAMES) + 1), "rule": NAMES, "instruction": [desc(x) for x in NAMES]}
    )
    links.to_csv(HERE / "instructions.csv", index=False, lineterminator="\n")
    target = HERE.parents[1] / "deliverables" / PDF
    tmp = target.with_suffix(".new.pdf")
    p = Paper(tmp)
    p.c.setTitle("随机 100 与工业 50｜周末 ETF 方向与错峰选股")
    p.start(
        "summary",
        "随机 100 可以简化 ETF 操作，工业仍贴近尾部门槛",
        "2013–2025 起息   /   963 只深市名册   /   每组 77,000 本模拟一年期卖方账   /   当日 14:30 算 Delta，收盘成交",
    )
    p.t(30, 145, "两组候选的逐年均值和尾部均胜过每日对冲", 20, b=True)
    p.para(
        30,
        174,
        "每组预登记 672 种设置。在逐年双过者中，要求全期平均净增和最弱年尾差都高于 21 号，然后选平均净增最高的一条。随机 100 仅 1 条、工业 50 有 3 条同时改进。",
        896,
        14,
        22,
    )
    vals = []
    for g in GROUP:
        for role, tag in [("prior", "21 号"), ("joint", "本轮")]:
            r = picks.loc[g, role]
            vals.append(
                [
                    GROUP[g] + " · " + tag,
                    bp(r.gain_bp),
                    bp(r.saved_bp),
                    bp(r.holding_bp),
                    f"{r.min_tail_gain_bp:+.3f}",
                    f"{r.joint_months}/154",
                    pct(r.bootstrap_rate),
                ]
            )
    table(
        p,
        251,
        ["组合与规则", "均值净增 bp", "节费 bp", "持仓含融资 bp", "最弱尾差 bp", "逐月双过", "整月重抽"],
        vals,
        [32, 192, 335, 449, 604, 745, 854],
        32,
        13,
    )
    paragraph(
        p,
        441,
        "随机 100   /   保留原股票调仓，只去掉周末 ETF 空头",
        "一整本名义 3 亿元。平均比每日少亏 214.75 万元，其中节费 38.25 万元。与 21 号相比另省 1.05 bp，持仓含融资贡献少 0.35 bp，合计再改善 0.70 bp。最弱年尾部领先从 2.22 万元升至 10.55 万元。",
    )
    paragraph(
        p,
        549,
        "工业 50   /   平均改善更大，逐月表现却有退步",
        "一整本名义 1.5 亿元。平均比每日少亏 35.79 万元，其中节费 7.45 万元。最弱年尾部领先从 167 元升至 3,209 元。双过月份从 137 降至 133，整月重抽通过率 53.7%。",
    )
    p.end()

    p.start(
        "terms",
        "交易员怎样执行这两条规则",
        "股票的计划股数与 ETF 订单均使用收盘前可知的信息。下单单位为 100 股，到期清理余股。",
    )
    paragraph(
        p,
        140,
        "随机 100   /   每 15 个报价日错峰，周末 ETF 只做多",
        "每只股票在起息时分配固定相位，每 15 个自身有效报价日轮到一次，收盘把持股调到当日 14:30 的 Delta。若本周最后一个交易日没有轮到，才查 WW 带；持股在带内不动，越界只回到最近带边。",
    )
    paragraph(
        p,
        247,
        "工业 50   /   起息时选定 37 只慢调，其余 13 只每日调",
        "取起息前 60 个市场日，对每股收益剔除当月合格名册等权收益的线性影响。按剩余收益今天与前一天的相关系数从低到高排，同分按代码。前 37 只每 3 个自身报价日错峰，周末补查 WW；其他 13 只每日回到 Delta。名单保持到期。",
    )
    paragraph(
        p,
        368,
        "ETF 买卖   /   创业板 159915，覆盖股票计划仓差",
        "用每日规则计划持股市值减候选计划持股市值，逐股乘起息前 60 日对 ETF 的 beta（限 0.25–2）后加总。周末随机 100 取正目标，负目标归零；工业 50 覆盖正负两侧。非周末目标为零，按可成交日期执行。收盘个股阻单的结果不用于倒算同日 ETF 订单。",
    )
    paragraph(
        p,
        498,
        "风险与模型   /   条带只控制何时调股，不能锁住下一段的价格",
        "若股票持续下跌，延后减仓会放大损失；若急涨时持股偏少，也会落后每日。ETF 只能覆盖估算的共同风险。原费率买万二、卖万七，另加成交冲击；股票融资与 ETF 多头年化 2%，ETF 空头 8%，假定可借券。收盘价格与成交均为模拟。",
    )
    p.end()

    p.start(
        "legs",
        "少交易与多承担的仓位，各贡献多少？",
        "下表均为同一批账、同一每日基准。单位为每本 bp。纯股票与 ETF 净贡献按腿拆分，节费与持仓则按损益来源拆分。",
    )
    vals = []
    for g in GROUP:
        q = picks.loc[g, "joint"]
        z = l[(l.group == g) & (l.rule == q.rule)].sort_values("year")
        weights = a[(a.group == g) & (a.rule == q.rule)].sort_values("year").books
        vals.append(
            [
                GROUP[g],
                bp(q.gain_bp),
                bp(q.saved_bp),
                pct(q.saved_bp / q.gain_bp),
                bp(q.holding_bp),
                bp(np.average(z.stock_net_bp, weights=weights)),
                bp(np.average(z.etf_net_bp, weights=weights)),
            ]
        )
    table(
        p,
        151,
        ["组合", "均值净增", "节费", "节费占比", "持仓含融资", "纯股票净增", "ETF 额外净增"],
        vals,
        [32, 164, 303, 418, 545, 687, 817],
        33,
        13,
    )
    paragraph(
        p,
        316,
        "随机 100   /   为什么做多与做空要分开？",
        "同样的股票逐股调仓，不用 ETF 已有 +65.83 bp，最弱尾差 +1.57 bp。只买周末 ETF 后，平均另增 5.76 bp，最弱尾差升到 +3.52 bp。单留空头只达标 12 年。相对每日的大头来自持仓，去掉空头相对上一版的额外收益则全部可由净节费解释。",
    )
    paragraph(
        p,
        429,
        "工业 50   /   哪个部件对达标起作用？",
        "同样 37 只慢调股票，去掉 ETF 后平均仍高 20.68 bp，但最弱尾差为 −1.20 bp。换成原始收益排序，平均 +24.13 bp，最弱尾差 −0.54 bp。残差排序配双向 ETF 后才在该设置下双过。额外在连续下跌时查带，降为 10/13 年。",
    )
    p.para(
        30,
        566,
        "2017 年单看候选最差的相同 300 本，随机 100 比每日落后 2.71 bp，工业落后 1.16 bp。每日按自身最差账重排后，分别抬高差值 6.22 和 1.38 bp。通过年度约束仍容许部分相同账本上亏得更多。",
        895,
        14,
        23,
    )
    p.end()

    p.start(
        "year",
        "哪一年最吃力？两组都落在 2017 起息年",
        "折线为相对每日基准的改善，单位 bp。绿色为年度平均，棕色为两边各自最差 5% 账本的均值差。两图纵轴刻度不同。",
    )
    main_rows = {}
    for j, g in enumerate(GROUP):
        main_rows[g] = a[(a.group == g) & (a.rule == picks.loc[g, "joint"].rule)].set_index("year").sort_index()
        panel(p, 35 + j * 466, 150, 415, 120, main_rows[g], g)
    vals = []
    for y in range(2013, 2026):
        r, b = (main_rows[g].loc[y] for g in GROUP)
        vals.append(
            [
                y,
                int(r.books),
                bp(r.gain_bp),
                bp(r.tail_gain_bp),
                bp(r.saved_bp),
                bp(b.gain_bp),
                bp(b.tail_gain_bp),
                bp(b.saved_bp),
            ]
        )
    table(
        p,
        333,
        [
            "起息年",
            "每组账数",
            "随机 · 均值",
            "随机 · 尾差",
            "随机 · 节费",
            "工业 · 均值",
            "工业 · 尾差",
            "工业 · 节费",
        ],
        vals,
        [31, 119, 238, 356, 472, 592, 710, 823],
        20,
        12,
    )
    p.t(
        30,
        624,
        "每月 500 本。2016 年 1 月首日熔断，2025 年只有 1–11 月已结清，各为 5,500 本、尾部 275 本；其余年份为 6,000 本、尾部 300 本。",
        12,
        col=GREY,
    )
    p.end()

    p.start(
        "validation",
        "冻结规则后，把起息月整块重抽",
        "每个起息年单独有放回抽原月数，每个抽中的月带入整批 500 本；两种规则与每日使用相同抽样，重复 1,000 次。",
    )
    vals = []
    for g in GROUP:
        z = picks.loc[g, "joint"]
        vals.append(
            [
                GROUP[g],
                pct(z.bootstrap_rate),
                pct(z.paired_superior_rate),
                f"{z.joint_months}/154",
                int(z.mean_loss_months),
                int(z.tail_loss_months),
                f"{z.boot_low_bp:+.2f} 至 {z.boot_high_bp:+.2f}",
            ]
        )
    table(
        p,
        151,
        ["组合", "13 年双过", "均值及最弱尾差胜旧", "月双过", "均值输月", "尾部输月", "最弱尾差 5%–95% bp"],
        vals,
        [32, 148, 280, 472, 572, 669, 767],
        34,
        12,
    )
    paragraph(
        p,
        296,
        "在 2013–2019 年内选一次，再看 2021–2025",
        "2020 年隔开一年期合约。随机 100 的早期第一名就是本轮只做多规则，随后 5/5 年双过，平均 +71.83 bp。工业早期第一名选相同 37 只、ETF 只做多，随后也 5/5，平均 +26.63 bp。双向工业候选在全期均值上仅比只做多高 0.0074 bp。",
    )
    paragraph(
        p,
        407,
        "逐月有得有失，年度平均也可能仍是亏损",
        "随机 100 救回 2017-05、2017-12 两个双过月份，没有新增失守；最差起息月 2018-01 尾差 −52.16 bp。工业救回 2 个月但新增 6 个失守，最差 2023-07 尾差 −55.94 bp。候选全期平均净 P&L 仍为负，随机每本 −190.49 万元、工业 −207.14 万元。",
    )
    paragraph(
        p,
        528,
        "证据边界与可复核输入",
        "股票与 ETF 盘中/收盘面板沿用 20 号，含前复权行情、TuShare 预热、CSMAR 限价及 ETF 分钟归档/新浪/通达信。固定现存名册和行业存在事后偏差，历史年份已反复用于研究。重抽不重新选规则，相邻起息月仍共享行情，不能作实盘胜率。两组 2017 年各 6,000 本已用第二套现金账算法重放。",
    )
    p.end()

    p.start(
        "menu",
        "怎样查附录中的 672 条规则",
        "每组一张可放大的矢量表。行决定股票腿，列决定 ETF 腿，行列交点给出完整设置与该组结果。",
    )
    paragraph(
        p,
        143,
        "第一步   /   每本哪些股票慢调",
        "全本指所有持仓；偶数位指按代码从小到大编号后取第 2、4、6…只。原始或残差 25%、50%、75% 指按起息前 60 日一阶自相关从低到高选，股数向下取整。残差按合格名册等权收益回归计算。其他股票每日调仓。",
    )
    paragraph(
        p,
        251,
        "第二步   /   什么时候查带，调到哪里",
        "周期为 3、7、15、20 个本股报价日。轮到时全调至 Delta，定期阻单在下一个能执行的报价日按新 Delta 重试。其余周末查 WW 带。带宽为 (1.5 × 0.00045 × 归一化股价 × Gamma² / 300) 的立方根，按当日 14:30 重算，越界调到最近带边。",
    )
    paragraph(
        p,
        370,
        "第三步   /   除周末外是否提前查带",
        "无指只在周末加查。跌指 14:30 相对前次有效收盘的对数跌幅达到起息前 60 日日波动、前次收盘也下跌且仓位偏多。双指同时考虑对称的上涨且仓位偏少情形。必须在账内已有两次收盘；提前检查只调至带边。",
    )
    paragraph(
        p,
        482,
        "第四步   /   ETF 工具与方向",
        "无覆盖、创业板 159915 或沪深 300（510300）。只多将负目标置零，只空将正目标置零，双向接受两种符号。基金只覆盖周末，平日目标为零。附录每个单元格对应独立设置；操作指令、逐年金额和通过明细也可按 ID 在仓库目录查询。",
    )
    p.end()

    for g in GROUP:
        z = picks.loc[g, "joint"]
        p.start(
            "g_" + g,
            GROUP[g] + "｜全部 672 条规则",
            "每行 7 个完整设置，由左到右对应连续 ID。绿底表示 13 年双过。每格依次为平均净 P&L（万元） / 尾均（万元） / 节费（bp） / 双过年数。",
            size=(1960, 2170),
        )
        p.t(
            30,
            136,
            f"每日基准：每本均值 {z.daily_mean_cny / 1e4:,.2f} 万元，尾均 {z.daily_tail_cny / 1e4:,.2f} 万元。  均值按账数加权，尾均按各年最差 5% 本数加权。  达标 {c.loc[g, 'pass13']} 条；本轮入选 ID {z.idx + 1}。",
            16,
            b=True,
        )
        group_rows = s[s.group == g].set_index("rule")
        heads = [
            "不用 ETF",
            "创业板 · 双向",
            "创业板 · 只多",
            "创业板 · 只空",
            "沪深 300 · 双向",
            "沪深 300 · 只多",
            "沪深 300 · 只空",
        ]
        step = 238
        p.box(28, 161, 1900, 33)
        p.t(32, 183, "ID 段 / 慢组 / 周期 / 加查", 15, b=True)
        for j, label in enumerate(heads):
            p.t(277 + j * step, 183, label, 15, b=True)
        for i in range(len(SELECT) * len(SPECS)):
            y = 216 + i * 19.7
            sel, (n, h), _ = GRID[i * 7]
            if i % 12 == 0:
                p.line(30, y - 14, 1927, y - 14, GREEN)
            header = (
                f"{i * 7 + 1}–{i * 7 + 7}   {short_select(sel)}   {n} 日   "
                + {"base": "无", "down": "跌", "both": "双"}[h]
            )
            p.t(31, y, header, 13)
            for j in range(7):
                q = group_rows.loc[NAMES[i * 7 + j]]
                x = 274 + j * step
                if q.joint_years == 13:
                    p.box(x, y - 14, 231, 18, "#d9eee6")
                p.t(
                    x + 3,
                    y,
                    f"{q.mean_cny / 10000:+.2f} / {q.tail_cny / 10000:+.2f} / {q.saved_bp:+.2f} / {q.joint_years}",
                    13,
                    b=(i * 7 + j == z.idx),
                )
        p.end()
    p.c.save()
    tmp.replace(target)


if __name__ == "__main__":
    main()
