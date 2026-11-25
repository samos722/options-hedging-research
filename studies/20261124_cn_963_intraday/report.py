"""Publish the 14:30 study, with ten portfolio appendices and machine-readable full rankings."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from market_sources import HERE, ROOT
from cohorts import GROUPS, NAMES
from book_cash import INCUMBENT

FILE = "20_cn_963_intraday.pdf"
PAGE = (1000, 690)
PAPER = "#ffffff"
TEXT = "#142a39"
MUTED = "#496575"
TEAL = "#006958"
RUST = "#a44527"
LINE = "#cddadf"
PALE = "#edf4f4"
FAMES = {"ETF159915 叠加": "创业板 ETF 叠加", "ETF510300 叠加": "沪深 300 ETF 叠加"}


def label(rule):
    singles = {
        "ETF159915_every10_weekend": "股票每 10 日错峰，周末叠加创业板 ETF",
        "daily": "维持每日对冲",
        "buy03sell08": "周末买带 0.03／卖带 0.08",
        "buy04sell10": "周末买带 0.04／卖带 0.10",
        "buy02sell10": "周末买带 0.02／卖带 0.10",
        "week00": "周末调回 Delta",
        "week05": "周末 0.05 带",
        "week05_idio": "按市场因子调 Delta，周末重设锚点",
        "wedfri05": "周三及周末查 0.05 带",
        "ww300": "周末 WW 带",
        "week05_edge": "周末 0.05 带调至带边",
        "policy_band": "LPR 双条带",
        "gamma_band": "Gamma 双条带",
        "split_A50": "两套逐股条带各占一半",
        "branch_WW_week_x2": "周末两倍分支 WW 带",
        "friday_retry_delta": "周五涨停受阻，下次补至 Delta",
        "friday_retry_edge": "周五涨停受阻，下次补至 WW 带边",
        "branch_final": "错峰、周末带及组合风险触发",
        "branch_g025": "周末组合风险触发",
        "E20": "20 日错峰及组合风险触发",
        "risk_rank": "按 Delta 风险排序调仓",
        "net_edge": "组合净敞口触发",
        "sector_edge": "行业净敞口触发",
        "liquid_edge": "组合净敞口触发，低成本股优先",
        "drawdown_ww": "回撤触发每日对冲",
        "cum_gamma": "累计 Gamma 触发",
    }
    if rule in singles:
        return singles[rule]
    m = re.fullmatch(r"(wed_week|band_week|week_bi)_(\d+)_(low|high|spread)", rule)
    if m:
        pair, f, kind = m.groups()
        term = {"low": "低相关", "high": "高相关", "spread": "按代码均匀选"}[kind]
        return {
            "wed_week": f"{term} {f}% 加周三检查",
            "band_week": f"{term} {f}% 每日查 0.02 带",
            "week_bi": f"{term} {f}% 每周查，其余隔周",
        }[pair]
    m = re.fullmatch(r"replace_(\d+)_(high|low|spread)", rule)
    if m:
        return {"high": "高相关", "low": "低相关", "spread": "按代码均匀选"}[
            m[2]
        ] + f" {m[1]}% 改用非对称周末带"
    return rule


def explanation(key, g):
    if key == "net_edge":
        return [
            "先按周末 WW 条带计算逐股计划持仓。以起息前 60 日的组合 beta 折算剩余 Delta 风险，再加总到全本。",
            "若净敞口超过组合名义的 1.5%，按同方向个股的风险贡献补调，目标降至 0.75%。最弱年尾差仅 0.22 bp。",
        ]
    if key == "ETF159915_every10_weekend":
        return [
            "股票按各自相位每 10 个报价日调回 Delta。周末用创业板 ETF 调节组合的 beta 敞口，之后首个非周末交易日将 ETF 目标置零。",
            "ETF 可买入也可卖空。其承担的指数风险、融资、费税和冲击全部计入。第 2 页另列只改动 ETF 一条腿的对照。",
        ]
    if key.startswith("wed_week_"):
        idx = key.split("_")
        return [
            f"起息时选定 {idx[2]}% 的股票，周三和每周末检查；其余股票只在每周末检查。两组均在 Delta 偏离超过 0.05 时调回当日目标。",
            "高、低相关按起息前 60 个市场日个股与其余持仓合计收益的绝对相关排序；均匀分组按股票代码选，整本存续期固定分组。",
        ]
    if key.startswith("replace_"):
        count = GROUPS[g] * int(key.split("_")[1]) // 100
        return [
            f"起息时选定 {count} 只股票。这部分在周末买入缺口超过 0.03 或卖出缺口超过 0.08 时调回当日 Delta。",
            f"其余股票沿用该组的固定参照规则（{label(INCUMBENT[g])}）。相关性使用起息前 60 个市场日，与其余持仓的绝对相关。",
        ]
    if key.startswith("friday_retry"):
        return [
            "原规则是周末两倍分支 WW 带。周五普通买单若在收盘涨停受阻，就在之后有盘中信号的交易日重算订单。",
            "带边版本只补至当日 WW 下界，回带内撤销补买。全 Delta 版本补至当日目标；收盘涨停继续等待。",
        ]
    if key == "week05_idio":
        return [
            "以起息前 60 日收益估计个股对股票池的 beta。每日用 14:30 价格分出市场与个股成分，按市场成分推算调仓目标。",
            "每周末若当前 Delta 与持仓相差超过 0.05，按完整 Delta 调仓。完整委托成交后更新个股和市场价格的比较起点。",
        ]
    return [
        "固定参数用于全部起息年。规则标识可在逐规则排名及年度表中定位相应现金账。",
        "下表展示相对每日的净差，尾差使用各自整账盈亏最差的 5%。",
    ]


def draw(w, a, s, st, old):
    for alias, name in [("Han", "Deng.ttf"), ("HB", "Dengb.ttf")]:
        pdfmetrics.registerFont(TTFont(alias, str(Path("C:/Windows/Fonts") / name)))
    c = Canvas(str(ROOT / "deliverables" / FILE), pagesize=PAGE, invariant=True)
    c.setTitle("20 · 963 只深市标的盘中 Delta 对冲复测")
    W, H = PAGE

    def box(x, y, ww, hh, col):
        c.setFillColor(HexColor(col))
        c.rect(x, H - y - hh, ww, hh, stroke=0, fill=1)

    def text(x, y, v, size=13, bold=False, color=TEXT, align="left", maxw=None):
        v = str(v)
        font = "HB" if bold else "Han"
        if maxw:
            size = min(size, maxw * size / max(0.01, pdfmetrics.stringWidth(v, font, size)))
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        (c.drawRightString if align == "right" else c.drawString)(x, H - y, v)

    pg = 0

    def begin(title, sub):
        nonlocal pg
        pg += 1
        box(0, 0, W, 5, TEAL)
        text(35, 41, title, 25, True)
        text(35, 67, sub, 12, color=MUTED)
        box(35, 82, 930, 1, LINE)

    def end():
        box(35, 652, 930, 1, LINE)
        text(35, 674, "963 只深市名册   ·   模拟卖出一年期个股看涨期权   ·   2013–2025 起息", 10, color=MUTED)
        text(965, 674, f"{pg} / 13", 10, color=MUTED, align="right")
        c.showPage()

    def head(x, y, v, size=15):
        text(x, y, v, size, True, color=TEAL)

    def num(x, y, v, size=13):
        text(x, y, f"{v:+.2f}", size, color=RUST if v < 0 else TEXT, align="right")

    passed = w.passing.gt(0).sum()
    count = int(w.etf_passing.sum())
    begin(
        "14:30 算 Delta，收盘成交后，哪些规则仍然达标？",
        "每组按全期平均净 P&L 排名。入选须在 13 个起息年逐年守住均值和尾部。",
    )
    head(35, 116, f"十组中 {passed} 组找到替代规则")
    text(
        35,
        140,
        f"每组 77,000 本，545 个设置含每日基准。两只 ETF 的 192 个叠加设置一起排名，十组合计 {count} 个 ETF 搭配通过。",
        13,
    )
    headers = [
        (37, "组合"),
        (142, "入选规则"),
        (488, "通过数"),
        (582, "平均净增"),
        (664, "节费"),
        (763, "持仓含融资"),
        (851, "节费占比"),
        (958, "最弱年尾差"),
    ]
    box(35, 160, 930, 30, PALE)
    for x, v in headers:
        text(x, 180, v, 12, True, align="right" if x >= 488 else "left")
    for i, g in enumerate(GROUPS):
        r = w.loc[g]
        y = 215 + i * 32
        if i % 2:
            box(35, y - 20, 930, 30, "#f6f8f8")
        text(37, y, NAMES[g], 14, True)
        text(142, y, label(r.rule), 13, maxw=275)
        text(488, y, int(r.passing), 13, align="right")
        for x, k in [(582, "gain_bp"), (664, "saved_bp"), (763, "holding_bp"), (958, "worst_tail_bp")]:
            num(x, y, r[k])
        text(851, y, f"{r.saved_share_pct:.1f}%" if r.passing else "—", 13, align="right")
    text(
        35,
        548,
        "表中差额均为每本名义本金的 bp。50 股本名义 1.5 亿元，1 bp = 1.5 万元；100 股本名义 3 亿元，1 bp = 3 万元。",
        13,
    )
    text(
        35,
        575,
        "净改善 = 费税和市场冲击的节省 + 股票及 ETF 持仓损益差（含融资）。按每日执行的组，其差额自然为零。",
        13,
    )
    text(
        35,
        606,
        "低波动和可选消费最弱年尾差不足 0.4 bp。整月重抽后，13 年仍全过的比例分别为 27.1% 和 13.6%。",
        13,
        True,
    )
    end()
    begin(
        "ETF 和逐股规则在同一批账上比较",
        "创业板 ETF 159915 与沪深 300 ETF 510300 各有 96 个设置，覆盖全部有效起息月。",
    )
    head(35, 116, "各组最接近年度要求的 ETF 设置")
    text(35, 141, "先比双过年数，再比全期均值。以下列出各组 ETF 第一名，未过 13 年的设置保留作诊断。", 13)
    cols = [
        (38, "组合"),
        (170, "ETF 及设置"),
        (552, "双过年数"),
        (670, "平均净增"),
        (758, "节费"),
        (866, "最弱年均值差"),
        (958, "最弱年尾差"),
    ]
    box(35, 158, 930, 28, PALE)
    for x, v in cols:
        text(x, 177, v, 12, True, align="right" if x >= 550 else "left")
    for i, g in enumerate(GROUPS):
        r = w.loc[g]
        y = 210 + i * 29
        text(38, y, NAMES[g], 13, True)
        text(170, y, r.etf_rule, 12)
        text(552, y, f"{int(r.etf_joint_years)}/13", 13, align="right")
        for x, k in [(670, "gain_bp"), (758, "saved_bp"), (866, "worst_mean_bp"), (958, "worst_tail_bp")]:
            num(x, y, r["etf_" + k])
    head(35, 526, "ETF 实际对冲哪部分风险？")
    text(
        35,
        551,
        "逐股慢规则先产生可在 14:30 看到的委托。用它与逐股每日对冲的计划持仓差、当时股价及起息前 60 日的 ETF beta，估算 ETF 目标。",
        12,
    )
    text(
        35,
        575,
        "ETF 订单按当时可得的基金报价换算为 100 份整手；分钟档案缺报价时用拆分调整的前收盘价定数量，统一在收盘记成交。",
        12,
    )
    text(
        35,
        599,
        "买卖均计原费用和冲击。多头融资按年化 2%，空头按原年化 8% 并假定可借券。ETF 只能覆盖与指数共同变化的部分。",
        12,
    )
    detail = pd.read_csv(HERE / "etf_attribution.csv")
    calibrated = detail[detail.rule.eq("ETF159915_every10_weekend")]
    extra = np.average(calibrated.net_vs_stock_bp, weights=calibrated.books)
    extra_cost = np.average(calibrated.cost_vs_stock_bp, weights=calibrated.books)
    text(
        35,
        623,
        f"高波动组单独加入周末创业板 ETF，相对同批只做每 10 日股票对冲每本再增 {extra:+.2f} bp，增加交易成本 {extra_cost:.2f} bp。",
        12,
        True,
    )
    end()
    begin("怎样理解这次复测", "时钟、尾部、费用与原规则的可比范围")
    sections = [
        (
            "同一天生成信号和成交",
            [
                "股票均以当日 14:30 前复权价算 Delta，买卖按当日收盘价。每天对冲与全部候选共享报价、抽样、定价、整手和限价限制。",
                "起息当日 14:30 定一年期平值执行价和模型权利金，每份名义 300 万元。周年日或之后首个有效收盘定赔付，跌停未卖出可延后清仓。",
            ],
        ),
        (
            "年度门槛",
            [
                "每组按月固定抽 500 本，每本不重复选股。2013–2025 共 155 个计划起息月，2016 年 1 月首日提前熔断，没有 14:30 报价。",
                "2016 和 2025 各 5,500 本，尾部取 275 本；其他年各 6,000 本，取 300 本。均值差至少为零，双方各自最差 5% 的整账均值差须严格大于零。",
            ],
        ),
        (
            "交易成本和 P&L 归因",
            [
                "逐股买入万二、卖出万七，另按原平方根模型计冲击，输入为交易金额、事前波动率和成交额。盘中缺价不发常规委托。",
                "同本的期权权利金和赔付相同，组合间净 P&L 差可完全拆为持仓含融资差与节费。模拟以整手收盘成交，无法观测收盘队列中的真实成交量。",
            ],
        ),
        (
            "十个组合和历史解释",
            [
                "名册固定于当前 963 只；四个国证行业按 2026-11-24 固定归属。设 250 个报价日波动预热，十类有效起息月全部能抽足。",
                "行业标签、名册和同样本选规则均限制历史推断。档案中 13.49% 的配对股票日存在不同来源的同标签价差，分钟标签无法保证逐秒成交时钟。",
            ],
        ),
        (
            "读各组合附录",
            [
                "每页左侧给出一条规则 13 年对每日的均值差、尾差与节费；右侧各规则类别先按通过年数、再按平均 P&L 选代表。",
                "整月重抽在每年内有放回抽起息月，保留每月 500 本，双方重新计算尾部。1,000 次复核固定赢家；一年期合约重叠，结果仅用于检查样本敏感性。",
            ],
        ),
    ]
    for j, (h, lines) in enumerate(sections):
        y = 115 + 103 * j
        head(35, y, h)
        text(35, y + 24, lines[0], 12, maxw=925)
        text(35, y + 47, lines[1], 12, maxw=925)
    end()
    for g, n in GROUPS.items():
        r = w.loc[g]
        b = st.loc[g]
        key = b.rule
        valid = bool(r.passing)
        grp = s[s.group.eq(g)]
        v = a[a.group.eq(g) & a.rule.eq(key)].sort_values("year")
        yrow = grp[grp.rule.eq(key)].iloc[0]
        begin(
            f"{NAMES[g]}  ·  {n} 只／本",
            f"年度双过 {int(r.passing)} 个设置，其中 ETF {int(r.etf_passing)} 个。"
            + ("本页展示样本内均值第一名。" if valid else "维持每日。本页展示最接近门槛的替代设置。"),
        )
        head(35, 114, label(key))
        text(965, 114, key, 12, color=MUTED, align="right")
        for i, l in enumerate(explanation(key, g)):
            text(35, 138 + i * 19, l, 12, maxw=930)
        head(35, 199, "每个起息年相对每日的差额（bp）")
        head(505, 199, "各类规则中的代表")
        box(35, 211, 430, 24, PALE)
        box(505, 211, 460, 24, PALE)
        for x, t in [(39, "起息年"), (188, "均值差"), (291, "尾差"), (390, "尾差方向"), (452, "节费")]:
            text(x, 228, t, 11, True, align="right" if x > 40 else "left")
        for x, t in [(509, "类别"), (731, "双过年"), (842, "均值差"), (955, "最弱年尾差")]:
            text(x, 228, t, 11, True, align="right" if x > 509 else "left")
        for i, yr in enumerate(v.itertuples()):
            y = 255 + i * 23
            if i % 2:
                box(35, y - 16, 430, 23, "#f4f7f7")
            text(39, y, int(yr.year), 12)
            for x, k in [(188, "gain_bp"), (291, "tail_gain_bp"), (452, "saved_bp")]:
                num(x, y, getattr(yr, k), 12)
            length = 43 * yr.tail_gain_bp / max(1.0, v.tail_gain_bp.abs().max())
            box(350 + min(length, 0), y - 9, max(abs(length), 0.4), 6, TEAL if length > 0 else RUST)
            box(350, y - 12, 0.65, 12, MUTED)
        for i, (_, u) in enumerate(grp.groupby("family", sort=False).first().reset_index().iterrows()):
            y = 255 + i * 25
            text(509, y, FAMES.get(u.family, u.family), 12, maxw=155)
            text(731, y, "基准" if u.rule == "daily" else f"{int(u.joint_years)}/13", 12, align="right")
            num(842, y, u.gain_bp, 12)
            num(955, y, u.worst_tail_bp, 12)
        text(505, 540, f"固定此规则后，逐月双过 {int(b.joint_months)}/154。", 13, True)
        text(505, 563, f"整月重抽后，13 年仍全过的比例为 {b.all13_rate:.1%}。", 13)
        text(
            35,
            582,
            f"全期每本净差 {yrow.gain_bp:+.2f} bp，其中节费 {yrow.saved_bp:+.2f} bp（费税 {yrow.linear_saved_bp:+.2f}，冲击 {yrow.impact_saved_bp:+.2f}），持仓含融资 {yrow.holding_bp:+.2f} bp。",
            13,
            True,
        )
        if g in old.index:
            past = old.loc[g, "pnl_rule"]
            row = grp[grp.rule.eq(past)].iloc[0]
            text(
                35,
                610,
                f"同名组旧 P&L 第一名 {past} 在新账本双过 {int(row.joint_years)}/13 年，平均净差 {row.gain_bp:+.2f} bp。",
                12,
            )
        else:
            text(35, 610, "本组按新国证一级行业抽样，与旧单行业组合的成分范围不同。", 12)
        end()
    c.save()


def write_results(w, s, st, old):
    lines = [
        "# 20 · 963 只深市标的的盘中 Delta 对冲",
        "",
        f"十类组合中，{int((w.passing > 0).sum())} 类有固定设置在 2013–2025 每个起息年同时守住整账均值和尾部。每组测试 545 个设置，含每日基准、350 个旧逐股替代设置、两种周五涨停补买和 192 个 ETF 叠加。共有 {int(w.etf_passing.sum())} 个 ETF 与组合搭配满足双约束。按全期每本平均净 P&L 选第一名。样本内选优涉及多重比较。[报告及十类附录](../../deliverables/20_cn_963_intraday.pdf) · [原登记](protocol.md)",
        "",
        "| 组合 | 通过数 | 净 P&L 第一名 | 平均净增 bp | 节费 bp | 持仓含融资 bp | 最弱年尾差 bp | 整月重抽仍全过 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for g in GROUPS:
        r = w.loc[g]
        boot = f"{st.loc[g, 'all13_rate']:.1%}" if r.passing else "—"
        lines.append(
            f"| {NAMES[g]} | {int(r.passing)} | {label(r.rule)} | {r.gain_bp:+.2f} | {r.saved_bp:+.2f} | {r.holding_bp:+.2f} | {r.worst_tail_bp:+.2f} | {boot} |"
        )
    lines += [
        "",
        "[全部通过的规则](passing.csv) · [全部 5,450 个设置与组合的排名](all_rules.csv) · [逐年双方绝对均值、尾部和归因](annual.csv) · [附录中各类别的代表规则](family_leaders.csv) · [每组选择及最接近的 ETF](decisions.csv) · [逐月差额](winner_months.csv) · [整月重抽](stability.csv)",
        "",
        "## 高波动组合的 ETF 贡献",
        "",
        "创业板 ETF 只在每周末补充股票敞口，非周末目标为零。相对同一股票每 10 日错峰方案，加 ETF 平均再增 75.96 bp，已经扣除新增交易成本 15.55 bp。纯股票方案相对每日为 +50.35 bp、8/13 年双过；带 ETF 为 +126.32 bp、13/13 年双过。基金股数若全部用前收盘价换算，仍为 13/13，最弱年尾差 +7.19 bp。该差额包括 ETF 方向风险与融资。卖空按原假设年化 8% 且可借到券。[相同股票腿的逐年对照](etf_attribution.csv)",
        "",
        "## 规则、来源与可比范围",
        "",
        "每月首个交易日起息，组内无放回，按月独立抽 500 本。2016-01-04 提前熔断，当月为零本。2016 和 2025 各计 5,500 本、尾部 275 本，其余起息年 6,000 本、尾部 300 本。154 个有效月，每组 77,000 本。按本数加权全期均值。年度门槛是均值至少持平每日、双方分别排序后各自尾均严格胜出；每日自身尾差为零。",
        "",
        "名册 963 只，其中 953 只至少入选一次。10 只在这段起息期内尚未上市或历史长度等条件不足。四个国证一级行业按 2026-11-24 固定归属；信息技术等四组与老行业并非同一批成分。股票名单具有事后存续偏差。全期按规则设置计数，参数或实现相同的历史别名也各占一个设置。[逐月候选数量](sample.csv) · [未入选的 10 只](unused_stocks.csv) · [组合定义](../20261124_cn_cni_monthly/results.md)",
        "",
        "每份名义 300 万元的一年期模型 ATM 看涨期权，在起息当日 14:30 定执行价与权利金。股票和每日基准均按当日 14:30 估 Delta、按收盘记账。普通订单缺盘中信号则不发，涨跌停照方向拒单，股票 100 股整手、余股清仓。周年日后首个有效收盘固定赔付，遇跌停延后卖股；持股逐个有效报价区间扣原 2%/252 融资。每本净差等于费税、冲击节省与持仓含融资差之和。交易价、冲击和可成交数量均为模拟。",
        "",
        "波动用截至前一报价日的 20/60/120/250 日对数收益标准差按 15/25/30/30% 加权。成交额用截至前日 20 个报价日均值，冲击模型设成交额下限 100 万元。原费率买万二、卖万七；每笔冲击按交易金额 × 0.2 × 日波动率 × 平方根参与率 × 小额衰减系数。高低成交额、60 日波动各取起息可用池的上下三分之一。",
        "",
        "本轮逐股采用项目核对的前复权 14:30 与收盘面板；同日同股各来源标签可能对应不同成交时刻，有 360,602 个配对股票日跨源至少差一分。预热行情、成交额与风险警示名称取固定 TuShare 归档。涨跌停优先采用本地 CSMAR 实际边界，缺失时用前收、板块及当日风险警示状态按分取整推算；特殊复牌等日期可能有误差。宏观规则沿用当时可见的沪深 300 收盘、LPR、滞后月度 EPU。[盘中数据核对](../20261124_cn_1430_data/results.md) · [输入校验值](inputs.sha256.json) · [深交所 2026 年主板风险警示调整](https://www.szse.cn/lawrules/service/member/t20260630_621404.html)",
        "",
        "ETF 用原项目腾讯日线等复核档案和固定的分钟档案；缺盘中报价时按拆分调整的前收盘价定手数。逐股预期持仓差使用 14:30 已定的委托，收盘涨跌停结果不反馈到当日 ETF 订单。在此前 60 个市场日估算股票对该 ETF 的 beta，原模型截于 0.25–2。完整期的基金为 159915 和 510300，510500、159845、159939 起始期不足。基金按复权总回报记账。ETF 校验另用独立逐日算法复算了 48 本设置样例。[逐年基金定单报价覆盖](fund_coverage.csv) · [现金账核对](checks.json)",
        "",
        "旧规则中的 replace 使用 0.03 买带、0.08 卖带替换部分整股合约。高低成交额等六组沿用原参照。新行业沿用可比方法模板，工业为 Gamma 双带、信息技术为条带各半、原材料为周三及周末、可选消费为周末 0.05 带。高相关指起息前 60 个市场日与其余持仓合计收益的绝对相关排名。替换股数为总股数乘设定比例后向下取整。",
        "",
        "每年内整月有放回重抽 1,000 次，保持月内 500 本及策略与每日配对；每次重新排序计算各年尾部。冻结赢家后计算敏感性，未进行新的样本外测试。对无合格替代的组，月表用最接近的非每日规则，并在重抽表标为未入选。",
        "",
        "## 复算",
        "",
        "使用仓库 Python 环境，在本目录依次运行以下脚本。原始数据和逐本缓存留在桌面项目，Git 保存研究脚本、汇总、核验记录和 PDF。",
        "",
        "```text",
        "market_sources.py",
        "panel.py",
        "fund_inputs.py",
        "cache_paths.py",
        "book_cash.py",
        "book_risk_cash.py",
        "etf_replay.py",
        "retry_cash.py",
        "score_intraday.py",
        "etf_attribution.py",
        "stability.py",
        "verify.py --inputs",
        "verify.py",
        "provenance.py",
        "report.py",
        "```",
    ]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    w = pd.read_csv(HERE / "decisions.csv").set_index("group")
    s = pd.read_csv(HERE / "all_rules.csv")
    a = pd.read_csv(HERE / "annual.csv")
    st = pd.read_csv(HERE / "stability.csv").set_index("group")
    old = pd.read_csv(HERE.parent / "20261124_cn_monthly_gates/decisions.csv").set_index("group")
    draw(w, a, s, st, old)
    write_results(w, s, st, old)


if __name__ == "__main__":
    main()
