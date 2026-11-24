"""Build the Chinese decision report and one complete comparison page per portfolio."""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
path = HERE.parent / "20261123_cn_portfolio_rotation/publish.py"
spec = importlib.util.spec_from_file_location("previous_labels", path)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
LABEL = old.LABELS
RULE = {
    **old.RULE,
    "net_edge": "整本净额",
    "sector_edge": "行业净额",
    "liquid_edge": "低成本优先",
    "drawdown_ww": "回撤切换",
}
SIZE = landscape(A4)
INK = "#182E36"
TEAL = "#006A67"
MUTED = "#425E66"


def fmt(v, places=1):
    return "—" if pd.isna(v) else f"{v:,.{places}f}"


def tables():
    d = pd.read_csv(HERE / "decision_table.csv")
    annual = pd.read_csv(HERE / "annual.csv")
    rankings = pd.read_csv(HERE / "ranking.csv")
    aggregates = []
    for (g, r), a in annual.groupby(["group", "rule"], sort=False):
        aggregates.append(
            {
                "group": g,
                "rule": r,
                "mean_w": (a.mean_cny * a.books).sum()
                / a.books.sum()
                / (a.names.iloc[0] * 300),
                "tail_w": (a.tail_cny * a.tail_books).sum()
                / a.tail_books.sum()
                / (a.names.iloc[0] * 300),
            }
        )
    paired = pd.read_csv(HERE / "paired_tail.csv")
    passed = (
        paired.groupby(["group", "rule"]).within_budget.sum().rename("paired_passed")
    )
    rankings = rankings.merge(
        passed.reset_index(), on=["group", "rule"], validate="one_to_one"
    )
    d = d.merge(passed.reset_index(), on=["group", "rule"], validate="one_to_one")
    plain = rankings[rankings.rule == "week05"].set_index("group").gain_bp
    d["over_plain_band_bp"] = d.gain_bp - d.group.map(plain)
    return (
        d,
        rankings.merge(
            pd.DataFrame(aggregates), on=["group", "rule"], validate="one_to_one"
        ),
        paired,
    )


def segments_passed(rule, count):
    return "—" if rule == "daily" else f"{int(count)}/4"


class Report:
    def __init__(self, font, bold):
        pdfmetrics.registerFont(TTFont("Han", str(font)))
        pdfmetrics.registerFont(TTFont("HanBold", str(bold)))
        self.c = Canvas(
            str(ROOT / "deliverables/04_cn_annual_portfolios.pdf"),
            pagesize=SIZE,
            invariant=1,
        )
        self.c.setTitle("A 股卖出看涨期权组合 · 逐类对冲与交易成本归因")
        self.page = 0

    def text(self, x, y, s, size=10, color=INK, bold=False, right=False):
        c = self.c
        c.setFont("HanBold" if bold else "Han", size)
        c.setFillColor(HexColor(color))
        (c.drawRightString if right else c.drawString)(x, y, str(s))

    def line(self, y, s):
        assert pdfmetrics.stringWidth(s, "Han", 10) < 768, s
        self.text(39, y, s, 10)

    def begin(self, title, subtitle):
        self.page += 1
        self.text(34, 546, title, 22, bold=True)
        self.text(35, 521, subtitle, 10, MUTED)
        self.c.setStrokeColor(HexColor("#A3BAB8"))
        self.c.line(34, 505, 807, 505)

    def table(self, head, rows, widths, step=25, spacing=10, flags=None, left=1):
        edges = [34.0]
        for width in widths:
            edges.append(edges[-1] + width)
        assert edges[-1] <= 809
        y = 482
        for j, title in enumerate(head):
            self.text(
                edges[j] + 5 if j < left else edges[j + 1] - 5,
                y,
                title,
                9,
                MUTED,
                True,
                j >= left,
            )
        self.c.setStrokeColor(HexColor("#9AB4B2"))
        self.c.line(34, y - 7, edges[-1], y - 7)
        for i, row in enumerate(rows):
            y -= step
            flag = flags[i] if flags else ""
            if flag or i % 2 == 1:
                color = {"winner": "#D6EFEB", "baseline": "#E9EDF0"}.get(
                    flag, "#F3F6F6"
                )
                self.c.setFillColor(HexColor(color))
                self.c.rect(34, y - 4, edges[-1] - 34, step, fill=1, stroke=0)
            for j, s in enumerate(row):
                name = "HanBold" if flag == "winner" else "Han"
                assert pdfmetrics.stringWidth(str(s), name, spacing) < widths[j] - 6, (
                    s,
                    widths[j],
                )
                self.text(
                    edges[j] + 5 if j < left else edges[j + 1] - 5,
                    y,
                    s,
                    spacing,
                    TEAL if flag == "winner" else INK,
                    flag == "winner",
                    j >= left,
                )
        return y

    def finish(self, notes):
        for i, n in enumerate(notes):
            assert pdfmetrics.stringWidth(n, "Han", 9) < 772, n
            self.text(35, 30 + 14 * (len(notes) - i), n, 9, MUTED)
        self.text(807, 19, f"{self.page}", 9, MUTED, right=True)
        self.c.showPage()


def render(d, ranks, paired, font, bold):
    p = Report(font, bold)
    p.begin(
        "十类 A 股组合：少调仓相对每日对冲的历史结果",
        "样本内研究候选，尚无独立样本验证。一年期平值个股模型看涨期权，每份名义 300 万元，均相对每日逐股 Delta 对冲。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [
                LABEL[v.group],
                RULE[v.rule],
                fmt(v.gain_bp, 2),
                fmt(v.saved_bp, 2),
                fmt(v.other_bp, 2),
                fmt(v.recent_other_bp, 2),
                fmt(v.worst_tail_bp, 2),
                segments_passed(v.rule, v.paired_passed),
            ]
        )
    p.table(
        [
            "组合",
            "年度口径入选",
            "平均净增 bp",
            "其中节费 bp",
            "其中持仓差 bp",
            "2025 持仓差 bp",
            "最弱期尾增 bp",
            "配对口径过关",
        ],
        rows,
        [116, 100, 92, 92, 98, 100, 98, 79],
        step=27,
        spacing=11,
        left=2,
    )
    p.line(
        166,
        "净增里省下的交易费只占一成多。其余是慢对冲的持仓与每日账之差：行情反转时赚、延续时亏。",
    )
    p.line(
        147,
        "把每只股票的日收益打乱顺序再回放，周末固定带的净增从约 107 bp 降到约 7 bp，持仓差随之消失。",
    )
    p.line(
        128,
        "LPR 双条带、Gamma 双条带与普通周末固定带的全期净增只差约 1 bp。LPR 报价 2019 年 8 月才有，此前两者逐笔相同。",
    )
    p.finish(
        [
            "年度口径：每年双方各取最差 5% 整本净 P&L 的均值，13 期都严格高于每日后取平均净 P&L 最高者。25 条规则在同一批历史上选，含 2025。",
            "配对口径：策略减每日的逐本差，四段（2013–15、2016–17、2018–20、2021–25）中最差 5% 均值不低于负的每日交易成本的段数。",
            "股票池是 711 只现存深市股票，不含退市股。真实股票路径、模型期权、按收盘价模拟成交。核查记录见 studies/20261124_audit。",
        ]
    )
    p.begin(
        "平均净改善有多少来自省交易费",
        "单位为组合名义的 bp。节费占比＝交易成本节省 ÷ 净改善。负净改善期间看数值，比例按有符号分母计算。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [LABEL[v.group]]
            + [fmt(x, 2) for x in (v.gain_bp, v.saved_bp, v.other_bp)]
            + [fmt(v.cost_pct) + "%" if pd.notna(v.cost_pct) else "—"]
            + [
                fmt(x, 2)
                for x in (v.recent_gain_bp, v.recent_saved_bp, v.recent_other_bp)
            ]
        )
    p.table(
        [
            "组合",
            "全期净增",
            "其中节费",
            "其余损益",
            "节费占比",
            "2025 净增",
            "其中节费",
            "其余损益",
        ],
        rows,
        [124, 93, 93, 93, 89, 93, 93, 94],
        step=27,
        spacing=11,
    )
    p.finish(
        [
            "交易成本含买入万二、卖出万七和原模型市场冲击，按每笔实际模拟成交计提。资金成本沿用年化 2%，计入其余损益。",
            "全期每本等权。相同账本的期权端收支相抵，其余变化来自调仓后的持股损益与融资。节费超过净增时，占比可大于 100%。",
        ]
    )
    p.begin(
        "最差一组账的改善来自哪里",
        "单位为组合名义的 bp。全期按各期尾部本数加权。2025 年用双方各自最差 275 本。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [LABEL[v.group]]
            + [
                fmt(x, 2)
                for x in (
                    v.tail_gain_bp,
                    v.tail_saved_bp,
                    v.tail_other_bp,
                    v.recent_tail_gain_bp,
                    v.recent_tail_same_books_saved_cny / (v.names * 300),
                    v.recent_tail_cost_mix_cny / (v.names * 300),
                    v.recent_tail_other_bp,
                )
            ]
        )
    p.table(
        [
            "组合",
            "全期尾增",
            "其中费用差",
            "其余损益",
            "2025 尾增",
            "同账节费",
            "选样费用差",
            "其余损益",
        ],
        rows,
        [124, 93, 93, 93, 93, 92, 92, 92],
        step=27,
        spacing=11,
    )
    p.finish(
        [
            "2025 尾增＝同账节费＋选样费用差＋其余损益。同账节费用候选最差账同时跑每日和候选，比较交易费。",
            "选样费用差是每日策略在两批最差账上的成本之差。其余损益含两批账不同的期权收支、持股损益和融资。",
        ]
    )
    p.begin(
        "换成逐本配对来看：少调仓比每日多赚或少赚多少",
        "单位为组合名义的 bp。每格为“全部账的平均差 / 最差 5% 账的平均差（每日对冲的交易成本）”。最差 5% 低于负的交易成本记为不过。",
    )
    rows = []
    for v in d.itertuples():
        cells = []
        chosen = paired[(paired.group == v.group) & (paired.rule == v.rule)]
        for t in chosen.itertuples():
            verdict = "过" if t.within_budget else "不过"
            cells.append(
                "—"
                if v.rule == "daily"
                else f"{t.mean_gain_bp:+.0f} / {t.paired_tail_bp:+.0f}（{t.daily_cost_budget_bp:.0f}）{verdict}"
            )
        assert len(cells) == 4
        rows.append([LABEL[v.group], RULE[v.rule]] + cells)
    p.table(
        [
            "组合",
            "年度口径入选",
            "2013–15 起息",
            "2016–17 起息",
            "2018–20 起息",
            "2021–25 起息",
        ],
        rows,
        [116, 100, 140, 140, 140, 139],
        step=27,
        spacing=10.5,
        left=2,
    )
    p.line(
        166,
        "周末条带类规则平均多赚，但约一成的账比每日差。2013–15 年最差 5% 的账落后每日 141–197 bp，远超每日对冲一年的交易成本。",
    )
    p.line(
        147,
        "2026-11-22 的旧摘要按这一口径把周末固定带判为不过。年度口径比较的是两边各自最差账的整本盈亏，标准更宽。",
    )
    p.line(
        128,
        "年度口径看卖方整本账的最坏年景，配对口径看少调仓本身带来的额外亏损。两者回答不同的问题，采用哪一种需要业务确认。",
    )
    p.finish(
        [
            "配对差＝同一本账上策略净 P&L 减每日净 P&L。期权端收支相同，差额只来自股票持仓、交易成本与融资。逐规则逐段数值见 paired_tail.csv。",
        ]
    )
    for v in d.itertuples():
        a = ranks[ranks.group == v.group]
        assert len(a) == 25 and a.rule.nunique() == 25
        p.begin(
            "附录　" + LABEL[v.group] + "　各规则对比",
            f"每本 {v.names} 份合约，组合名义 {v.names * 0.03:.2f} 亿元，1 bp 为 {v.names * 0.03:.1f} 万元。年度口径入选{RULE[v.rule]}。下表列出 25 条规则，绿色行为入选规则。",
        )
        rows = []
        flags = []
        for t in a.itertuples():
            rows.append(
                [
                    RULE[t.rule],
                    fmt(t.mean_w, 2),
                    fmt(t.gain_bp, 2),
                    fmt(t.saved_bp, 2),
                    fmt(t.tail_w, 2),
                    fmt(t.tail_gain_bp, 2),
                    fmt(t.worst_tail_bp, 2),
                    fmt(t.recent_tail_gain_bp, 2),
                    "基准" if t.rule == "daily" else f"{t.passed}/13",
                    segments_passed(t.rule, t.paired_passed),
                ]
            )
            flags.append(
                "winner"
                if t.rule == v.rule
                else "baseline"
                if t.rule == "daily"
                else ""
            )
        p.table(
            [
                "规则",
                "平均净 P&L",
                "平均净增",
                "平均节费",
                "尾部净 P&L",
                "尾部净增",
                "最弱期尾增",
                "2025 尾增",
                "年度过关",
                "配对过关",
            ],
            rows,
            [106, 90, 72, 70, 88, 76, 78, 76, 60, 58],
            step=15.6,
            spacing=9.1,
            flags=flags,
        )
        p.finish(
            [
                "单位均为组合名义的 bp。平均净 P&L 和尾部净 P&L 是卖方整本账的水平值，其余各列是相对每日的增量。尾部为各年各自最差 5% 的均值，按尾部本数加权。",
                "每个完整年 6,000 本取 300 本；2025 年已结清 5,500 本取 275 本。年度过关按每期尾均值严格高于每日计，配对过关为四段中守住每日交易成本的段数。",
            ]
        )
    assert p.page == 4 + len(d)
    p.c.save()


def markdown(d, ranks):
    lines = [
        "# A 股十类组合 · 少调仓的历史结果与证据等级",
        "",
        "**这些是样本内的研究候选，不是已验证的推荐。** 每类组合有 77,500 本已结清账。年度口径下，2013–2024 每年 6,000 本各取最差 300 本，2025 年 1–11 月 5,500 本各取最差 275 本，13 期都严格高于每日后取平均净 P&L 最高者。25 条规则都在同一批历史上选，2025 也参与了选择。2026-11-24 的核查发现净增主要不是省交易费，见下文和[核查记录](../20261124_audit/results.md)。",
        "",
        "| 组合 | 年度口径入选 | 净增（bp） | 其中节费（bp） | 其中持仓差（bp） | 2025 持仓差（bp） | 2025 尾增（bp） | 配对口径过关段 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in d.itertuples():
        lines.append(
            f"| {LABEL[v.group]} | {RULE[v.rule]} | {fmt(v.gain_bp, 2)} | {fmt(v.saved_bp, 2)} | {fmt(v.other_bp, 2)} | {fmt(v.recent_other_bp, 2)} | {fmt(v.recent_tail_gain_bp, 2)} | {segments_passed(v.rule, v.paired_passed)} |"
        )
    spread = d[d.rule.isin(["policy_band", "gamma_band"])].over_plain_band_bp
    lines += [
        "",
        "## 怎么读这张表",
        "",
        "- **节费只占净增的一成多。** 每日对冲全年的交易成本约 36–65 bp，省不出 100 bp。其余是慢对冲的持仓与每日账之差，行情反转时赚、延续时亏。把每只股票的日收益打乱顺序再回放，周末固定带的净增从约 107 bp 降到约 7 bp。",
        "- **持仓差近年接近零。** 2025 年起息的账里，高成交额、高波动、材料化工、低波动四组的持仓差在 −4.1 到 +0.2 bp 之间。",
        "- **换成逐本配对来看，多数周末条带不过关。** 配对口径取同一本账上策略减每日的差，要求最差 5% 的均值不低于负的每日交易成本。2013–15 年各周末条带最差 5% 的账落后每日 141–197 bp。2026-11-22 的旧摘要按这一口径否决过周末固定带。逐规则逐段数值见[配对诊断](paired_tail.csv)。",
        f"- **LPR 双条带、Gamma 双条带与普通周末固定带没有实质区别。** 入选它们的组合里，全期净增比周末固定带多 {spread.min():.1f}–{spread.max():.1f} bp。LPR 报价 2019 年 8 月才有，此前 LPR 双条带与周末固定带逐笔相同，全样本只有 12 次降息。",
        "- **股票池是 711 只现存深市股票，不含退市股。** 早先按当日全部合格股票重建组合时，同类规则的结论出现过反转，见[股票池复核](../hedging_20261123/results/china/china_universe_results.md)。",
        "",
        "年度口径看卖方整本账最差年景的盈亏，配对口径看少调仓本身带来的额外亏损。两者回答不同的问题，采用哪一种需要业务确认。",
        "",
    ]
    lines += [
        "## 四条新规则",
        "",
        "| 规则 | 13 期全过的组合数 | 入选数 |",
        "|---|---:|---:|",
    ]
    for rule in ("net_edge", "sector_edge", "liquid_edge", "drawdown_ww"):
        lines.append(
            f"| {RULE[rule]} | {sum((ranks.rule == rule) & (ranks.passed == 13))} / 10 | {sum(d.rule == rule)} / 10 |"
        )
    lines += [
        "",
        "交易成本按买入万二、卖出万七与原冲击模型逐笔累计。平均净增等于节费加持股与融资损益差；年化 2% 的融资计入其余损益。尾部两边各用自己的最差账。费用差再拆为候选尾样本上的同账节费，加每日策略因换样产生的费用差。逐年表保存了两个分项。",
        "",
        "每类附录包含 25 条规则的平均净 P&L、平均节费、尾部净 P&L、历年最弱尾差、2025 尾差和通过期数。所有金额用卖方整本账计算，每份期权名义 300 万元。多个组合复用同一批真实股票路径，结果为历史模拟。",
        "",
        "[研究 PDF 及十页附录](../../deliverables/04_cn_annual_portfolios.pdf) · [逐年结果及成本拆分](annual.csv) · [十类年度口径入选表](decision_table.csv) · [250 个组合与规则的排序](ranking.csv) · [配对诊断](paired_tail.csv) · [事前登记](protocol.md)",
    ]
    lines[lines.index("## 四条新规则") : lines.index("## 四条新规则")] = [
        "高波动的 LPR 双条带与原 Gamma 双条带均为 13 期通过，全期平均仅相差 0.025 bp。材料化工的原周末 WW 在 2025 年尾部比每日少 94.20 bp，改用 LPR 切换后多 1.15 bp。电子信息最接近的每日 0.02 带在 2024 年仍差 0.82 bp。",
        "",
        "LPR 双条带在一年期 LPR 降息后的 90 个日历日内选周末 WW，其余时间选周末 0.05 固定带。LPR 切换在同一降息窗口用周末 WW，其余时间每日检查，Delta 缺口不超过 0.02 时只补一半。Gamma 双条带以昨日 Gamma 风险信号选择周末条带。",
        "",
    ]
    (HERE / "results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/Deng.ttf"))
    args.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/Dengb.ttf"))
    a = args.parse_args()
    d, r, paired = tables()
    markdown(d, r)
    render(d, r, paired, a.font, a.bold)
