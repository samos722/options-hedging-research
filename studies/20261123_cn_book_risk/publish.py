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
                "mean_w": (a.mean_cny * a.books).sum() / a.books.sum() / 10000,
                "tail_w": (a.tail_cny * a.tail_books).sum()
                / a.tail_books.sum()
                / 10000,
            }
        )
    return d, rankings.merge(
        pd.DataFrame(aggregates), on=["group", "rule"], validate="one_to_one"
    )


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
            self.text(35, 30 + 14 * (len(notes) - i), n, 9, MUTED)
        self.text(807, 19, f"{self.page}", 9, MUTED, right=True)
        self.c.showPage()


def render(d, ranks, font, bold):
    p = Report(font, bold)
    p.begin(
        "十类 A 股组合怎么对冲",
        "一年期平值个股模型看涨期权，每份名义 300 万元。以下均为相对每日逐股 Delta 对冲的历史结果。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [
                LABEL[v.group],
                RULE[v.prior],
                RULE[v.rule],
                fmt(v.gain_bp, 2),
                fmt(v.worst_tail_bp, 2),
                fmt(v.recent_tail_gain_bp, 2),
                str(v.eligible_rules),
            ]
        )
    p.table(
        [
            "组合",
            "此前推荐",
            "含 2025 推荐",
            "平均净增 bp",
            "最弱期尾增 bp",
            "2025 尾增 bp",
            "过关候选数",
        ],
        rows,
        [116, 108, 108, 112, 114, 110, 104],
        step=27,
        spacing=11,
        left=3,
    )
    p.text(
        39,
        166,
        "LPR 双条带在一年期 LPR 下调后 90 个日历日内用周末 WW，其余时间用周末 0.05 固定带。",
        10,
    )
    p.text(
        39,
        147,
        "LPR 切换在同一降息窗口用周末 WW，其余时间每日检查，Delta 缺口不超过 0.02 时只补一半。",
        10,
    )
    p.text(
        39,
        128,
        "Gamma 双条带按前收盘的 Gamma 风险信号在两种周末条带之间切换。WW 在带外只调到最近边界。",
        10,
    )
    p.finish(
        [
            "2013–2024 每年每类 6,000 本，各取最差 300 本。2025 年 1–11 月每类 5,500 本，不足 6,000 本，各取最差 275 本。",
            "每期策略尾均值须严格优于每日，在过关候选中按 77,500 本等权平均净 P&L 选取。无合格替代时保留每日。",
            "2025 已参与选规则，12 月起息批次尚待结清。所用为真实深市股票路径、模型期权与模拟股票成交。",
        ]
    )
    p.begin(
        "平均净改善有多少来自省交易费",
        "单位为万元／本。节费占比＝交易成本节省 ÷ 净改善。负净改善期间看金额，比例按有符号分母计算。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [LABEL[v.group]]
            + [fmt(x / 10000, 2) for x in (v.gain_cny, v.saved_cny, v.other_cny)]
            + [fmt(v.cost_pct) + "%" if pd.notna(v.cost_pct) else "—"]
            + [
                fmt(x / 10000, 2)
                for x in (v.recent_gain_cny, v.recent_saved_cny, v.recent_other_cny)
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
        "单位为万元／本。全期按各期尾部本数加权。2025 年用双方各自最差 275 本。",
    )
    rows = []
    for v in d.itertuples():
        rows.append(
            [LABEL[v.group]]
            + [
                fmt(x / 10000, 2)
                for x in (
                    v.tail_gain_cny,
                    v.tail_saved_cny,
                    v.tail_other_cny,
                    v.recent_tail_gain_cny,
                    v.recent_tail_same_books_saved_cny,
                    v.recent_tail_cost_mix_cny,
                    v.recent_tail_other_cny,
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
    for v in d.itertuples():
        a = ranks[ranks.group == v.group]
        assert len(a) == 25 and a.rule.nunique() == 25
        p.begin(
            "附录　" + LABEL[v.group] + "　各规则对比",
            f"每本 {v.names} 份合约，组合名义 {v.names * 0.03:.2f} 亿元。推荐采用{RULE[v.rule]}。下表列出 25 条规则，绿色行为推荐。",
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
                "平均净 P&L¹",
                "平均净增²",
                "平均节费²",
                "尾部净 P&L¹",
                "尾部净增²",
                "最弱期尾增²",
                "2025 尾增²",
                "过关期数",
            ],
            rows,
            [115, 96, 78, 75, 92, 81, 82, 86, 67],
            step=15.6,
            spacing=9.1,
            flags=flags,
        )
        p.finish(
            [
                "¹ 单位为万元／本。尾部净 P&L 为各年各自最差 5% 的均值，按尾部本数加权。² 单位为组合名义的 bp，增量与节费均相对每日。",
                "每个完整年 6,000 本取 300 本；2025 年已结清 5,500 本取 275 本。过关期数按每期尾均值严格高于每日计算。",
            ]
        )
    assert p.page == 3 + len(d)
    p.c.save()


def markdown(d, ranks):
    lines = [
        "# A 股十类组合 · 含 2025 的选择与成本归因",
        "",
        "每类组合有 77,500 本已结清账。2013–2024 每年 6,000 本取最差 300 本；2025 年 1–11 月有 5,500 本，不足 6,000，取最差 275 本。每年独立排序，每期尾均值严格高于每日后，取平均净 P&L 最高者。2025 已用于选择。",
        "",
        "| 组合 | 此前推荐 | 旧菜单纳入 2025 | 25 条含 2025 | 净增（万元/本） | 节费（万元/本） | 节费占比 | 2025 尾增（bp） |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for v in d.itertuples():
        pct = fmt(v.cost_pct) + "%" if pd.notna(v.cost_pct) else "—"
        lines.append(
            f"| {LABEL[v.group]} | {RULE[v.prior]} | {RULE[v.old_menu_including_2025]} | {RULE[v.rule]} | {fmt(v.gain_cny / 10000, 2)} | {fmt(v.saved_cny / 10000, 2)} | {pct} | {fmt(v.recent_tail_gain_bp, 2)} |"
        )
    lines += [
        "",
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
        "[研究 PDF 及十页附录](../../deliverables/04_cn_annual_portfolios.pdf) · [逐年结果及成本拆分](annual.csv) · [十类推荐](decision_table.csv) · [250 个组合与规则的排序](ranking.csv) · [事前登记](protocol.md)",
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
    d, r = tables()
    markdown(d, r)
    render(d, r, a.font, a.bold)
