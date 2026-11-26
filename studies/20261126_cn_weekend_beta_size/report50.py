"""Render the trade-off tables and the 6 by 6 holdout figure from ledger summaries."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
LABELS = ["关", "0.75→0.375", "1.5→0.75", "3→1.5", "1.5→0", "1.5→1.5"]


def tradeoffs(grid):
    metrics = [
        "test_gain_bp",
        "test_paired_es_bp",
        "test_weekend_es_bp",
        "cost_saved_bp",
        "filled_per_week",
        "beta_days_per_book",
        "mean_abs_gap_pct",
    ]
    effects = []

    def compare(dimension, first, second, keys):
        before = grid[grid[dimension] == first].set_index(keys)[metrics].sort_index()
        after = grid[grid[dimension] == second].set_index(keys)[metrics].sort_index()
        assert before.index.equals(after.index) and len(before) == len(after) == 60
        diff = after - before
        row = {"dimension": dimension, "before": first, "after": second, "pairs": len(diff)}
        for name in metrics:
            row["change_" + name] = diff[name].mean()
        for name in metrics[:3]:
            row["improved_" + name] = (diff[name] > 1e-8).sum()
        effects.append(row)

    for a, b in zip((0, 10, 25, 50, 75), (10, 25, 50, 75, 100)):
        compare("cap_pct", a, b, ["group", "beta"])
    for a, b in [(0, k) for k in (1, 2, 3, 4, 5)] + [(1, 2), (2, 3), (2, 4), (2, 5)]:
        compare("beta", a, b, ["group", "cap_pct"])
    return pd.DataFrame(effects)


def figure(grid):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [
        f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts
    ] + ["sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), layout="constrained")
    for ax, metric, agg, title, cmap, pattern in (
        (axes[0], "test_gain_bp", "mean", "平均比每日多赚多少（整本 bp）", "Blues", ".1f"),
        (axes[1], "test_passed", "sum", "通过年度双门槛（共 50 个组年）", "Greens", ".0f"),
    ):
        grid2 = grid.pivot_table(index="cap_pct", columns="beta", values=metric, aggfunc=agg)
        vals = grid2.to_numpy()
        img = ax.imshow(vals, cmap=cmap, aspect="auto")
        for (i, j), value in np.ndenumerate(vals):
            rgb = img.cmap(img.norm(value))
            light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            ax.text(
                j,
                i,
                format(value, pattern),
                ha="center",
                va="center",
                color="#13212a" if light > 0.53 else "white",
                fontsize=11,
            )
        ax.set_xticks(range(6), labels=LABELS, rotation=25, ha="right")
        ax.set_yticks(range(6), labels=[f"{v}%" for v in grid2.index])
        ax.set_title(title, loc="left", fontsize=14, pad=12)
        ax.set_xlabel("账本净 beta 触发线 → 回补目标（%）")
        ax.set_ylabel("周末额外名额占全本的比例")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("2021–2025 起息年 · 十组固定各自的常规对冲规则", fontsize=16)
    fig.savefig(HERE / "grid.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def beta_label(row):
    return LABELS[int(row.beta)]


def write_report(grid, effects, picks, all_scores):
    main = picks[picks.group != "large_csi"]
    full = all_scores.set_index(["group", "id"])
    lines = [
        "# 50 · 周末加查数量与净 beta 触发线",
        "",
        f"十组只用 2013–2019 年的 41,500 本训练账分别选参数。在 2021–2025 年各 29,500 本测试账上，{int((main.test_passed == 5).sum())} 组五年全过，共过 {int(main.test_passed.sum())}/50 个组年。十组冻结规则等权的平均净增为 {main.test_gain_bp.mean():+.2f} bp，原周末开关与原 beta 档在相同因子口径下为 {main.old_test_gain_bp.mean():+.2f} bp，分别过 {int(main.test_passed.sum())}、{int(main.old_test_passed.sum())} 个组年。每组均固定 46 号只用早年选出的常规周期、排班与动作。[开测前锁定的参数](train_frozen.csv)",
        "",
        "## 早年选定参数在后五年的表现",
        "",
        "| 组合 | 周末上限 | 每周入选 / 成交只数 | 净 beta 触发 → 目标（%） | 每本触发天数 | 平均净增 bp | 同账最差 5% bp | 周末仓差最差 5% bp | 双过年数 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in main.itertuples():
        lines.append(
            f"| {r.name} | {r.max_names} 只（{r.cap_pct}%） | {r.selected_per_week:.1f} / {r.filled_per_week:.1f} | {beta_label(r)} | {r.beta_days_per_book:.1f} | {r.test_gain_bp:+.2f} | {r.test_paired_es_bp:+.2f} | {r.test_weekend_es_bp:+.2f} | {r.test_passed}/5 |"
        )
    random = full.loc["r100"]
    small_cap, half_cap = random.loc["Q25-B0"], random.loc["Q50-B0"]
    industrial = full.loc["C03"]
    off, limited = industrial.loc["Q0-B0"], industrial.loc["Q0-B2"]
    lines += [
        "",
        f"随机 100 在关闭净 beta 时，上限 25 只与 50 只都通过完整 13 年以及测试期 5 年。测试期平均净增分别为 {small_cap.test_gain_bp:+.2f}、{half_cap.test_gain_bp:+.2f} bp，同账最差 5% 为 {small_cap.test_paired_es_bp:+.2f}、{half_cap.test_paired_es_bp:+.2f} bp，周末隔夜最差 5% 为 {small_cap.test_weekend_es_bp:+.2f}、{half_cap.test_weekend_es_bp:+.2f} bp。早年选中 50 只，扩大名额的价值主要体现在周末隔夜。",
        "",
        f"工业 50 在不作周末加查的同一本账上，从关闭 beta 换成 1.5%→0.75%，测试期净增从 {off.test_gain_bp:+.2f} 到 {limited.test_gain_bp:+.2f} bp，同账尾均从 {off.test_paired_es_bp:+.2f} 到 {limited.test_paired_es_bp:+.2f} bp，双过从 {int(off.test_passed)}/5 到 {int(limited.test_passed)}/5。",
    ]
    lines += [
        "",
        "每周最后一个交易日，先安排常规订单，再在其余可选股票中按 14:30 时预计降低的仓差方差逐只排名。每加一只就重算，达到名额或没有正减险订单即停。表中入选是这一轮额外选择，成交是入选股票的合并订单最终确有收盘成交。100% 允许从全本选，实际只数还取决于当日行情、条带、常规轮次、整手和涨跌停。净 beta 每日独立检查。",
        "",
        "同账最差 5% 是每本到期净 P&L 与同本每日逐股 Delta 对冲之差的最差 5% 均值。周末仓差尾均按账本周计算，从周末收盘到下一开盘。双过年数沿用原门槛，每个起息年平均净 P&L 至少持平每日，且双方各自最差 5% 的净 P&L 均值候选严格领先。所有 bp 都按整本名义。",
        "",
        "## 多给名额的边际效果",
        "",
        "固定同组的净 beta 参数，仅放宽周末上限。每步对十组 × 六个净 beta 设置的 60 个配对等权；每周多成交只数是入选名单中实际成交数的增量。费税及冲击节省为负表示多付了交易成本。",
        "",
        "| 上限变化 | 每周多成交只数 | 净 P&L 变化 bp | 费税及冲击节省 bp | 同账尾均变化 bp | 周末尾均变化 bp | 净 P&L 上升 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in effects[effects.dimension == "cap_pct"].itertuples():
        lines.append(
            f"| {v.before}% → {v.after}% | {v.change_filled_per_week:+.1f} | {v.change_test_gain_bp:+.2f} | {v.change_cost_saved_bp:+.2f} | {v.change_test_paired_es_bp:+.2f} | {v.change_test_weekend_es_bp:+.2f} | {v.improved_test_gain_bp}/60 |"
        )
    lines += [
        "",
        "## 净 beta 触发线和回补幅度",
        "",
        "以下固定同组周末上限，将每档净 beta 与关闭限额比较。净 P&L 与尾部变化均相对关限额，正数表示改善。平均绝对敞口用实际成交后仓位及当日信号计算，以整本名义为分母。",
        "",
        "| 触发 → 目标（%） | 每本触发天数 | 成交后平均绝对净敞口 | 净 P&L 变化 bp | 费税及冲击节省 bp | 同账尾均变化 bp | 周末尾均变化 bp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ref = effects[(effects.dimension == "beta") & (effects.before == 0)].set_index("after")
    for i in range(len(LABELS)):
        rows = grid[grid.beta == i]
        v = ref.loc[i] if i else pd.Series(0.0, index=ref.columns)
        lines.append(
            f"| {LABELS[i]} | {rows.beta_days_per_book.mean():.1f} | {rows.mean_abs_gap_pct.mean():.3f}% | {v.change_test_gain_bp:+.2f} | {v.change_cost_saved_bp:+.2f} | {v.change_test_paired_es_bp:+.2f} | {v.change_test_weekend_es_bp:+.2f} |"
        )
    lines += [
        "",
        "![十组在后五年各档上限与限额的均值和通过年数](grid.png)",
        "",
        "## 原 13 年门槛下的结果",
        "",
        "将同一网格放回完整 154 个起息月，在每组 77,000 本账中按原 13 年双过后平均净 P&L 最高的规则排序。此表使用了测试年份，供核对当前原门槛。",
        "",
        "| 组合 | 13 年全过数 / 36 | 全期选择 | 平均较每日 bp |",
        "|---|---:|---|---:|",
    ]
    for r in picks.itertuples():
        if r.full_winner_id == "daily":
            label = "每日逐股 Delta"
        else:
            winner = full.loc[r.group, r.full_winner_id]
            label = f"上限 {int(winner.max_names)} 只，beta {beta_label(winner)}"
        name = r.name + ("（沪深 300 复测）" if r.group == "large_csi" else "")
        lines.append(f"| {name} | {r.full_qualified}/36 | {label} | {r.full_winner_gain_bp:+.2f} |")
    market = picks[picks.group == "large_csi"].iloc[0]
    book = main[main.group == "large"].iloc[0]
    twin = full.loc["large_csi", book.id] if book.id != "daily" else None
    if twin is not None:
        lines += [
            "",
            f"高成交额 100 固定账本版在训练期选择的上限与触发档，账本 / 沪深 300 的测试平均净增分别为 {book.test_gain_bp:+.2f} / {twin.test_gain_bp:+.2f} bp，双过 {book.test_passed}/5 与 {int(twin.test_passed)}/5。沪深 300 自己用早年选得上限 {int(market.max_names)} 只、beta {beta_label(market)}，后五年平均净增 {market.test_gain_bp:+.2f} bp。",
        ]
    uniform = grid.groupby("id", sort=False).agg(
        train_all=("train_passed", "min"),
        train_gain=("train_gain_bp", "mean"),
        test_gain=("test_gain_bp", "mean"),
        test_years=("test_passed", "sum"),
        test_groups=("test_passed", lambda v: (v == 5).sum()),
    )
    valid = uniform[uniform.train_all == 7]
    if len(valid):
        winner = valid.train_gain.idxmax()
        common = valid.loc[winner]
        rule = grid[grid.id == winner].iloc[0]
        lines += [
            "",
            f"补充比较：若要求十组共用一个上限和账本 beta 档，以训练期十组逐年全部过关为前提，再取十组等权净增最高，选出上限 {int(rule.cap_pct)}%、{beta_label(rule)}。后五年净增 {common.test_gain:+.2f} bp，{int(common.test_groups)}/10 组五年全过，共过 {int(common.test_years)}/50 个组年。逐组训练选择的对应值为 {main.test_gain_bp.mean():+.2f} bp、{int((main.test_passed == 5).sum())}/10 组和 {int(main.test_passed.sum())}/50 个组年。这项统一参数比较是结果汇总时追加的。",
        ]
    half = grid[grid.id == "Q50-B0"]
    quarter = grid[grid.id == "Q25-B0"]
    lines += [
        "",
        f"另看原有的简单参照：不开净 beta，周末上限统一取 25% 或 50%，两者在后五年分别过 {int(quarter.test_passed.sum())}、{int(half.test_passed.sum())}/50 个组年，平均净增 {quarter.test_gain_bp.mean():+.2f}、{half.test_gain_bp.mean():+.2f} bp，周末仓差尾均 {quarter.test_weekend_es_bp.mean():+.2f}、{half.test_weekend_es_bp.mean():+.2f} bp。回看 13 年，两档分别只有 {int((quarter.full_passed == 13).sum())} 和 {int((half.full_passed == 13).sum())} 组年年合格。这解释了晚年总体较高的均值为什么不足以作为十组统一采用的依据。",
    ]
    lines += [
        "",
        "固定名额与触发档的历史表现依赖已选的常规对冲动作、既有股票池及样本市场。测试期只用于评价冻结设置。实际风险预算可另用压力情景换算。例如篮子变动 3% 时，1.5% 的净 beta 敞口对应约 4.5 bp 的一阶损益。回补目标与触发线之间的距离决定单次回补量和再次触发的频率。",
        "",
        "[方案](protocol.md) · [十组及大盘复测](picks.csv) · [全部参数](screen.csv) · [相邻参数配对](tradeoffs.csv) · [逐年门槛](annual.csv) · [独立逐笔检查](validation.csv)",
    ]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


def main():
    grid = pd.read_csv(HERE / "screen.csv").query("group != 'large_csi'").copy()
    grid["cost_saved_bp"] = grid.fee_saving_bp + grid.impact_saving_bp
    paired = tradeoffs(grid)
    paired.to_csv(
        HERE / "tradeoffs.csv", index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.12g"
    )
    figure(grid)
    write_report(grid, paired, pd.read_csv(HERE / "picks.csv"), pd.read_csv(HERE / "screen.csv"))


if __name__ == "__main__":
    main()
