"""Annual gates, fixed-period/action contrasts, and common-week pooled lower tails."""

import numpy as np
import pandas as pd
from run41 import GROUPS, HERE, MONTHS, NAMES, OUT, RULES, SIZE


def es(values):
    # Fractional boundary observation gives exactly 5% weight even after excluding missing book-weeks.
    x = np.asarray(values)
    count = len(x) / 20.0
    k = int(count)
    assert k > 0
    a = np.partition(x, k, axis=0)
    return (a[:k].sum(axis=0, dtype=np.float64) + (count - k) * a[k]) / count


def name(rule):
    if rule == "daily":
        return "每日逐股 Delta"
    period = rule[:-2]
    act = {"D": "回 Delta", "F": "固定 0.05 到边", "W": "WW 到边"}[rule[-2]]
    arm = {"R": "随机排班", "H": "高波动排周五"}[rule[-1]]
    return f"{period} 日{act}，{arm}"


def save(rows, filename):
    pd.DataFrame(rows).to_csv(
        HERE / filename,
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
        float_format="%.10g",
    )


def summarize():
    picks, screen, pairs, annual = [], [], [], []
    years = np.array(MONTHS) // 100
    for g in GROUPS:
        week_count = 0
        cash = []
        weeks = []
        errors = []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f:
                cash.append(f[g])
                week = f[g + "_week"].transpose(0, 2, 1).reshape(-1, 24)
                week_count += len(week)
                keep = np.isfinite(week[:, 0])
                assert np.array_equal(
                    np.isfinite(week), np.broadcast_to(keep[:, None], week.shape)
                )
                weeks.append(week[keep, :])
                errors.append(float(f["daily_error_cny"]))
        raw = np.stack(cash)
        unit = SIZE[g] * 300.0
        net = raw[:, :, :, 0] / unit
        mean = net.mean(axis=(0, 1))
        gain = (net - net[:, :, [-1]]).mean(axis=(0, 1))
        gains = []
        margins = []
        for y in np.unique(years):
            yr = net[years == y].reshape(-1, 25)
            av = yr.mean(axis=0)
            tail = es(yr)
            gains.append(av[:-1] - av[-1])
            margins.append(tail[:-1] - tail[-1])
            for j, id_ in enumerate(RULES):
                annual.append(
                    {
                        "group": g,
                        "rule": id_,
                        "year": y,
                        "books": len(yr),
                        "mean_net_bp": av[j],
                        "daily_net_bp": av[-1],
                        "mean_gain_bp": gains[-1][j],
                        "own_es_bp": tail[j],
                        "daily_es_bp": tail[-1],
                        "tail_margin_bp": margins[-1][j],
                        "passed": gains[-1][j] >= 0 and margins[-1][j] > 0,
                    }
                )
        gains, margins = np.array(gains), np.array(margins)
        passed = ((gains >= 0) & (margins > 0)).sum(axis=0)
        ok = np.flatnonzero(passed == 13)
        chosen = ok[np.argmax(mean[ok])] if len(ok) else 24
        best = (
            chosen if len(ok) else np.lexsort((np.arange(24), -mean[:24], -passed))[0]
        )
        del cash
        weekend = np.concatenate(weeks)
        del weeks
        wes = np.array([es(weekend[:, j]) for j in range(24)])
        full_weeks = week_count
        for j, id_ in enumerate(RULES):
            screen.append(
                {
                    "group": g,
                    "rule": id_,
                    "years_passed": passed[j],
                    "mean_net_bp": mean[j],
                    "gain_bp": gain[j],
                    "smallest_annual_mean_gain_bp": gains[:, j].min(),
                    "smallest_tail_margin_bp": margins[:, j].min(),
                    "weekend_es_bp": wes[j],
                    "eligible": passed[j] == 13,
                }
            )
        selected_pair = None
        for r in range(0, 24, 2):
            month_diff = (net[:, :, r + 1] - net[:, :, r]).mean(axis=1)
            line = {
                "group": g,
                "random": RULES[r],
                "high": RULES[r + 1],
                "random_years": passed[r],
                "high_years": passed[r + 1],
                "random_gain_bp": gain[r],
                "high_gain_bp": gain[r + 1],
                "high_minus_random_net_bp": month_diff.mean(),
                "high_vs_random_positive_months": (month_diff > 0).sum(),
                "months": len(MONTHS),
                "random_weekend_es_bp": wes[r],
                "high_weekend_es_bp": wes[r + 1],
                "weekend_es_change_bp": wes[r + 1] - wes[r],
                "weeks_used": len(weekend),
                "weeks_total": full_weeks,
            }
            pairs.append(line)
            if r == best // 2 * 2:
                selected_pair = line.copy()
        assert selected_pair is not None
        id_ = (RULES + ["daily"])[chosen]
        picks.append(
            dict(
                name=NAMES[g],
                id=id_,
                operation=name(id_),
                qualified=len(ok),
                books=net.shape[0] * net.shape[1],
                chosen_net_bp=mean[chosen],
                daily_net_bp=mean[-1],
                chosen_gain_bp=gain[chosen],
                comparison_basis="selected" if len(ok) else "diagnostic_only",
                max_daily_error_cny=max(errors),
                **selected_pair,
            )
        )
        print(
            g,
            id_,
            round(gain[chosen], 3),
            round(selected_pair["high_minus_random_net_bp"], 3),
            round(selected_pair["weekend_es_change_bp"], 3),
            flush=True,
        )
        del raw, net, weekend
    save(picks, "picks.csv")
    save(pairs, "pairs.csv")
    save(screen, "screen.csv")
    save(annual, "annual.csv")
    return pd.DataFrame(picks)


def report(picks):
    lines = [
        "# 41 · 高波动股票优先排周五是否有帮助",
        "",
        "每组独立从 24 个候选中筛选，13 个起息年逐年通过均值和自身尾部门槛后，取全期平均净 P&L 最高者。比较两种排班时，固定这一行的周期、常规动作和逐只减险算法。未过关的组合继续每日对冲，该行列出最接近过关的一对作为诊断。",
        "",
        "| 组合 | 推荐 | 过关数 / 24 | 推荐较每日净增 | 配对周期动作 | 双过年数（随机/高波动） | 高波动减随机净增 | 随机周末最差 5% | 高波动周末最差 5% | 尾均变化 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for s in picks.itertuples():
        lines.append(
            f"| {s.name} | {s.operation} | {s.qualified} | {s.chosen_gain_bp:+.2f} | {s.random[:-1]} | {s.random_years}/{s.high_years} | {s.high_minus_random_net_bp:+.3f} | {s.random_weekend_es_bp:.3f} | {s.high_weekend_es_bp:.3f} | {s.weekend_es_change_bp:+.3f} |"
        )
    pair = pd.read_csv(HERE / "pairs.csv")
    lines.extend(
        [
            "",
            "表中数值均为整本名义 bp。50 只每 bp 为 1.5 万元，100 只为 3 万元。D 回 Delta，F 固定 0.05 越界调到最近带边，W 为 1 倍 WW 越界到边。R 是原随机排班，H 是起息时用过去 60 日波动率占首轮周末名额，相位随后固定，遇节假日或停牌可漂移。",
            "",
            f"固定周期和动作的 120 对比较中，高波动排班让 {sum(pair.high_minus_random_net_bp > 0)} 对的全期净 P&L 上升，{sum(pair.weekend_es_change_bp > 0)} 对的周末尾均改善，{sum((pair.high_minus_random_net_bp > 0) & (pair.weekend_es_change_bp > 0))} 对同时改善。样本内择优，同月账本共享股票和市场行情。",
            "",
            "周末指标按每本每周统计。将周末收盘成交后的股票仓位减去每日对冲仓位，乘该收盘到下一交易日开盘的复权价差。两种排班各取自己最差 5% 的账本周求平均，尾均变化等于高波动尾均减随机尾均，正数表示亏损收窄。原年度门槛衡量整个存续期、含费用融资期权的净 P&L，两项尾部使用不同观察单位。",
            "",
            f"每组共 {int(picks.books.iloc[0]):,} 本、{int(picks.weeks_total.iloc[0]):,} 个账本周，各组配对覆盖率最低为 {(picks.weeks_used / picks.weeks_total).min():.2%}。开盘来自本地逐日行情，用 25 号当日复权因子调整，原始收盘与面板核对到半分钱。次日确认停牌按上一收盘估值，无法核实则该本该周在两种排班同时排除。",
            "",
            "每周最后交易日先计划正常轮次的交易，再试算其余个股到 WW 带边的整手订单。按整本 Delta 缺口的历史协方差，选预计方差下降最多的一只，更新仓位并重算，降幅不再为正或额外选满 25/50 只即停。名单使用 14:30 可见信号，收盘按真实涨跌停决定能否成交。",
            "",
            "[事前方案](protocol.md) · [十组推荐与对照基数](picks.csv) · [120 对排班对比](pairs.csv) · [240 个筛选记录](screen.csv) · [逐年门槛](annual.csv) · [独立情景回放核对](validation.csv)",
        ]
    )
    lines.insert(
        2,
        f"{picks.id.str.endswith('R').sum()} 组采用随机排班，{picks.id.str.endswith('H').sum()} 组采用高波动优先，{picks.id.eq('daily').sum()} 组沿用每日。{len(pair)} 个固定周期与动作的配对等权平均，高波动排班的全期净 P&L 变化为 {pair.high_minus_random_net_bp.mean():+.3f} bp，周末尾均变化为 {pair.weekend_es_change_bp.mean():+.4f} bp。\n",
    )
    align = pd.read_csv(HERE / "weekday_alignment.csv")
    p = int(picks.loc[picks.group == "r100", "random"].iloc[0][:-2])
    share = (
        align[(align.group == "r100") & (align.period == p)]
        .set_index(["arm", "stage"])
        .share
    )
    lines.insert(
        -1,
        f"随机 100 在配对的 {p} 日规则里，起息时选出的高波动股票，其计划常规轮次落在周末的比例，优先排班首轮为 {share['H', 'first_cycle']:.1%}，后续为 {share['H', 'later_cycles']:.1%}；随机排班分别为 {share['R', 'first_cycle']:.1%}、{share['R', 'later_cycles']:.1%}。这里统计日历轮次，未计加查或涨跌停重试。[全部排班核对](weekday_alignment.csv)\n",
    )
    lines.insert(
        -1,
        "2020 年 1 月起息的账本采用起息时已公告的 1 月 31 日开市日程分配首轮名额。1 月 27 日延长假期后，后续按实际开市日期交易。[深交所原日历](https://www.szse.cn/disclosure/notice/general/t20191220_572766.html) · [延长假期通知](https://www.szse.cn/disclosure/notice/t20200127_573917.html)\n",
    )
    contracts = pd.read_csv(HERE / "daily_validation.csv")
    lines.insert(
        -1,
        f"每日对冲的 {contracts.contracts.sum():,} 个个股起息合约逐一核对了净 P&L 和实付交易成本，各月原始账本的最大差异小于 0.001 元。[逐合约核对汇总](daily_validation.csv)\n",
    )
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    report(summarize())
