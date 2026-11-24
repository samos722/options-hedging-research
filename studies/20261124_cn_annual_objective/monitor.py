"""Third round: switch newly issued books away from the week-end band when its recent realised holding gain is negative."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CACHE, GROUPS, RULES, RULES2  # noqa: E402

YEARS = list(range(2013, 2026))


def names_in(group):
    return 60 if group == "div" else 50 if group == "r50" or group.startswith("ind_") else 100


def months(year):
    return [100 * year + m for m in range(1, 12 if year == 2025 else 13)]


WINDOWS = (3, 6, 12)
FALLBACKS = ("wedfri05", "daily")


def signal():
    """Sum of the week-end band's holding and financing gain over the K calendar months before each issuance month."""
    frame = pd.read_csv(HERE.parent / "20261124_cn_2025_breakdown/calendar_months.csv")
    month = frame.calendar_month.str.replace("-", "").astype(int).to_numpy()
    value = (frame.holding_bp + frame.financing_bp).to_numpy()
    out = {}
    for k in WINDOWS:
        for year in YEARS:
            for m in months(year):
                before = value[month < m][-k:]
                out[(k, m)] = before.sum() if len(before) == k else np.nan
    return out


def books(group, month):
    """Net P&L in bp of book notional for daily, the week-end band and the twice-weekly band."""
    scale = 10000 / names_in(group)
    with np.load(CACHE / f"{month}.npz") as first, np.load(CACHE / f"second_{month}.npz") as second:
        return {"daily": first[group][:, RULES.index("daily"), 0] * scale,
                "week05": first[group][:, RULES.index("week05"), 0] * scale,
                "wedfri05": second[group][:, RULES2.index("wedfri05"), 0] * scale}


def main():
    watch = signal()
    plans = {"week05": lambda m: "week05", "wedfri05": lambda m: "wedfri05"}
    for k in WINDOWS:
        for fallback in FALLBACKS:
            plans[f"switch{k}_{fallback}"] = lambda m, k=k, fallback=fallback: fallback if watch[(k, m)] < 0 else "week05"
    rows = []
    for group in GROUPS:
        for year in YEARS:
            ledgers = {m: books(group, m) for m in months(year)}
            daily = np.concatenate([ledgers[m]["daily"] for m in ledgers])
            cut = len(daily) // 20
            floor = np.sort(daily)[:cut].mean()
            for name, plan in plans.items():
                net = np.concatenate([ledgers[m][plan(m)] for m in ledgers])
                rows.append(dict(group=group, year=year, plan=name, books=len(net),
                                 switched_months=sum(plan(m) != "week05" for m in ledgers),
                                 gain_bp=net.mean() - daily.mean(), tail_gain_bp=np.sort(net)[:cut].mean() - floor))
    annual = pd.DataFrame(rows)
    annual.to_csv(HERE / "monitor_annual.csv", index=False, lineterminator="\n", float_format="%.4f")
    summary = annual.groupby("plan", sort=False).apply(lambda a: pd.Series(dict(
        gain_bp=np.average(a.gain_bp, weights=a.books),
        periods_passed=int((a.tail_gain_bp > 0).sum()), periods=len(a),
        worst_tail_bp=a.tail_gain_bp.min(),
        gain_2025_bp=a[a.year == 2025].gain_bp.mean(), passed_2025=int((a[a.year == 2025].tail_gain_bp > 0).sum()),
        switched_share=a.switched_months.sum() / (len(a) / len(a.year.unique()) * 155) if a.switched_months.sum() else 0.0,
    )), include_groups=False).reset_index()
    base = summary.set_index("plan").loc["week05"]
    summary["useful"] = (summary.periods_passed > base.periods_passed) & (summary.gain_bp >= 0.9 * base.gain_bp)
    summary.to_csv(HERE / "monitor_summary.csv", index=False, lineterminator="\n", float_format="%.4f")
    print(summary.round(2).to_string(index=False))
    wide = annual[annual.group == "r50"].pivot(index="plan", columns="year", values="tail_gain_bp")
    print(wide.round(0).astype(int).to_string())


if __name__ == "__main__":
    main()
