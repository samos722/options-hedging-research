"""Show where the A-share hedging research stands and check the published tables, from any working directory."""

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
ANNUAL = STUDIES / "20261123_cn_book_risk"
FRONTIER = STUDIES / "20261124_cn_frequency_frontier"
ONE_SIDED = STUDIES / "20261124_cn_one_sided"
OBJECTIVE = STUDIES / "20261124_cn_annual_objective"
EXECUTION = STUDIES / "20261124_cn_execution"
RECHECK = STUDIES / "20261124_cn_recheck"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def status():
    """Annual report picks with their fee and holding split, then the reversal-free frequency frontier."""
    paired = rows(ANNUAL / "paired_tail.csv")
    print("A-share annual report, in-sample picks (bp of book notional a year, against daily hedging)")
    for row in rows(ANNUAL / "decision_table.csv"):
        if row["rule"] == "daily":
            print(f'  {row["group"]:9s} | daily (no rule passed all 13 annual tails)')
            continue
        passed = sum(r["within_budget"] == "True" for r in paired if r["group"] == row["group"] and r["rule"] == row["rule"])
        print(f'  {row["group"]:9s} | {row["rule"]:13s} | gain {float(row["gain_bp"]):+6.1f} = fees {float(row["saved_bp"]):+5.1f}'
              f' + holdings {float(row["other_bp"]):+6.1f} | 2025 holdings {float(row["recent_other_bp"]):+5.1f}'
              f' | paired tail within cost in {passed}/4 segments')
    print("Hedge frequency without serial dependence (shuffled paths, 50-name books, 711-name roster)")
    for row in rows(FRONTIER / "selection.csv"):
        mark = "  <- registered choice" if row["chosen"] == "True" else ""
        print(f'  {row["rule"]:8s} | fees saved {float(row["saved_bp"]):5.1f} | paired worst 5% {float(row["paired_tail_bp"]):7.1f}'
              f' | within budget in {row["cells_within_budget"]}/{row["cells"]} cells{mark}')
    print("One-sided slow rules (same shuffled test); the registered choice and its neighbours")
    for row in rows(ONE_SIDED / "selection.csv"):
        if row["rule"].startswith("band0"):
            mark = "  <- registered choice" if row["chosen"] == "True" else ""
            print(f'  {row["rule"]:18s} | fees saved {float(row["saved_bp"]):5.1f} | paired worst 5% {float(row["paired_tail_bp"]):7.1f}'
                  f' | within budget in {row["cells_within_budget"]}/{row["cells"]} cells{mark}')
    print("Annual tail objective: the week-end 0.05 band by portfolio (13 issuance periods; 39 shuffled cells)")
    for row in rows(OBJECTIVE / "ranking.csv"):
        if row["rule"] == "week05":
            print(f'  {row["group"]:9s} | gain {float(row["gain_bp"]):6.1f} = fees {float(row["saved_bp"]):5.1f} + holdings'
                  f' {float(row["other_bp"]):6.1f} | annual tail above daily in {row["passed"]}/{row["periods"]}'
                  f' | shuffled: {int(float(row["stress_passed"]))}/{int(float(row["stress_cells"]))},'
                  f' worst {float(row["stress_tail_min_bp"]):7.1f}')
    execution = STUDIES / "20261124_cn_execution"
    recent = next(r for r in rows(execution / "annual.csv")
                  if (r["group"], r["rule"], r["mode"], r["year"]) == ("r50", "week05", "lots", "2025"))
    print("Board-lot replay, random 50, week-end band, 2025 settled books"
          f' | books {recent["books"]} | tail gain {float(recent["tail_gain_bp"]):+.2f} bp'
          f' | paired worst 5% {float(recent["paired_tail_bp"]):+.2f} bp')
    print("In-sample winners under board-lot execution (four rules including daily, all annual tails must pass)")
    for row in rows(RECHECK / "choices.csv"):
        if row["mode"] == "lots":
            print(f'  {row["group"]:9s} | {row["rule"]:9s} | gain {float(row["gain_bp"]):6.2f} bp'
                  f' | fees saved {float(row["saved_bp"]):5.2f} bp')
    print("Evidence levels and the next research task: HANDOFF.md")


def check_execution():
    annual = rows(EXECUTION / "annual.csv")
    summary = {(r["group"], r["rule"]): r for r in rows(EXECUTION / "summary.csv")}
    by_series = defaultdict(list)
    assert len(annual) == 10 * 13 * 4 * 2 and len(summary) == 40
    for row in annual:
        year = int(row["year"])
        expected = 5500 if year == 2025 else 6000
        assert int(row["books"]) == int(row["expected"]) == expected
        assert int(row["tail_books"]) == expected // 20 and row["complete"] == "True"
        assert abs(float(row["gain_bp"]) - float(row["saved_bp"]) - float(row["other_bp"])) < 2e-8
        by_series[row["group"], row["rule"], row["mode"]].append(row)
    assert len(by_series) == 80
    for (group, rule, mode), series in by_series.items():
        assert {int(r["year"]) for r in series} == set(range(2013, 2026))
        result = summary[group, rule]
        for col in ("gain_bp", "saved_bp", "other_bp"):
            mean = sum(float(r[col]) * int(r["books"]) for r in series) / 77500
            assert isclose(mean, float(result[f"{mode}_{col}"]), abs_tol=2e-8)
        if rule != "daily":
            count = sum(float(r["tail_gain_bp"]) >= 0 for r in series)
            assert count == float(result[f"{mode}_passed"])
    print(f"Verified {len(annual)} execution rows and {len(summary)} portfolio/rule summaries.")


def check_rolling():
    dates = {(r["group"], int(r["year"])): int(r["available_after_close"])
             for r in rows(OBJECTIVE / "training_calendar.csv")}
    decisions = rows(OBJECTIVE / "rolling.csv")
    assert len(dates) == 110 and len(decisions) == 300
    keys = {(r["menu"], r["group"], int(r["year"])) for r in decisions}
    groups = {g for g, _ in dates}
    assert keys == {(m, g, y) for m in ("new", "report", "merged") for g in groups for y in range(2016, 2026)}
    for row in decisions:
        year = int(row["year"])
        available = sum(dates[row["group"], y] < year * 10000 + 101 for y in range(2013, year - 1))
        assert int(row["known_years"]) == available


def check(local, books=False):
    extra = ["--local"] if local else []
    subprocess.run([sys.executable, str(ROOT / "maintenance/workspace.py"), "check", *extra], check=True)
    decisions = rows(ANNUAL / "decision_table.csv")
    annual = rows(ANNUAL / "annual.csv")
    assert len(decisions) == 10 and len(annual) == 10 * 25 * 13, "annual report tables changed shape"
    for row in annual:  # net gain is fee saving plus everything else, row by row
        assert abs(float(row["gain_cny"]) - float(row["saved_cny"]) - float(row["other_cny"])) < 1e-3
    menu = rows(FRONTIER / "selection.csv")
    chosen = [r["rule"] for r in menu if r["chosen"] == "True"]
    eligible = [r for r in menu if r["eligible"] == "True"]
    best = max(eligible, key=lambda r: float(r["saved_bp"]))["rule"] if eligible else "daily"
    assert chosen == ([best] if eligible else []), "frontier choice no longer follows the registered rule"
    scored = rows(OBJECTIVE / "annual.csv")
    assert len(scored) == 10 * 39 * 13, "tail-objective table changed shape"
    for row in scored:
        assert abs(float(row["gain_bp"]) - float(row["saved_bp"]) - float(row["other_bp"])) < 2e-4
    verdicts = rows(OBJECTIVE / "second_verdict.csv")
    for row in verdicts:
        qualifies = all(int(row[f"{g}_passed"]) == 13 and float(row[f"{g}_gain_share"]) >= 0.8
                        and float(row[f"{g}_stress_sd_share"]) <= 0.7 for g in ("r50", "r100"))
        assert qualifies == (row["replaces_week05"] == "True")
    check_execution()
    check_rolling()
    if books:
        subprocess.run([sys.executable, str(RECHECK / "verify_ledgers.py")], check=True)
    print(f"Verified {len(annual)} annual rows, {len(decisions)} picks and the registered frontier choice ({best}).")
    print(f"Verified {len(scored)} tail-objective rows and {len(verdicts)} second-round decisions.")
    status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="Print the current results from the committed tables")
    command = actions.add_parser("check", help="Verify links and the committed tables offline")
    command.add_argument("--local", action="store_true", help="Also require current navigation copies beside the repository")
    command.add_argument("--books", action="store_true", help="Recompute joint rankings from local 04/06/07 book ledgers")
    args = parser.parse_args()
    if args.action == "status":
        status()
    else:
        check(args.local, args.books)


if __name__ == "__main__":
    main()
