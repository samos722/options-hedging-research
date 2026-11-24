"""Show where the A-share hedging research stands and check the published tables, from any working directory."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
ANNUAL = STUDIES / "20261123_cn_book_risk"
FRONTIER = STUDIES / "20261124_cn_frequency_frontier"
ONE_SIDED = STUDIES / "20261124_cn_one_sided"
OBJECTIVE = STUDIES / "20261124_cn_annual_objective"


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
    print("Evidence levels and the next research task: HANDOFF.md")


def check(local):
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
    assert not any(r["replaces_week05"] == "True" for r in rows(OBJECTIVE / "second_verdict.csv")), \
        "a second-round rule now meets the registered test; the recommendation must be revisited"
    print(f"Verified {len(annual)} annual rows, {len(decisions)} picks and the registered frontier choice ({best}).")
    print(f"Verified {len(scored)} tail-objective rows; no second-round rule replaces the week-end 0.05 band.")
    status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="Print the current results from the committed tables")
    command = actions.add_parser("check", help="Verify links and the committed tables offline")
    command.add_argument("--local", action="store_true", help="Also require current navigation copies beside the repository")
    args = parser.parse_args()
    if args.action == "status":
        status()
    else:
        check(args.local)


if __name__ == "__main__":
    main()
