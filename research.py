"""Run the current hedging study from any checkout or working directory."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "studies" / "hedging_20261123"
DATA = STUDY / "delta_bands"


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def status():
    calendar = rows("us_calendar_fee_calendar.csv")
    summary = rows("us_calendar_fee_summary.csv")
    for size in ("50", "100"):
        stats, = (row for row in summary if row["names"] == size
                  and row["period"] == "late_identified" and row["mark"] == "mid"
                  and float(row["per_share"]) == 0.005 and float(row["minimum"]) == 0.35)
        formed = [row for row in calendar if row["names"] == size and row["formation"] == "formed"]
        gaps = [row for row in formed if row["endpoint_evidence"] == "unresolved"]
        if len(formed) - len(gaps) != int(stats["windows"]):
            raise ValueError(f"Calendar and fee ledger disagree for {size} names")
        print(f'US {size} names | valued {stats["windows"]}/{len(formed)} formed | '
              f'10-day mean net gain {float(stats["net_gain_bp"]):+.3f} bp | '
              f'whole-book ES95 change {float(stats["es_diff_bp"]):+.3f} bp')
        for row in gaps:
            print(f'  {row["start"]} to {row["terminal"]}  {row["status"]}')
        unseen = sum(row["names"] == size and row["formation"] == "outside_source_dates"
                     for row in calendar)
        print(f'  Additional dates with unknown formation: {unseen}')
    print('Next research task and Shenzhen evidence: HANDOFF.md')


def run_study(name, arguments=()):
    if not name.isidentifier():
        raise SystemExit("Supply a study script name without an extension")
    matches = [p for p in (STUDY / (name + ".py"), *STUDY.glob("*/" + name + ".py")) if p.is_file()]
    if len(matches) != 1:
        raise SystemExit(f"Expected one study module named {name}, found {len(matches)}")
    module = ".".join(matches[0].relative_to(STUDY).with_suffix("").parts)
    subprocess.run([sys.executable, "-m", module, *arguments], cwd=STUDY, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="Read the published fee results and list missing windows")
    actions.add_parser("wrds-check", help="Check the live read-only WRDS connection")
    check = actions.add_parser("check", help="Verify the published reports and cash/risk ledgers offline")
    check.add_argument("--local", action="store_true", help="Also require the USB workspace and its local reports")
    actions.add_parser("reproduce", help="Rebuild fee summaries, missing-window bounds and the decision table")
    run = actions.add_parser("run", help="Run one dated study by its historical module name")
    run.add_argument("name")
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "status":
        status()
    elif args.action == "wrds-check":
        run_study("provider_audit", ["--check-connection"])
    elif args.action == "run":
        run_study(args.name, args.arguments)
    elif args.action == "check":
        extra = ["--local"] if args.local else []
        subprocess.run([sys.executable, str(ROOT / "maintenance/workspace.py"), "check", *extra], check=True)
        run_study("us_calendar_fee_checks")
        status()
    else:
        for name in ("us_calendar_fee_summary", "us_calendar_missing", "decision_table", "us_calendar_fee_checks"):
            run_study(name)
        status()


if __name__ == "__main__":
    main()
