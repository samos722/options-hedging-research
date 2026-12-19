"""Rebuild the reader tables from the four historical cash-ledger archives."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = dict(r50="随机50", r100="随机100", large="高成交额100", small="低成交额100",
              highvol="高波动100", lowvol="低波动100", C03="工业50", C08="信息技术50",
              C02="原材料50", C04="可选消费50")
PACKS = {
    "52": ("tail_protection", "N W R B L G M WL".split()),
    "54": ("protection_dial", [f"{d}x{w}" for d in (1, 2, 3) for w in ("0.5", "1", "2")]),
    "61": ("check_to_delta", "D1 D2 C1 C2".split()),
    "62": ("interval_placebo", "5 7 8 9 10 11 15".split()),
}
DIRS = {k: "20261126_cn_" + v[0] for k, v in PACKS.items()}
LABELS = [(k, label) for k, (_, labels) in PACKS.items() for label in labels]
MONTHS = [100 * y + m for y in range(2013, 2026) for m in range(1, 13)
          if 100 * y + m not in (201601, 202512)]


def tail(a):
    k = len(a) // 20
    return np.partition(a, k - 1, axis=0)[:k].mean(axis=0)


def stats(net, fees):
    delta = net[:, 1:] - net[:, :1]
    tails = tail(net)
    return np.column_stack([np.full(len(LABELS), net[:, 0].mean()), net[:, 1:].mean(axis=0),
                            delta.mean(axis=0), (fees[:, :1] - fees[:, 1:]).mean(axis=0),
                            np.full(len(LABELS), tails[0]), tails[1:], tails[1:] - tails[0], tail(delta)])


def read_group(home, group):
    unit = 15000 if GROUPS[group].endswith("50") else 30000
    net, fees = [], []
    for month in MONTHS:
        blocks = []
        for k, folder in DIRS.items():
            with np.load(home / folder / f"{month}.npz", allow_pickle=False) as rec:
                if k == "52":
                    premium = rec[group + "_premium"][:, None]
                    blocks.append(rec[group + "_daily"][:, None, :4])
                a = rec[group]
                assert a.shape[:2] == (500, len(PACKS[k][1]))
                blocks.append(a[:, :, :4])
        cash = np.concatenate(blocks, axis=1)
        net.append((premium + cash[:, :, 3] - cash[:, :, :3].sum(axis=2)) / unit)
        fees.append(cash[:, :, :2].sum(axis=2) / unit)
    return np.concatenate(net), np.concatenate(fees)


def verify(group, full, annual):
    lookup = dict(zip(LABELS, range(len(LABELS))))
    lookup.update({("61", "W"): lookup["54", "1x1"], ("61", "W2"): lookup["54", "2x1"],
                   ("62", "none"): lookup["61", "C2"]})
    wins = ((annual[:, :, 2] >= 0) & (annual[:, :, 6] > 0)).sum(axis=0)
    for k, d in DIRS.items():
        with (ROOT / "studies" / d / "metrics.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["group"] != group or r["span"] != "all":
                    continue
                i = lookup[k, r.get("setting") or r["interval"]]
                expected = [float(r[x]) for x in ("gain", "saved", "paired_es", "min_tail_margin")]
                actual = [*full[i, [2, 3, 7]], annual[:, i, 6].min()]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.000051)
                assert wins[i] == int(r["years_passed"])
    return wins


def main():
    parser = ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--dest", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    month = np.repeat(MONTHS, 500)
    year = month // 100
    header = ["period", "group", "portfolio", "study", "rule", "books", "daily_mean_bp",
              "strategy_mean_bp", "gain_bp", "saved_bp", "daily_tail_bp", "strategy_tail_bp",
              "tail_margin_bp", "paired_tail_bp"]
    tables = {"monthly": [header], "annual": [header + ["pass"]], "full": [header + ["years_passed"]]}
    for group, title in GROUPS.items():
        net, fees = read_group(args.outputs, group)
        full = stats(net, fees)
        annual = np.array([stats(net[year == y], fees[year == y]) for y in range(2013, 2026)])
        wins = verify(group, full, annual)
        for kind, dates in (("full", [0]), ("annual", range(2013, 2026)), ("monthly", MONTHS)):
            for j, date in enumerate(dates):
                if kind == "monthly":
                    sl = slice(j * 500, (j + 1) * 500)
                    x, n = stats(net[sl], fees[sl]), 500
                elif kind == "annual":
                    x, n = annual[j], int((year == date).sum())
                else:
                    x, n = full, len(net)
                for i, (study, rule) in enumerate(LABELS):
                    row = [date or "2013-2025", group, title, study, rule, n, *[f"{v:.6f}" for v in x[i]]]
                    if kind == "annual":
                        row.append(int(x[i, 2] >= 0 and x[i, 6] > 0))
                    if kind == "full":
                        row.append(int(wins[i]))
                    tables[kind].append(row)
        print("checked", group, flush=True)
    totals = [["study", "rule", "gain_bp", "saved_bp", "paired_tail_bp", "passed_group_years",
               "groups_passing_all_13", "weakest_annual_tail_margin_bp"]]
    for study, rule in LABELS:
        entries = [r for r in tables["full"][1:] if r[3:5] == [study, rule]]
        annual_rows = [r for r in tables["annual"][1:] if r[3:5] == [study, rule]]
        assert len(entries) == 10 and len(annual_rows) == 130
        totals.append([study, rule, *[f"{np.mean([float(r[i]) for r in entries]):.6f}" for i in (8, 9, 13)],
                       sum(r[-1] for r in entries), sum(r[-1] == 13 for r in entries),
                       min(float(r[12]) for r in annual_rows)])
    tables["summary"] = totals
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.dest / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        print(name, len(rows) - 1)


if __name__ == "__main__":
    main()
