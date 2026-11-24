"""Recompute the US handoff table from the per-window ledgers with the standard library only.

Shows what the headline rests on: the split between modelled fee savings and the
holding difference, the windows that set the tail, and the result by formation year.
Read-only; prints a short report.
"""

import csv
import gzip
import io
import math
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGERS = HERE.parent / "hedging_20261123/delta_bands"
SOURCES = ("2019", "2021", "2023", "2025", "recovered", "identified")
SELECTION_YEARS = ("2021", "2025")  # the years the 0.02 band was first formed on


def windows(per_share=0.005, minimum=0.35):
    rows = []
    for tag in SOURCES:
        root = HERE.parents[1]
        path = (LEDGERS / f"us_calendar_fee_{tag}.csv.gz").relative_to(root)
        archived = subprocess.check_output(["git", "-C", str(root), "show", f"pre-prune-20261124:{path.as_posix()}"])
        with gzip.open(io.BytesIO(archived), "rt", encoding="utf-8") as stream:
            rows += [
                r
                for r in csv.DictReader(stream)
                if abs(float(r["per_share"]) - per_share) < 1e-12 and abs(float(r["minimum"]) - minimum) < 1e-12
            ]
    return rows


def es95(losses):
    """Discrete expected shortfall: mean of the worst 5% probability mass."""
    left = mass = 0.05 * len(losses)
    total = 0.0
    for loss in sorted(losses, reverse=True):
        weight = min(1.0, left)
        total += weight * loss
        left -= weight
        if left <= 1e-12:
            break
    return total / mass


def column(rows, name):
    return [float(r[name]) for r in rows]


def mean_t(values):
    mu = sum(values) / len(values)
    sd = math.sqrt(sum((x - mu) ** 2 for x in values) / (len(values) - 1))
    return mu, mu / (sd / math.sqrt(len(values)))


def es_change(rows):
    return es95(column(rows, "alt_loss_bp")) - es95(column(rows, "daily_loss_bp"))


def bootstrap(rows, draws=4000):
    sample = sorted(es_change([random.choice(rows) for _ in rows]) for _ in range(draws))
    return sample[int(0.025 * draws)], sample[int(0.975 * draws) - 1], sum(x >= 0 for x in sample) / draws


def main():
    random.seed(3)
    rows = windows()
    for names in ("50", "100"):
        book = [r for r in rows if r["names"] == names]
        net, t_net = mean_t(column(book, "net_gain_bp"))
        saved, t_saved = mean_t(column(book, "cost_saved_bp"))
        hold, t_hold = mean_t(column(book, "holding_bp"))
        print(
            f"US {names} names: {len(book)} windows | net {net:+.3f} bp (t {t_net:.1f}, about {25 * net:.1f} bp a year)"
            f" = fee saving {saved:+.3f} (t {t_saved:.0f}) + holding {hold:+.3f} (t {t_hold:.1f})"
            f" | whole-book ES95 change {es_change(book):+.3f}"
        )
        worst = sorted(book, key=lambda r: -float(r["daily_loss_bp"]))[:4]
        print("   tail windows:", ", ".join(f"{r['signal']} ({float(r['daily_loss_bp']):.0f} bp)" for r in worst))
        for label, keep in (("formation years 2021+2025", True), ("other years 2019+2023", False)):
            part = [r for r in book if (r["signal"][:4] in SELECTION_YEARS) == keep]
            low, high, share = bootstrap(part)
            print(
                f"   {label}: {len(part)} windows, net {mean_t(column(part, 'net_gain_bp'))[0]:+.3f},"
                f" ES95 change {es_change(part):+.3f} [{low:+.2f}, {high:+.2f}], P(no improvement) {share:.2f}"
            )


if __name__ == "__main__":
    main()
