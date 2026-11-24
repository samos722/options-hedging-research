"""Annual worst-300 net P&L on the original A-share industry books."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hedging_20261123"))
from portfolio_methods import sector_policy as sector

NOTIONAL = 3_000_000
TAIL = 300


def monthly_books(part):
    root = sector.P3
    features = pd.read_csv(root / f"final_book314/feats_{part}.csv",
                           usecols=["code", "window", "ind"], dtype=str)
    if features.isna().any().any() or features.duplicated(["window", "code"]).any():
        raise ValueError(f"Invalid contract roster for {part}")
    windows = features.window.to_numpy()
    labels = np.unique(windows)
    # The trusted local archive stores its issuance labels as an object array.
    with np.load(root / f"final_book283/arr_{part}.npz", allow_pickle=True) as base, \
            np.load(root / f"final_ww277/runs_{part}.npz") as ww, \
            np.load(root / f"final_book283/cal_{part}.npz") as calendar:
        np.testing.assert_array_equal(windows, base["window"].astype(str))
        np.testing.assert_array_equal(np.unique(features.code)[calendar["cidx"]], features.code)
        np.testing.assert_array_equal(ww["c0"], base["c0"])
        np.testing.assert_array_equal(ww["days"], base["mask"].sum(axis=1))
        daily = base["p0"].astype(float) * NOTIONAL
        np.testing.assert_allclose(base["pd0"].sum(axis=1, dtype=float) * NOTIONAL,
                                   daily, atol=4, rtol=0)
        daily_cost_bp = base["c0"].astype(float) * 10_000
        candidate = daily + ww["d|300"] * (NOTIONAL / 10_000)
        at_expiry = (base["roll"][:, 252] != 0) & (ww["days"] > 252)
    if not np.isfinite(daily).all() or not np.isfinite(candidate).all():
        raise ValueError(f"Non-finite contract P&L in {part}")

    controls = {}
    for group, _ in sector.GROUPS:
        with np.load(sector.CACHE / f"fixedsplit_{part}_{group}.npz") as archive:
            np.testing.assert_array_equal(archive["wins"].astype(str), labels)
            controls[group] = archive["cost_daily"]
    rng = np.random.default_rng(sector.SEEDS[part])
    industries = features.ind.to_numpy()
    for j, label in enumerate(labels):
        books = sector.draw_books(rng, np.flatnonzero(windows == label), industries)
        # last1y is a second October 2025 start and cannot fill a missing month.
        if label == "last1y":
            continue
        year, month = map(int, label.split("-")) if "-" in label else (int(label), 1)
        for (group, _), idx in zip(sector.GROUPS, books, strict=True):
            names = 60 if group == "div" else 50
            if idx.shape != (500, names) or (np.diff(np.sort(idx, axis=1)) == 0).any():
                raise ValueError(f"Invalid book membership: {part} {label} {group}")
            # This independently archived per-book cost checks roster and draw order.
            np.testing.assert_allclose(daily_cost_bp[idx].mean(axis=1), controls[group][j],
                                       rtol=0, atol=0.001)
            yield (year, month, group, names, daily[idx].sum(axis=1),
                   candidate[idx].sum(axis=1), (~at_expiry[idx]).any(axis=1))


def run():
    cohorts = {}
    for part in ("h1617", "early", "late"):
        for year, month, group, names, daily, candidate, unexpired in monthly_books(part):
            months = cohorts.setdefault((year, group, names), {})
            if month in months:
                raise ValueError(f"Duplicate month: {year} {month} {group}")
            months[month] = daily, candidate, unexpired

    annual, coverage = [], []
    for (year, group, names), months in sorted(cohorts.items()):
        missing = sorted(set(range(1, 13)) - months.keys())
        daily, candidate, unexpired = (np.concatenate(series) for series in
                                      zip(*(months[m] for m in sorted(months)), strict=True))
        coverage.append(dict(year=year, group=group, observed_months=len(months), books=daily.size,
                             missing_months=" ".join(map(str, missing)), unexpired_books=unexpired.sum()))
        if missing or unexpired.any():
            continue
        if daily.size != 6_000 or candidate.size != 6_000:
            raise ValueError("Annual comparison requires 6,000 matching books")
        di = np.argsort(daily, kind="stable")[:TAIL]
        ci = np.argsort(candidate, kind="stable")[:TAIL]
        daily_tail, ww_tail = daily[di].mean(), candidate[ci].mean()
        difference = ww_tail - daily_tail
        annual.append(dict(year=year, group=group, contracts_per_book=names, books=daily.size,
                           tail_books=TAIL, daily_tail_cny=daily_tail, ww_tail_cny=ww_tail,
                           tail_gain_cny=difference, tail_gain_bp=difference / (names * NOTIONAL / 10_000),
                           mean_gain_cny=(candidate - daily).mean(), common_tail_books=len(set(ci) & set(di)),
                           outcome="pass" if difference > 0 else "tie" if difference == 0 else "fail"))
    pd.DataFrame(annual).to_csv(HERE / "annual.csv", index=False, float_format="%.8f", lineterminator="\n")
    pd.DataFrame(coverage).to_csv(HERE / "coverage.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    run()
