"""Apply the registered ACT/365F expiry and liquidation to the exact step-322 industry books."""
import sys

import numpy as np
import pandas as pd

from portfolio_methods import anniversary as ann
from portfolio_methods import calendar_risk as cr
from portfolio_methods import sector_policy as sec
import split_policy as sp


def new_outcomes(part, windows):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as a:
        assert np.array_equal(a["window"].astype(str), windows)
        paths = {key: a[key] for key in sp.PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz") as c:
        dm = c["dm"]
    old_life = paths["mask"].sum(1).astype(int)
    assert np.array_equal(dm > 0, paths["mask"] > 0)
    dates = ann.date_table(dm)
    paths["delta"], paths["roll"], paths["mask"], status, blocked, delay = ann.prepare(
        paths["S"], paths["sd"], paths["lim"], dm, old_life, *dates)
    ann.verify_delta(paths, dm, old_life, dates)
    ann.verify_exit(dm, paths["lim"], old_life, dates, paths["mask"], paths["roll"], status, delay)
    openpos = ann.open_positions(paths["delta"], paths["mask"], paths["lim"], paths["mk"], paths["roll"], status)
    actual = sp.contract_results(*(paths[key] for key in sp.PATH_FIELDS))
    old_life_trades = actual[:, :, sp.TRADES] * (paths["mask"].sum(1) / old_life)[:, None]
    return actual, status, openpos, old_life_trades


def load_controls(part, labels):
    refs = []
    for di, (group, _) in enumerate(sec.GROUPS):
        full = sec.legacy(part, di)
        with np.load(sp.CACHE / f"fixedsplit_{part}_{group}.npz") as z:
            split = {key: z[key] for key in z.files}
        for item in (full, split):
            assert np.array_equal(item.pop("wins").astype(str), labels)
        refs.append({"N5": full, "split": split})
    return refs


def run(part, budgets):
    windows, industries, original = sec.load_inputs(part)
    labels = np.unique(windows)
    sources = load_controls(part, labels)
    actual, status, openpos, old_life_trades = new_outcomes(part, windows)
    replays = [{rule: {} for rule in books} for books in sources]
    paired = [{rule: [] for rule in books} for books in sources]
    rng = np.random.default_rng(sec.SEEDS[part])
    for j, window in enumerate(labels):
        books = sec.draw_books(rng, np.flatnonzero(windows == window), industries)
        for di, idx in enumerate(books):
            mask, ph = sec.allocation(idx.shape, di, j, 0)
            old_daily = original[idx, sp.DAILY]
            daily = actual[idx, sp.DAILY]
            for rule, phase in (("N5", ph), ("split", np.where(mask, ph, sp.DAILY))):
                archived = sources[di][rule]
                old = sp.aggregate(original[idx, phase], old_daily)
                for key, ref in archived.items():
                    err = np.max(np.abs(old[key] - ref[j]))
                    if err >= 1e-5:
                        raise ValueError(f"Old control failed {part} / {di} / {window} / {rule} / {key}: {err}")
                    check = replays[di][rule]
                    check[key] = max(check.get(key, 0), err)
                metrics = sp.aggregate(actual[idx, phase], daily)
                np.testing.assert_allclose(metrics["V"], metrics["cost_saved"] + metrics["gross_diff"], atol=1e-10, rtol=0)
                metrics["open_names"] = (openpos[idx, phase] != 0).sum(1)
                metrics["daily_open_names"] = (openpos[idx, sp.DAILY] != 0).sum(1)
                metrics["unsettled_names"] = (status[idx] != 0).sum(1)
                metrics["Tr_old_life"] = old_life_trades[idx, phase].mean(1)
                metrics["daily_Tr_old_life"] = old_life_trades[idx, sp.DAILY].mean(1)
                paired[di][rule].append(metrics)
    rows, audits = [], []
    for di, (group, _) in enumerate(sec.GROUPS):
        for rule in ("N5", "split"):
            monthly = paired[di][rule]
            saved = {key: np.stack([r[key] for r in monthly]) for key in monthly[0]}
            checksum = replays[di][rule]
            audits.append(dict(group=group, part=part, rule=rule, **checksum))
            np.savez_compressed(ann.CACHE / f"anniv_{part}_{group}_{rule}.npz", wins=labels, **saved)
            rows.extend(summary_rows(part, group, rule, saved, labels, budgets))
        print(part, group, flush=True)
    return rows, audits


def summary_rows(part, group, rule, saved, labels, budgets):
    rows = []
    for scope, keep in ann.scopes(part, labels):
        cash = budgets.loc[(part, scope)]
        subset = {k: v[keep] for k, v in saved.items()}
        selected = labels[keep]
        row = sp.summarize(group, part, 0, scope, subset, selected, cash.budget)
        row.update(rule=rule, archived_budget=cash.archived_full_budget,
                   archived_budget_pass=min(row["mean_V"], row["mean_Vx"]) >= 0 and
                   min(row["ES"], row["ESx"]) >= -cash.archived_full_budget)
        if part in cr.STRESS:
            row["archived_budget_L12_incl"], row["archived_budget_L12_joint"] = ann.block12(
                selected, subset, cash.archived_full_budget)
        rows.append(row)
    return rows


def refresh(budgets):
    rows = []
    for part in sp.PARTS:
        for group, _ in sec.GROUPS:
            for rule in ("N5", "split"):
                with np.load(ann.CACHE / f"anniv_{part}_{group}_{rule}.npz") as z:
                    labels = z["wins"].astype(str)
                    saved = {key: z[key] for key in z.files if key != "wins"}
                rows.extend(summary_rows(part, group, rule, saved, labels, budgets))
    pd.DataFrame(rows).to_csv(sp.HERE / "sector_anniversary.csv", index=False)


def main():
    ann.CACHE.mkdir(parents=True, exist_ok=True)
    common = pd.read_csv(sp.HERE / "anniversary_budgets.csv").set_index(["part", "scope"])
    if sys.argv[1:] == ["--refresh-budgets"]:
        refresh(common)
        return
    if sys.argv[1:]:
        raise SystemExit("Use --refresh-budgets to update risk limits on saved book P&L.")
    rows, audits = [], []
    for part in sp.PARTS:
        r, a = run(part, common)
        rows.extend(r)
        audits.extend(a)
    pd.DataFrame(rows).to_csv(sp.HERE / "sector_anniversary.csv", index=False)
    pd.DataFrame(audits).to_csv(sp.HERE / "sector_anniversary_replay.csv", index=False)


if __name__ == "__main__":
    main()
