"""Reconstruct step 322's industry books and test the preregistered split on the same contracts."""
import numpy as np
import pandas as pd

from portfolio_methods import calendar_risk
from split_policy import HERE, P3, CACHE, PATH_FIELDS, DAILY, contract_results, aggregate, summarize, tail_mean

SEEDS = {"h1617": 2381, "early": 2382, "late": 2383, "h1315": 2380}
GROUPS = (("div", None), ("ind_other", "其他"), ("ind_mat", "材料化工"),
          ("ind_elec", "电子信息"), ("ind_equip", "装备制造"), ("ind_cons", "消费"))
BOOKS = 500


def load_inputs(part):
    folder = P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as a:
        windows = a["window"].astype(str)
        paths = {key: a[key] for key in PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz", allow_pickle=True) as c:
        first_dates = c["dm"][:, 0]
        indices = c["cidx"]
        assert np.isin(first_dates, c["cal"]).all()
    assert np.array_equal(paths["mask"] > 0, np.arange(paths["S"].shape[1])[None, :] < paths["mask"].sum(axis=1)[:, None])
    features = pd.read_csv(P3 / f"final_book314/feats_{part}.csv", dtype={"code": str, "window": str})
    assert not features[["code", "window", "ind"]].isna().any().any()
    assert not features.duplicated(["code", "window"]).any()
    assert features.groupby("code").ind.nunique().eq(1).all()
    assert np.array_equal(np.unique(features.code)[indices], features.code)
    assert np.array_equal(features.window, windows)
    for field in ("adv", "sd"):
        np.testing.assert_allclose(features[field], paths[field][:, 0], rtol=1e-6, atol=0)
    calendar_months = np.array([calendar_risk.month_number(w) for w in windows])
    expected = (calendar_months // 12) * 100 + calendar_months % 12 + 1
    exceptions = list(zip(features.code[first_dates // 100 != expected], windows[first_dates // 100 != expected],
                          first_dates[first_dates // 100 != expected]))
    assert exceptions == ([("300353", "last1y", 20251103)] if part == "late" else [])
    by_code = features.set_index("code").ind
    for code, ind in (("002291", "电子信息"), ("002044", "医药")):
        if code in by_code:
            assert (features.loc[features.code == code, "ind"] == ind).all()
    assert set(features.ind) == {n for _, n in GROUPS if n} | {"医药"}
    return windows, features.ind.to_numpy(), contract_results(*(paths[k] for k in PATH_FIELDS))


def draw_books(rng, ids, sectors):
    """PCG64 state recovered against the legacy full-N5 books. Each skipped block is 500×universe."""
    pools = {name: ids[sectors[ids] == name] for name in np.unique(sectors[ids])}
    assert len(pools) == 6

    def choose(pool, count):
        return pool[np.argsort(rng.random((BOOKS, len(pool))), axis=1)[:, :count]]

    rng.bit_generator.advance(BOOKS * len(ids))
    diversified = np.concatenate([choose(pool, 10) for pool in pools.values()], axis=1)
    assert diversified.shape == (BOOKS, 60)
    rng.bit_generator.advance(BOOKS * len(ids))
    return [diversified] + [choose(pools[code], 50) for _, code in GROUPS[1:]]


def legacy_budget_draws(part, windows, labels):
    """Recover step-272 random-50 budget anchor in the original six-industry PCG64 stream."""
    if part == "h1315":
        raise ValueError("The 2013–15 budget anchor uses step 308")
    feature = pd.read_csv(P3 / f"final_book314/feats_{part}.csv", dtype={"window": str})
    assert np.array_equal(feature.window, windows)
    industries = feature.ind.to_numpy()
    rng = np.random.default_rng(SEEDS[part])
    for w in labels:
        ids = np.flatnonzero(windows == w)
        rng.bit_generator.advance(2 * BOOKS * len(ids))
        selected = ids[np.argsort(rng.random((BOOKS, len(ids))), axis=1)[:, :50]]
        rng.bit_generator.advance(BOOKS * int(np.count_nonzero(industries[ids] != "医药")))
        yield selected


def allocation(shape, group_id, cohort, k):
    phase_rng = np.random.default_rng([9000 + k, 5, cohort, group_id])
    phases = phase_rng.integers(0, 5, size=shape)
    parts = 6 if group_id == 0 else 1
    width = shape[1] // parts
    slow = np.zeros((shape[0], parts, width), dtype=bool)
    if k == 0:
        slow[:, :, :width // 2] = True
    else:
        allocation_rng = np.random.default_rng([20261123, group_id, cohort, k, 50])
        sort_order = np.argsort(allocation_rng.random(slow.shape), axis=2)
        np.put_along_axis(slow, sort_order[:, :, :width // 2], True, axis=2)
    assert np.all(slow.sum(axis=2) == width // 2)
    return slow.reshape(shape), phases


def legacy(part, group_id):
    with np.load(P3 / f"final_book322/{part}_{group_id}_N5_H0.05.npz") as z:
        return {k: z[k] for k in ("wins", "V", "Vx", "Tr")}


def run(part, budget):
    windows, sectors, outcomes = load_inputs(part)
    labels = np.unique(windows)
    actual = [legacy(part, group_id) for group_id in range(len(GROUPS))]
    assert all(np.array_equal(item["wins"].astype(str), labels) for item in actual)
    rng = np.random.default_rng(SEEDS[part])
    controls = [[] for _ in GROUPS]
    results = [[[] for k in range(6)] for _ in GROUPS]
    counts = [[] for _ in GROUPS]
    for j, window in enumerate(labels):
        books = draw_books(rng, np.flatnonzero(windows == window), sectors)
        for di, idx in enumerate(books):
            counts[di].append(idx.shape[1])
            daily = outcomes[idx, DAILY]
            for k in range(6):
                slow, phases = allocation(idx.shape, di, j, k)
                every_five = outcomes[idx, phases]
                if k == 0:
                    control = aggregate(every_five, daily)
                    for key in ("V", "Vx", "Tr"):
                        np.testing.assert_allclose(control[key], actual[di][key][j], rtol=0,
                                                   atol=0.00001 if key != "Tr" else 1e-8)
                    controls[di].append(control)
                selected = np.where(slow[:, :, None], every_five, daily)
                results[di][k].append(aggregate(selected, daily))
    rows, audit = [], []
    for di, (group, _) in enumerate(GROUPS):
        fullslow = {m: np.stack([a[m] for a in controls[di]]) for m in controls[di][0]}
        old = actual[di]
        check = dict(part=part, group=group, cohorts=len(labels), books_per_cohort=BOOKS,
                     min_names=min(counts[di]), max_names=max(counts[di]), reduced_cohorts=sum(n < 50 for n in counts[di]),
                     old_mean=old["V"].mean(), old_ES=tail_mean(old["V"]),
                     old_mean_x=old["Vx"].mean(), old_ESx=tail_mean(old["Vx"]), old_Tr=old["Tr"].mean(),
                     mean_diff=fullslow["V"].mean()-old["V"].mean(), ES_diff=tail_mean(fullslow["V"])-tail_mean(old["V"]),
                     mean_x_diff=fullslow["Vx"].mean()-old["Vx"].mean(), ESx_diff=tail_mean(fullslow["Vx"])-tail_mean(old["Vx"]))
        check.update({f"max_error_{m}": np.max(np.abs(old[m]-fullslow[m])) for m in ("V", "Vx", "Tr")})
        audit.append(check)
        for k, monthly in enumerate(results[di]):
            saved = {key: np.stack([m[key] for m in monthly]) for key in monthly[0]}
            np.testing.assert_allclose(saved["V"], saved["gross_diff"] + saved["cost_saved"], atol=1e-9, rtol=0)
            out = (CACHE / f"fixedsplit_{part}_{group}.npz" if k == 0 else
                   CACHE / "sector_phases" / f"fixedsplit_{part}_{group}_k{k}.npz")
            # k=0 stores the auditable execution cost components. All randomisations store book-level P&L.
            fields = saved if k == 0 else {name: saved[name] for name in ("V", "Vx", "Tr")}
            np.savez_compressed(out, wins=labels, **fields)
            rows.append(summarize(group, part, k, "full", saved, labels, budget))
            if part == "late":
                keep = ~np.isin(labels, list(calendar_risk.CUTOFF))
                rows.append(summarize(group, part, k, "trim", {n: x[keep] for n, x in saved.items()}, labels[keep], budget))
        print(part, group, "max replay error bp", format(check["max_error_V"], ".3g"), flush=True)
    return rows, audit


def phase_ranges(table):
    metrics = ["mean_V", "ES", "mean_Vx", "ESx", "mean_Tr", "mean_cost_saved",
               "reserve_fraction", "L6_incl", "L12_incl", "L24_incl", "L12_joint"]
    ranges = table.groupby(["group", "part", "scope"])[metrics].agg(["min", "max"])
    ranges.columns = ["_".join(names) for names in ranges.columns]
    return ranges


def main():
    (CACHE / "sector_phases").mkdir(parents=True, exist_ok=True)
    rows, audit = [], []
    budget = calendar_risk.budgets()
    for part in SEEDS:
        r, a = run(part, budget[part])
        rows.extend(r)
        audit.extend(a)
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "sector_summary.csv", index=False)
    phase_ranges(summary).to_csv(HERE / "sector_phase_ranges.csv")
    pd.DataFrame(audit).to_csv(HERE / "sector_control.csv", index=False)


if __name__ == "__main__":
    main()
