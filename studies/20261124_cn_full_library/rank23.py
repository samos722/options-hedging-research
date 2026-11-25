"""Score all original labels at a common issuance-year gate, then rank by mean."""

from contextlib import ExitStack
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from library23 import HERE, OUT, GROUPS, EXTRA, CAT, old, newer, months
from rulebook import BOOKS, setting
from publish_tail import describe
from publish22 import desc

BASE = "R20-" + f"{sorted(BOOKS).index('daily') + 1:03}"
KEYS = [
    "group",
    "year",
    "sid",
    "books",
    "mean_cny",
    "tail_cny",
    "gain_bp",
    "tail_gain_bp",
    "saved_bp",
    "linear_saved_bp",
]


def save(frame, name):
    kwargs = (
        {"compression": {"method": "gzip", "compresslevel": 6, "mtime": 0}} if name.endswith(".gz") else {}
    )
    frame.to_csv(HERE / name, index=False, float_format="%.9f", lineterminator="\n", **kwargs)


def catalog():
    rows = []
    for stage, names in [(20, sorted(BOOKS)), *CAT.items()]:
        for i, name in enumerate(names, 1):
            instruction = setting(name)[1] if stage == 20 else (describe(name) if stage == 21 else desc(name))
            rows.append(dict(sid=f"R{stage}-{i:03}", stage=stage, rule=name, instruction=instruction))
    result = pd.DataFrame(rows)
    assert len(result) == 1841 and result.sid.is_unique and not result.duplicated(["stage", "rule"]).any()
    return result


def complete_year(y, cat):
    dest = OUT / "annual"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{y}.csv"
    dates = months(y)
    rows = []
    for stage in CAT:
        labels = cat.loc[cat.stage.eq(stage), "sid"].tolist()
        with ExitStack() as stack:
            files = [stack.enter_context(np.load(OUT / str(stage) / f"{m}.npz")) for m in dates]
            assert all(f["names"].tolist() == CAT[stage] for f in files)
            for j, g in enumerate(EXTRA):
                cash = np.concatenate([f[g] for f in files])
                daily = np.concatenate([f["daily"][500 * j : 500 * (j + 1)] for f in files])
                k = len(daily) // 20
                net = cash[:, :, 0]
                avg = cash.mean(axis=0)
                base = daily.mean(axis=0)
                tail = np.partition(net, k - 1, axis=0)[:k].mean(axis=0)
                dtail = np.sort(daily[:, 0])[:k].mean()
                den = GROUPS[g] * old.N / 10000
                rows.append(
                    pd.DataFrame(
                        dict(
                            group=g,
                            year=y,
                            sid=labels,
                            books=len(daily),
                            mean_cny=avg[:, 0],
                            tail_cny=tail,
                            gain_bp=(avg[:, 0] - base[0]) / den,
                            tail_gain_bp=(tail - dtail) / den,
                            saved_bp=(base[1] - avg[:, 1]) / den,
                            linear_saved_bp=(base[2] - avg[:, 2]) / den,
                        )
                    )
                )
    tmp = path.with_suffix(".partial.csv")
    pd.concat(rows)[KEYS].to_csv(tmp, index=False, float_format="%.9f", lineterminator="\n")
    tmp.replace(path)
    return path


def annual(cat):
    parts = []
    for stage, p in [(20, old.PREV), (21, old.HERE), (22, newer.HERE)]:
        x = pd.read_csv(p / "annual.csv")
        x = x.merge(cat.loc[cat.stage.eq(stage), ["rule", "sid"]], on="rule", validate="m:1")
        parts.append(x[KEYS])
    for y in range(2013, 2026):
        p = OUT / "annual" / f"{y}.csv"
        if not p.exists():
            p = complete_year(y, cat)
        parts.append(pd.read_csv(p))
    a = pd.concat(parts, ignore_index=True).sort_values(["group", "sid", "year"]).reset_index(drop=True)
    assert len(a) == 10 * 1841 * 13 and not a.duplicated(["group", "sid", "year"]).any()
    assert np.isfinite(a.select_dtypes("number")).all().all()
    assert (a.books == np.where(a.year.isin([2016, 2025]), 5500, 6000)).all()
    assert a[a.sid.eq(BASE)][["gain_bp", "tail_gain_bp", "saved_bp"]].eq(0).all().all()
    # All published values reproduce the benchmark series from the same group and year.
    base = a[a.sid.eq(BASE)].set_index(["group", "year"])
    join = a.join(base[["mean_cny", "tail_cny"]], on=["group", "year"], rsuffix="_daily")
    den = a.group.map(GROUPS) * old.N / 10000
    for field, delta in [("mean_cny", "gain_bp"), ("tail_cny", "tail_gain_bp")]:
        np.testing.assert_allclose(
            (join[field] - join[field + "_daily"]) / den, join[delta], rtol=1e-9, atol=3e-8
        )
    return a


def summarize(a):
    key = ["group", "sid"]
    t = a.assign(mean_ok=a.gain_bp >= 0, tail_ok=a.tail_gain_bp > 0)
    t["joint"] = t.mean_ok & t.tail_ok
    gb = t.groupby(key, sort=False)
    cols = ["mean_cny", "tail_cny", "gain_bp", "tail_gain_bp", "saved_bp", "linear_saved_bp"]
    s = t[cols].mul(t.books, axis=0).groupby([t.group, t.sid]).sum().div(gb.books.sum(), axis=0)
    s["holding_bp"] = s.gain_bp - s.saved_bp
    s["min_tail_bp"] = gb.tail_gain_bp.min()
    s["min_mean_bp"] = gb.gain_bp.min()
    s["weak_year"] = t.loc[gb.tail_gain_bp.idxmin(), key + ["year"]].set_index(key).year
    s["mean_years"] = gb.mean_ok.sum()
    s["tail_years"] = gb.tail_ok.sum()
    s["joint_years"] = gb.joint.sum()
    return s.reset_index()


def winner(s, n, inc=None):
    ok = s[s.joint_years.eq(n)].sort_values(["gain_bp", "sid"], ascending=[False, True])
    if ok.empty:
        return BASE
    best = ok.iloc[0]
    # Ledger arithmetic across two replay engines can differ below a billionth of a bp.
    equal = ok[
        np.isclose(ok.gain_bp, best.gain_bp, rtol=0, atol=1e-9)
        & np.isclose(ok.min_tail_bp, best.min_tail_bp, rtol=0, atol=1e-9)
        & np.isclose(ok.saved_bp, best.saved_bp, rtol=0, atol=1e-9)
    ]
    return inc if inc in equal.sid.values else equal.sid.min()


def main():
    cat = catalog()
    save(cat, "catalog.csv")
    a = annual(cat)
    save(a, "annual.csv.gz")
    # Group aliases on observed cash results only, without excluding any labels from selection.
    signatures = a.pivot(
        index="sid",
        columns=["group", "year"],
        values=["gain_bp", "tail_gain_bp", "saved_bp", "linear_saved_bp"],
    )
    pairs = cKDTree(signatures).query_pairs(1e-7, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(signatures), len(signatures)))
    _, component = connected_components(graph, directed=False)
    canonical = signatures.index.to_series().groupby(component).transform("min")
    for names in canonical.groupby(canonical).groups.values():
        if len(names) > 1:
            assert np.ptp(signatures.loc[names].to_numpy(), axis=0).max() <= 1e-7
    save(canonical[canonical.index != canonical].rename("same_results_as").reset_index(), "aliases.csv")
    s = summarize(a)
    save(s, "all_rules.csv")
    early = summarize(a[a.year <= 2019])
    late = summarize(a[a.year >= 2021]).set_index(["group", "sid"])
    previous20 = pd.read_csv(old.PREV / "decisions.csv").set_index("group")
    previous22 = pd.read_csv(newer.HERE / "decisions.csv").query("role == 'joint'").set_index("group")
    key = cat.set_index(["stage", "rule"]).sid
    decisions = []
    for g, n in GROUPS.items():
        prev = (20, previous20.loc[g, "rule"]) if g in EXTRA else (22, previous22.loc[g, "rule"])
        inc = key.loc[prev]
        block = s[s.group == g]
        best = winner(block, 13, inc)
        ranked = block.set_index("sid")
        b, o = ranked.loc[best], ranked.loc[inc]
        outcome = dict(
            group=g,
            stocks=n,
            previous=inc,
            winner=best,
            changed=best != inc,
            passing=(block.joint_years == 13).sum(),
            distinct_passing=block.loc[block.joint_years.eq(13), "sid"].map(canonical).nunique(),
            gain_bp=b.gain_bp,
            saved_bp=b.saved_bp,
            holding_bp=b.holding_bp,
            previous_gain_bp=o.gain_bp,
            previous_saved_bp=o.saved_bp,
            min_tail_bp=b.min_tail_bp,
            previous_min_tail_bp=o.min_tail_bp,
            weak_year=b.weak_year,
            min_mean_bp=b.min_mean_bp,
            previous_rule=prev[1],
            winner_rule=cat.set_index("sid").loc[best, "rule"],
            gain_cny=b.gain_bp * n * old.N / 10000,
            saved_cny=b.saved_bp * n * old.N / 10000,
            saved_share=b.saved_bp / b.gain_bp if b.gain_bp > 0 else np.nan,
        )
        for col in ["gain_bp", "saved_bp", "linear_saved_bp", "holding_bp"]:
            value = b[col] - o[col]
            outcome["increment_" + col] = value
            outcome["increment_" + col.replace("_bp", "_cny")] = value * n * old.N / 10000
        assert outcome["increment_gain_bp"] >= -1e-8
        outcome["increment_fee_share"] = (
            outcome["increment_saved_bp"] / outcome["increment_gain_bp"]
            if outcome["increment_gain_bp"] > 1e-8
            else np.nan
        )
        outcome["increment_impact_saved_bp"] = (
            outcome["increment_saved_bp"] - outcome["increment_linear_saved_bp"]
        )
        np.testing.assert_allclose(
            outcome["increment_gain_bp"],
            outcome["increment_saved_bp"] + outcome["increment_holding_bp"],
            atol=2e-8,
        )
        train = winner(early[early.group == g], 7)
        lv = late.loc[g, train]
        outcome.update(
            early_rule=train,
            later_joint_years=lv.joint_years,
            later_gain_bp=lv.gain_bp,
            later_min_tail_bp=lv.min_tail_bp,
        )
        np.testing.assert_allclose(
            o.gain_bp, previous20.loc[g, "gain_bp"] if g in EXTRA else previous22.loc[g, "gain_bp"], atol=2e-8
        )
        decisions.append(outcome)
    d = pd.DataFrame(decisions)
    save(d, "decisions.csv")
    print(
        d[
            ["group", "previous", "winner", "increment_gain_bp", "increment_saved_bp", "min_tail_bp"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
