"""Score 500 matched books per month and independently sort each annual P&L series."""

import numpy as np
import pandas as pd

from inputs import CACHE, HERE, MONTHS, P3, sector
from simulator import NOTIONAL, contract_terms, path_ledgers

GROUPS = {
    "r50": "随机50",
    "r100": "随机100",
    "div": "六行业各10",
    "ind_other": "其他行业50",
    "ind_mat": "材料化工50",
    "ind_elec": "电子信息50",
    "ind_equip": "装备制造50",
    "ind_cons": "消费50",
    "small": "低成交额100",
    "large": "高成交额100",
    "lowvol": "低波动100",
    "highvol": "高波动100",
}
RULES = ["daily", "band02", "week05", "ww300", "five", "seven", "half5", "beta5"]
CLOCKS = ("same", "next")
TERMS = ("anniversary", "252")
BOOKS = CACHE / "books"


def memberships(z, month):
    valid = np.flatnonzero(z["dm"][:, 0] == z["first_session"])
    rng = np.random.default_rng([2361, month])
    order = valid[np.argsort(rng.random((500, len(valid))), axis=1)]
    yield "r50", order[:, :50]
    yield "r100", order[:, :100]
    rng = np.random.default_rng([2382, month])
    by_industry = sector.draw_books(rng, valid, z["industry"])
    for (key, _), ids in zip(sector.GROUPS, by_industry):
        if ids.shape[1] == (60 if key == "div" else 50):
            yield key, ids
    for j, (low, high, feature) in enumerate(
        [
            ("small", "large", z["adv"][:, 0]),
            ("lowvol", "highvol", z["history"].std(axis=1)),
        ]
    ):
        sorted_ids = valid[np.argsort(feature[valid], kind="stable")]
        size = len(valid) // 3
        for key, pool in ((low, sorted_ids[:size]), (high, sorted_ids[-size:])):
            rng = np.random.default_rng([3480, j, month])
            if len(pool) >= 100:
                yield (
                    key,
                    pool[np.argsort(rng.random((500, len(pool))), axis=1)[:, :100]],
                )


def allocations(group, ids, history, month):
    g = list(GROUPS).index(group)
    rows, names = ids.shape
    if rows != 500 or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("Invalid portfolio membership")
    phases = 4 + np.random.default_rng([9000, 5, month, g]).integers(5, size=ids.shape)
    seven = 9 + np.random.default_rng([9000, 7, month, g]).integers(7, size=ids.shape)
    block = 10 if group == "div" else names
    slow = np.arange(names) % block < block // 2
    h = history[ids]
    market = h.mean(axis=1)
    denom = np.einsum("bt,bt->b", market, market)
    beta = np.einsum("bnt,bt->bn", h, market) / np.maximum(denom[:, None], 1.0e-15)
    beta = np.where(np.any(h != 0, axis=2), np.abs(beta), 1.0)
    rank = np.argsort(
        np.argsort(beta.reshape(rows, -1, block), axis=-1, kind="stable"),
        axis=-1,
        kind="stable",
    )
    beta_slow = rank.reshape(ids.shape) < block // 2
    return [
        0,
        1,
        2,
        3,
        phases,
        seven,
        np.where(slow, phases, 0),
        np.where(beta_slow, phases, 0),
    ]


def score_month(path, ww_controls):
    with np.load(path) as src:
        z = dict(src)
    month = int(path.stem.replace("-", ""))
    groups = {
        g: (ids, allocations(g, ids, z["history"], month))
        for g, ids in memberships(z, month)
    }
    packed = {g: np.zeros((2, 2, len(RULES), 500, 3)) for g in groups}
    spot, sd, adv = (z[k].astype(float) for k in ("S", "sd", "adv"))
    audit = {}
    for ti, term in enumerate(TERMS):
        delta, width, fix, option = contract_terms(z["dm"], spot, sd, term)
        net, trades, end = path_ledgers(
            spot, sd, adv, z["lim"], z["mk"], z["dm"], delta, width, fix, option
        )
        if not np.isfinite(net).all():
            raise ValueError(f"Nonfinite ledger: {path.stem}")
        if term == "252" and "p0" in z:
            settled = end[0, :, 0] > 0
            error = abs(net[0, settled, 0] / 300 - z["p0"][settled] * 10000)
            audit["max_daily_error_bp"] = error.max(initial=0.0)
            if path.stem in ww_controls:
                reference = ww_controls[path.stem]
                np.testing.assert_array_equal(z["code"], reference.index.to_numpy())
                settled = settled & (end[0, :, 3] > 0)
                error = abs(
                    (net[0, settled, 3] - net[0, settled, 0]) / 300
                    - reference.to_numpy()[settled]
                )
                audit["max_ww_gain_error_bp"] = error.max(initial=0.0)
        for g, (ids, alloc) in groups.items():
            for si, slots in enumerate(alloc):
                a = packed[g][ti, :, si]
                a[:, :, 0] = net[:, ids, slots].sum(axis=2)
                a[:, :, 1] = trades[:, ids, slots].sum(axis=2)
                expires = end[:, ids, slots]
                a[:, :, 2] = np.where(
                    np.all(expires > 0, axis=2), expires.max(axis=2), 0
                )
    np.savez_compressed(BOOKS / path.name, **packed)
    return dict(
        month=path.stem,
        archive=str(z["part"]),
        contracts=len(spot),
        available_first_session=int(np.sum(z["dm"][:, 0] == z["first_session"])),
        **audit,
    )


def annual_scores():
    records, coverage = [], []
    for year in range(2013, 2025):
        months = [BOOKS / f"{year}-{m:02d}.npz" for m in range(1, 13)]
        if not all(p.is_file() for p in months):
            raise ValueError(f"Missing cohort file in {year}")
        data = {g: [] for g in GROUPS}
        for path in months:
            with np.load(path) as z:
                for g in z.files:
                    data[g].append(z[g])
        for g, items in data.items():
            if not items:
                coverage.append(dict(year=year, group=g, months=0))
                continue
            all_books = np.concatenate(items, axis=3)
            names = (
                60 if g == "div" else 50 if g.startswith("ind_") or g == "r50" else 100
            )
            for ti, term in enumerate(TERMS):
                for ci, clock in enumerate(CLOCKS):
                    pnl, ntr, ends = np.moveaxis(all_books[ti, ci], -1, 0)
                    bad = (ends == 0).any(axis=0).sum()
                    coverage.append(
                        dict(
                            year=year,
                            group=g,
                            term=term,
                            clock=clock,
                            months=len(items),
                            books=pnl.shape[1],
                            unfinished_books=bad,
                        )
                    )
                    if len(items) != 12 or bad:
                        continue
                    if pnl.shape != (len(RULES), 6000):
                        raise ValueError("Need 6,000 books per rule")
                    tail = np.partition(pnl, 299, axis=1)[:, :300].mean(axis=1)
                    np.testing.assert_allclose(
                        tail,
                        np.sort(pnl, axis=1)[:, :300].mean(axis=1),
                        atol=1.0e-6,
                        rtol=0,
                    )
                    for si, rule in enumerate(RULES):
                        diff = tail[si] - tail[0]
                        gain = (pnl[si] - pnl[0]).mean()
                        records.append(
                            dict(
                                year=year,
                                group=g,
                                term=term,
                                clock=clock,
                                rule=rule,
                                names=names,
                                books=6000,
                                tail_books=300,
                                daily_tail_cny=tail[0],
                                tail_cny=tail[si],
                                tail_gain_cny=diff,
                                tail_gain_bp=diff / (300 * names),
                                mean_cny=pnl[si].mean(),
                                mean_gain_cny=gain,
                                mean_gain_bp=gain / (300 * names),
                                fills_per_name=ntr[si].mean() / names,
                                last_final_cashflow=int(ends.max()),
                                pass_tail=bool(diff > 0),
                            )
                        )
    return pd.DataFrame(records), pd.DataFrame(coverage)


def ranked(years):
    scores = years.groupby("rule", sort=False).agg(
        avg=("mean_gain_bp", "mean"),
        worst=("tail_gain_bp", "min"),
        fills=("fills_per_name", "mean"),
        passes=("pass_tail", "sum"),
    )
    eligible = scores.loc[scores.worst > 0].sort_values(
        ["avg", "fills"], ascending=[False, True]
    )
    winner = eligible.index[0] if len(eligible) else "daily"
    return winner, scores, len(eligible)


def recommend(annual):
    choices = []
    for (g, term, clock), y in annual.groupby(["group", "term", "clock"]):
        winner, scores, count = ranked(y)
        record = scores.loc[winner]
        train = y[(y.year < 2024) & (y.last_final_cashflow < 20240101)]
        trained = ranked(train)[0] if len(train) else None
        last = y[(y.year == 2024) & (y.rule == trained)]
        choices.append(
            dict(
                group=g,
                term=term,
                clock=clock,
                years=y.year.nunique(),
                year_list=" ".join(map(str, np.sort(y.year.unique()))),
                eligible_alternatives=count,
                recommended=winner,
                mean_gain_bp=record.avg,
                min_tail_gain_bp=record.worst,
                min_tail_year=int(
                    y[y.rule == winner].sort_values("tail_gain_bp").iloc[0].year
                )
                if winner != "daily"
                else None,
                fills_per_name=record.fills,
                daily_fills=scores.loc["daily", "fills"],
                frozen_2024=trained,
                training_years=" ".join(map(str, np.sort(train.year.unique()))),
                frozen_2024_tail_bp=last.tail_gain_bp.iloc[0] if len(last) else np.nan,
                frozen_2024_mean_bp=last.mean_gain_bp.iloc[0] if len(last) else np.nan,
            )
        )
    return pd.DataFrame(choices)


def write(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.8f")


def candidate_scores(annual):
    return (
        annual.groupby(["group", "term", "clock", "rule"], sort=False)
        .agg(
            years=("year", "size"),
            passed_years=("pass_tail", "sum"),
            mean_gain_bp=("mean_gain_bp", "mean"),
            min_tail_gain_bp=("tail_gain_bp", "min"),
            mean_gain_cny=("mean_gain_cny", "mean"),
            min_tail_gain_cny=("tail_gain_cny", "min"),
            average_fills_per_name=("fills_per_name", "mean"),
        )
        .reset_index()
    )


def run():
    BOOKS.mkdir(parents=True, exist_ok=True)
    controls = {}
    for part in ("h1617", "early", "late"):
        feat = pd.read_csv(P3 / f"final_book314/feats_{part}.csv", dtype=str)
        with np.load(P3 / f"final_ww277/runs_{part}.npz") as z:
            feat["diff"] = z["d|300"]
        for w, sub in feat.groupby("window"):
            if w != "last1y":
                controls[w if "-" in w else w + "-01"] = sub.set_index("code")["diff"]
    audit = []
    for path in sorted(MONTHS.glob("*.npz")):
        audit.append(score_month(path, controls))
        if path.stem.endswith("-12"):
            print("Replayed", path.stem[:4], flush=True)
    a = pd.DataFrame(audit)
    if a.max_daily_error_bp.max() > 0.15 or a.max_ww_gain_error_bp.max() > 0.15:
        raise ValueError(
            f"Source replay check failed: {a.nlargest(4, 'max_daily_error_bp')}"
        )
    write(a, "audit.csv")
    annual, cover = annual_scores()
    write(annual, "annual.csv")
    write(cover, "coverage.csv")
    write(recommend(annual), "recommendations.csv")
    write(candidate_scores(annual), "candidate_scores.csv")


if __name__ == "__main__":
    run()
