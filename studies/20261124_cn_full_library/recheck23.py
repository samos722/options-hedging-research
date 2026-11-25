"""Reconstruct winners, prior comparators and whole-month uncertainty on matched books."""

from collections import defaultdict
import numpy as np
import pandas as pd

from library23 import HERE, GROUPS, CAT, old, folder, months
from score_intraday import STORES
from rank23 import BASE, save
from stability import resampled_es
from verify_frontier import replay
from verify_tail import book


def locations(cat, g):
    indices = {}
    for store in STORES:
        path = old.CACHE / store
        with np.load(path / "201301.npz") as f:
            for j, name in enumerate(f["names"].tolist()):
                assert (20, name) not in indices
                indices[20, name] = (path, j)
    for stage, names in CAT.items():
        for j, name in enumerate(names):
            indices[stage, name] = (folder(stage, g), j)
    return {r.sid: indices[r.stage, r.rule] for r in cat.itertuples()}


def accruals(m, g, look, ids):
    paths = defaultdict(list)
    for sid in sorted(set(ids)):
        path, i = look[sid]
        paths[path].append((sid, i))
    out = {}
    for folder_name, requests in paths.items():
        with np.load(folder_name / f"{m}.npz") as f:
            v = f[g]
            for sid, idx in requests:
                out[sid] = v[:, idx].copy()
    return np.stack([out[s] for s in ids], axis=1)


def main():
    d = pd.read_csv(HERE / "decisions.csv")
    cat = pd.read_csv(HERE / "catalog.csv")
    keys = cat.set_index(["stage", "rule"]).sid
    cross = [
        keys.loc[(stage, rule)]
        for period in (5, 10, 15)
        for stage, rule in [(20, f"period{period}_week0.05"), (21, f"A{period}F_100_none_0_none")]
    ]
    a = pd.read_csv(HERE / "annual.csv.gz").set_index(["group", "year", "sid"])
    out, calendar, checks = [], [], []
    panel = old.load()
    funds = {code: old.fund(code) for code in old.CODES}
    for rr in d.itertuples():
        g = rr.group
        den = GROUPS[g] * old.N / 10000
        look = locations(cat, g)
        chosen = cat.set_index("sid").loc[rr.winner]
        ids = [BASE, rr.previous, rr.winner]
        rng = np.random.default_rng(4838)
        passed = np.ones((1000, 2), dtype=bool)
        uplift_boot = np.zeros(1000)
        all_means = []
        for year in range(2013, 2026):
            dates = months(year)
            block = []
            max_error = 0.0
            full_check = year == rr.weak_year and chosen.stage in (21, 22)
            for m in dates:
                values = accruals(m, g, look, ids + cross)
                np.testing.assert_allclose(values[:, 3::2], values[:, 4::2], rtol=1e-10, atol=0.0002)
                cash = values[:, :3]
                block.append(cash)
                if full_check:
                    z = old.prepare(panel, m)
                    if chosen.stage == 22:
                        daily, rule = replay(z, g, chosen.rule, funds)
                    else:
                        code = chosen.rule.split("_")[2]
                        daily, rule = book(z, g, chosen.rule, funds.get(code, funds["159915"]))
                    for v, reference in [(cash[:, 0], daily), (cash[:, 2], rule)]:
                        max_error = max(max_error, float(np.max(np.abs(v - reference))))
                        np.testing.assert_allclose(v, reference, rtol=0, atol=0.002)
            v = np.stack(block)
            n = len(dates) * 500
            k = n // 20
            counts = rng.multinomial(len(dates), np.ones(len(dates)) / len(dates), size=1000)
            labels = np.repeat(np.arange(len(dates)), 500)
            net = v[:, :, :, 0]
            means = net.mean(axis=1)
            avg = v.reshape(-1, 3, 3).mean(axis=0)
            bottom = np.sort(net.reshape(-1, 3), axis=0)[:k].mean(axis=0)
            monthly_es = np.sort(net, axis=1)[:, :25].mean(axis=1)
            all_means.append(avg * len(dates) / 154)

            def resample_es(x):
                order = np.argsort(x, axis=None)
                return resampled_es(x.ravel()[order], labels[order], counts, k)

            es0 = resample_es(net[:, :, 0])
            for j in [1, 2]:
                avg_diff = (avg[j, 0] - avg[0, 0]) / den
                tail_diff = (bottom[j] - bottom[0]) / den
                row = a.loc[g, year, ids[j]]
                np.testing.assert_allclose(
                    [avg_diff, tail_diff, (avg[0, 1] - avg[j, 1]) / den],
                    [row.gain_bp, row.tail_gain_bp, row.saved_bp],
                    rtol=0,
                    atol=2e-7,
                )
                passed[:, j - 1] &= ((counts @ (means[:, j] - means[:, 0])) >= 0) & (
                    (resample_es(net[:, :, j]) - es0) > 0
                )
            uplift_boot += counts @ ((means[:, 2] - means[:, 1]) / den) / 154
            for j, m in enumerate(dates):
                calendar.append(
                    dict(
                        group=g,
                        month=m,
                        previous_gain_bp=(means[j, 1] - means[j, 0]) / den,
                        gain_bp=(means[j, 2] - means[j, 0]) / den,
                        previous_tail_bp=(monthly_es[j, 1] - monthly_es[j, 0]) / den,
                        tail_bp=(monthly_es[j, 2] - monthly_es[j, 0]) / den,
                    )
                )
            if year == rr.weak_year:
                cent = np.sort(np.rint(net.reshape(-1, 3) * 100), axis=0)[:k].mean(axis=0) / 100
                checks.append(
                    dict(
                        group=g,
                        winner=rr.winner,
                        year=year,
                        books=n,
                        tail_books=k,
                        cash_replay_books=n if full_check else 0,
                        max_error_cny=max_error if full_check else np.nan,
                        tail_win_cny=(cent[2] - cent[0]),
                        prior_tail_win_cny=(cent[1] - cent[0]),
                    )
                )
                assert cent[2] > cent[0]
        av = np.sum(all_means, axis=0)
        np.testing.assert_allclose(
            [(av[2, 0] - av[1, 0]) / den, (av[1, 1] - av[2, 1]) / den],
            [rr.increment_gain_bp, rr.increment_saved_bp],
            rtol=0,
            atol=2e-7,
        )
        mframe = pd.DataFrame(calendar)
        mframe = mframe[mframe.group == g]
        out.append(
            dict(
                group=g,
                prior_boot=passed[:, 0].mean(),
                winner_boot=passed[:, 1].mean(),
                paired_gain_positive=(uplift_boot > 0).mean() if rr.changed else np.nan,
                uplift_p05_bp=np.quantile(uplift_boot, 0.05),
                uplift_p95_bp=np.quantile(uplift_boot, 0.95),
                prior_joint_months=((mframe.previous_gain_bp >= 0) & (mframe.previous_tail_bp > 0)).sum(),
                joint_months=((mframe.gain_bp >= 0) & (mframe.tail_bp > 0)).sum(),
            )
        )
        print(g, flush=True)
    save(pd.DataFrame(out), "stability.csv")
    save(pd.DataFrame(calendar), "monthly.csv")
    save(pd.DataFrame(checks), "verification.csv")


if __name__ == "__main__":
    main()
