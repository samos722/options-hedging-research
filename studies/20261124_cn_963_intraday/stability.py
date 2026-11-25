"""Month-cluster sensitivity of the selected fixed rules, without reselecting in a resample."""

import numpy as np
import pandas as pd
from numba import njit
from cohorts import CACHE, GROUPS, N
from market_sources import HERE
from score_intraday import YEARS, STORES, months


@njit(cache=True)
def resampled_es(sorted_pnl, labels, count, k):
    result = np.zeros(len(count))
    for b in range(len(count)):
        remaining = k
        for j, v in enumerate(sorted_pnl):
            used = min(remaining, count[b, labels[j]])
            result[b] += v * used
            remaining -= used
            if remaining == 0:
                break
        result[b] /= k
    return result


def main():
    w = pd.read_csv(HERE / "decisions.csv").set_index("group")
    allrules = pd.read_csv(HERE / "all_rules.csv")
    rows = []
    for g, n in GROUPS.items():
        # For groups without a qualifying candidate, inspect the nearest non-daily alternative.
        winner = w.loc[g, "rule"]
        if winner == "daily":
            winner = allrules[allrules.group.eq(g) & allrules.rule.ne("daily")].iloc[0].rule
        rng = np.random.default_rng(4838)
        passed = np.ones(1000, bool)
        monthly = monthly_tail = 0
        observed = []
        for y in YEARS:
            dates = months(y)
            picks = {}
            for store in STORES:
                with np.load(CACHE / store / f"{dates[0]}.npz") as f:
                    labels = f["names"].tolist()
                needed = [(k, labels.index(k)) for k in ("daily", winner) if k in labels]
                if not needed:
                    continue
                tmp = {k: [] for k, _ in needed}
                for m in dates:
                    with np.load(CACHE / store / f"{m}.npz") as f:
                        v = f[g]
                    for k, col in needed:
                        tmp[k].append(v[:, col, 0])
                picks.update({k: np.array(vals) for k, vals in tmp.items()})
            d, c = picks["daily"], picks[winner]
            mn = (c - d).mean(axis=1)
            md = np.sort(c, axis=1)[:, :25].mean(axis=1) - np.sort(d, axis=1)[:, :25].mean(axis=1)
            monthly += int(((md > 0) & (mn >= 0)).sum())
            monthly_tail += int((md > 0).sum())
            cnt = rng.multinomial(len(dates), np.ones(len(dates)) / len(dates), size=1000)
            ids = np.repeat(np.arange(len(dates)), 500)

            def tail(v):
                order = np.argsort(v, axis=None)
                return resampled_es(v.ravel()[order], ids[order], cnt, len(ids) // 20)

            gain = cnt @ mn / len(dates)
            margin = tail(c) - tail(d)
            passed &= (gain >= 0) & (margin > 0)
            observed.extend(
                [
                    dict(
                        group=g,
                        rule=winner,
                        cohort=m,
                        mean_diff_bp=v / (n * N / 10000),
                        tail_diff_bp=t / (n * N / 10000),
                    )
                    for m, v, t in zip(dates, mn, md)
                ]
            )
        rows.append(
            dict(
                group=g,
                rule=winner,
                selected=w.loc[g, "rule"] != "daily",
                joint_months=monthly,
                tail_months=monthly_tail,
                sampled_months=154,
                replicates=len(passed),
                all13_rate=passed.mean(),
            )
        )
        if g == next(iter(GROUPS)):
            monthly_data = []
        monthly_data.extend(observed)
    pd.DataFrame(rows).to_csv(HERE / "stability.csv", index=False, lineterminator="\n")
    pd.DataFrame(monthly_data).to_csv(
        HERE / "winner_months.csv", index=False, lineterminator="\n", float_format="%.9f"
    )


if __name__ == "__main__":
    main()
