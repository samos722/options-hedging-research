"""Compare complete implementations before aggregating tails across assignment seeds."""

import numpy as np
import pandas as pd
from numba import njit

from paired_books import HERE, MONTHS, OUT, SEEDS


def es(values):
    # Each row is one complete strategy over an integral number of 20-book blocks.
    k = values.shape[-1] // 20
    assert k * 20 == values.shape[-1]
    return np.partition(values, k-1, axis=-1)[..., :k].mean(axis=-1)


def block_weights():
    months = pd.PeriodIndex([str(m) for m in MONTHS], freq="M")
    calendar = pd.period_range(months[0], months[-1], freq="M")
    n = len(calendar)
    indices = calendar.get_indexer(months)
    rng = np.random.default_rng(3602)
    starts = rng.integers(n, size=(3000, (n+11)//12, 1))
    blocks = ((starts + np.arange(12)) % n).reshape(len(starts), -1)[:, :n]
    return np.stack([np.bincount(draw, minlength=n)[indices] for draw in blocks])


@njit(cache=True)
def weighted_tails(values, months, weights):
    tails = np.empty(len(weights))
    for i in range(len(weights)):
        n = weights[i].sum() * 25
        total = 0.0
        left = n
        for j in range(len(values)):
            count = min(left, weights[i, months[j]])
            total += values[j] * count
            left -= count
            if left == 0:
                break
        tails[i] = total / n
    return tails


def bootstrap_es(values, weights):
    flat = values.ravel()
    order = np.argsort(flat)
    return weighted_tails(flat[order], order // 500, weights)


def by_period(daily, ranked, rand):
    # rand is seed x book. rank and daily share the same book order.
    rank_gain = ranked - daily
    random_gain = rand - daily
    own = es(ranked) - es(rand)
    relative = es(rank_gain) - es(random_gain)
    return dict(rank_net_es=es(ranked), random_net_es=es(rand), net_es_diff=own,
                rank_daily_gain=rank_gain.mean(), random_daily_gain=random_gain.mean(axis=1),
                rank_daily_es=es(rank_gain), random_daily_es=es(random_gain), daily_gain_es_diff=relative,
                rank_minus_random_es=es(ranked - rand),
                rank_minus_random_mean=(ranked-rand).mean(axis=1),
                rank_tail_margin_to_daily=es(ranked)-es(daily), random_tail_margin_to_daily=es(rand)-es(daily))


def collect(group, spec):
    ranked, expected, random, daily, errors = [], [], [], [], []
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f:
            ranked.append(f[f"{group}_rank"][:, :, spec])
            expected.append(f[f"{group}_expected"][:, :, spec])
            random.append(f[f"{group}_random"][:, :, spec])
            daily.append(f[f"{group}_daily"])
            errors.append(f[f"{group}_error"].item())
    return (np.stack(ranked), np.stack(expected), np.stack(random, axis=1),
            np.stack(daily), max(errors))


def summarize(group, spec, label, weights):
    rank_cash, expected_cash, random, daily, max_error = collect(group, spec)
    assert np.isfinite(random).all() and np.isfinite(rank_cash).all() and np.isfinite(expected_cash).all()
    ranked = rank_cash[:,:,0]
    expected = expected_cash[:,:,0]
    exact = ranked - expected
    monthly = pd.DataFrame(dict(group=group, spec=label, month=MONTHS,
                                mean_rank_minus_random_bp=exact.mean(axis=1),
                                net_fees_saved_bp=(expected_cash[:,:,1]-rank_cash[:,:,1]).mean(axis=1)))
    per_seed = np.arange(SEEDS)
    annual = []
    passes = np.zeros(SEEDS, dtype=int)
    for year in np.unique(np.array(MONTHS) // 100):
        which = np.array(MONTHS) // 100 == year
        metrics = by_period(daily[which].ravel(), ranked[which].ravel(), random[:, which].reshape(SEEDS,-1))
        passed = (metrics["random_daily_gain"] >= 0) & (metrics["random_tail_margin_to_daily"] > 0)
        passes += passed
        annual.append(dict(group=group, spec=label, year=year,
                           rank_pass=int(metrics["rank_daily_gain"]>=0 and metrics["rank_tail_margin_to_daily"]>0),
                           random_pass_share=passed.mean(), exact_gain_diff_bp=exact[which].mean(),
                           **{name: np.mean(v) for name,v in metrics.items()}))

    values = by_period(daily.ravel(), ranked.ravel(), random.reshape(SEEDS,-1))
    seed_frame = pd.DataFrame(dict(group=group, spec=label, seed=per_seed,
                                   years_passing=passes, **values))

    draws = np.arange(len(weights))
    boot_mean = weights @ exact.mean(axis=1) / weights.sum(axis=1)
    boot_own = bootstrap_es(ranked, weights)
    boot_vs_daily = bootstrap_es(ranked-daily, weights)
    for seed in per_seed:
        idx = draws[draws % SEEDS == seed]
        boot_own[idx] -= bootstrap_es(random[seed], weights[idx])
        boot_vs_daily[idx] -= bootstrap_es(random[seed]-daily, weights[idx])

    row = dict(group=group, spec=label, books=ranked.size, max_reconcile_cny=max_error,
               exact_gain_diff_bp=exact.mean(), exact_random_gain_daily_bp=(expected-daily).mean(),
               months_rank_ahead=int((exact.mean(axis=1)>0).sum()), random_seeds_passing_13=int((passes==13).sum()),
               rank_years_passing=sum(v["rank_pass"] for v in annual),
               years_rank_es_ahead=sum(v["net_es_diff"]>0 for v in annual),
               rank_fee_advantage_bp=(expected_cash[:,:,1]-rank_cash[:,:,1]).mean(),
               random_seeds_with_better_rank_es=int((values["net_es_diff"]>0).sum()),
               rank_es_minus_random_seed_p025=np.quantile(values["net_es_diff"],.025),
               rank_es_minus_random_seed_p975=np.quantile(values["net_es_diff"],.975),
               **{name: np.mean(v) for name,v in values.items()})
    for metric, data in (("mean",boot_mean),("own_es",boot_own),("es_vs_daily",boot_vs_daily)):
        row[f"{metric}_block_low"], row[f"{metric}_block_high"] = np.quantile(data, [.025,.975])
    # With 200 independent assignments, MC estimates of the mean should agree with the exact benchmark.
    error = abs(row["rank_minus_random_mean"]-row["exact_gain_diff_bp"])
    assert error < 5*np.std(values["rank_minus_random_mean"],ddof=1)/np.sqrt(SEEDS) + 1e-9
    return row, pd.DataFrame(annual), seed_frame, monthly


def main():
    weights = block_weights()
    results = [summarize(g,s,label,weights) for g,s,label in
               (("C08",0,"original"),("C08",1,"fixed_sleeves"),("C02",0,"original"))]
    for i, name in enumerate(("summary","annual","seeds","months")):
        frames = [entry[i] for entry in results]
        table = pd.DataFrame(frames) if i==0 else pd.concat(frames,ignore_index=True)
        table.to_csv(HERE / f"{name}.csv",index=False,float_format="%.9f",lineterminator="\n")
    print(pd.read_csv(HERE/"summary.csv")[["group","spec","exact_gain_diff_bp","net_es_diff",
                                           "mean_block_low","mean_block_high","own_es_block_low","own_es_block_high"]].
          to_string(index=False))


if __name__ == "__main__":
    main()
