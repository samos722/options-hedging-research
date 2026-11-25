"""Apply the registered gates, comparison to 21 and whole-month stress tests."""

import numpy as np
import pandas as pd
from families22 import HERE, NAMES, OUT, PRIOR, old
from score import score, store, months, resampled_es


def save(frame, name):
    store(frame, name, HERE)


def pick(df, col):
    return df.sort_values([col, "idx"], ascending=[False, True]).iloc[0].rule


def selections(annual, summary):
    results, counts = [], []
    for g in old.GROUP:
        rows = summary[summary.group == g].copy()
        rows["idx"] = rows.rule.map(NAMES.index)
        ref = rows[rows.rule.eq(PRIOR[g])].iloc[0]
        ok = rows[rows.joint_years == 13]
        better = ok[(ok.gain_bp > ref.gain_bp) & (ok.min_tail_gain_bp > ref.min_tail_gain_bp)]
        choices = {
            "prior": PRIOR[g],
            "joint": pick(better, "gain_bp") if len(better) else PRIOR[g],
            "highest_mean": pick(ok, "gain_bp"),
            "strongest_tail": pick(ok[ok.gain_bp >= ref.gain_bp], "min_tail_gain_bp"),
        }
        a = annual[(annual.group == g) & (annual.year <= 2019)]
        train = a.groupby("rule").joint.sum()
        score_train = a.gain_bp.mul(a.books).groupby(a.rule).sum() / a.books.groupby(a.rule).sum()
        eligible_train = rows[rows.rule.isin(train[train == 7].index)].assign(
            train_gain=lambda x: x.rule.map(score_train)
        )
        if len(eligible_train):
            choices["early"] = pick(eligible_train, "train_gain")
        counts.append(
            dict(
                group=g,
                settings=len(rows),
                pass13=len(ok),
                joint_better=len(better),
                pass_stock=int((~ok.is_overlay).sum()),
                pass_overlay=int(ok.is_overlay.sum()),
                early_pass=len(eligible_train),
            )
        )
        for role, name in choices.items():
            v = rows[rows.rule == name].iloc[0].to_dict()
            test = annual[(annual.group == g) & (annual.rule == name) & (annual.year >= 2021)]
            results.append(
                dict(
                    **v,
                    role=role,
                    train_gain_bp=score_train[name],
                    later_pass=int(test.joint.sum()),
                    later_gain_bp=np.average(test.gain_bp, weights=test.books),
                    later_worst_tail_bp=test.tail_gain_bp.min(),
                    later_failed_years=",".join(map(str, test.loc[~test.joint, "year"])),
                )
            )
    return pd.DataFrame(results), pd.DataFrame(counts)


def diagnose(g, gj, selections):
    den = old.N * old.GROUPS[g] / 10000
    indices = list(dict.fromkeys(selections.idx))
    prior = indices.index(NAMES.index(PRIOR[g]))
    stock_idx = [idx // 7 * 7 for idx in indices]
    rng = np.random.default_rng(4838)
    passed = np.ones((1000, len(indices)), bool)
    total_gain = np.zeros((1000, len(indices)))
    worst_es = np.full_like(total_gain, np.inf)
    statistics, calendar = [], []
    for year in range(2013, 2026):
        starts = months(year)
        block, stock = [], []
        for m in starts:
            with np.load(OUT / f"{m}.npz") as f:
                v = f[g]
                daily = f["daily"][gj * 500 : (gj + 1) * 500]
                block.append(np.concatenate([daily[:, None], v[:, indices]], axis=1))
                stock.append(v[:, stock_idx])
        block = np.stack(block)
        stock = np.concatenate(stock)
        d = block[:, :, 0, 0]
        flat = block.reshape(-1, len(indices) + 1, 3)
        k = len(flat) // 20
        labels = np.repeat(np.arange(len(starts)), 500)
        counts = rng.multinomial(len(starts), np.ones(len(starts)) / len(starts), size=1000)

        def resample(v):
            order = np.argsort(v, axis=None)
            return resampled_es(v.ravel()[order], labels[order], counts, k)

        baseline_boot = resample(d)
        daily_tail = np.sort(d, axis=None)[:k].mean()
        for j, idx in enumerate(indices):
            name = NAMES[idx]
            cash = flat[:, j + 1]
            c = block[:, :, j + 1, 0]
            gain = (c - d).mean(axis=1) / den
            tail = (np.sort(c, axis=1)[:, :25].mean(axis=1) - np.sort(d, axis=1)[:, :25].mean(axis=1)) / den
            for m, average, es in zip(starts, gain, tail):
                calendar.append(dict(group=g, rule=name, month=m, gain_bp=average, tail_gain_bp=es))
            boot_es = (resample(c) - baseline_boot) / den
            boot_mean = counts @ gain / len(starts)
            worst_es[:, j] = np.minimum(worst_es[:, j], boot_es)
            total_gain[:, j] += boot_mean * len(starts) / 154
            passed[:, j] &= (boot_mean >= 0) & (boot_es > 0)
            ids = np.argsort(c, axis=None)[:k]
            paired = (c.ravel()[ids] - d.ravel()[ids]).mean() / den
            saving = (flat[ids, 0, 1] - cash[ids, 1]).mean() / den
            mix = (d.ravel()[ids].mean() - daily_tail) / den
            tail_gain = (c.ravel()[ids].mean() - daily_tail) / den
            np.testing.assert_allclose(tail_gain, paired + mix, atol=1e-9)
            cents = np.sort(np.rint(c.ravel() * 100))[:k].mean() - np.sort(np.rint(d.ravel() * 100))[:k].mean()
            stock_gain = (stock[:, j, 0] - d.ravel()).mean() / den
            etf_net = (c.ravel() - stock[:, j, 0]).mean() / den
            statistics.append(
                dict(
                    group=g,
                    rule=name,
                    year=year,
                    tail_cent_rounded_cny=cents / 100,
                    stock_net_bp=stock_gain,
                    etf_net_bp=etf_net,
                    etf_cost_bp=(cash[:, 1] - stock[:, j, 1]).mean() / den,
                    same_tail_hold_bp=paired - saving,
                    same_tail_saved_bp=saving,
                    tail_selection_bp=mix,
                    tail_gain_bp=tail_gain,
                    same_tail_books=len(set(ids) & set(np.argsort(d, axis=None)[:k])),
                )
            )
    monthly = pd.DataFrame(calendar)
    checks = []
    for j, i in enumerate(indices):
        m = monthly[monthly.rule == NAMES[i]]
        checks.append(
            dict(
                group=g,
                rule=NAMES[i],
                bootstrap_rate=passed[:, j].mean(),
                paired_superior_rate=(
                    (total_gain[:, j] > total_gain[:, prior]) & (worst_es[:, j] > worst_es[:, prior])
                ).mean()
                if j != prior
                else np.nan,
                joint_months=((m.gain_bp >= 0) & (m.tail_gain_bp > 0)).sum(),
                tail_loss_months=(m.tail_gain_bp <= 0).sum(),
                mean_loss_months=(m.gain_bp < 0).sum(),
                boot_low_bp=np.quantile(worst_es[:, j], 0.05),
                boot_high_bp=np.quantile(worst_es[:, j], 0.95),
            )
        )
    return pd.DataFrame(checks), monthly, pd.DataFrame(statistics)


def main():
    a, s = score(NAMES, OUT, HERE, lambda name: not name.endswith("-none"))
    selected, counts = selections(a, s)
    pieces = [diagnose(g, j, selected[selected.group == g]) for j, g in enumerate(old.GROUP)]
    checks, monthly, legs = [pd.concat(v, ignore_index=True) for v in zip(*pieces)]
    selected = selected.merge(checks, on=["group", "rule"], validate="m:1")
    prior21 = pd.read_csv(old.HERE / "decisions.csv").set_index("group")
    for r in selected[selected.role.eq("prior")].itertuples():
        for col in ("gain_bp", "saved_bp", "min_tail_gain_bp", "bootstrap_rate", "joint_months"):
            np.testing.assert_allclose(getattr(r, col), prior21.loc[r.group, col], atol=1e-7, rtol=1e-9)
    save(selected, "decisions")
    save(counts, "counts")
    save(monthly, "winner_months")
    save(legs, "winning_legs")
    print(counts.to_string(index=False))
    print(
        selected[
            ["group", "role", "rule", "gain_bp", "min_tail_gain_bp", "saved_bp", "bootstrap_rate", "later_pass"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
