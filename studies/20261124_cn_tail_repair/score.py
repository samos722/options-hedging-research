"""Score the full menu, then evaluate fixed winners with month-cluster bootstrap."""

import numpy as np
import pandas as pd
from hybrid_ledger import HERE, OUT, N, GROUP, GROUPS, STOCKS, OVERLAYS, SETTINGS, catalog
from score_intraday import months
from stability import resampled_es


def store(frame, name, folder=HERE):
    frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.9f", lineterminator="\n")


def score(names=None, out=OUT, folder=HERE, is_overlay=None):
    names = catalog() if names is None else names
    rows = []
    for y in range(2013, 2026):
        days = months(y)
        for j, g in enumerate(GROUP):
            data = []
            base = []
            for m in days:
                with np.load(out / f"{m}.npz") as f:
                    assert f["names"].tolist() == names
                    data.append(f[g])
                    base.append(f["daily"][j * 500 : (j + 1) * 500])
            v = np.concatenate(data)
            d = np.concatenate(base)
            k = len(d) // 20
            denominator = N * GROUPS[g] / 10000
            tail = np.partition(v[:, :, 0], k - 1, axis=0)[:k].mean(axis=0)
            ref = np.sort(d[:, 0])[:k].mean()
            avg = v.mean(axis=0)
            b = d.mean(axis=0)
            rows.append(
                pd.DataFrame(
                    dict(
                        group=g,
                        year=y,
                        rule=names,
                        books=len(d),
                        tail_books=k,
                        mean_cny=avg[:, 0],
                        tail_cny=tail,
                        daily_mean_cny=b[0],
                        daily_tail_cny=ref,
                        gain_bp=(avg[:, 0] - b[0]) / denominator,
                        tail_gain_bp=(tail - ref) / denominator,
                        saved_bp=(b[1] - avg[:, 1]) / denominator,
                        linear_saved_bp=(b[2] - avg[:, 2]) / denominator,
                        holding_bp=(avg[:, 0] + avg[:, 1] - b[0] - b[1]) / denominator,
                    )
                )
            )
    a = pd.concat(rows, ignore_index=True)
    a["joint"] = (a.gain_bp >= 0) & (a.tail_gain_bp > 0)
    np.testing.assert_allclose(a.gain_bp, a.holding_bp + a.saved_bp, atol=1e-8)
    assert len(a) == len(GROUP) * 13 * len(names)
    store(a, "annual", folder)
    keys = ["group", "rule"]
    vals = [
        "gain_bp",
        "saved_bp",
        "linear_saved_bp",
        "holding_bp",
        "mean_cny",
        "tail_cny",
        "daily_mean_cny",
        "daily_tail_cny",
    ]
    group = a.groupby(keys)
    s = a[vals].mul(a.books, axis=0).groupby([a.group, a.rule]).sum().div(group.books.sum(), axis=0)
    s["joint_years"] = group.joint.sum()
    s["mean_years"] = group.gain_bp.agg(lambda x: x.ge(0).sum())
    s["tail_years"] = group.tail_gain_bp.agg(lambda x: x.gt(0).sum())
    for col in ["gain_bp", "tail_gain_bp"]:
        s["min_" + col] = group[col].min()
        s["weak_" + col + "_year"] = a.loc[group[col].idxmin().values].set_index(keys).year
    s = s.reset_index()
    s["is_overlay"] = ~s.rule.str.contains("_none_") if is_overlay is None else s.rule.map(is_overlay)
    s = s.sort_values(
        ["group", "joint_years", "gain_bp", "min_tail_gain_bp", "rule"],
        ascending=[True, False, False, False, True],
    )
    store(s, "all_rules", folder)
    return a, s


def sensitivity(a, s):
    names = catalog()
    winners = []
    monthly = []
    tails = []
    for gi, g in enumerate(GROUP):
        ss = s[s.group.eq(g)]
        # Evaluate the highest ranked rule overall and (if different) the highest ranked ETF combination.
        for name in dict.fromkeys([ss.iloc[0].rule, ss[ss.is_overlay].iloc[0].rule]):
            row = ss[ss.rule.eq(name)].iloc[0]
            idx = names.index(name)
            stock = idx // len(OVERLAYS) * len(OVERLAYS)
            rng = np.random.default_rng(4838)
            passed = np.ones(1000, dtype=bool)
            for y in range(2013, 2026):
                days = months(y)
                both = []
                stocklegs = []
                for m in days:
                    with np.load(OUT / f"{m}.npz") as f:
                        base = f["daily"][gi * 500 : (gi + 1) * 500]
                        v = f[g]
                        both.append(np.stack([base, v[:, idx]], axis=1))
                        stocklegs.append(v[:, stock])
                z = np.array(both)
                cash = z.reshape(-1, 2, 3)
                n = len(cash)
                k = n // 20
                net = z[:, :, :, 0]
                gains = net[:, :, 1] - net[:, :, 0]
                d = net[:, :, 0]
                c = net[:, :, 1]
                ids = np.argsort(c.ravel(), kind="stable")[:k]
                base_ids = np.argsort(d.ravel(), kind="stable")[:k]
                den = N * GROUPS[g] / 10000
                cs = cash[ids, 0, 1].mean() - cash[ids, 1, 1].mean()
                paired = gains.ravel()[ids].mean()
                selection = d.ravel()[ids].mean() - d.ravel()[base_ids].mean()
                assert (
                    abs((paired + selection) - (c.ravel()[ids].mean() - d.ravel()[base_ids].mean())) < 0.0001
                )
                leg = np.concatenate(stocklegs)
                newleg = cash[:, 1, :] - leg
                tails.append(
                    dict(
                        group=g,
                        rule=name,
                        year=y,
                        books=n,
                        same_books_cost_bp=cs / den,
                        same_books_holding_bp=(paired - cs) / den,
                        selection_bp=selection / den,
                        common_books=len(set(ids) & set(base_ids)),
                        matched_stock_gain_bp=(leg[:, 0].mean() - d.mean()) / den,
                        etf_net_bp=newleg[:, 0].mean() / den,
                        etf_cost_bp=newleg[:, 1].mean() / den,
                        etf_tail_contribution_bp=(c.ravel()[ids].mean() - np.sort(leg[:, 0])[:k].mean())
                        / den,
                    )
                )
                mmean = gains.mean(axis=1) / den
                mes = (
                    np.sort(c, axis=1)[:, :25].mean(axis=1) - np.sort(d, axis=1)[:, :25].mean(axis=1)
                ) / den
                for i, m in enumerate(days):
                    monthly.append(dict(group=g, rule=name, month=m, gain_bp=mmean[i], tail_gain_bp=mes[i]))
                counts = rng.multinomial(len(days), np.ones(len(days)) / len(days), size=1000)
                labels = np.repeat(np.arange(len(days)), 500)

                def es(v):
                    ix = np.argsort(v, axis=None)
                    return resampled_es(v.ravel()[ix], labels[ix], counts, k)

                passed &= ((counts @ mmean) >= 0) & ((es(c) - es(d)) > 0)
            mrows = pd.DataFrame(monthly)
            mrows = mrows[(mrows.group == g) & (mrows.rule == name)]
            winners.append(
                dict(
                    **row.to_dict(),
                    qualifiers=int(ss.joint_years.eq(13).sum()),
                    overlay_qualifiers=int((ss.joint_years.eq(13) & ss.is_overlay).sum()),
                    joint_months=int(((mrows.gain_bp >= 0) & (mrows.tail_gain_bp > 0)).sum()),
                    bootstrap_rate=passed.mean(),
                )
            )
    store(pd.DataFrame(winners), "decisions")
    store(pd.DataFrame(monthly), "winner_months")
    store(pd.DataFrame(tails), "winning_legs")
    print(
        pd.DataFrame(winners)[
            [
                "group",
                "rule",
                "joint_years",
                "qualifiers",
                "overlay_qualifiers",
                "gain_bp",
                "saved_bp",
                "min_tail_gain_bp",
                "joint_months",
                "bootstrap_rate",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    sensitivity(*score())
