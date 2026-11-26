"""Full screen and one-factor paired comparisons; all reported P&L in whole-book bp."""

import argparse

import numpy as np
import pandas as pd

from run40 import CELLS, GROUPS, HERE, MONTHS, NAMES, OUT, SIZE, menu

DAILY = "R20-311"
AXES = ["period", "schedule", "action", "weekend", "wed", "beta"]


def es(values):
    # Columns are different settings, rows are complete books.
    k = len(values) // 20
    assert k * 20 == len(values)
    return np.partition(values, k - 1, axis=0)[:k].mean(axis=0)


def describe(row):
    if row.id == DAILY:
        return "每日逐股回 Delta"
    wk = "，周末 WW" if row.weekend else ""
    wed = "" if row.wed == "无" else f"，周三查{row.wed}"
    risk = "，每日净 beta 限额" if row.beta else ""
    return f"{int(row.period)} 日{row.schedule} {row.action}{wk}{wed}{risk}"


def read_group(months, g):
    rows = []
    for m in months:
        with np.load(OUT / f"{m}.npz") as f:
            rows.append(f[g])
    return np.stack(rows)


def summary(months=MONTHS, folder=HERE):
    cells = menu()
    ids = [*cells.id, DAILY]
    desc = dict(zip(cells.id, cells.apply(describe, axis=1)))
    desc[DAILY] = "每日逐股回 Delta"
    picks, screen, annual, ablation, contrib, examples = [], [], [], [], [], []
    correlation_rows, timing = [], []
    validation = []
    tail_masks = {}
    years = np.array(months) // 100
    for g in GROUPS:
        # Monthly arrays are uncompressed in the local cache; one portfolio at a time.
        raw = read_group(months, g)
        unit = SIZE[g] * 300.0
        net = raw[:, :, :, 0] / unit
        gain = net - net[:, :, -1, None]
        means = gain.mean(axis=(0, 1))
        margin, own_tail, mn = [], [], []
        for y in np.unique(years):
            batch = net[years == y].reshape(-1, len(ids))
            own = es(batch)
            net_means = batch.mean(axis=0)
            delta = (batch - batch[:, [-1]]).mean(axis=0)
            mn.append(delta)
            own_tail.append(own)
            margin.append(own - own[-1])
            annual.extend(
                dict(
                    group=g,
                    id=ids[k],
                    year=int(y),
                    books=len(batch),
                    mean_gain_bp=delta[k],
                    mean_net_bp=net_means[k],
                    daily_mean_net_bp=net_means[-1],
                    own_es_bp=own[k],
                    daily_es_bp=own[-1],
                    margin_bp=own[k] - own[-1],
                    passed=bool(delta[k] >= 0 and own[k] > own[-1]),
                )
                for k in range(288)
            )
        mn, margin, own_tail = map(np.asarray, (mn, margin, own_tail))
        passed = ((mn >= 0) & (margin > 0)).sum(axis=0)
        years_list = np.unique(years)
        eligible = np.r_[cells.candidate.to_numpy(), False] & (passed == len(years_list))
        k = int(np.argmax(np.where(eligible, means, -np.inf))) if eligible.any() else 288
        paired = es(gain.reshape(-1, len(ids)))
        full_own = es(net.reshape(-1, len(ids)))
        tail_flag = np.zeros((len(months), 500), dtype=bool)
        order = np.argsort(gain[:, :, k].ravel(), kind="stable")
        tail_flag.ravel()[order[: len(order) // 20]] = True
        tail_masks[g] = tail_flag
        avg_cash = raw.mean(axis=(0, 1)) / unit
        effects = (avg_cash - avg_cash[[-1]]) * np.array([1.0, -1.0, -1.0, -1.0, 1.0])
        np.testing.assert_allclose(effects[:, 0], effects[:, 1:].sum(axis=1), atol=2e-7, rtol=0)
        np.testing.assert_allclose(means, effects[:, 0], atol=2e-7, rtol=0)
        saved = effects[:, 1:3].sum(axis=1)

        def row(i):
            worst = np.argmin(own_tail[:, i])
            weak = np.argmin(margin[:, i])
            return dict(
                group=g,
                name=NAMES[g],
                id=ids[i],
                operation=desc[ids[i]],
                books=len(months) * 500,
                years_passed=int(passed[i]),
                gain_bp=means[i],
                mean_net_bp=avg_cash[i, 0],
                daily_mean_net_bp=avg_cash[-1, 0],
                saved_bp=saved[i],
                linear_saved_bp=effects[i, 1],
                impact_saved_bp=effects[i, 2],
                financing_bp=effects[i, 3],
                stock_bp=effects[i, 4],
                gain_cny=means[i] * unit,
                paired_es_bp=paired[i],
                worst_year=years_list[worst],
                own_es_bp=own_tail[worst, i],
                daily_es_bp=own_tail[worst, -1],
                weak_year=years_list[weak],
                min_tail_margin_bp=margin[weak, i],
                min_mean_gain_bp=mn[:, i].min(),
            )

        screen.extend(dict(**row(i), candidate=bool(cells.candidate[i])) for i in range(288))
        for j, cell in enumerate(CELLS):
            if cell[4] not in (1, 2):
                continue
            alt_j = CELLS.index((*cell[:4], 3, cell[5]))
            delta = (net[:, :, j] - net[:, :, alt_j]).ravel()
            correlation_rows.append(
                dict(
                    group=g,
                    ranked=ids[j],
                    random=ids[alt_j],
                    side=cells.wed[j],
                    ranked_gain_over_random_bp=delta.mean(),
                    own_es_change_bp=full_own[j] - full_own[alt_j],
                    paired_daily_es_change_bp=paired[j] - paired[alt_j],
                    ranked_minus_random_es_bp=es(delta),
                    ranked_years=passed[j],
                    random_years=passed[alt_j],
                )
            )
        picks.append(
            dict(
                **row(k),
                qualified=int(eligible.sum()),
                random_passed=int(((~cells.candidate.to_numpy()) & (passed[:288] == len(years_list))).sum()),
                best_years=int(passed[:288][cells.candidate.to_numpy()].max()),
            )
        )
        contribution = (raw[:, :, k, :] - raw[:, :, -1, :]) / unit * np.array([1.0, -1.0, -1.0, -1.0, 1.0])
        monthly = contribution.mean(axis=1)
        for idx, m in enumerate(months):
            contrib.append(
                dict(
                    group=g,
                    month=m,
                    id=ids[k],
                    gain_bp=monthly[idx, 0],
                    linear_saved_bp=monthly[idx, 1],
                    impact_saved_bp=monthly[idx, 2],
                    financing_bp=monthly[idx, 3],
                    stock_bp=monthly[idx, 4],
                )
            )
        if k != 288:
            target = cells.iloc[k]
            for j, cell in enumerate(CELLS):
                if all(cell[axis] == CELLS[k][axis] for axis in (2, 4, 5)):
                    timing.append(
                        dict(
                            group=g,
                            pick=ids[k],
                            id=ids[j],
                            period=cell[0],
                            stagger=cell[1],
                            weekend=cell[3],
                            action=target.action,
                            wed=target.wed,
                            beta=target.beta,
                            gain_bp=means[j],
                            saved_bp=saved[j],
                            paired_es_bp=paired[j],
                            passed_years=passed[j],
                        )
                    )
            for c in range(len(AXES)):
                matches = cells[AXES].eq(target[AXES]).to_numpy()
                matches[:, c] = True
                for j in np.flatnonzero(matches.all(axis=1)):
                    if j == k:
                        continue
                    diff = (net[:, :, k] - net[:, :, j]).ravel()
                    ablation.append(
                        dict(
                            group=g,
                            pick=ids[k],
                            axis=AXES[c],
                            alternative=ids[j],
                            alternative_setting=cells.iloc[j][AXES[c]],
                            gain_vs_alternative_bp=diff.mean(),
                            saved_vs_alternative_bp=saved[k] - saved[j],
                            own_es_change_bp=full_own[k] - full_own[j],
                            change_in_paired_daily_es_bp=paired[k] - paired[j],
                            pick_minus_alternative_es_bp=es(diff),
                        )
                    )
            # Representative positive month nearest the full-sample stock benefit; nearest
            # book to that month's mean stock benefit among positive-stock, positive-net books.
            choice = np.flatnonzero((monthly[:, 0] > 0) & (monthly[:, 4] > 0))
            if len(choice):
                mi = choice[np.abs(monthly[choice, 4] - effects[k, 4]).argmin()]
                pos = np.flatnonzero((contribution[mi, :, 0] > 0) & (contribution[mi, :, 4] > 0))
                if len(pos):
                    bi = pos[np.abs(contribution[mi, pos, 4] - monthly[mi, 4]).argmin()]
                    examples.append(dict(group=g, id=ids[k], kind="gain", month=months[mi], book=bi + 1))
            delta = gain[:, :, k]
            if delta.min() < 0.0:
                rank = np.argsort(delta.ravel(), kind="stable")
                ix = rank[min(len(rank) // 40, max(0, int((delta < 0).sum()) - 1))]
                mi, bi = np.unravel_index(ix, delta.shape)
                examples.append(dict(group=g, id=ids[k], kind="loss", month=months[mi], book=bi + 1))
        if months == MONTHS and g in ("r50", "r100", "small"):
            old = pd.read_csv(HERE.parent / "20261125_cn_simple_menu/picks.csv").set_index("group").loc[g]
            a = row(CELLS.index((15, 1, 0, 1, 0, 0)))
            err = max(abs(a[x] - old[x]) for x in ("gain_bp", "saved_bp", "paired_es_bp"))
            assert err < 1e-6, (g, err)
            validation.append((g, err))
        print(g, ids[k], len(months), flush=True)
        del raw, net, gain
    folder.mkdir(exist_ok=True)
    if months == MONTHS:
        np.savez(OUT / "selected_tail.npz", **tail_masks)
    for name, rows in (
        ("screen", screen),
        ("annual", annual),
        ("picks", picks),
        ("factors", ablation),
        ("selected_months", contrib),
        ("case_ids", examples),
        ("correlation_pairs", correlation_rows),
        ("timing", timing),
    ):
        pd.DataFrame(rows).to_csv(
            folder / f"{name}.csv",
            index=False,
            lineterminator="\n",
            encoding="utf-8-sig",
            float_format="%.9f",
        )
    return pd.DataFrame(picks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    summary(MONTHS[: args.sample], OUT / "preview") if args.sample else summary()
