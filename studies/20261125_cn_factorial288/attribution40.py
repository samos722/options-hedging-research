"""Reconcile selected book returns, identify stock/move concentrations and quote actual trades."""

import argparse

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

from audit40 import inputs, replay
from run40 import CELLS, GROUPS, HERE, MONTHS, N, OUT, SIZE, lists, load, prepare

DAILY = np.array((1, 0, 0, 0, 0, 0))
CHANNELS = ["more_up", "more_down", "less_up", "less_down"]


@njit(cache=True)
def split_prices(ids, trace, daily, close, last):
    cash = np.zeros((len(ids), 4))
    for j, i in enumerate(ids):
        prior = -1
        for t in range(last[i] + 1):
            px = close[i, t]
            if not np.isfinite(px):
                continue
            if prior >= 0:
                h = trace[j, prior, 0] - daily[i, prior, 0]
                move = px - close[i, prior]
                channel = (0 if h > 0.0 else 2) + (0 if move > 0.0 else 1)
                cash[j, channel] += h * move * N
            prior = t
    return cash


@njit(cache=True, parallel=True)
def risk_parts(ids, beta, masks, spec, market, daily):
    cash = np.empty((len(ids), ids.shape[1], 4))
    for b in prange(len(ids)):
        selected = (masks[b] & (1 << spec[4])) != 0
        _, trace = replay(ids[b], beta[b], selected, spec, *market, True)
        cash[b] = split_prices(ids[b], trace, daily, market[0], market[9])
    return cash


def one_case(z, g, book, kind, spec, market, beta, masks, daily, expected, dominant_more):
    ids = z.books[g][book]
    selected = (masks[book] & (1 << spec[4])) != 0
    cash, tr = replay(ids, beta[book], selected, spec, *market, 2)
    data = daily[ids]
    pieces = split_prices(ids, tr, daily, z.close, z.last)
    tickers = z.p.codes[z.valid[ids]]
    stock = pieces.sum(axis=1)
    sign = 1 if kind == "gain" else -1
    side_total = pieces[:, :2].sum(axis=1) if dominant_more else pieces[:, 2:].sum(axis=1)
    if kind == "gain" and np.any((side_total > 0) & (stock > 0)):
        j = int(np.argmax(np.where(stock > 0, side_total, -np.inf)))
    else:
        j = int(np.argmax(sign * stock))
    i = ids[j]
    dates = z.p.dates[z.ii]
    ok = np.flatnonzero(np.isfinite(z.close[i]) & (z.ticks <= z.last[i]))
    start, end = ok[:-1], ok[1:]
    inventory = tr[j, start, 0] - data[j, start, 0]
    dollars = inventory * np.diff(z.close[i, ok]) * N
    valid = (start > 0) & (start < z.fix[i]) & np.isfinite(z.mid[i, start]) & (dollars * sign > 0)
    side_matches = (inventory > 0) if dominant_more else (inventory < 0)
    if kind == "gain" and (valid & side_matches).any():
        valid &= side_matches
    traded = np.abs(data[j, start, 1] * z.units[i, start]) > 1.0
    diverged = (tr[j, start, 1] - data[j, start, 1]) * inventory > 0.0
    for filt in (valid & traded & diverged, valid & traded, valid):
        if np.any(filt):
            break
    sel = np.flatnonzero(filt)
    k = sel[(dollars[sel] * sign).argmax()]
    s, e = start[k], end[k]
    prev = ok[k - 1]
    assert prev < s and abs(stock.sum() - (expected[4] - expected[9])) < 0.002
    np.testing.assert_allclose(cash.sum(axis=0), expected[:5], atol=0.002, rtol=0)
    others = 0
    coincident = 0
    collateral = 0.0
    for a, other in enumerate(ids):
        if a == j or not np.isfinite(z.close[other, [s, e]]).all() or z.last[other] < e:
            continue
        if np.isfinite(z.close[other, s + 1 : e]).any():
            continue
        others += 1
        gap = tr[a, s, 0] - data[a, s, 0]
        move = z.close[other, e] - z.close[other, s]
        if inventory[k] * gap > 0 and move * (z.close[i, e] - z.close[i, s]) > 0:
            coincident += 1
            collateral += gap * move * N
    factor = z.strike[i, 0]
    unit = z.units[i, s]
    top = np.sort(sign * stock)[::-1]
    return dict(
        group=g,
        kind=kind,
        month=z.m,
        book=book + 1,
        code=str(tickers[j]),
        net_book_cny=expected[0] - expected[5],
        stock_book_cny=stock.sum(),
        stock_name_cny=stock[j],
        top3_same_sign_share=top[:3].clip(0).sum() / top.clip(0).sum(),
        date=dates[s].date(),
        previous_date=dates[prev].date(),
        next_date=dates[e].date(),
        prior_close_qfq=z.close[i, prev] * factor,
        mid_qfq=z.mid[i, s] * factor,
        delta=z.delta[i, s],
        close_qfq=z.close[i, s] * factor,
        next_qfq=z.close[i, e] * factor,
        next_pct=100 * (z.close[i, e] / z.close[i, s] - 1),
        daily_trade_shares=data[j, s, 1] * unit,
        rule_trade_shares=tr[j, s, 1] * unit,
        relative_shares=inventory[k] * unit,
        interval_cny=dollars[k],
        aligned_peers=coincident,
        quoted_peers=others,
        aligned_peer_cny=collateral,
        wed_member=bool(selected[j]),
        limit=int(market[7][i, s]),
        reason=int(tr[j, s, 3]),
        pretrade_delta_gap=z.delta[i, s] - (tr[j, s, 0] - tr[j, s, 1]),
        band=(z.width[i, s] if tr[j, s, 3] == 4 or spec[2] == 2 else 0.05 if spec[2] == 1 else 0.0),
        overlay_change=tr[j, s, 5],
        blocked_shares=tr[j, s, 6] * unit,
    )


def attribute(months, folder):
    picks = pd.read_csv(folder / "picks.csv").set_index("group")
    chosen = pd.read_csv(folder / "case_ids.csv")
    panel = load()
    detailed = []
    sector = []
    for m in months:
        z = prepare(panel, m)
        market = inputs(z)
        all_ids = np.arange(len(z.valid))
        dummy = np.ones(len(all_ids))
        _, daily = replay(all_ids, dummy, dummy > 0, DAILY, *market, True)
        separable = {}
        monthly = {}
        with (
            np.load(OUT / f"{m}.npz") as cached,
            np.load(OUT / "selected_tail.npz" if months == MONTHS else folder / "sample_tail.npz") as tails,
        ):
            for g in GROUPS:
                name = picks.at[g, "id"]
                if name == "R20-311":
                    continue
                ix = int(name[1:]) - 1
                spec = np.array(CELLS[ix])
                ids = z.books[g]
                masks, beta = lists(z, g)
                if spec[5]:
                    stocks = risk_parts(ids, beta, masks, spec, market, daily)
                else:
                    key = tuple(spec[:4])
                    if key not in separable:
                        paths = []
                        for select in (False, True):
                            one = spec.copy()
                            one[4] = int(select)
                            _, trace = replay(all_ids, dummy, dummy > 0, one, *market, True)
                            paths.append(split_prices(all_ids, trace, daily, z.close, z.last))
                        separable[key] = np.stack(paths, axis=1)
                    assigned = ((masks & (1 << spec[4])) != 0).astype(int)
                    stocks = separable[key][ids, assigned]
                value = cached[g][:, [ix, 288]]
                assert np.max(np.abs(stocks.sum(axis=(1, 2)) - (value[:, 0, 4] - value[:, 1, 4]))) < 0.002, (
                    m,
                    g,
                )
                # Preserve sums by actual stock ID and gross gains/losses separately.
                byname = np.bincount(ids.ravel(), weights=stocks.sum(axis=2).ravel(), minlength=len(all_ids))
                full = np.zeros(len(panel.codes))
                full[z.valid] = byname
                monthly[g] = full
                bottom = tails[g][months.index(m)]
                for label, subset in (("all", np.ones(500, dtype=bool)), ("paired_tail", bottom)):
                    components = stocks[subset].sum(axis=(0, 1))
                    sector.append(
                        dict(
                            group=g,
                            month=m,
                            subset=label,
                            books=int(subset.sum()),
                            **dict(zip(CHANNELS, components)),
                        )
                    )
        stock_folder = OUT / "stock_totals"
        stock_folder.mkdir(exist_ok=True)
        np.savez(stock_folder / f"{m}.npz", **monthly)
        if m == months[0] or months.index(m) % 20 == 19:
            print("stock contributions", m, flush=True)
    directions = pd.DataFrame(sector)
    directions.to_csv(
        folder / "direction_months.csv",
        index=False,
        lineterminator="\n",
        encoding="utf-8-sig",
        float_format="%.7f",
    )
    overall = directions[directions.subset == "all"].groupby("group")[CHANNELS].sum()
    for m, these in chosen.groupby("month"):
        z = prepare(panel, m)
        market = inputs(z)
        all_ids = np.arange(len(z.valid))
        dummy = np.ones(len(all_ids))
        _, daily = replay(all_ids, dummy, dummy > 0, DAILY, *market, True)
        with np.load(OUT / f"{m}.npz") as cache:
            for case in these.itertuples():
                g = case.group
                ix = int(case.id[1:]) - 1
                bi = case.book - 1
                masks, beta = lists(z, g)
                group = overall.loc[g]
                more = (group.more_up + group.more_down) > (group.less_up + group.less_down)
                expected = cache[g][bi, [ix, 288]].ravel()
                detailed.append(
                    one_case(
                        z, g, bi, case.kind, np.array(CELLS[ix]), market, beta, masks, daily, expected, more
                    )
                )
    pd.DataFrame(detailed).to_csv(
        folder / "cases.csv", index=False, lineterminator="\n", encoding="utf-8-sig", float_format="%.8f"
    )
    totals = []
    for m in months:
        with np.load(OUT / "stock_totals" / f"{m}.npz") as f:
            for g in f.files:
                totals.append(pd.DataFrame(dict(group=g, code=panel.codes, stock_cny=f[g])))
    totals = pd.concat(totals).groupby(["group", "code"]).stock_cny.sum().reset_index()
    totals = totals[totals.stock_cny != 0].sort_values(["group", "stock_cny"], ascending=[True, False])
    totals["contribution_bp"] = totals.stock_cny / totals.group.map(SIZE) / (300.0 * len(months) * 500)
    totals.to_csv(
        folder / "selected_stocks.csv",
        index=False,
        lineterminator="\n",
        encoding="utf-8-sig",
        float_format="%.7f",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    set_num_threads(10)
    with threadpool_limits(1, user_api="blas"):
        if args.sample:
            folder = OUT / "preview"
            months = MONTHS[: args.sample]
            with np.load(OUT / f"{months[0]}.npz") as f:
                # Preview masks only exercise the reporting pipeline.
                np.savez(folder / "sample_tail.npz", **{g: np.ones((len(months), 500), bool) for g in GROUPS})
            attribute(months, folder)
        else:
            attribute(MONTHS, HERE)
