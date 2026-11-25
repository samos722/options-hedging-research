"""Reconcile the selected random-50 stock inventories and separately selected annual tail books."""

import numpy as np
import pandas as pd
from numba import njit
from cohorts import CACHE, GROUPS, N, load, prepare
from market_sources import HERE
from rules import fee, lot_order
from score_intraday import STORES


@njit(cache=True)
def paired(close, delta, unit, lim, sd, adv, fix, last, wed, week):
    n, T = close.shape
    components = np.zeros((n, 2, 6))
    held = np.zeros((n, T, 3))
    for i in range(n):
        q = np.zeros(3)
        opened = np.zeros(3, np.bool_)
        prev = np.nan
        for t in range(last[i] + 1):
            px = close[i, t]
            if not np.isfinite(px):
                held[i, t] = q
                continue
            if np.isfinite(prev):
                for j in range(2):
                    gap = q[j + 1] - q[0]
                    move = px - prev
                    k = (0 if gap < 0 else 2) + (0 if move < 0 else 1)
                    components[i, j, k] += gap * move * N
                    components[i, j, 4] -= gap * prev * 0.02 / 252 * N
            prev = px
            expiry = t >= fix[i]
            fees = np.zeros(3)
            for j in range(3):
                target = 0.0 if expiry else delta[i, t]
                if not np.isfinite(target):
                    continue
                if not (
                    expiry
                    or not opened[j]
                    or j == 0
                    or ((week[t] or (j == 2 and wed[t])) and abs(target - q[j]) > 0.05)
                ):
                    continue
                order = lot_order(target - q[j], q[j], expiry, unit[i, t], unit[i, t])
                if order and lim[i, t] * order <= 0:
                    fees[j] = fee(order, px, sd[i, t], adv[i, t]) * N
                    q[j] += order
                    opened[j] = True
            held[i, t] = q
            for j in range(2):
                components[i, j, 5] += fees[0] - fees[j + 1]
    return components, held


def main():
    p = load()
    w = pd.read_csv(HERE / "decisions.csv").set_index("group")
    a = pd.read_csv(HERE / "annual.csv").set_index(["group", "year", "rule"])
    tail = {}
    parts = []
    for m in p.starts:
        if m == 201601:
            continue
        z = prepare(p, m)
        with np.load(CACHE / "books_final" / f"{m}.npz") as f:
            baseid = f["names"].tolist().index("daily")
            daily = {g: f[g][:, baseid] for g in GROUPS}
        candidates = {}
        for store in STORES:
            with np.load(CACHE / store / f"{m}.npz") as f:
                names = f["names"].tolist()
                for g, k in w.rule.items():
                    if k in names:
                        candidates[g] = f[g][:, names.index(k)]
        for g, k in w.rule.items():
            option = (N * z.option[z.books[g]]).sum(axis=1)
            rows = np.column_stack([daily[g][:, :2], candidates[g][:, :2], option])
            tail.setdefault((g, m // 100), []).append(rows)
        if m // 100 not in (2014, 2017):
            continue
        comp, held = paired(
            z.close,
            z.delta,
            z.units,
            z.tape("limit"),
            z.sd,
            z.adv,
            z.fix,
            z.last,
            p.dates[z.ii].dayofweek.to_numpy() == 2,
            p.week[z.ii],
        )
        ids = z.books["r50"]
        rank = np.argsort(np.argsort(ids, axis=1), axis=1)
        extra = (rank % 2).astype(int)
        values = comp[ids, extra].sum(axis=1)
        np.testing.assert_allclose(
            values.sum(axis=1), candidates["r50"][:, 0] - daily["r50"][:, 0], atol=0.003
        )
        parts.append([m, *values.mean(axis=0)])
        if m == 201701:
            # Fixed, reproducible example: first book, lowest-numbered stock, first 16 sessions.
            pos = np.argmin(ids[0])
            i = ids[0, pos]
            j = 1 + extra[0, pos]
            sl = slice(0, 16)
            pd.DataFrame(
                dict(
                    date=p.dates[z.ii[sl]],
                    code=p.codes[z.valid[i]],
                    raw_close=z.close[i, sl] * N / z.units[i, sl],
                    daily_shares=held[i, sl, 0] * z.units[i, sl],
                    candidate_shares=held[i, sl, j] * z.units[i, sl],
                    chosen_path="wedfri05" if j == 2 else "week05",
                )
            ).to_csv(HERE / "position_example.csv", index=False, float_format="%.5f", lineterminator="\n")
    pd.DataFrame(
        parts, columns=["month", "under_down", "under_up", "over_down", "over_up", "funding", "saved"]
    ).to_csv(HERE / "inventory_attribution.csv", index=False, float_format="%.6f", lineterminator="\n")
    rows = []
    for (g, y), chunks in tail.items():
        vals = np.concatenate(chunks)
        k = len(vals) // 20
        d = vals[np.argsort(vals[:, 0], kind="stable")[:k]].mean(axis=0)
        v = vals[np.argsort(vals[:, 2], kind="stable")[:k]].mean(axis=0)
        ref = a.loc[g, y, w.rule[g]]
        np.testing.assert_allclose([d[0], v[2]], [ref.tail_cny_daily, ref.tail_cny], atol=0.001)
        costs = d[1] - v[3]
        opt = v[4] - d[4]
        carry = (v[2] + v[3] - v[4]) - (d[0] + d[1] - d[4])
        assert abs(v[2] - d[0] - costs - opt - carry) < 0.001
        rows.append([g, y, w.rule[g], k, v[2], d[0], costs, opt, carry])
    pd.DataFrame(
        rows,
        columns=[
            "group",
            "year",
            "rule",
            "tail_books",
            "strategy",
            "daily",
            "cost_saving",
            "option_mix",
            "hedge_including_funding",
        ],
    ).to_csv(HERE / "selected_tail_attribution.csv", index=False, float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
