"""Matched high-volatility ETF leg and uniform prior-close fund-sizing sensitivity."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from scipy.sparse import csr_matrix
from cohorts import load, prepare, CACHE, N, GROUPS
from market_sources import HERE
from etf_replay import fund
from rules import legacy, FUND_STOCK


def main():
    p = load()
    df = fund("159915")
    rows = []
    set_num_threads(3)
    records = {}
    references = set()
    observable = set()
    no_signal = set()
    for m in p.starts:
        if m == 201601:
            continue
        z = prepare(p, m)
        with np.load(CACHE / "paths_final" / f"{m}.npz") as f:
            plans = f["plans"]
            stock = f["cash"]
            pathnames = f["names"].tolist()
        with np.load(CACHE / "etf_verified" / f"{m}.npz") as f:
            overlay = f["highvol"]
            overlay = overlay[:, f["names"].tolist().index("ETF159915_every10_weekend")]
        ids = z.books["highvol"]
        base = stock[ids, pathnames.index("every10")].sum(axis=1)
        daily = stock[ids, pathnames.index("daily")].sum(axis=1)
        T = z.dt - z.start + 1
        tape = df.reindex(p.dates[z.ii[:T]])
        references.update(tape.index.tolist())
        observable.update(tape.index[tape.mid.notna()].tolist())
        no_signal.update(tape.index[tape.mid.isna()].tolist())
        pre = df.r.reindex(p.ret_dates[z.rid - 60 : z.rid]).to_numpy()
        beta = legacy.obj.shared.betas(z.hist, pre)
        # Replay just the chosen overlay, independently, with a single pre-session price convention.
        jj = 1 + FUND_STOCK.index("every10")
        W = csr_matrix(
            (np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
            shape=(len(ids), len(z.valid)),
        )
        gap = W @ ((plans[:, 0, :T] - plans[:, jj, :T]) * beta[:, None])
        rr = tape.r.to_numpy().copy()
        rr[0] = 0.0
        value = np.zeros(len(ids))
        net = value.copy()
        cost = value.copy()
        lin = value.copy()
        ref = tape.prev.to_numpy()
        raw = tape.raw.to_numpy()
        for t in range(T):
            before = value.copy()
            if t:
                net += value * rr[t] - abs(value) * np.where(value >= 0, 0.02, 0.08) / 252
            value *= 1 + rr[t]
            if tape.volume.iloc[t] <= 0 or (
                t < T - 1 and (pd.isna(tape.mid.iloc[t]) or not np.isfinite(p.mid[z.ii[t]]).any())
            ):
                continue
            goal = gap[:, t] * N if t < T - 1 and p.week[z.ii[t]] else np.zeros(len(ids))
            diff = goal - before
            order = np.where(
                goal == 0, -value, np.sign(diff) * np.floor(abs(diff) / (100 * ref[t]) + 0.5) * 100 * raw[t]
            )
            if t < T - 1:
                order = np.where(diff == 0, 0, order)
            sz = abs(order)
            linear = sz * np.where(order > 0, 0.0002, 0.0007)
            root = np.sqrt(sz / tape.adv.iloc[t] + 1e-10)
            paid = linear + sz * 0.2 * tape.vol.iloc[t] * root * np.minimum(1.0, root / np.sqrt(0.001))
            value += order
            net -= paid
            cost += paid
            lin += linear
        assert np.max(abs(value)) < 1e-6
        alt = base + np.column_stack([net, cost, lin])
        year = m // 100
        records.setdefault(year, []).append(np.stack([daily, base, overlay, alt], axis=1))
    for y, chunks in records.items():
        t = np.concatenate(chunks)
        num = len(t)
        pnl, cost, linear = t.mean(axis=0).T
        tail = np.sort(t[:, :, 0], axis=0)[: num // 20].mean(axis=0)
        denom = GROUPS["highvol"] * N / 10000
        for h, k in enumerate(("daily", "every10", "ETF159915_every10_weekend", "prior_close_sizing")):
            rows.append(
                dict(
                    year=y,
                    rule=k,
                    books=num,
                    gain_bp=(pnl[h] - pnl[0]) / denom,
                    saved_bp=(cost[0] - cost[h]) / denom,
                    tail_gain_bp=(tail[h] - tail[0]) / denom,
                    net_vs_stock_bp=(pnl[h] - pnl[1]) / denom,
                    cost_vs_stock_bp=(cost[h] - cost[1]) / denom,
                )
            )
    pd.DataFrame(rows).to_csv(
        HERE / "etf_attribution.csv", index=False, lineterminator="\n", float_format="%.9f"
    )
    print(
        "Unique fund sessions, mid available, untradeable at 14:30:",
        len(references),
        len(observable),
        len(no_signal),
    )


if __name__ == "__main__":
    main()
