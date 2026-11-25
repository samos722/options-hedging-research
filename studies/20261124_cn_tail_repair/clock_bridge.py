"""Isolate the ongoing rehedge spot input on fixed new books and benchmark, keeping inception unchanged."""

import numpy as np
import pandas as pd
from scipy.special import ndtr
from numba import set_num_threads
from hybrid_ledger import HERE, PREV, N, load, prepare, cached
from stock_ledger import simulate
from rules import SPECS, correlation_ranks


def run(z, lag):
    s = z.mid
    if lag:
        s = pd.DataFrame(z.close.T).ffill().shift().to_numpy().T.copy()
        s[:, 0] = z.mid[:, 0]
        s[~np.isfinite(z.mid)] = np.nan
    d1 = (np.log(s) + (0.02 + 126 * z.sd**2) * np.maximum(z.tau, 0)) / z.scale
    gamma = np.exp(-0.5 * d1**2) / (np.sqrt(2 * np.pi) * s * z.scale)
    h = np.cbrt(1.5 * 0.00045 * s * gamma**2 / 300)
    p = z.p
    flags = np.column_stack([p.dates[z.ii].dayofweek, p.week[z.ii], p.bi[z.ii], p.epu[z.ii]]).astype(np.int64)
    names = ["daily", "buy03sell08", "policy_band"]
    out, _ = simulate(
        z.close,
        s,
        z.sd,
        z.adv,
        z.tape("limit"),
        z.units,
        ndtr(d1),
        h,
        gamma,
        z.high_gamma,
        d1,
        z.scale,
        z.fix,
        z.last,
        z.option,
        z.phase,
        flags,
        p.stress[z.ii],
        p.easing[z.ii],
        np.zeros(len(z.ii)),
        np.zeros(len(z.valid)),
        z.start + p.clock_offset,
        np.array([SPECS[k] for k in names], dtype=float),
        np.full(3, -1),
    )
    ids = z.books["r100"]
    upper = correlation_ranks(z.hist, ids)[0]
    daily = out[ids, 0].sum(axis=1)
    candidate = out[ids, np.where(upper < 75, 1, 2)].sum(axis=1)
    if not lag:
        for key, v in [("daily", daily), ("replace_75_high", candidate)]:
            np.testing.assert_allclose(v, cached(z, "books_final", "r100", key), atol=0.001)
    return np.stack([daily, candidate], axis=1)


def main():
    p = load()
    set_num_threads(4)
    rows = []
    for y in range(2013, 2026):
        by = [[], []]
        for m in p.starts:
            if m // 100 != y or m == 201601:
                continue
            z = prepare(p, m)
            for k in (0, 1):
                by[k].append(run(z, k))
        for k, v in enumerate(by):
            a = np.concatenate(v)
            d, c = a.mean(axis=0)
            tail = np.sort(a[:, :, 0], axis=0)[: len(a) // 20].mean(axis=0)
            den = N * 100 / 10000
            rows.append(
                dict(
                    clock=("current_1430", "prior_spot")[k],
                    year=y,
                    books=len(a),
                    gain_bp=(c[0] - d[0]) / den,
                    tail_gain_bp=(tail[1] - tail[0]) / den,
                    saved_bp=(d[1] - c[1]) / den,
                    mean_cny=c[0],
                    daily_mean_cny=d[0],
                    tail_cny=tail[1],
                    daily_tail_cny=tail[0],
                )
            )
    old = pd.read_csv(HERE.parent / "20261124_cn_portfolio_uplift/annual.csv").query(
        "group=='r100' and rule=='replace_75_high'"
    )
    old = old.assign(clock="old_report", daily_mean_cny=old.mean_cny - old.gain_bp * (100 * N / 10000))
    result = pd.concat([old[list(rows[0])], pd.DataFrame(rows)], ignore_index=True)
    assert len(result) == 39
    result.to_csv(HERE / "clock_bridge.csv", index=False, float_format="%.9f", lineterminator="\n")
    print(result[result.year.eq(2017)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
