"""Generate monthly book cash ledgers; pair every stock leg with each fund overlay."""

import argparse
import numpy as np
from numba import set_num_threads
from hybrid_ledger import (
    GROUP,
    CACHE,
    OUT,
    STOCKS,
    SPECS,
    CODES,
    N,
    GROUPS,
    load,
    prepare,
    stock_run,
    book_weights,
    fund_inputs,
    etf_batch,
    fund,
    catalog,
    cached,
    fund_path,
)


def month(z, fs, groups=GROUP):
    weights = [book_weights(z, portfolios=groups), book_weights(z, True, groups)]
    cash, plan, _ = stock_run(z, SPECS)
    assert np.isfinite(cash).all()
    T = z.dt - z.start + 1
    with np.load(CACHE / "paths_final" / f"{z.m}.npz") as f:
        np.testing.assert_array_equal(z.valid, f["valid"])
        names = f["names"].tolist()
        old = f["cash"]
        controls = {0: "daily", 1: "every15", 2: "buy04sell10"}
        for j, (mode, n, h) in enumerate(STOCKS, 3):
            if mode == "A" and n in (5, 10, 15) and h == "F":
                controls[j] = f"period{n}_week0.05"
        for j, name in controls.items():
            np.testing.assert_allclose(cash[:, j], old[:, names.index(name)], rtol=1e-10, atol=0.0001)
        legacy_plan = f["plans"]
        from rules import FUND_STOCK

        for j, slot in [(0, 0), (1, 1 + FUND_STOCK.index("every15"))]:
            np.testing.assert_allclose(plan[:, j, :T], legacy_plan[:, slot, :T], atol=1e-12)
    daily = weights[0] @ cash[:, 0]
    for gi, g in enumerate(groups):
        np.testing.assert_allclose(
            daily[gi * 500 : (gi + 1) * 500], cached(z, "books_final", g, "daily"), atol=0.0002
        )
    out = np.empty((len(daily), len(STOCKS), 2, 13, 3))
    stockdiff = cash[:, 3:] - cash[:, :1]
    gap = plan[:, :1, :T] - plan[:, 3:, :T]
    for j, W in enumerate(weights):
        out[:, :, j, 0] = daily[:, None, :] + (W @ stockdiff.reshape(len(cash), -1)).reshape(
            -1, len(STOCKS), 3
        )
    for fi, code in enumerate(CODES):
        beta, tape = fund_inputs(z, fs[code])
        weighted = beta[:, None, None] * gap * N
        for j, W in enumerate(weights):
            target = (W @ weighted.reshape(len(cash), -1)).reshape(len(daily), len(STOCKS), T)
            extra = etf_batch(target, tape)
            out[:, :, j, 1 + fi * 6 : 7 + fi * 6] = out[:, :, j, :1] + extra
        if code == "159915":
            target = weights[0] @ (beta[:, None] * (plan[:, 0, :T] - plan[:, 1, :T]) * N)
            stock = weights[0] @ cash[:, 1]
            for gi, g in enumerate(groups):
                old = cached(z, "etf_verified", g, "ETF159915_every15_weekend")
                for i in (0, 221, 499):
                    b = gi * 500 + i
                    check = fund_path(target[b], tape, 1.0, 1, np.empty((0, 3)))
                    np.testing.assert_allclose(stock[b] + check, old[i], rtol=1e-9, atol=0.003)
    flat = out.reshape(len(daily), -1, 3)
    assert np.isfinite(flat).all() and (flat[:, :, 1] + 0.00001 >= flat[:, :, 2]).all()
    return daily, flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    set_num_threads(args.threads)
    p = load()
    fs = {code: fund(code) for code in CODES}
    OUT.mkdir(parents=True, exist_ok=True)
    for m in p.starts:
        if m == 201601:
            continue
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        daily, flat = month(prepare(p, m), fs)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, names=catalog(), daily=daily, **dict(zip(GROUP, np.split(flat, 2))))
        tmp.replace(path)
        print(m, flush=True)


if __name__ == "__main__":
    main()
