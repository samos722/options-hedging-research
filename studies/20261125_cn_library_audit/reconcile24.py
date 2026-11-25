"""Stock-by-stock and book-by-book comparison of the independent replay with the study 20 and 21 caches."""

import sys

import numpy as np
import pandas as pd

from replay24 import GROUPS, HERE, LIBRARY, ROOT, books, greeks, load, prepare, run

OLD = ROOT / "outputs/20261124_cn_963_intraday"
ST21 = {"r100": ROOT / "outputs/20261124_cn_tail_repair", "C03": ROOT / "outputs/20261124_cn_tail_repair"}
LIB21 = ROOT / "outputs/20261124_cn_full_library/21"
KEY21 = "A15W_100_none_0_none"


def main(only=None):
    p = load()
    labels = list(LIBRARY)
    shared = [k for k in labels if k != "A15W"]
    rows = []
    for m in p.starts:
        if m == 201601 or (only and m not in only):
            continue
        z = prepare(p, m)
        d, w = greeks(z.mid, z.sd, z.tau)
        live = np.isfinite(z.delta)
        greek_gap = max(np.abs(d - z.delta)[live].max(), np.abs(w - z.width)[live].max())
        mine = run(z, LIBRARY)
        with np.load(OLD / "paths_final" / f"{m}.npz") as f:
            names = f["names"].tolist()
            np.testing.assert_array_equal(f["valid"], z.valid)
            theirs = f["cash"][:, [names.index(k) for k in shared], :2]
        stock_gap = np.abs(mine[:, :-1] - theirs).max(axis=(0, 2))
        mybooks = books(z, mine)
        book_gap = 0.0
        with np.load(OLD / "books_final" / f"{m}.npz") as f:
            names = f["names"].tolist()
            for g in GROUPS:
                book_gap = max(book_gap, np.abs(mybooks[g][:, :-1] - f[g][:, [names.index(k) for k in shared], :2]).max())
        k5 = 0.0
        for g in GROUPS:
            path = ST21.get(g, LIB21) / f"{m}.npz"
            with np.load(path) as f:
                names = f["names"].tolist()
                k5 = max(k5, np.abs(mybooks[g][:, -1] - f[g][:, names.index(KEY21), :2]).max())
        rows.append(dict(month=m, stocks=len(z.valid), greeks=greek_gap, books=book_gap, a15w_books=k5,
                         **{"stock_" + k: v for k, v in zip(shared, stock_gap)}))
        print(m, len(z.valid), f"greeks {greek_gap:.2e} stocks {stock_gap.max():.6f} books {book_gap:.6f} A15W {k5:.6f}", flush=True)
    f = pd.DataFrame(rows)
    if not only:
        f.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.6f")
    print(f.drop(columns=["month", "stocks"]).max().to_string())


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
