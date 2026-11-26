"""Independent return-scenario replay for every grid cell in four actual cohorts."""

import argparse
import time

import numpy as np
import pandas as pd
from market44 import (
    MARKET_LABELS,
    MARKET_OUT,
    index_prices,
    market_window,
    stock_loadings,
)
from run44 import CELLS, HERE, LABELS, OUT, prev
from threadpoolctl import threadpool_limits

# isort: split
from audit42 import CheckLimit, reference


def audit(months, market=False):
    panel = prev.load()
    gap = prev.overnight_prices(panel)
    rows = []
    price = index_prices() if market else None
    for mi, m in enumerate(months):
        path = (MARKET_OUT if market else OUT) / f"{m}.npz"
        while not path.exists():
            time.sleep(10)
        z = prev.prepare(panel, m)
        holds, _ = prev.daily_path(prev.tape(z))
        if market:
            dates = z.p.ret_dates[z.rid - 60 : z.rid]
            idxret = price.pct_change(fill_method=None).reindex(dates).to_numpy()
            returns = z.p.ret[z.rid - 60 : z.rid, z.valid]
            design = np.column_stack((np.ones(60), idxret))
            ols = np.linalg.lstsq(design, returns, rcond=None)[0][1]
            market_weights = np.clip(np.where(np.ptp(returns, axis=0) > 0, ols, 1.0), 0.25, 2.0)
            np.testing.assert_allclose(
                market_weights, stock_loadings(z.hist, market_window(z, price)), rtol=0, atol=1e-11
            )
        with np.load(path) as f:
            for gi, g in enumerate(prev.GROUPS):
                cash = f[g]
                weekly = f[g + "_week"]
                for j, (p, stagger, action, w, beta) in enumerate(CELLS):
                    col = j // 2 if market else j
                    if (market and not beta) or (col + mi * 3) % len(prev.GROUPS) != gi:
                        continue
                    book = (m + 31 * j + mi) % 500
                    ids = z.books[g][book]
                    phase = z.phase[ids] % p if stagger else np.zeros(len(ids), int)
                    overlay = CheckLimit(z.hist[ids], 0.015, 0.0075) if beta else None
                    if market:
                        overlay.beta = market_weights[ids]
                    actual, we, *_ = reference(
                        z,
                        ids,
                        phase,
                        p,
                        action,
                        gap,
                        holds,
                        overlay,
                        weekend_action=action if w else None,
                    )
                    ce = np.max(abs(actual - cash[book, col]))
                    ee = np.max(abs(we - weekly[book, col]))
                    assert ce < 0.002 and ee < 0.001, (m, g, j, ce, ee)
                    rows.append(
                        {
                            "month": m,
                            "group": g,
                            "book_one_based": book + 1,
                            "id": MARKET_LABELS[col] if market else LABELS[j],
                            "cash_error_cny": ce,
                            "weekend_error_bp": ee,
                        }
                    )
        print("independent checks", m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(
        HERE / ("market_validation.csv" if market else "validation.csv"), index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("months", nargs="*", type=int)
    parser.add_argument("--market", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        audit(args.months or [201301, 201506, 202001, 202511], args.market)
