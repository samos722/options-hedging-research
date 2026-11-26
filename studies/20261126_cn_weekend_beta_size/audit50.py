"""Independent return-scenario replay of cap/limit paths and their execution counts."""

import sys
import time

import numpy as np
import pandas as pd
from run50 import CELLS, HERE, LIMITS, OUT, POLICIES, TRAIN, index_prices, prev
from threadpoolctl import threadpool_limits

# isort: split
from audit42 import CheckLimit, reference


def audit(months):
    panel = prev.load()
    gaps = prev.overnight_prices(panel)
    price = index_prices()
    picks = pd.read_csv(TRAIN / "picks.csv").set_index("group")
    rows = []
    for mi, m in enumerate(months):
        path = OUT / f"{m}.npz"
        while not path.exists():
            time.sleep(5)
        z = prev.prepare(panel, m)
        daily, _ = prev.daily_path(prev.tape(z))
        dates = z.p.ret_dates[z.rid - 60 : z.rid]
        returns = z.p.ret[z.rid - 60 : z.rid, z.valid]
        design = np.column_stack((np.ones(60), price.pct_change(fill_method=None).loc[dates]))
        slopes = np.linalg.lstsq(design, returns, rcond=None)[0][1]
        market_weights = np.clip(np.where(np.ptp(returns, axis=0) > 0, slopes, 1), 0.25, 2)
        with np.load(path) as f:
            for market in (False, True):
                for j, (cap, band) in enumerate(CELLS):
                    g = "large" if market else prev.GROUPS[(j + 3 * mi) % len(prev.GROUPS)]
                    key = "large_csi" if market else g
                    book = (m + 17 * j + 77 * mi) % 500
                    ids = z.books[g][book]
                    pick = picks.loc[g]
                    phase = (
                        z.phase[ids] % pick.period if pick.schedule == "随机错峰" else np.zeros(len(ids), int)
                    )
                    action = pick.id.split("-")[0][-1]
                    hi, lo = LIMITS[band]
                    limit = CheckLimit(
                        z.hist[ids], np.inf if hi is None else hi / 100, 0 if lo is None else lo / 100
                    )
                    if market:
                        limit.beta = market_weights[ids]
                    counts = np.zeros(3)
                    cash, week, *_ = reference(
                        z,
                        ids,
                        phase,
                        pick.period,
                        action,
                        gaps,
                        daily,
                        limit,
                        weekend_action=action,
                        weekend_cap=len(ids) * cap // 100,
                        weekend_counts=counts,
                    )
                    ce = abs(cash - f[key][book, j]).max()
                    we = abs(week - f[key + "_week"][book, j]).max()
                    se = abs(np.r_[counts, limit.metrics[:2]] - f[key + "_stats"][book, j]).max()
                    assert ce < 0.002 and we < 0.001 and se < 1e-8, (m, key, book, j, ce, we, se)
                    rows.append([m, key, book + 1, POLICIES[j], ce, we, se])
        print("audited", m, len(rows), flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "month",
            "group",
            "book_one_based",
            "id",
            "cash_error_cny",
            "week_error_bp",
            "statistics_error",
        ],
    ).to_csv(HERE / "validation.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        audit([int(v) for v in sys.argv[1:]] or [201301, 202101, 202511])
