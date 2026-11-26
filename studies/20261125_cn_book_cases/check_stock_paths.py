"""Reconcile all independently rebuilt standard contract paths to the round-20/22 engines."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

import stock_paths as sp
from check_picks import ORIGINAL, old


def main():
    panel = sp.load_panel()
    records = []
    with threadpool_limits(limits=1, user_api="blas"):
        for month in panel.starts:
            if month == 201601:
                continue
            z = sp.cohorts.prepare(panel, month)
            q, charges = sp.standard(z)
            parts = sp.attribution(z, q, charges, sp.prior_prices(z))
            result = np.stack([parts[:, :, :5].sum(axis=2) + parts[:, :, 5],
                               charges[:, :, 1] * sp.N, charges[:, :, 0] * sp.N], axis=2)
            path = sp.FIXED / "paths_final" / f"{month}.npz"
            if not path.exists():
                path = ORIGINAL / "paths_final" / f"{month}.npz"
            with np.load(path) as saved:
                keys = list(saved["names"])
                stock20 = saved["cash"][:, [keys.index(s) for s in sp.PATHS[:6]]]
            stock22, _, trail = old.stock_run(z, [(0, 15, 2), (0, 3, 2)], details=True)
            comparison = np.concatenate((stock20, stock22), axis=1)
            error = np.abs(comparison - result).max(axis=(0, 1))
            inventory_err = np.abs(q[:, 6:] - trail[:, :, :, 0]).max()
            np.testing.assert_allclose(result, comparison, atol=0.002, rtol=0)
            assert inventory_err < 1e-12
            records.append(dict(month=month, contracts=len(z.valid), stock_settings=len(sp.PATHS),
                                max_net_cny=error[0], max_total_cost_cny=error[1], max_linear_cost_cny=error[2],
                                max_etf_stock_position_units=inventory_err))
    pd.DataFrame(records).to_csv(sp.HERE / "stock_reconciliation.csv", index=False, float_format="%.10g",
                                 lineterminator="\n")
    print(pd.DataFrame(records).max().to_string())


if __name__ == "__main__":
    set_num_threads(3)
    main()
