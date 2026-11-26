"""Post-selection sensitivity for the industrial 50 rule that newly cleared both gates."""

import numpy as np
import pandas as pd
from run42 import OUT, prev, replay, simulator
from summary42 import LABELS, es, save
from threadpoolctl import threadpool_limits


def main():
    cp, ks = simulator()
    p = prev.load()
    gap = prev.overnight_prices(p)
    portfolio = "C03"
    fixed = prev.RULES.index("10FR")
    modes = [28, fixed, 24, 25, 26, 27]
    net = []
    weeks = []
    days = []
    fees = []
    daily = []
    for m in prev.MONTHS:
        z = prev.prepare(p, m)
        data, wt, week, _ = prev.make_inputs(z, gap)
        src = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        cv = prev.covariance(z, wt, cp)
        ids = z.books[portfolio]
        part, w, stats = replay(cp, ks, src, cv, cp.asarray(week), z, ids, fixed)
        cash = prev.cash_parts(part, z.option[ids].sum(axis=1, keepdims=True))
        with np.load(prev.OUT / f"{m}.npz") as off, np.load(OUT / f"{m}.npz") as old:
            np.testing.assert_allclose(cash[:, 28], off[portfolio][:, fixed], rtol=0, atol=0.002)
            np.testing.assert_allclose(cash[:, fixed], old[portfolio][:, fixed], rtol=0, atol=0.002)
            np.testing.assert_array_equal(w[:, 28], off[portfolio + "_week"][:, fixed])
            np.testing.assert_array_equal(w[:, fixed], old[portfolio + "_week"][:, fixed])
            daily.append(off[portfolio][:, -1, 0] / 15000)
        net.append(cash[:, modes, 0] / 15000)
        fees.append(cash[:, modes, 1:3].sum(axis=2) / 15000)
        weeks.append(w[:, modes].transpose(0, 2, 1).reshape(-1, 6))
        days.append(stats[:, modes, 0])
        del cv, src
        if m % 100 == 11:
            print("industrial", m, flush=True)
    net = np.stack(net)
    daily = np.stack(daily)
    week = np.concatenate(weeks)
    days = np.concatenate(days)
    fees = np.stack(fees)
    year = np.array(prev.MONTHS) // 100
    annual = []
    passed = np.zeros(6, int)
    for y in np.unique(year):
        x = net[year == y].reshape(-1, 6)
        d = daily[year == y].ravel()
        gain = x.mean(axis=0) - d.mean()
        margin = es(x) - es(d)
        pts = (gain >= 0) & (margin > 0)
        passed += pts
        for j, setting in enumerate(LABELS):
            annual.append(
                {
                    "year": y,
                    "setting": setting,
                    "gain_vs_daily_bp": gain[j],
                    "tail_margin_bp": margin[j],
                    "passed": pts[j],
                }
            )
    rows = []
    for j, tag in enumerate(LABELS):
        rows.append(
            {
                "group": portfolio,
                "base": "10FR",
                "setting": tag,
                "years_passed": passed[j],
                "gain_vs_daily_bp": (net[:, :, j] - daily).mean(),
                "net_change_bp": (net[:, :, j] - net[:, :, 0]).mean(),
                "fee_change_bp": (fees[:, :, j] - fees[:, :, 0]).mean(),
                "daily_trigger_days": days[:, j].mean(),
                "weekend_es_bp": es(week[:, j]),
                "weekend_es_change_bp": es(week[:, j]) - es(week[:, 0]),
            }
        )
    save(rows, "industrial_parameters")
    save(annual, "industrial_annual")
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
