"""First weekend breach in a fixed random-100 book; isolate that single closing decision."""

import numpy as np
import pandas as pd
from audit42 import CheckLimit, reference
from run42 import HERE, OUT, prev
from threadpoolctl import threadpool_limits


class Event(CheckLimit):
    def __init__(self, z, ids, gaps):
        super().__init__(z.hist[ids], 0.015, 0.0075)
        self.z, self.ids, self.gaps = z, ids, gaps
        self.t = -1
        self.event = None

    def adjust(self, h, q, goal, mid, units, active):
        self.t += 1
        new = super().adjust(h, q, goal, mid, units, active)
        z, ids, t = self.z, self.ids, self.t

        def net(pos):
            return np.where(active, (goal - pos) * mid * self.beta, 0.0).mean() * 100.0

        pre = net(h + q)
        if self.event is not None or abs(pre) <= 1.5 or not z.p.week[z.ii[t]]:
            return new
        stock = z.valid[ids]
        lim = z.p.limit[z.ii[t], stock]
        basefill = np.where(q * lim > 0.0, 0.0, q)
        fill = np.where(new * lim > 0.0, 0.0, new)
        self.event = {
            "group": "r100",
            "month": z.m,
            "book_one_based": 1,
            "base": "15DR",
            "trade_date": str(z.p.dates[z.ii[t]].date()),
            "next_open": str(z.p.dates[z.ii[t] + 1].date()),
            "residual_before_overlay_pct": pre,
            "planned_residual_pct": net(h + new),
            "executed_residual_pct": net(h + fill),
            "base_executed_residual_pct": net(h + basefill),
            "changed_stock_orders": int(np.sum(abs(fill - basefill) > 1e-10)),
            "planned_changed_names": int(np.sum(abs(new - q) > 1e-10)),
            "blocked_sell_names": int(np.sum((abs(new - q) > 1e-10) & (new < 0) & (lim < 0))),
        }
        diff = fill - basefill
        gaps = self.gaps[z.ii[t], stock] / z.strike[ids, 0]
        effect = diff * gaps * prev.N

        def fee(order):
            ok = order != 0
            val = abs(order[ok]) * z.close[ids[ok], t]
            part = np.sqrt(val * prev.N / z.adv[ids[ok], t] + 1e-10)
            return prev.N * np.sum(
                val
                * (
                    np.where(order[ok] > 0, 0.0002, 0.0007)
                    + 0.2 * z.sd[ids[ok], t] * part * np.minimum(1, part / np.sqrt(0.001))
                )
            )

        i = np.argmax(abs(effect))
        u = len(ids) * 300.0
        self.event.update(
            stock_weekend_pnl_change_bp=effect.sum() / u,
            incremental_fee_bp=(fee(fill) - fee(basefill)) / u,
            largest_stock=z.p.codes[stock[i]],
            largest_stock_share_change=round(diff[i] * units[i]),
            largest_stock_open_return=gaps[i] / z.close[ids[i], t],
            largest_stock_pnl_bp=effect[i] / u,
        )
        return new


def run():
    z = prev.prepare(prev.load(), 201506)
    ids = z.books["r100"][0]
    gaps = prev.overnight_prices(z.p)
    r = prev.RULES.index("15DR")
    sched = prev.phases(z, ids[None])[0, r // 6, r % 2]
    h, _ = prev.daily_path(prev.tape(z))
    ev = Event(z, ids, gaps)
    cash, weekend, *_ = reference(z, ids, sched, 15, "D", gaps, h, ev)
    with np.load(OUT / "201506.npz") as ledger:
        np.testing.assert_allclose(cash, ledger["r100"][0, r], atol=0.002, rtol=0)
        np.testing.assert_allclose(weekend, ledger["r100_week"][0, r], atol=0.001, rtol=0)
    assert ev.event is not None
    pd.DataFrame([ev.event]).to_csv(HERE / "case.csv", index=False, lineterminator="\n")
    print(ev.event)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
