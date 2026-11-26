"""Independent scalar-book overlay, using the CPU scenario replay for ordinary and Friday orders."""

import argparse
import time

import numpy as np
import pandas as pd
from run42 import HERE, OUT, frozen_rules, prev
from threadpoolctl import threadpool_limits

# isort: split
# run42 installs the prior study on the module search path.
from audit41 import edge, reference

PARAMS = [(0.0075, 0.00375), (0.03, 0.015), (0.015, 0.0), (0.015, 0.015), (np.inf, 0.0)]


class CheckLimit:
    def __init__(self, history, hi, lo):
        market = history.mean(axis=0)
        var = market.var()
        if var > 1e-15 / len(market):
            beta = np.array(
                [np.cov(s, market, ddof=0)[0, 1] / var if np.abs(s).sum() > 0 else 1 for s in history]
            )
        else:
            beta = np.ones(len(history))
        self.beta = np.clip(beta, 0.25, 2.0)
        self.hi, self.lo = hi, lo
        self.metrics = np.zeros(3)

    def adjust(self, h, q, goal, mid, units, active):
        gap = np.where(active, (goal - h - q) * mid * self.beta, 0.0)
        net = gap.mean()
        if abs(net) <= self.hi:
            return q
        self.metrics[0] += 1
        affected = gap * net > 0
        np.sign(net)
        fraction = (abs(net) - self.lo) * len(gap) / abs(gap[affected].sum())
        desired = h + q + fraction * (goal - h - q)
        return np.where(affected, edge(h, desired, units, 0.0), q)

    def measure(self, h, goal, mid, active):
        residual = np.where(active, (goal - h) * mid * self.beta, 0.0).mean()
        self.metrics[1:] += [abs(residual), residual**2]


def audit():
    p = prev.load()
    gaps = prev.overnight_prices(p)
    fixed = frozen_rules()
    rows = []
    for mi, m in enumerate((201301, 201506, 202001, 202511)):
        path = OUT / f"{m}.npz"
        while not path.exists():
            time.sleep(8)
        z = prev.prepare(p, m)
        h, _ = prev.daily_path(prev.tape(z))
        with np.load(path) as cache:
            for j, g in enumerate(prev.GROUPS):
                b = (43 * j + m) % 500
                ids = z.books[g][b]
                phases = prev.phases(z, ids[None])[0]
                for k in ((mi * 7 + 2 * j) % 24, 24 + (j + mi) % 4):
                    r = fixed[g] if k >= 24 else k
                    lab = prev.RULES[r]
                    par = PARAMS[k - 24] if k >= 24 else (0.015, 0.0075)
                    obj = CheckLimit(z.hist[ids], *par)
                    cash, we, *_ = reference(
                        z, ids, phases[r // 6, r % 2], int(lab[:-2]), lab[-2], gaps, h, obj
                    )
                    err = max(abs(cash - cache[g][b, k]))
                    werr = max(abs(we - cache[g + "_week"][b, k]))
                    serr = max(abs(obj.metrics - cache[g + "_stats"][b, k]))
                    assert err < 0.002 and werr < 0.001 and serr < 1e-8, (g, m, k, err, werr, serr)
                    rows.append(
                        {
                            "month": m,
                            "group": g,
                            "book": b,
                            "base": lab,
                            "variant": k,
                            "cash_error_cny": err,
                            "weekend_error_bp": werr,
                            "metrics_error": serr,
                        }
                    )
        print("audit", m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "validation.csv", index=False, lineterminator="\n")


def stress():
    p = prev.load()
    rows = {g: [] for g in prev.GROUPS}
    for m in prev.MONTHS:
        z = prev.prepare(p, m)
        for g in prev.GROUPS:
            # Use raw returns, with no demeaning, for actual percentage shock sizes.
            hist = p.ret[z.rid - 60 : z.rid, z.valid].T
            basket = hist[z.books[g]].mean(axis=1)
            rows[g].append(np.quantile(abs(basket), 0.95, axis=1))
    result = []
    for g, series in rows.items():
        q = np.concatenate(series)
        result.append(
            {
                "group": g,
                "median_issuance_q95_abs_return_pct": 100 * np.median(q),
                "median_stress_loss_bp": np.median(q) * 150,
                "p10_stress_bp": np.quantile(q, 0.10) * 150,
                "p90_stress_bp": np.quantile(q, 0.90) * 150,
            }
        )
    pd.DataFrame(result).to_csv(HERE / "stress.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        stress() if args.stress else audit()
