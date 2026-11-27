# Five issue months through the engine with and without price limits, against the two frictionless predictions.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ratio51  # noqa: E402
from ratio51 import GROUPS, SERIES, load, month, prepare, roster_market  # noqa: E402
from replay30 import CAL, EVERY, STAGGER, arrays, one, rule  # noqa: E402

SAMPLE = (201406, 201509, 201803, 202101, 202310)
TESTED = (5, 10, 15, 20)
RULES = np.array([rule(CAL, EVERY)] + [rule(STAGGER, 0, period=k) for k in TESTED], dtype=float)
OWN = SERIES.index("path_own")


@njit(cache=True, parallel=True)
def stock(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, rules):
    """Stock P&L of every rule on every contract, in units of the contract notional."""
    out = np.zeros((close.shape[0], len(rules)))
    for i in prange(close.shape[0]):
        hold = np.zeros(close.shape[1])
        for j in range(len(rules)):
            out[i, j] = one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, rules[j], hold)[4]
    return out


def main():
    p = load()
    market = roster_market(p)
    rows = []
    for m in SAMPLE:
        z = prepare(p, m)
        a = list(arrays(z))
        real = stock(*a, RULES)
        a[6] = np.zeros_like(a[6])
        free = stock(*a, RULES)
        plain, limited = month(p, market, m)
        for g in GROUPS:
            w = np.bincount(z.books[g].ravel(), minlength=len(z.valid)) / z.books[g].size
            for q, k in enumerate(TESTED):
                rows.append(dict(month=m, group=g, k=k, engine_bp=w @ (real[:, q + 1] - real[:, 0]) * 1e4, engine_no_limits_bp=w @ (free[:, q + 1] - free[:, 0]) * 1e4,
                                 path_all_days_bp=plain[g][OWN, k - 1] * 1e4, path_limit_aware_bp=limited[g][OWN, k - 1] * 1e4))
        print(m, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "limits_check.csv", index=False, float_format="%.4f")
    print(t.groupby("k")[["engine_bp", "path_limit_aware_bp", "engine_no_limits_bp", "path_all_days_bp"]].mean().round(1).to_string())
    print("largest gaps", (t.engine_bp - t.path_limit_aware_bp).abs().max().round(2), (t.engine_no_limits_bp - t.path_all_days_bp).abs().max().round(2))


if __name__ == "__main__":
    main()
