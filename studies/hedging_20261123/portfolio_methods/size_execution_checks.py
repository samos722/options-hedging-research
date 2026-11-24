"""Regression checks for order timing, blocked trades, marking and matched portfolios."""
from dataclasses import replace
import numpy as np
import pandas as pd

from size_execution import MarketPath, MODES, account, compare, matched_groups, tail


def main():
    rng = np.random.default_rng(779)
    prices = np.exp(np.vstack([np.zeros(4), rng.normal(0, .02, size=(10,4)).cumsum(0)]))
    path = MarketPath(prices, np.full(prices.shape, 5e8), np.ones_like(prices,dtype=bool),
                      np.ones_like(prices,dtype=bool), np.ones(10), np.array([.02,.03,.015,.02]))
    proj = np.array([[.8,.4],[.2,.5]])
    for mode in MODES[1:]:
        audit = []
        book = account(path, 150e6, 5, proj, mode, audit=audit)
        for k in range(1,11):
            # Reprice every asset on the proposed fill day. All submitted quantities
            # up to and including this close must remain exactly invariant.
            shocked = prices.copy()
            shocked[k] *= np.array([.85,1.10,1.12,.9])
            trial = []
            account(replace(path,prices=shocked), 150e6, 5, proj, mode, audit=trial)
            for i in range(k):
                np.testing.assert_array_equal(audit[i][0], trial[i][0])
        assert book["fills"] > 0
        daily = account(path, 150e6, 1, np.zeros_like(proj), mode)
        assert compare(daily,daily)["net_gain_bp"]==0
    # All execution directions blocked. Book keeps its initial hedge and funding
    # remains due, though no asset has incurred turnover costs.
    never = np.zeros_like(prices,dtype=bool)
    stopped = account(replace(path,buy=never,sell=never), 150e6, 5, proj, "lag_limits_long")
    assert stopped["fills"] == 0 and stopped["rejected"] > 0 and stopped["funding"] > 0
    assert stopped["commission"] == stopped["impact"] == stopped["spread"] == 0
    # Cohort disjointness and nesting at fixed turnover-bin weights.
    adv = pd.Series(np.arange(1., 612.), index=[f"{k:06}" for k in range(611)])
    cap = pd.Series(rng.uniform(size=len(adv)), index=adv.index)
    groups = {(a,b,n):set(codes) for a,b,n,codes in matched_groups(adv,cap,pd.Timestamp("2020-05-14"))}
    for a in ["low","high"]:
        for b in ["small","large"]:
            assert len(groups[a,b,50])==50 and len(groups[a,b,100])==100
            assert groups[a,b,50] <= groups[a,b,100]
        assert not (groups[a,"small",100] & groups[a,"large",100])
    assert len(set.union(*(g for (a,b,n),g in groups.items() if n==100)))==400
    assert tail([0]*19+[100])==100
    np.testing.assert_allclose(tail([0]*20+[100]),100/1.05)
    print("Verified lagged-order invariance, blocked execution, shared-account identity, matched groups and ES weights.")


if __name__ == "__main__":
    main()
