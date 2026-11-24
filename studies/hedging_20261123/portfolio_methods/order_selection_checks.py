"""Independent enumeration, timing perturbations and legacy ledger consistency checks."""
from dataclasses import replace
from itertools import product
import numpy as np

from order_selection import largest_prefix, prune_orders, replay_book
from size_execution import MarketPath


def exact_small_books():
    rng = np.random.default_rng(730213)
    n = 10
    choices = np.array(list(product([False,True],repeat=n)))
    ratios = []
    for _ in range(250):
        basis = rng.normal(size=(n,3))
        cov = (.18*np.eye(n)+basis@basis.T)*.0002
        x = rng.normal(0,.012,size=n)
        q = x.copy()
        cost = abs(q)*rng.uniform(.0005,.002,size=n)
        limit = .3*(x@cov@x)
        active, flagged = prune_orders(x,q,cost,cov,limit)
        residual = x-q*active
        assert residual@cov@residual<=limit+1e-17 and not flagged
        possible = x-q*choices
        feasible = ((possible@cov)*possible).sum(1)<=limit+1e-18
        best = (choices@cost)[feasible].min()
        ratios.append((active@cost)/best)
        keep, breach = largest_prefix(x,q,cov,limit)
        rank = np.argsort(-abs(x),kind="stable")
        direct = np.zeros(n,dtype=bool)
        for j in rank:
            remaining = x-q*direct
            if remaining@cov@remaining <= limit+1e-18:
                break
            direct[j] = True
        np.testing.assert_array_equal(keep,direct)
        assert not breach
    ratios = np.asarray(ratios)
    assert ratios.min() >= 1-1e-10 and ratios.max()>1.05
    print(f"250 ten-stock books, 1,024 subsets each. Greedy/exact estimated cost: "
          f"median {np.median(ratios):.4f}, p95 {np.quantile(ratios,.95):.4f}, max {ratios.max():.4f}; "
          f"exact in {np.isclose(ratios,1.,rtol=1e-9).sum()} books.")
    # When full feasible orders cannot recover the budget, record the breach without inventing fills.
    use, flagged = prune_orders(np.ones(2),np.zeros(2),np.zeros(2),np.eye(2),.01)
    assert flagged and not use.any()
    # A hedged pair can have a small joint gap even while its two individual absolute gaps are large.
    cov = np.array([[1.,.999],[.999,1.]])
    x = np.array([1.,-1.])
    use, flagged = prune_orders(x,x,np.ones(2),cov,.01)
    assert not flagged and not use.any()


def timing():
    rng = np.random.default_rng(219)
    n = 10
    vol = np.linspace(.016,.04,n+2)
    cov = np.outer(vol,vol)*.45 + np.diag(vol**2*.55)
    changes = rng.multivariate_normal(np.zeros(n+2),cov,size=10)
    prices = np.exp(np.vstack([np.zeros(n+2),changes.cumsum(0)]))
    buy = rng.random(prices.shape)>.22
    sell = rng.random(prices.shape)>.16
    path = MarketPath(prices,np.full(prices.shape,2e8),buy,sell,np.array([1,1,1,3,1,1,1,1,3,1]),vol)
    book = {"names":n,"signal":"2020-04-13","adv_band":"low","cap_band":"small"}
    rows, before = replay_book(book,cov,path,150e6,return_audits=True)
    assert rows[0]["normal_requested"]>0 and rows[0]["alt_rejected"]>0
    for k in range(1,11):
        # Alter all future marks, fills and trailing amounts from the fill close onward.
        # Frozen stock and random-control orders through this close must remain identical.
        marks, buys, sells, amounts = prices.copy(),buy.copy(),sell.copy(),path.adv.copy()
        marks[k:] *= np.linspace(.82,1.19,n+2)
        buys[k:] = ~buys[k:]
        sells[k:] = ~sells[k:]
        amounts[k:] *= .1
        _, after = replay_book(book,cov,replace(path,prices=marks,buy=buys,sell=sells,adv=amounts),
                               150e6,return_audits=True)
        for kind in before:
            for i in range(k):
                np.testing.assert_array_equal(before[kind][i][0],after[kind][i][0])
    for r in rows:
        assert r["normal_requested"]+r["unmatched_normal_tickets"] == rows[0]["normal_requested"]
    print("Causal perturbations passed for all ten fill dates and all five policies; matched ticket counts verified.")


def selection_timing():
    from portfolio_methods.net_tail_selection import POLICIES, SCENARIOS, load
    from order_walkforward import rolling_actions
    data = load().query("adv_band=='low' and cap_band=='large' and names==100 and size_rule=='fixed_total'").copy()
    original = rolling_actions(data,candidates=POLICIES,scenarios=SCENARIOS)
    # Move all decisions' evaluation data from this date onward, including both tails.
    cutoff = sorted(data.signal.unique())[60]
    changed = data.signal>=cutoff
    data.loc[changed,"net_gain_bp"] *= -5
    data.loc[changed,"alt_loss_bp"] += 400*data.loc[changed,"candidate"].ne("daily")
    replay = rolling_actions(data,candidates=POLICIES,scenarios=SCENARIOS)
    assert original[original.signal<=cutoff].equals(replay[replay.signal<=cutoff])
    assert (original.last_train_signal < original.signal).all()
    assert original.train_es_increase_bp.max()<1e-8
    print("Tail-constrained selections verified invariant to contemporaneous and future P&L.")


if __name__=="__main__":
    exact_small_books()
    timing()
    selection_timing()
