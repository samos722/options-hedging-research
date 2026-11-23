"""Select individual stock orders under a portfolio tracking-risk budget."""
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import ndtr

from size_execution import BP, CAPITALS, FUNDS, account, compare, prepared_books, tail
from split_policy import HERE

TEN_DAY_BUDGET_BP = 10.
MODE = "lag_limits_long"
POLICIES = ("marginal", "largest", "random0", "random1", "random2")


@njit(cache=True)
def prune_orders(gap, orders, costs, covariance, variance_limit):
    """Greedy deletion. Inputs and objective costs are in initial-notional units."""
    active = orders != 0.
    if gap @ covariance @ gap <= variance_limit:
        return np.zeros_like(active), False
    residual = gap-orders
    gradient = covariance @ residual
    variance = residual @ gradient
    tolerance = 1e-18
    if variance > variance_limit+tolerance:
        return active, True
    while True:
        best = -1
        best_class = -1
        best_score = -np.inf
        chosen_increase = 0.
        for i in range(len(gap)):
            if not active[i]:
                continue
            q = orders[i]
            increase = 2*q*gradient[i]+q*q*covariance[i,i]
            if variance+increase > variance_limit+tolerance:
                continue
            no_extra_risk = int(increase <= 0.)
            score = costs[i] if no_extra_risk else costs[i]/increase
            if no_extra_risk>best_class or (no_extra_risk==best_class and score>best_score):
                best, best_class, best_score, chosen_increase = i, no_extra_risk, score, increase
        if best < 0:
            return active, False
        active[best] = False
        variance += chosen_increase
        gradient += orders[best]*covariance[:,best]


@njit(cache=True)
def largest_prefix(gap, orders, covariance, variance_limit):
    """Stop at the first admissible prefix ordered by absolute pretrade dollar gap."""
    active = np.zeros(len(orders),np.bool_)
    product = covariance @ gap
    variance = gap @ product
    if variance <= variance_limit:
        return active, False
    for i in np.argsort(-np.abs(gap),kind="mergesort"):
        q = orders[i]
        if q == 0.:
            continue
        active[i] = True
        variance += q*q*covariance[i,i]-2*q*product[i]
        if variance <= variance_limit+1e-18:
            return active, False
        product -= q*covariance[:,i]
    return active, True


def stock_inventory(initial, audit):
    position = np.empty((len(audit)+1, len(initial)))
    position[0] = initial
    for i, (_, filled) in enumerate(audit):
        position[i+1] = position[i]+filled[:len(initial)]
    return position


class StockOrders:
    def __init__(self, cov, capital, daily, kind, seed, counts=None, budget_bp=TEN_DAY_BUDGET_BP):
        self.cov = cov
        self.sigma = np.sqrt(cov.diagonal())
        self.capital = capital
        self.daily = daily
        self.kind = kind
        self.budget_bp = budget_bp
        self.rng = np.random.default_rng(seed)
        self.counts = counts
        self.requested = []
        self.planned_variance = []
        self.full_over = 0
        self.short_counts = 0

    def __call__(self, k, horizon, spot, held, delta, capacity, adv):
        # Only the PRIOR filled daily inventory enters today's decision.
        prior_daily = self.daily[k-1]
        target = prior_daily+np.clip(delta-prior_daily,-capacity,capacity)
        shares = np.clip(target-held,-capacity,capacity)
        shares[abs(shares)<1e-14] = 0.
        q = shares*spot
        x = (target-held)*spot
        eligible = np.flatnonzero(shares)
        if k == horizon:
            use = eligible
        elif self.kind in ("marginal","largest_first"):
            abs_q = abs(q)
            cost = abs_q*(.0005+.2*self.sigma*np.sqrt(abs_q*self.capital/adv))
            allowed = (self.budget_bp/BP)**2/horizon
            if self.kind == "marginal":
                keep, over = prune_orders(x, q, cost, self.cov, allowed)
            else:
                keep, over = largest_prefix(x, q, self.cov, allowed)
            self.full_over += over
            use = np.flatnonzero(keep)
        else:
            count = min(self.counts[k-1], len(eligible))
            self.short_counts += self.counts[k-1]-count
            if self.kind == "largest":
                use = eligible[np.argsort(-abs(x[eligible]),kind="stable")[:count]]
            else:
                use = self.rng.choice(eligible, size=count, replace=False)
        submitted = np.zeros_like(shares)
        submitted[use] = shares[use]
        self.requested.append(len(use))
        remaining = x-submitted*spot
        self.planned_variance.append(remaining@self.cov@remaining)
        return submitted


def replay_book(entry, cov, path, capital, policies=POLICIES, return_audits=False, budget_bp=TEN_DAY_BUDGET_BP, validation_cov=None):
    n = entry["names"]
    covariance = np.ascontiguousarray(cov[:n,:n])
    zero_etf = np.zeros((len(FUNDS),n))
    daily_audit = []
    daily = account(path,capital,1,zero_etf,MODE,audit=daily_audit)
    initial = ndtr(.5*path.sigma[:n]*np.sqrt(30))/n
    ref = stock_inventory(initial,daily_audit)
    rows, records = [], {}
    counts = None
    for kind in policies:
        seed = [2026112307, pd.Timestamp(entry["signal"]).toordinal(), n,
                int(entry["adv_band"]=="high"), int(entry["cap_band"]=="large"),
                int(kind[-1]) if kind.startswith("random") else 0]
        rule = StockOrders(covariance,capital,ref,kind,seed,counts,budget_bp)
        orders = []
        alt = account(path,capital,1,zero_etf,MODE,audit=orders,stock_policy=rule)
        if kind=="marginal":
            counts = rule.requested
        if kind.startswith("random") or kind == "largest":
            assert counts is not None
        pair = compare(daily,alt)
        gap = (ref-stock_inventory(initial,orders))*path.prices[:,:n]
        actual_returns = path.prices[1:,:n]/path.prices[:-1,:n]-1
        increments = (gap[:-1]*actual_returns).sum(1)
        np.testing.assert_allclose(increments.sum()*BP,pair["D_bp"],atol=1e-9)
        post_var = ((gap[:-1]@covariance)*gap[:-1]).sum(1)
        # No P&L interval follows the last submitted order. Both forecasts start with zero gap.
        planned_var = np.array(rule.planned_variance[:-1])
        executed = [np.count_nonzero(filled) for _,filled in orders]
        row = {**pair, "rule":kind, "normal_requested":sum(rule.requested[:-1]),
               "normal_fills":sum(executed[:-1]), "terminal_requested":rule.requested[-1],
               "terminal_fills":executed[-1], "unmatched_normal_tickets":rule.short_counts,
               "full_plan_over_count":rule.full_over, "plan_var_bp2":BP**2*planned_var.sum(),
               "post_var_bp2":BP**2*post_var.sum(), "realized_sum_squares_bp2":BP**2*(increments@increments)}
        if validation_cov is not None:
            row["validation_post_var_bp2"] = BP**2*((gap[:-1]@validation_cov)*gap[:-1]).sum()
        rows.append(row)
        if return_audits:
            records[kind] = orders
    return (rows,records) if return_audits else rows


def group_matrix(g, col):
    return g.pivot(index="signal",columns="rule",values=col).sort_index().to_numpy()


def summarize(windows):
    data = windows.copy()
    data["method"] = data.rule.where(~data.rule.str.startswith("random"),"random")
    result = []
    for key, group in data.groupby(["adv_band","cap_band","names","size_rule"],sort=True):
        primary = group[group.method.eq("marginal")].sort_values("signal")
        d = primary.D_bp.to_numpy()
        m = len(d)
        rng = np.random.default_rng(2026112320)
        chunk = rng.integers(m,size=(1999,(m+5)//6))
        draws = ((chunk[:,:,None]+np.arange(6))%m).reshape(len(chunk),-1)[:,:m]
        primary_rms_draw = np.sqrt((d**2)[draws].mean(1))
        for method, g in group.groupby("method"):
            err = group_matrix(g,"D_bp")
            net = group_matrix(g,"net_gain_bp")
            costs = group_matrix(g,"cost_saved_bp")
            assert not np.isnan(err).any() and len(err)==m
            square = (err**2).mean(1)
            rms_draw = np.sqrt(square[draws].mean(1))
            net_draw = net.mean(1)[draws].mean(1)
            cost_draw = costs.mean(1)[draws].mean(1)
            q = lambda v: np.quantile(v,[.025,.975])
            lo, hi = q(rms_draw)
            net_lo, net_hi = q(net_draw)
            cost_lo, cost_hi = q(cost_draw)
            rmsdiff = rms_draw-primary_rms_draw
            diff_lo, diff_hi = q(rmsdiff)
            netdiff = primary.net_gain_bp.to_numpy()-net.mean(1)
            gain_lo, gain_hi = q(netdiff[draws].mean(1))
            result.append(dict(zip(["adv_band","cap_band","names","size_rule"],key)) | dict(
                method=method,windows=m,rms_bp=np.sqrt(square.mean()),rms_lo=lo,rms_hi=hi,
                cost_saved_bp=costs.mean(),cost_lo=cost_lo,cost_hi=cost_hi,
                net_gain_bp=net.mean(),net_lo=net_lo,net_hi=net_hi,
                pred_plan_rms_bp=np.sqrt(g.plan_var_bp2.mean()),
                pred_post_rms_bp=np.sqrt(g.post_var_bp2.mean()),
                rms_advantage_of_marginal_bp=np.sqrt(square.mean())-np.sqrt((d*d).mean()),
                advantage_lo=diff_lo,advantage_hi=diff_hi,
                net_advantage_of_marginal_bp=netdiff.mean(),gain_lo=gain_lo,gain_hi=gain_hi,
                daily_loss_es95_bp=tail(primary.daily_loss_bp),
                alt_loss_es95_bp=tail(group_matrix(g,"alt_loss_bp").ravel()),
                relative_loss_es95_bp=tail(-net.ravel()),
                samples_above_budget=(abs(err)>TEN_DAY_BUDGET_BP).mean(),
                normal_tickets_mean=g.normal_requested.mean(),normal_fills_mean=g.normal_fills.mean(),
                ticket_shortfalls=g.unmatched_normal_tickets.sum(),
                full_plan_over=g.full_plan_over_count.mean() if method=="marginal" else np.nan,
                **{col:g[col].mean() for col in ["commission_saved_bp","spread_saved_bp","impact_saved_bp",
                    "funding_saved_bp","daily_fills","alt_fills","terminal_fills","residual_bp"]}))
    return pd.DataFrame(result)


def run(books=None,prefix="order_selection"):
    rows = []
    all_books = []
    books = prepared_books() if books is None else books
    for entry,cov,path in books:
        all_books.append(entry)
        if path is None:
            continue
        reuse = {}
        for size_rule,size in CAPITALS.items():
            capital = size if size_rule=="fixed_total" else size*entry["names"]
            if capital not in reuse:
                reuse[capital] = replay_book(entry,cov,path,capital)
            rows.extend({**entry,"size_rule":size_rule,"capital_cny":capital,**r} for r in reuse[capital])
    data = pd.DataFrame(rows)
    assert not data.duplicated(["signal","adv_band","cap_band","names","size_rule","rule"]).any()
    assert len(data)==sum(e["status"]=="evaluated" for e in all_books)*len(POLICIES)*len(CAPITALS)
    data.to_csv(HERE/(prefix+"_windows.csv.gz"),index=False,float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    summary = summarize(data)
    summary.to_csv(HERE/(prefix+"_summary.csv"),index=False)
    print(pd.DataFrame(all_books).status.value_counts().to_string())
    print(summary.query("size_rule=='fixed_total' and method=='marginal'")[
        ["adv_band","cap_band","names","windows","rms_bp","cost_saved_bp","net_gain_bp","daily_fills","alt_fills"]
    ].round(2).to_string(index=False))


if __name__=="__main__":
    run()
