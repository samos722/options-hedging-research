"""Does a stock's absolute correlation to the other 99 names predict its next score or hedge gain?"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_book_cases"))
import stock_paths as sp
from check_picks import FIXED, ORIGINAL
from industrial import rank_ic
from rules import correlation_ranks

UNIT = 100 * sp.N / 10000
AFFECTED = set(json.loads((HERE.parent / "20261125_cn_factor_fix/affected_months.json").read_text()))
SUBSET = ("low_corr", "code_spread", "random_expected")
CASE_BOOKS = {202202: 212, 202011: 314}  # 27, large, the two reported winner/loser books (zero-based).


def score(centered, ids):
    r = centered[ids]
    others = r.sum(axis=1, keepdims=True) - r
    numerator = np.einsum("bnt,bnt->bn", r, others)
    divisor = np.sqrt(np.einsum("bnt,bnt->bn", r, r) * np.einsum("bnt,bnt->bn", others, others))
    return np.divide(abs(numerator), divisor, out=np.zeros_like(numerator), where=divisor>0), divisor>0


def cash(z, ids, chosen, spread):
    q, charges = sp.standard(z)
    parts = sp.attribution(z, q, charges, sp.prior_prices(z))
    slow_idx, fast_idx = sp.PATHS.index("week05"), sp.PATHS.index("wedfri05")
    slow = parts[ids, slow_idx, :5]
    advantage = parts[ids, fast_idx, :5] - slow
    cases = (slow.sum(axis=1) + (advantage * chosen[:,:,None]).sum(axis=1),
             slow.sum(axis=1) + (advantage * spread[:,:,None]).sum(axis=1),
             slow.sum(axis=1) + advantage.sum(axis=1)/2)
    folder = FIXED if z.m in AFFECTED else ORIGINAL
    with np.load(folder / "books_final" / f"{z.m}.npz") as f:
        labels = list(f["names"])
        values = f["large"]
        base = values[:,labels.index("daily")]
        worst = 0.
        for tag, part in zip(("wed_week_50_low", "wed_week_50_spread"), cases[:2]):
            rule = values[:, labels.index(tag)]
            delta = np.column_stack((rule[:,0]-base[:,0],base[:,1]-rule[:,1],base[:,2]-rule[:,2]))
            test = np.column_stack((part.sum(axis=1),part[:,3:].sum(axis=1),part[:,3]))
            worst = max(worst, np.max(abs(test-delta)))
            np.testing.assert_allclose(test, delta, atol=.002, rtol=0)
    return cases, advantage, worst


def calc_month(z):
    ids = z.books["large"]
    pre, pre_defined = score(z.hist, ids)
    order = np.argsort(np.argsort(pre, axis=1, kind="stable"), axis=1)
    chosen = order < 50
    np.testing.assert_array_equal(chosen, correlation_ranks(z.hist,ids)[1] < 50)
    spread = np.argsort(np.argsort(ids,axis=1),axis=1) % 2 == 1
    assert (chosen.sum(axis=1)==50).all() and (spread.sum(axis=1)==50).all()
    future_slice=slice(z.rid+1,z.rid+61)
    history = z.p.ret[future_slice, z.valid].T.copy()
    assert history.shape[1]==60 and z.p.ret_dates[future_slice].equals(z.p.dates[z.ii[1:61]])
    history -= history.mean(axis=1,keepdims=True)
    future, defined = score(history, ids)
    low_future, rest_future = future[chosen].reshape(-1,50).mean(axis=1), future[~chosen].reshape(-1,50).mean(axis=1)
    pair, adv, check = cash(z, ids, chosen, spread)
    ic = rank_ic(pre,future)
    # Finite-price sensitivity uses the same 99-name reference for every name; it filters the name
    # whose persistence is counted. Requiring all 100 to quote on every day would change the books.
    complete = np.isfinite(z.close[:,1:61]).all(axis=1)[ids]
    good = complete & pre_defined & defined
    sensitivity = rank_ic(np.where(good,pre,np.nan),np.where(good,future,np.nan))
    marginal_net = adv.sum(axis=2)
    result = dict(month=z.m,books=len(ids),names_in_each=ids.shape[1],
                  prior_start=z.p.ret_dates[z.rid-60].date(),prior_end=z.p.ret_dates[z.rid-1].date(),
                  future_start=z.p.ret_dates[z.rid+1].date(),future_end=z.p.ret_dates[z.rid+60].date(),
                  prior_low_score=pre[chosen].mean(),prior_rest_score=pre[~chosen].mean(),
                  future_low_score=low_future.mean(),future_rest_score=rest_future.mean(),
                  future_low_minus_rest=(low_future-rest_future).mean(),
                  future_low_below_rest_share=(low_future<rest_future).mean(),
                  future_group_overlap=np.mean(chosen & (np.argsort(np.argsort(future,axis=1,kind="stable"),axis=1)<50)) * 2,
                  forward_ic=ic.mean(), complete_name_ic=np.nanmean(sensitivity),
                  complete_frac=complete.mean(),zero_pre=int((~pre_defined).sum()),zero_post=int((~defined).sum()),
                  rank_vs_extra_check_net_ic=rank_ic(pre, marginal_net).mean(),max_check_cny=check)
    for name, x in zip([*SUBSET,"low_minus_random","low_minus_spread"], [*pair,pair[0]-pair[2],pair[0]-pair[1]]):
        over, under, financing, linear, impact = x.mean(axis=0)/UNIT
        result.update({f"{name}_{measure}_bp":value for measure,value in [
            ("net",over+under+financing+linear+impact),("stock",over+under),("funding",financing),
            ("saved",linear+impact),("linear_saved",linear),("impact_saved",impact)]})
    examples=[]
    if z.m in CASE_BOOKS:
        b=CASE_BOOKS[z.m]
        selected=np.flatnonzero(chosen[b])
        rows=selected[[marginal_net[b,selected].argmin(),marginal_net[b,selected].argmax()]]
        for j in rows:
            stock=z.p.codes[z.valid[ids[b,j]]]
            rel=adv[b,j]
            examples.append(dict(month=z.m,book_number=b+1,code=stock,prior_score=pre[b,j],prior_rank=int(order[b,j])+1,
                                 future_score=future[b,j],extra_check_net_cny=rel.sum(),extra_check_cost_saved_cny=rel[3:].sum(),
                                 extra_check_price_cny=rel[:2].sum(),extra_check_funding_cny=rel[2]))
    return result,examples


def summarize(data):
    # The same 5,000 circular 12-calendar-month draws as industrial.summarize, retaining the Jan 2016 gap.
    index = pd.PeriodIndex(data.month.astype(str), freq="M")
    calendar = data.set_index(index).reindex(pd.period_range(index.min(), index.max(), freq="M"))
    n = len(calendar)
    starts = np.random.default_rng(28137).integers(n, size=(5000, (n+11)//12, 1))
    samples = ((starts+np.arange(12))%n).reshape(5000,-1)[:,:n]
    stats=[]
    for name in ["prior_low_score","prior_rest_score","future_low_score","future_rest_score","future_low_minus_rest",
                 "future_low_below_rest_share","future_group_overlap","forward_ic","complete_name_ic","complete_frac",
                 "rank_vs_extra_check_net_ic",*[s for s in data.columns if s.endswith("_bp")]]:
        block=data[name]
        bounds=np.quantile(np.nanmean(calendar[name].to_numpy()[samples],axis=1),[.025,.975])
        stats.append(dict(metric=name,monthly_mean=block.mean(),median=block.median(),min_month=block.min(),
                          p05_month=block.quantile(.05),p95_month=block.quantile(.95),max_month=block.max(),
                          positive_months=int((block>0).sum()),negative_months=int((block<0).sum()),
                          block12_p025=bounds[0],block12_p975=bounds[1]))
    return pd.DataFrame(stats)


def main():
    set_num_threads(3)
    rows,examples=[],[]
    panel=sp.load_panel()
    with threadpool_limits(limits=1,user_api="blas"):
        for m in panel.starts:
            if m==201601: continue
            row,case=calc_month(sp.cohorts.prepare(panel,m))
            rows.append(row)
            examples.extend(case)
    data=pd.DataFrame(rows)
    assert len(data)==154 and data.books.sum()==77000 and len(examples)==4
    for frame,path in [(data,"pairwise_months.csv"),(summarize(data),"pairwise_summary.csv"),
                       (pd.DataFrame(examples),"pairwise_books.csv")]:
        frame.to_csv(HERE/path,index=False,float_format="%.9f",lineterminator="\n")


if __name__=="__main__":
    main()
