"""Explain a selected grid point using the actual 77,000 books and their stock and ETF fills."""

import argparse

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

from cases import etf, stock, OUT, ROOT, UNIT, N, weights, write


@njit(cache=True, parallel=True)
def fund_intervals(target, tape):
    books, days = target.shape
    moves = np.zeros((books,days))
    value = np.zeros((books,days))
    for b in prange(books):
        detail=np.zeros((days,3))
        etf.old.fund_path(target[b],tape,1.,1,detail)
        moves[b] = detail[:,0]
        value[b] = -detail[:,1] * 252 / .02  # this grid permits only long ETF positions
    return moves, value


def possible(tape):
    flags = np.zeros(len(tape),bool)
    eligible = False
    for i, (_,_,mid,_,_,_,volume,week,can) in enumerate(tape):
        flags[i] = eligible
        if volume>0 and can and np.isfinite(mid):
            eligible = bool(week)
    return flags


def calendar_rows(frame, quote):
    rows=[]
    for scope, sample, books in (("full",frame,77000),("issue2024",frame[frame.month//100==2024],6000)):
        totals=sample.groupby("date").sum(numeric_only=True)
        for sign, subset in (("top",totals.nlargest(12,"etf_cny")),("bottom",totals.nsmallest(5,"etf_cny"))):
            for dt,r in subset.iterrows():
                q=quote.loc[dt]
                prior=quote.iloc[quote.index.get_loc(dt)-1]
                rows.append(dict(sample=scope,rank_direction=sign,date=dt.date(),previous=prior.name.date(),
                                 contributing_books=int(r.active),avg_prior_value_per_active_book_cny=r.value/r.active,
                                 all_live_stock_bp_per_book=r.x_all/UNIT/books,
                                 active_stock_bp_per_book=r.x_held/UNIT/books,etf_bp_per_book=r.etf_cny/UNIT/books,
                                 active_stock_bp_per_active_book=r.x_held/UNIT/r.active,
                                 etf_bp_per_active_book=r.etf_cny/UNIT/r.active,
                                 etf_prior_raw=prior.raw,etf_raw=q.raw,prior_reference=q.prev,
                                 split=q.split,adj_return=q.r,prior_sina_close=prior.sina_close,sina_close=q.sina_close,
                                 volume=q.volume,low=q.low,high=q.high))
    return rows


def print_sizes(orders, df):
    """Post-hoc size check on the closures around the two largest ETF cash contributions."""
    dates=pd.to_datetime(["2024-09-27","2024-09-30","2024-10-08"])
    path=ROOT/"data/cn_etf_1430_close/159915_hf.parquet"
    bars=pd.read_parquet(path,filters=[("timestamp",">=",dates.min()),("timestamp","<",dates.max()+pd.Timedelta(days=1))])
    out=[]
    for day in dates:
        matched=bars[bars.timestamp==day+pd.Timedelta(hours=15)]
        assert len(matched)==1
        bar=matched.iloc[0]
        price=df.loc[day,"raw"]
        assert abs(bar.close-price)<1e-6
        all_orders=np.concatenate(orders[day])
        buys=all_orders[all_orders>0.01]
        sells=all_orders[all_orders<-.01]
        out.append(dict(date=day.date(),raw_close=price,observed_last_minute_price=bar.close,
                        observed_last_minute_shares=bar.volume,observed_last_minute_turnover_cny=bar.turnover,
                        order_books=len(buys)+len(sells),buys=len(buys),sells=len(sells),
                        mean_buy_shares=buys.mean() if len(buys) else 0,
                        median_buy_shares=np.median(buys) if len(buys) else 0,
                        p90_buy_shares=np.percentile(buys,90) if len(buys) else 0,
                        buys_larger_than_last_minute=(buys>bar.volume).sum(),
                        mean_sell_shares=-sells.mean() if len(sells) else 0,
                        sells_larger_than_last_minute=(-sells>bar.volume).sum()))
    return out


def lower(values, order=None):
    k, remainder = divmod(len(values), 20)
    if order is None:
        order = np.argsort(values,kind="stable")
    return (values[order[:k]].sum() + remainder/20*values[order[k]])/(k+remainder/20)


def top_share(values):
    pos=np.sort(values[values>0])
    return pos[-5:].sum()/pos.sum() if len(pos) else np.nan


def holding_cash(sides, over, x, y, held, dates, cash, etf_fees):
    """Partition paired cash by the ETF inventory entering each price interval, in bp/book."""
    rally = dates.isin(pd.to_datetime(["2024-09-30", "2024-10-08"]))
    amounts = []
    for label, mask in (("etf_held_two_rallies", held & rally), ("etf_held_other", held & ~rally)):
        gross_over = over[mask].sum()
        amounts.append((label, gross_over, x[mask].sum()-gross_over, y[mask].sum(), 0., 0.))
    rows = pd.DataFrame(amounts, columns=["interval","stock_over","stock_under","etf","fees_saved","funding"])
    rows.iloc[:,1:] = rows.iloc[:,1:] / (len(sides)*UNIT)
    # sides covers the entire stock ledger, including any liquidation after ETF expiry.
    row0 = sides.mean(axis=0)-rows[["stock_over","stock_under"]].sum().to_numpy()
    rows.loc[len(rows)] = ["etf_flat", *row0, 0., 0., 0.]
    rows.loc[len(rows)] = ["costs_and_funding", 0., 0., 0.,
                           (cash[:,2]+cash[:,3]-etf_fees).mean(), (cash[:,1]+cash[:,5]).mean()]
    rows["net"] = rows.iloc[:,1:].sum(axis=1)
    np.testing.assert_allclose(rows.net.sum(), (cash.sum(axis=1)-etf_fees).mean(), atol=.002/UNIT, rtol=0)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("period",type=int)
    ap.add_argument("ww",type=int,choices=(0,1))
    ap.add_argument("etf_on",type=int,choices=(0,1))
    args=ap.parse_args()
    p,w,e=args.period,args.ww,args.etf_on
    assert 1 <= p <= 30
    panel=stock.load_panel()
    df=etf.old.fund(etf.CODE)
    set_num_threads(2)
    monthly,by_code,active,ledgers=[],np.zeros((len(panel.codes),2)),[],[]
    calendar,allocation,holding_rows=[],[],[]
    focus={day:[] for day in pd.to_datetime(["2024-09-27","2024-09-30","2024-10-08"])}
    for m in panel.starts:
        if m==201601:
            continue
        z=stock.cohorts.prepare(panel,m)
        ids=z.books["r100"]
        W=weights(ids,len(z.valid))
        spec=[(2,1,0),(0 if w else 3,p,2 if w else 0)]
        _,plan,trail=etf.old.stock_run(z,spec,details=True)
        prior=stock.prior_prices(z)
        change=np.where(np.isfinite(prior) & np.isfinite(z.close),z.close-prior,0)
        q=trail[:,1,:-1,0]-trail[:,0,:-1,0]
        pnl = q*change[:,1:]*N
        parts=np.column_stack((np.where(q>0,pnl,0).sum(axis=1),np.where(q<0,pnl,0).sum(axis=1)))
        freq=np.bincount(ids.ravel(),minlength=len(z.valid))/len(ids)
        by_code[z.valid] += parts*freq[:,None]/UNIT
        sides=W@parts/UNIT
        with np.load(OUT/f"{m}.npz") as grid:
            a=grid["money"][:,p-1,w,e,:]/UNIT
            fee=grid["etf_cost"][:,p-1,w,e].sum(axis=1)/UNIT
        np.testing.assert_allclose(sides.sum(axis=1),a[:,0],atol=.002/UNIT,rtol=0)
        gain=a.sum(axis=1)-fee
        ledgers.append(np.column_stack((gain,sides,a[:,4],a[:,1]+a[:,5],a[:,2]+a[:,3]-fee)))
        monthly.append(dict(month=m,over_bp=sides[:,0].mean(),under_bp=sides[:,1].mean(),
                            stock_bp=a[:,0].mean(),etf_bp=a[:,4].mean(),gain_bp=gain.mean()))
        if e:
            beta,tape=etf.old.fund_inputs(z,df)
            days=len(tape)
            target=W @ ((plan[:,0,:days]-plan[:,1,:days])*(beta*N)[:,None])
            y, value=fund_intervals(np.maximum(0.,target),tape)
            stay=value>0
            x=np.pad(W @ pnl[:,:days-1],((0,0),(1,0)))
            np.testing.assert_allclose(y.sum(axis=1)/UNIT,a[:,4],atol=.002/UNIT,rtol=0)
            np.testing.assert_allclose(y,value*tape[:,0],atol=.002,rtol=0)
            active.append(np.column_stack((x[stay],y[stay]))/UNIT)
            ok=possible(tape)
            assert not stay[:,~ok].any()
            dates=z.p.dates[z.ii[:days]]
            over=np.pad(W @ np.where(q[:,:days-1]>0,pnl[:,:days-1],0.), ((0,0),(1,0)))
            holding_rows.append(holding_cash(sides,over,x,y,stay,dates,a,fee))
            for dt, orders in focus.items():
                if dt in dates:
                    t=dates.get_loc(dt)
                    after=value[:,t+1] if t+1<days else np.zeros(len(ids))
                    orders.append((after-value[:,t]-y[:,t])/tape[t,1])
            calendar.append(pd.DataFrame(dict(month=m,date=dates,active=stay.sum(axis=0),value=value.sum(axis=0),
                                              etf_cny=y.sum(axis=0),x_held=np.where(stay,x,0).sum(axis=0),
                                              x_all=x.sum(axis=0))))
            with np.load(etf.OUT/f"{m}.npz") as f:
                r15=f["r100"]
            # For each ledger, spread its own realised total ETF yuan-days evenly over all eligible
            # weekend marks. The difference in price P&L is covariance with this cohort's returns.
            for label, gross, yuan_days in (("selected",y.sum(axis=1),value.sum(axis=1)),
                                           ("frozen15",r15[:,0],-r15[:,1]*252/.02)):
                constant=yuan_days/ok.sum()*tape[ok,0].sum()
                allocation.append(dict(month=m,rule=label,books=len(ids),opportunities_per_book=int(ok.sum()),
                                       avg_weekend_value_cny=yuan_days.mean()/ok.sum(),
                                       avg_weekend_pct=100*yuan_days.mean()/ok.sum()/(100*N),
                                       etf_gross_bp=gross.mean()/UNIT,constant_weekend_gross_bp=constant.mean()/UNIT,
                                       timing_size_difference_bp=(gross-constant).mean()/UNIT))
    mo=pd.DataFrame(monthly)
    assert len(mo)==154
    by_code /= len(mo)
    long=pd.DataFrame(dict(code=panel.codes,over_bp=by_code[:,0],under_bp=by_code[:,1],stock_bp=by_code.sum(axis=1)))
    all_books=np.concatenate(ledgers)
    low=all_books[np.argsort(all_books[:,0],kind="stable")[:3850]]
    row=dict(period=p,ww=w,etf_on=e,books=len(all_books),
             stock_bp=mo.stock_bp.mean(),over_bp=mo.over_bp.mean(),under_bp=mo.under_bp.mean(),
             positive_stock_months=(mo.stock_bp>0).sum(),positive_over_months=(mo.over_bp>0).sum(),
             positive_under_months=(mo.under_bp>0).sum(),stock_top5_codes_share=top_share(long.stock_bp),
             stock_top5_months_share=top_share(mo.stock_bp),positive_codes=(long.stock_bp>0).sum(),
             tail_gain_bp=low[:,0].mean(),tail_over_bp=low[:,1].mean(),tail_under_bp=low[:,2].mean(),
             tail_etf_bp=low[:,3].mean(),tail_funding_bp=low[:,4].mean(),tail_net_savings_bp=low[:,5].mean(),
             negative_over_tail_books=(low[:,1]<0).sum(),negative_under_tail_books=(low[:,2]<0).sum())
    np.testing.assert_allclose(long.stock_bp.sum(),row["stock_bp"],atol=.002/UNIT,rtol=0)
    np.testing.assert_allclose(low[:,1:].sum(axis=1),low[:,0],atol=.002/UNIT,rtol=0)
    if e and sum(len(b) for b in active):
        x,y=np.concatenate(active).T
        combined=x+y
        ix=np.argsort(x,kind="stable")
        row.update(active_book_days=len(x),stock_etf_corr=np.corrcoef(x,y)[0,1],stock_sd_bp=x.std(),
                   stock_etf_sd_bp=combined.std(),sd_ratio=combined.std()/x.std(),
                   stock_es_day_bp=lower(x,ix),stock_etf_es_day_bp=lower(combined),
                   etf_mean_on_stock_bottom5_day_bp=lower(y,ix),stock_neg_observations=(x<0).sum(),
                   joint_loss_observations=((x<0)&(y<0)).sum(),etf_negative_on_stock_loss_share=(y[x<0]<0).mean())
        cal=pd.concat(calendar)
        np.testing.assert_allclose(cal.etf_cny.sum()/UNIT/77000,mo.etf_bp.mean(),atol=.002/UNIT,rtol=0)
        write(calendar_rows(cal,df),"etf_calendar")
        write(allocation,"etf_exposure_months")
        write(print_sizes(focus,df),"etf_closes")
        bridge=pd.concat(holding_rows).groupby("interval",sort=False).mean().reset_index()
        write(bridge.assign(period=p,ww=w,etf_on=e),"holding_cash")
        row["etf_sd_bp"]=y.std()
        row["etf_sd_over_stock_sd"]=y.std()/x.std()
    else:
        row["active_book_days"]=0
    write([row],"mechanism")
    write(mo.assign(period=p,ww=w,etf_on=e),"mechanism_months")
    write(long.assign(period=p,ww=w,etf_on=e),"mechanism_codes")
    print(pd.Series(row).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
