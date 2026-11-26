"""Independently replay two frozen random-100 books and audit all 120 settings in their months."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S27 = HERE.parent / "20261125_cn_book_cases"
S28 = HERE.parent / "20261125_cn_mechanisms"
sys.path.insert(0, str(S27))
import etf_paths as etf
import stock_paths as stock

OUT = ROOT / "outputs" / HERE.name
UNIT = 30_000.0
N = 3_000_000.0
COLS = ["stock", "stock_funding", "linear_saved", "impact_saved", "etf", "etf_funding", "etf_linear", "etf_impact"]


def write(rows, name):
    pd.DataFrame(rows).to_csv(HERE / f"case_{name}.csv", index=False, float_format="%.9f", lineterminator="\n")


def weights(ids, n):
    return csr_matrix((np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
                      shape=(len(ids), n))


def equity(z, p, w, limit):
    """Vector implementation independent of the grid's Numba stock ledger."""
    n,T = z.close.shape
    days = z.dt-z.start+1
    q = np.zeros(n)
    mark = np.zeros(n)
    prev = np.zeros(n)
    opened = np.zeros(n,bool)
    retry = np.zeros(n,bool)
    ticks = np.full(n,-1)
    hist = np.zeros((n,T))
    plan = np.zeros((n,days))
    paid = np.zeros(n)
    linear = np.zeros(n)
    flags = np.zeros((n,T), dtype=np.int8)
    gross = np.zeros(n)
    fund = np.zeros(n)
    for t in range(T):
        close = z.close[:,t]
        quote = np.isfinite(close) & (t <= z.last)
        accrue = quote & (prev > 0)
        gross[accrue] += q[accrue] * (close[accrue]-prev[accrue]) * N
        fund[accrue] -= q[accrue] * prev[accrue] * N * .02 / 252
        prev[quote] = close[quote]
        ticks += quote
        expiry = t>=z.fix
        signal = quote & (expiry | np.isfinite(z.delta[:,t]))
        target = np.where(expiry,0.,z.delta[:,t])
        gap = target-q
        slot = (ticks+z.phase)%p==0
        due = (slot | retry) & opened & ~expiry
        edge = w & z.p.week[z.start+t] & (abs(gap)>z.width[:,t])
        forced = expiry | ~opened | due
        goal = np.where(forced,target,np.where(edge,np.clip(q,target-z.width[:,t],target+z.width[:,t]),q))
        unit = z.units[:,t]
        want = goal-q
        lots = np.maximum(np.sign(want)*np.floor(abs(want)*unit/100+.5),-np.floor(q*unit/100+1e-9))
        order = np.where(signal,np.where(expiry,want,lots*100/unit),0.)
        if t < days:
            plan[:,t] = np.where(signal,np.where(expiry,0.,(q+order)*z.mid[:,t]),mark)
        blocked = order * limit[:,t] > 0
        flags[:,t] = np.where(signal,np.select([expiry,~opened,retry,due,edge],[1,2,3,4,5],default=0),-1)
        retry[signal] = (due & blocked)[signal]
        fill = (order != 0) & ~blocked
        value = order[fill]*close[fill]*N
        root = np.sqrt(abs(value)/z.adv[fill,t]+1e-10)
        lin = abs(value)*np.where(value>0,.0002,.0007)
        linear[fill] += lin
        paid[fill] += lin+abs(value)*.2*z.sd[fill,t]*root*np.minimum(1,root/np.sqrt(.001))
        q[fill] += order[fill]
        opened |= fill
        hist[:,t] = q
        mark[quote] = q[quote]*close[quote]
    np.testing.assert_allclose(q,0.,atol=1e-9,rtol=0)
    return SimpleNamespace(q=hist, plan=plan, gross=gross, funding=fund, paid=paid, linear=linear, flags=flags)


def one_event(z, dates, label, code, date, daily, cand, trend, item, p, w, ids, net_x):
    i, = np.flatnonzero(z.p.codes[z.valid] == code)
    assert i in ids
    t = dates.get_loc(date)
    prior = np.flatnonzero(np.isfinite(z.close[i,:t]))[-1]
    nxt = t + 1 + np.flatnonzero(np.isfinite(z.close[i,t+1:]))[0]
    base_px = z.strike[i,0]
    px = z.close[i,t]
    move = z.close[i,nxt] - px
    dd = daily.q[i,t]; cd = cand.q[i,t]
    u = z.units[i,t]
    fund = trend[(trend.date > dates[t]) & (trend.date <= dates[nxt])]
    f0 = trend.loc[trend.date==dates[t]].iloc[0]
    side = ["wait","expiry","open","retry","rotation","WW_edge"]
    flag = int(cand.flags[i,t])
    assert flag >= 0
    row = dict(case=item.case,month=z.m,book_number=item.book_number,event=label,
               period=p,ww=w,code=code,date=dates[t].date(),next_date=dates[nxt].date(),
               previous_quote=dates[prior].date(),previous_close_qfq=z.close[i,prior]*base_px,
               mid_qfq=z.mid[i,t]*base_px,known_move_1430=z.mid[i,t]/z.close[i,prior]-1,
               delta=z.delta[i,t],width=z.width[i,t],prior_delta=cand.q[i,t-1],
               phase=int(z.phase[i]),quote_number0=np.isfinite(z.close[i,:t+1]).sum()-1,
               weekend=bool(z.p.week[z.start+t]),decision=side[flag],limit=int(z.p.limit[z.ii[t],z.valid[i]]),
               daily_trade_shares=(dd-daily.q[i,t-1])*u,rule_trade_shares=(cd-cand.q[i,t-1])*u,
               daily_after_shares=dd*u,rule_after_shares=cd*u,share_difference=(cd-dd)*u,
               close_qfq=px*base_px,next_close_qfq=z.close[i,nxt]*base_px,next_return=move/px,
               stock_pnl_bp=(cd-dd)*move*N/UNIT,stock_pnl_full_booklife_bp=(cand.gross[i]-daily.gross[i])/UNIT,
               all_stock_interval_bp=net_x[t+1:nxt+1].sum()/UNIT, ETF_code=etf.CODE,
               ETF_signal_mid=f0.px_1430,ETF_close=f0.close,ETF_close_shares=f0.shares_post,
               ETF_order_shares=f0.order_shares,ETF_goal_cny=f0.target_cny,
               ETF_next_return=f0.next_adj_return,ETF_interval_bp=fund.gross_cny.sum()/UNIT)
    return row


def book_paths(z, df, item, featured, cache):
    b = int(item.book_number)-1
    ids = z.books["r100"]
    wts = weights(ids,len(z.valid))
    selected = ids[b]
    dates = z.p.dates[z.ii]
    lim = z.tape("limit")
    daily = equity(z,1,False,lim)
    daily_cash = wts @ (z.option*N + daily.gross + daily.funding - daily.paid)
    beta,tape = etf.old.fund_inputs(z,df)
    rows, trades = [], []
    dates_etf = dates[:len(tape)]
    money = np.zeros((len(ids),30,2,2,8))
    prev = stock.prior_prices(z)
    delta_px = np.where(np.isfinite(prev) & np.isfinite(z.close),z.close-prev,0.)
    band_examples = pd.read_csv(S28/"clock_band_examples.csv",dtype={"code":str})
    overlay_examples = pd.read_csv(S28/"etf_cases.csv",dtype={"nearest_largest_abs_stock_code":str})
    fond = overlay_examples.query("group=='r100' and case==@item.case").iloc[0]
    examples = [("stock",item.code,item.date),
                ("ETF_nearest",fond.nearest_largest_abs_stock_code,fond.nearest_etf_close)]
    if item.case == "gain":
        band = band_examples.query("group=='r100'").iloc[0]
        examples.append(("WW_edge",band.code,band.date))
    for period in range(1,31):
        for ww in (0,1):
            cand = daily if period==1 else equity(z,period,bool(ww),lim)
            linear = daily.linear - cand.linear
            costs = daily.paid - cand.paid
            cash = wts @ np.column_stack((cand.gross-daily.gross,cand.funding-daily.funding,linear,costs-linear))
            goals = wts @ ((daily.plan-cand.plan)*(beta*N)[:,None])
            np.maximum(goals,0.,out=goals)
            fund_values = etf.etf_path(goals,tape,dates_etf)
            gr,fin,fee,lin = fund_values.T
            slot = money[:,period-1,ww]
            slot[:,:,:4] = cash[:,None,:]
            slot[:,1,4:] = np.column_stack((gr,fin,lin,fee-lin))
            for on in (0,1):
                a = slot[b,on]
                net = a[:6].sum()-a[6:].sum()
                rows.append(dict(case=item.case,month=z.m,book_number=item.book_number,period=period,ww=ww,
                                 etf_on=on,daily_net_bp=daily_cash[b]/UNIT,candidate_net_bp=(daily_cash[b]+net)/UNIT,
                                 gain_bp=net/UNIT,**dict(zip((c+"_bp" for c in COLS),a/UNIT))))
            if period not in featured:
                continue
            detailed = etf.etf_path(goals[[b]],tape,dates_etf,details=True)
            anti = cand.q[selected,:-1]-daily.q[selected,:-1]
            x = np.r_[0.,(anti*delta_px[selected,1:]*N).sum(axis=0)]
            np.testing.assert_allclose(x.sum(),cash[b,0],atol=.002,rtol=0)
            for label,code,date in examples:
                if label == "ETF_nearest":
                    t = dates.get_loc(date)
                    quoted = np.flatnonzero(np.isfinite(z.mid[selected,t]) & np.isfinite(z.close[selected,t])
                                            & np.isfinite(z.close[selected,t+1]) & (t < z.fix[selected]))
                    impact = anti[:,t] * delta_px[selected,t+1]
                    best = quoted[np.argmax(abs(impact[quoted]))]
                    code = z.p.codes[z.valid[selected[best]]]
                trades.append(one_event(z,dates,label,code,date,daily,cand,detailed,item,period,ww,
                                        selected,x))
    np.savez(cache,daily=daily_cash,money=money)
    return rows,trades


def check_grid(month, src):
    with np.load(src) as test, np.load(OUT/f"{month}.npz") as ref:
        observed = test["money"]
        expected = np.concatenate((ref["money"],ref["etf_cost"]),axis=-1)
        assert observed.shape == expected.shape == (500,30,2,2,8)
        err = abs(observed-expected).max(axis=(0,1,2,3))
        np.testing.assert_allclose(observed,expected,atol=.002,rtol=0)
        np.testing.assert_allclose(test["daily"],ref["daily"],atol=.002,rtol=0)
        return dict(month=month,books=500,settings=120,max_daily_error_cny=abs(test["daily"]-ref["daily"]).max(),
                    **dict(zip((c+"_max_error_cny" for c in COLS),err)))


def windfall(panel, df, p, w):
    """First book of April 2024, chosen after locating the two largest calendar marks."""
    z=etf.cohorts.prepare(panel,202404)
    ids=z.books["r100"][0]
    limit=z.tape("limit")
    base=equity(z,1,False,limit)
    cand=equity(z,p,bool(w),limit)
    beta,tape=etf.old.fund_inputs(z,df)
    dates=z.p.dates[z.ii]
    goals=np.maximum(0.,((base.plan[ids]-cand.plan[ids])*(beta[ids]*N)[:,None]).sum(axis=0,keepdims=True))
    et=etf.etf_path(goals,tape,dates[:len(tape)],details=True)
    previous=stock.prior_prices(z)
    move=np.where(np.isfinite(previous) & np.isfinite(z.close),z.close-previous,0.)
    by_stock=(cand.q[ids,:-1]-base.q[ids,:-1])*move[ids,1:]*N
    x=np.r_[0.,by_stock.sum(axis=0)]
    item=SimpleNamespace(case="calendar_top",book_number=1)
    rows=[]
    for day in ("2024-09-27","2024-09-30"):
        t=dates.get_loc(day)
        known=np.isfinite(z.mid[ids,t]) & np.isfinite(z.close[ids,t]) & np.isfinite(z.close[ids,t+1])
        i=np.flatnonzero(known)[by_stock[known,t].argmin()]
        code=z.p.codes[z.valid[ids[i]]]
        event=one_event(z,dates,"worst_stock_next_interval",code,day,base,cand,et,item,p,w,ids,x)
        event["etf_next_close"]=et.loc[et.date==dates[t+1],"close"].item()
        event["stocks_up_on_shared_dates"]=((z.close[ids,t+1]>z.close[ids,t]) & known).sum()
        event["stocks_with_two_closes_and_mid"]=known.sum()
        rows.append(event)
    write(rows,"etf_windfall_book")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--period",type=int,nargs="+",default=[15])
    ap.add_argument("--check",action="store_true",help="compare cached independent runs with the grid")
    ap.add_argument("--windfall",type=int,metavar="PERIOD",help="audit the two largest ETF calendar marks, WW off")
    args=ap.parse_args()
    inputs=pd.read_csv(S27/"case_trades.csv",dtype={"code":str}).query("group=='r100'")
    temp=OUT/"independent_cases"
    temp.mkdir(exist_ok=True,parents=True)
    records,events=[],[]
    if args.check:
        write([check_grid(m,temp/f"{m}.npz") for m in inputs.month],"verification")
        return
    panel=etf.corrected_panel()
    df=etf.old.fund(etf.CODE)
    with threadpool_limits(limits=1,user_api="blas"):
        if args.windfall is not None:
            windfall(panel,df,args.windfall,0)
            return
        for item in inputs.itertuples():
            z=etf.cohorts.prepare(panel,item.month)
            a,b=book_paths(z,df,item,set(args.period)|{15},temp/f"{item.month}.npz")
            records.extend(a)
            events.extend(b)
            print(item.month,flush=True)
    write(records,"settings")
    write(events,"events")


if __name__=="__main__":
    main()
