"""Twenty trading sessions on one January 2026 Shenzhen seller book."""
from dataclasses import replace
from functools import lru_cache, partial
import hashlib
from threading import Lock

import numpy as np
import pandas as pd

from china_band import CAPITAL, COSTS, METHODS, Policy, plan
from china_portfolios.china_band_forward_source import BREAK, load
from china_forward_replay import DistributionAccount, event_schedule
from china_forward_source_panel import load as original
from china_market_data.china_forward_source_tape import marks
from china_preclose_pilot import intraday_window
from delta_bands import DATA
from size_execution import BP, FUNDS, account
from split_policy import HERE

KEY=["names","adv_band","cap_band"]
MINUTE_CACHE_LOCK=Lock()


@lru_cache(None)
def reader(code,last_trade=False):
    # The original minute reader temporarily selects a cache via a module global.
    with MINUTE_CACHE_LOCK:
        part=marks([code],last_trade)[code]
    return code,part.reset_index()


def share_id(held,ex):
    lots=np.rint(held/ex.units).astype("<i8")
    return hashlib.sha256(lots.tobytes()).hexdigest()[:20]


def forward_scenes(scenes,p,events):
    n=len(p.members)
    ids={s:j for j,s in enumerate(p.members+FUNDS)}
    result=[]
    for k,sc in enumerate(scenes,1):
        cash=np.zeros(n+2)
        for r in events.itertuples():
            if r.announcement<p.dates[k] and r.ex==p.dates[k+1] and r.symbol in ids:
                j=ids[r.symbol]
                cash[j]+=r.cash/p.raw_prices[0,j]
        # Includes the tomorrow cash right in stock total return exactly once.
        # The call holder has no dividend right. The actual cash ledger already
        # settled today's payments and interest before providing signal_cash.
        px=sc.second_prices-cash
        assert np.isfinite(px).all() and np.min(px)>0
        result.append(replace(sc,known_cash_per_unit=None,option_value=p.option_value(px[:,:n],k+1)))
    return result


def journal(p,ex,taxes,states,orders,acct,ledger,rule,log):
    n=len(p.members);dates=p.dates
    spread=np.r_[np.full(n,.0004),np.full(len(ex.units)-n,.00005)]
    result=[]
    marks_at=[p.option_value(row[:n],k) for k,row in enumerate(p.prices)]
    start_wealth=states[0][1]+states[0][0]@p.prices[0]-marks_at[0]
    assert abs(start_wealth)<1e-12
    expected_payments={}
    outstanding=0.
    for k,((desired,fill),cashrow) in enumerate(zip(orders,ledger.journal),1):
        before,old_cash=states[k-1];after,cash=states[k]
        spot=p.preclose_prices[k];adv=p.adv[k-1]
        cap=np.where(p.preclose_tradable[k],.01*adv/(CAPITAL*spot),0.)
        submitted=plan(ex,desired,before,cap)
        blocked=((submitted>0)&~p.buy[k])|((submitted<0)&~p.sell[k])
        np.testing.assert_allclose(fill,np.where(blocked,0.,submitted),atol=1e-14,rtol=0)
        assert not before[n:].any() and not fill[n:].any()
        earned=before@p.cash_dividends[k]
        for asset,pay,amount in ledger.schedule.get(dates[k],()):
            expected_payments[pay]=expected_payments.get(pay,0.)+before[asset]*amount
        paid=sum(expected_payments.pop(d) for d in list(expected_payments) if d<=dates[k])
        outstanding+=earned-paid
        np.testing.assert_allclose([earned,paid,outstanding],
            [cashrow["earned"],cashrow["paid"],cashrow["receivable"]],rtol=0,atol=5e-14)
        v=fill*p.prices[k]
        fees=dict(commission=abs(v)@ex.rate+ex.extra(fill[None,:],p.prices[k:k+1],k)[0,0],
                  spread=abs(v)@spread,impact=(abs(v)*.2*p.sigma*np.sqrt(abs(v)*CAPITAL/adv)).sum(),
                  stamp_tax=taxes[k]*np.maximum(-v[:n],0).sum(),funding=cashrow["interest"])
        gross=before@(p.prices[k]-p.prices[k-1])+cashrow["earned"]
        seller_gross=gross+marks_at[k-1]-marks_at[k]
        wealth=cash+cashrow["receivable"]+after@p.prices[k]-marks_at[k]
        np.testing.assert_allclose(wealth-start_wealth,seller_gross-sum(fees.values()),atol=5e-14,rtol=0)
        np.testing.assert_allclose(cash,old_cash+cashrow["paid"]-v.sum()-sum(fees.values()),atol=5e-14,rtol=0)
        rec=log[k-1] if log else dict(gate="off",outside=0)
        result.append(dict(k=k,date=str(dates[k].date()),method=rule,gate=rec["gate"],outside=rec["outside"],
            gate_excess_bp=rec.get("proposal_excess_bp",np.nan),fallback_excess_bp=rec.get("fallback_excess_bp",np.nan),
            opening_wealth_bp=start_wealth*BP,wealth_bp=wealth*BP,net_change_bp=(wealth-start_wealth)*BP,
            starting_cash_bp=old_cash*BP,ending_cash_bp=cash*BP,receivable_bp=cashrow["receivable"]*BP,
            cash_paid_bp=cashrow["paid"]*BP,stock_gross_bp=gross*BP,short_option_gain_bp=(marks_at[k-1]-marks_at[k])*BP,
            total_fees_bp=sum(fees.values())*BP,stock_mv_bp=(after@p.prices[k])*BP,call_liability_bp=marks_at[k]*BP,
            starting_lots_hash=share_id(before,ex),ending_lots_hash=share_id(after,ex),
            submitted_lots_hash=share_id(submitted,ex),
            submitted=int(np.count_nonzero(submitted)),rejected=int(np.count_nonzero(blocked)),
            tickets=ex.tickets(fill,k),capacity_limited=int((np.floor(cap/ex.units)<np.floor(abs(desired)/ex.units+.5)).sum()),
            **{c+"_bp":x*BP for c,x in fees.items()}))
        start_wealth=wealth
    np.testing.assert_allclose(acct["net"],start_wealth,atol=1e-13,rtol=0)
    frame=pd.DataFrame(result)
    np.testing.assert_allclose(frame[[c+"_bp" for c in COSTS]].sum(),[acct[c]*BP for c in COSTS],atol=1e-9,rtol=0)
    assert acct["fills"]==frame.tickets.sum() and acct["rejected"]==frame.rejected.sum()
    return result


def evaluate(e,cov,p,scenes,next_signal,ex,taxes,*,source,methods=METHODS,policy_class=Policy):
    events=source["events"]
    plan_cash=event_schedule(p,events)
    conditioned=forward_scenes(scenes,p,events)
    results=[]
    n=len(p.members)
    assert p.expiry_days==30 and p.weights is None and p.strike==1.
    daily_account = None
    for rule in ("daily",*methods):
        dist=DistributionAccount(p.dates,plan_cash)
        states,orders=[],[]
        choose=None
        if rule!="daily":
            assert daily_account is not None
            choose=policy_class(rule,daily_account.states,conditioned,ex,np.full(n,1./n))
        acct=account(p,CAPITAL,1,np.zeros((2,n)),"lag_limits_long",joint_policy=choose,
                     execution=ex,sell_tax=taxes,distribution_account=dist,state_history=states,audit=orders)
        if rule=="daily":
            daily_account=dist
        rows=journal(p,ex,taxes,states,orders,acct,dist,rule,choose.log if choose else [])
        results.extend(rows)
    return pd.DataFrame(results)


def source_check(p,src):
    ds=p.dates[11:]; n=len(p.members);assets=p.members+FUNDS
    names=src["raw_close"].columns
    assert list(names)==assets
    timings={key:np.zeros((10,n+2),int) for key in ["active_1430","restored","age","unavailable"]}
    for j,code in enumerate(assets):
        b=reader(code)[1].set_index("timestamp")
        close=b.close.reindex(ds+pd.Timedelta(hours=15)).to_numpy()
        ref=src["raw_close"].loc[ds,code].to_numpy()
        np.testing.assert_allclose(close,ref,rtol=0,atol=.0005 if code in FUNDS else .005)
        t=ds+pd.Timedelta(hours=14,minutes=30)
        active=b.volume.reindex(t).gt(0).to_numpy()
        timings["active_1430"][:,j]=active
        actual=b.close.reindex(t).to_numpy()
        if (~active).any() and j<n:
            recent=reader(code,True)[1].copy()
            recent=recent.set_index(recent.timestamp.dt.normalize())
            for k in np.flatnonzero(~active):
                if ds[k] not in recent.index:
                    continue
                row=recent.loc[ds[k]]
                assert row.volume>0
                age=(t[k]-row.timestamp).total_seconds()/60
                assert 0<age<=30
                timings["restored"][k,j]=1
                timings["age"][k,j]=age
                actual[k]=row.close
        available=active|timings["restored"][:,j].astype(bool)
        timings["unavailable"][:,j]=~available
        np.testing.assert_array_equal(available,p.preclose_tradable[11:,j])
        np.testing.assert_allclose(actual,p.preclose_prices[11:,j]*p.raw_prices[0,j],rtol=0,atol=1e-10)
    return dict(new_sessions=10,new_stock_close_matched=10*n,new_etf_close_matched=20,
                stock_active_1430=int(timings["active_1430"][:,:n].sum()),
                stock_restored=int(timings["restored"][:,:n].sum()),stock_unavailable=int(timings["unavailable"][:,:n].sum()),
                max_age=int(timings["age"][:,:n].max()),etf_active_1430=int(timings["active_1430"][:,n:].sum()),
                new_halt_cells=int(src["known_halts"].loc[ds].to_numpy().sum()),
                new_nontrading_buy_directions=int((~src["buy"].loc[ds]).to_numpy().sum()),
                new_nontrading_sell_directions=int((~src["sell"].loc[ds]).to_numpy().sum()),
                different_reference_tick_error_cny=src["new_reference_error"],
                new_stock_cash_events=int(src["events"].ex.gt(BREAK).sum()))


def segments(tape):
    sums=[]
    for ids,g in tape.groupby(KEY+["horizon","method"]):
        g=g.sort_values("k").set_index("k")
        names,adv,cap,h,m=ids
        for a,b,period in [(1,10,"standalone10")] if h==10 else [(1,10,"first10"),(11,20,"last10"),(1,20,"full20")]:
            f=g.loc[a:b]
            record=dict(zip(KEY+["horizon","method"],ids))|dict(period=period,start=str(pd.Timestamp("2026-01-05").date()) if a==1 else str(BREAK.date()),
                end=f.date.iloc[-1],opening_loss_bp=-f.opening_wealth_bp.iloc[0],ending_loss_bp=-f.wealth_bp.iloc[-1],
                loss_change_bp=-f.net_change_bp.sum(),net_pnl_bp=f.net_change_bp.sum(),
                ending_inventory_hash=f.ending_lots_hash.iloc[-1],opening_inventory_hash=f.starting_lots_hash.iloc[0],
                opening_cash_bp=f.starting_cash_bp.iloc[0],ending_cash_bp=f.ending_cash_bp.iloc[-1],ending_receivable_bp=f.receivable_bp.iloc[-1])
            for c in ["stock_gross_bp","short_option_gain_bp","total_fees_bp","tickets","rejected","submitted","capacity_limited","cash_paid_bp",*[c+"_bp" for c in COSTS]]:
                record[c]=f[c].sum()
            record.update(gate_pass=int(f.gate.eq("pass").sum()),gate_veto=int(f.gate.eq("veto").sum()))
            sums.append(record)
    s=pd.DataFrame(sums)
    keys=KEY+["horizon","period"]
    cols=["net_pnl_bp","stock_gross_bp","total_fees_bp","tickets",*[c+"_bp" for c in COSTS]]
    ref=s[s.method.eq("daily")][keys+cols].rename(columns={c:"daily_"+c for c in cols})
    s=s.merge(ref,on=keys,validate="many_to_one")
    s["net_gain_bp"]=s.net_pnl_bp-s.daily_net_pnl_bp
    s["holding_gain_bp"]=s.stock_gross_bp-s.daily_stock_gross_bp
    s["cost_saved_bp"]=s.daily_total_fees_bp-s.total_fees_bp
    s["tickets_saved"]=s.daily_tickets-s.tickets
    for c in COSTS:
        s[c+"_saved_bp"]=s["daily_"+c+"_bp"]-s[c+"_bp"]
    np.testing.assert_allclose(s.net_gain_bp,s.holding_gain_bp+s.cost_saved_bp,atol=1e-8,rtol=0)
    for _,g in s[s.horizon.eq(20)].groupby(KEY+["method"]):
        t=g.set_index("period")
        for c in cols+["cost_saved_bp","holding_gain_bp","net_gain_bp"]:
            np.testing.assert_allclose(t.loc["full20",c],t.loc[["first10","last10"],c].sum(),atol=1e-8,rtol=0)
        assert t.loc["first10","ending_inventory_hash"]==t.loc["last10","opening_inventory_hash"]
        assert t.loc["first10","ending_cash_bp"]==t.loc["last10","opening_cash_bp"]
    return s


def main():
    previous=pd.read_csv(HERE/"china_forward_replay_2026.csv").set_index(KEY)
    tapes=[];coverage=[]
    for key,r in previous.iterrows():
        n,a,h=key
        for T in (10,20):
            if T==10:
                e,cov,p,src=original(a,h,n,carry_halts=True)
            else:
                e,cov,p,src=load(a,h,n)
            frame=intraday_window(e,cov,p,src|dict(minute_reader=reader),True,partial(evaluate,source=src))
            for col,z in dict(zip(KEY,key)).items():frame[col]=z
            frame["horizon"]=T
            tapes.append(frame)
            if T==10:
                d=frame.loc[frame.method.eq("daily")]
                np.testing.assert_allclose(-d.net_change_bp.sum(),r.daily_loss_bp,atol=1e-8,rtol=0)
                assert d.tickets.sum()==r.daily_fills and d.rejected.sum()==r.daily_rejected
                mirror=frame
            else:
                for method in ("daily",*METHODS):
                    head=frame[frame.method.eq(method)].set_index("k").loc[:9]
                    exact=mirror[mirror.method.eq(method)].set_index("k").loc[:9]
                    np.testing.assert_array_equal(head.ending_lots_hash,exact.ending_lots_hash)
                    np.testing.assert_allclose(head.ending_cash_bp,exact.ending_cash_bp,atol=1e-9,rtol=0)
                coverage.append(dict(zip(KEY,key))|source_check(p,src))
        print("matched",key,flush=True)
    tape=pd.concat(tapes,ignore_index=True)
    assert len(tape)==8*6*(10+20) and not tape.duplicated(KEY+["horizon","method","k"]).any()
    out=segments(tape)
    out.to_csv(DATA/"china_band_forward_segments.csv",index=False)
    tape.to_csv(DATA/"china_band_forward_tape.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(coverage).to_csv(DATA/"china_band_forward_coverage.csv",index=False)


if __name__=="__main__":
    main()
