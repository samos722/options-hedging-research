"""Economically adjusted model call and whole-lot hedges on the 31 excluded Shenzhen books."""
from dataclasses import replace
from decimal import Decimal, ROUND_FLOOR
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd

from china_action_audit import sources, verify
from china_historical import inputs
from china_split_terms import CAPITAL, DatedLots, check_contract
from china_market_data.china_split_universe_sources import events, snapshot_terms
from conditional_tail_policy import RATE, Selector, scenarios, top_mean
from order_walkforward import resamples
from size_execution import FUNDS, compare, matched_groups, prepared_books
from split_policy import HERE

TARGET = "adv_band=='low' and cap_band=='small' and names==100"


def award(shares,rate,upper):
    exact=Decimal(int(shares))*Decimal(str(rate))
    whole=int(exact.to_integral_value(rounding=ROUND_FLOOR))
    return whole + int(upper and exact!=whole), float(exact)


def ledger(p,cov,rows,cashps,scale,announced,upper,reference=None):
    n=len(p.members)
    raw=p.raw_prices
    unit=raw[0]/CAPITAL
    hy=p.dates>=pd.Timestamp("2023-08-28")
    tax=np.where(hy,.0005,.001)
    lots=[DatedLots(p,a) for a in announced]
    held0=lots[0].initial(np.r_[p.delta(p.prices[0,:n],0),np.zeros(len(FUNDS))])
    shares=np.rint(held0/unit).astype(int)
    premium=p.option_value(p.prices[0,:n],0)
    cash=premium-shares@raw[0]/CAPITAL
    states=[(held0.copy(),cash)]
    fees=dict(commission=0.,spread=0.,impact=0.,funding=0.,stamp_tax=0.)
    totals=dict(fills=0,requested=0,clipped=0,rejected=0)
    selector=None
    if reference is not None:
        scene=[replace(s,sell_tax=np.r_[np.full(n,tax[k]),0.,0.],execution=lots[k+1],decision=k+1,
                first_rate=RATE*p.calendar_days[k],second_rate=RATE*p.calendar_days[k+1])
               for k,s in enumerate(scenarios(p))]
        selector=Selector(cov,CAPITAL,scene,reference,"paired_orders")
    gross=0.
    history=[]
    for k,day in enumerate(p.dates[1:],1):
        old=shares.copy()
        prior_cash=cash
        prev_held,_=states[-1]
        # Orders are decided in old economic units, converted to actual whole lots using only
        # the factor published at the previous close. Physical allocation is handled separately.
        spot=p.prices[k-1]
        delta=p.delta(spot[:n],k-1)
        cap=.01*p.adv[k-1]/(CAPITAL*spot)
        desired=np.r_[delta-prev_held[:n],-prev_held[n:]] if selector is None else selector(
            k,len(raw)-1,spot,prev_held,delta,cap,p.adv[k-1],prior_cash)
        desired[abs(desired)<1e-14]=0.
        rounded=lots[k].round_order(np.clip(desired,-cap,cap),prev_held,cap)
        ordered=np.rint(rounded*announced[k]/unit).astype(int)
        totals["requested"]+=np.count_nonzero(desired)
        totals["clipped"]+=np.count_nonzero(abs(desired-rounded)>1e-14)
        dated=rows[rows.day.eq(str(day.date()))]
        current=[]
        for r in dated.itertuples():
            j=p.members.index(r.asset)
            assert str(p.dates[k-1].date())==r.record and r.credit==r.listed==r.day
            assert r.known_on<=r.record
            assert shares[j]%100==0
            added,exact=award(shares[j],r.physical_ratio,upper)
            shares[j]+=added
            current.append((j,dict(asset=r.asset,day=r.day,record_shares=int(old[j]),exact_award=exact,
                                    credited=added,fractional=abs(exact-round(exact))>1e-9,
                                    effective_ratio=r.physical_ratio,known_ratio=r.prior_ratio,
                                    issuer_cash_cny=old[j]*cashps[k,j],requested=int(ordered[j]))))
        # By these specific notices all allocated shares have both settled and listed before the close.
        limited=np.maximum(ordered,-(shares//100)*100)
        blocked=(limited>0)&~p.buy[k] | (limited<0)&~p.sell[k]
        totals["rejected"]+=np.count_nonzero(blocked | (limited!=ordered))
        filled=np.where(blocked,0,limited)
        assert (filled%100==0).all() and (shares+filled>=0).all()
        # This dollar identity also covers allocation rounding at the ex date.
        price_gain=(shares@raw[k]-old@raw[k-1])/CAPITAL
        ideal=(old*unit/scale[k-1])@(p.prices[k]-p.prices[k-1])
        rounding=(shares-old*scale[k]/scale[k-1])@raw[k]/CAPITAL
        np.testing.assert_allclose(price_gain,ideal+rounding,atol=1e-13,rtol=0)
        accrued=old@cashps[k]/CAPITAL
        gross+=price_gain+accrued
        interest=max(-prior_cash,0.)*.03*p.calendar_days[k-1]/365
        fees["funding"]+=interest
        traded=filled*raw[k]/CAPITAL
        value=abs(traded)
        # Dated units cancel consistently for each physical fill, even when a last-minute
        # bulletin changed the conversion after the previous-close order decision.
        fill_units=filled*unit/announced[k]
        fill_mark=raw[k]*announced[k]/raw[0]
        charge=dict(commission=value@np.r_[np.full(n,.0001),.00005,.00005]+
                        lots[k].extra(fill_units[None,:],fill_mark[None,:],k)[0,0],
                    spread=value@np.r_[np.full(n,.0004),.00005,.00005],
                    impact=value@(.2*p.sigma*np.sqrt(value*CAPITAL/p.adv[k-1])),
                    stamp_tax=tax[k]*np.maximum(-traded[:n],0.).sum())
        totals["fills"]+=lots[k].tickets(fill_units,k)
        cash=prior_cash+accrued-interest-traded.sum()-sum(charge.values())
        for name,expense in charge.items():
            fees[name]+=expense
        shares+=filled
        for j,d in current:
            history.append(d|dict(filled=int(filled[j]),closing_shares=int(shares[j]),available_before_close=int(shares[j]-filled[j])))
        states.append((shares*unit/scale[k],cash))
        net=cash+shares@raw[k]/CAPITAL-p.option_value(p.prices[k,:n],k)
        np.testing.assert_allclose(net,gross+premium-p.option_value(p.prices[k,:n],k)-sum(fees.values()),atol=1e-12)
    return dict(net=net,gross=gross,exposure=shares*raw[-1]/CAPITAL,**fees,**totals), states,history


def old_windows():
    fields=["signal","terminal","phase","daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","D_bp","daily_fills","alt_fills"]
    main=pd.concat([pd.read_csv(HERE/f"china_universe_{yr}_windows.csv.gz") for yr in range(2018,2026)])
    prior=pd.read_csv(HERE/"china_action_audit_windows.csv")
    old=pd.concat([main.query(TARGET+" and method=='paired_orders'")[fields].assign(source="original137"),
                   prior.query(TARGET+" and method=='paired_orders'")[fields].assign(source="action_audit3")])
    assert len(old)==old.signal.nunique()==140
    return old


def main():
    evidence=pd.DataFrame([snapshot_terms(r) for r in events().itertuples()])
    source,quotes=sources(1)
    covrows,balances=[],[]
    old=old_windows()
    for year,group in evidence.groupby(evidence.signal.str[:4]):
        panels=inputs(int(year))
        coverage=pd.read_csv(HERE/f"china_universe_{year}_coverage.csv").query(TARGET)
        calibration=coverage[coverage.status.eq("complete")].head(1)
        fixed=coverage[coverage.signal.isin(group.signal)].copy()
        fixed=pd.concat([fixed,calibration])
        assert fixed.signal.is_unique
        def target(adv,caps,day):
            return (g for g in matched_groups(adv,caps,day) if g[:3]==("low","small",100))
        for phase,sub in fixed.groupby("phase"):
            for entry,cov,p in prepared_books(phase=phase,cash_inputs=True,group_builder=target,
                            fixed_signals=sorted(sub.signal),**panels):
                signal=entry["signal"]
                assert p is not None and str(p.dates[0].date())==signal
                selected=group[group.signal.eq(signal)]
                check,details,_,sched=verify(p,source,quotes)
                assert check["positive_sd"]==len(selected) and check["mismatch_cells"]==0
                assert check["etf_cash"]==check["delayed_ca"]==check["rights"]==check["other"]==0
                cashps=np.zeros_like(p.raw_prices)
                for k,j,paid,amount in sched:
                    assert paid==p.dates[k]
                    cashps[k,j]+=amount*p.raw_prices[0,j]
                scale=np.ones_like(cashps)
                for r in selected.itertuples():
                    j=p.members.index(r.asset)
                    ex=p.dates.get_loc(pd.Timestamp(r.day))
                    assert abs(cashps[ex,j]-r.cash)<1e-6
                    cashps[ex,j]=r.cash
                    scale[ex:,j]*=1+r.physical_ratio
                announced=scale.copy()
                for r in selected.itertuples():
                    if r.final_on>r.record:
                        ix=p.dates.get_loc(pd.Timestamp(r.day))
                        col=p.members.index(r.asset)
                        announced[ix,col]=scale[ix-1,col]*(1+r.prior_ratio)
                p.prices=p.raw_prices*scale/p.raw_prices[0]
                check_contract(p,scale)
                control=selected.empty
                # Exact share fractions can arise only in the one late-revised announcement.
                unknown=any((Decimal(str(x))*100)%1 for x in selected.physical_ratio)
                kinds=["floor","ceil"] if unknown else ["exact"]
                for first in kinds:
                    b,ref,checks=ledger(p,cov,selected,cashps,scale,announced,first=="ceil")
                    for second in kinds:
                        a,alt,vals=ledger(p,cov,selected,cashps,scale,announced,second=="ceil",ref)
                        np.testing.assert_array_equal(ref[0][0],alt[0][0])
                        assert ref[0][1]==alt[0][1]
                        pair=compare(b,a)
                        if control:
                            prior=old[old.signal.eq(signal)].iloc[0]
                            for f in ["daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","D_bp","daily_fills","alt_fills"]:
                                np.testing.assert_allclose(pair[f],prior[f],atol=1e-7,rtol=1e-10)
                            continue
                        status=("fractional_award" if unknown else
                            "reorganization_no_otc_discretion" if selected.scope.ne("ordinary_award").any() else "ordinary_exact")
                        row=dict(signal=signal,phase=phase,terminal=str(p.dates[-1].date()),source=status,
                                 daily_round=first,paired_round=second)
                        cum=dict(daily_total_charges_bp=sum(b[v] for v in ("commission","spread","funding","impact","stamp_tax"))*1e4,
                                 paired_total_charges_bp=sum(a[v] for v in ("commission","spread","funding","impact","stamp_tax"))*1e4)
                        covrows.append(row|pair|cum)
                        for book,events_in in [("daily",checks),("paired_orders",vals)]:
                            balances.extend(row|dict(method=book)|x for x in events_in)
                print(signal, "original control" if control else f"{len(selected)} events",flush=True)
    result=pd.DataFrame(covrows)
    details=pd.DataFrame(balances)
    assert result.signal.nunique()==31 and len(result)==34
    assert details.groupby(["asset","day"]).ngroups==56
    evidence.to_csv(HERE/"china_split_universe_sources.csv",index=False,float_format="%.12g")
    details.to_csv(HERE/"china_split_universe_allocations.csv",index=False,float_format="%.12g")
    result.to_csv(HERE/"china_split_universe_additions.csv",index=False,float_format="%.12g")
    summarize(old,result)


def summarize(old,new):
    exact=new[new.source.eq("ordinary_exact")]
    reorg=new[new.source.eq("reorganization_no_otc_discretion")]
    tail=new[new.source.eq("fractional_award")]
    assert [len(exact),len(reorg),len(tail)]==[29,1,4]
    frames=[("prior140",old),("ordinary169",pd.concat([old,exact])),("ordinary_plus_reorg170",pd.concat([old,exact,reorg]))]
    for r in tail.itertuples():
        code="daily_"+r.daily_round+"__pair_"+r.paired_round
        frames.append((code,pd.concat([old,exact,reorg,tail.loc[[r.Index]]])))
    rows=[]
    for label,f in frames:
        f=f.sort_values("signal").reset_index(drop=True)
        assert not f.signal.duplicated().any()
        for phase,g in [(-1,f),*list(f.groupby("phase"))]:
            daily=g.daily_loss_bp.to_numpy()
            alt=g.alt_loss_bp.to_numpy()
            gain=g.net_gain_bp.to_numpy()
            np.testing.assert_allclose(gain,daily-alt,atol=1e-7)
            np.testing.assert_allclose(gain,g.cost_saved_bp-g.D_bp,atol=1e-7)
            ix=resamples(len(g))
            a,b=top_mean(np.stack([daily,alt]))
            lo,hi=np.quantile(gain[ix].mean(axis=1),[.025,.975])
            elo,ehi=np.quantile(top_mean(alt[ix])-top_mean(daily[ix]),[.025,.975])
            rows.append(dict(sample=label,phase=phase,windows=len(g),tail_mass=.05*len(g),
                net_gain_bp=gain.mean(),cost_saved_bp=g.cost_saved_bp.mean(),holding_gain_bp=-g.D_bp.mean(),
                gain_lo=lo,gain_hi=hi,daily_es95_bp=a,paired_es95_bp=b,es_change_bp=b-a,es_lo=elo,es_hi=ehi,
                daily_worst_bp=daily.max(),paired_worst_bp=alt.max(),daily_worst_start=g.signal.iloc[daily.argmax()],
                paired_worst_start=g.signal.iloc[alt.argmax()],daily_tickets=g.daily_fills.mean(),paired_tickets=g.alt_fills.mean()))
    s=pd.DataFrame(rows)
    s.to_csv(HERE/"china_split_universe_summary.csv",index=False,float_format="%.12g")
    dates=pd.read_csv(HERE/"china_action_audit_market.csv").query("cohort!=2015")[["signal","phase","underlying_return_pct"]]
    labels=pd.concat([old[["signal","source"]],new[["signal","source"]].drop_duplicates()])
    cover=dates.merge(labels,on="signal",how="outer",validate="one_to_one",indicator=True)
    assert len(cover)==171 and cover._merge.eq("both").all()
    cover.drop(columns="_merge").sort_values("signal").to_csv(HERE/"china_split_universe_coverage.csv",index=False,float_format="%.10g")
    print(s[s.phase.eq(-1)][["sample","windows","net_gain_bp","es_change_bp","gain_lo","gain_hi","es_lo","es_hi"]].to_string(index=False))


if __name__=="__main__":
    with patch("us_option_pilot.connect",side_effect=RuntimeError("missing local audit source")):
        main()
