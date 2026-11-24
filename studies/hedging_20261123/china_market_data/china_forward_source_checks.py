"""Count real source coverage, without evaluating any strategy or observing P&L."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from china_market_data.china_forward_source import CACHE
from china_forward_source_panel import load
from china_market_data.china_forward_source_tape import marks, frozen
from size_execution import FUNDS
from split_policy import HERE

def check():
    invested=set()
    for adv in ['low','high']:
        for cap in ['small','large']:
            invested.update(frozen(adv,cap,100))
    all_assets=sorted(invested)+FUNDS
    bars=marks(all_assets)
    fallback=[a for a in invested if bars[a].loc['2026-01-06':'2026-01-19'].loc[lambda z:z.index.hour==14].volume.le(0).any()]
    fixes=marks(sorted(fallback),True)
    out=[]
    for adv in ['low','high']:
        for cap in ['small','large']:
            for n in (50,100):
                entry,cov,p,src=load(adv,cap,n,carry_halts=True)
                idx=p.dates;assets=p.members+FUNDS
                reference=src['panels'][6]
                cal=reference.index
                def panel(h,m,column):
                    stamps=cal+pd.Timedelta(hours=h,minutes=m)
                    return pd.DataFrame({a:bars[a][column].reindex(stamps).to_numpy() for a in assets},index=cal)
                pre=panel(14,30,'close'); vol=panel(14,30,'volume');auction=panel(15,0,'close')
                tick=pd.Series([.01]*n+[.001,.001],index=assets)
                verified=(auction-reference).abs().lt(tick/2)
                halts=src['known_halts']
                day_ok=verified.loc[idx]|halts
                direct=((vol.loc[idx[1:]]>0)&pre.loc[idx[1:]].gt(0)&~halts.loc[idx[1:]])
                restored=0;ages=[];unresolved=0
                for dat in idx[1:]:
                    for a in p.members:
                        if halts.loc[dat,a] or direct.loc[dat,a]:continue
                        rec=fixes.get(a)
                        if rec is None:unresolved+=1;continue
                        eligible=rec.loc[str(dat.date())] if dat.date() in rec.index.date else pd.DataFrame()
                        if len(eligible)==0:unresolved+=1;continue
                        r=eligible.iloc[-1];stamp=eligible.index[-1]
                        age=(dat+pd.Timedelta(hours=14,minutes=30)-stamp).total_seconds()/60
                        assert 0<=age<=30 and r.close>0 and r.volume>0
                        restored+=1;ages.append(age)
                # Same 120 trailing marks and 119 two-leg scenarios as the original historical builder.
                dates=cal[cal<=idx[0]][-120:]
                valid=(verified.loc[dates[:-1]]&pre.loc[dates[:-1]].gt(0)).all(axis=1)
                assert np.isfinite(p.history_returns).all() and p.history_returns.shape==(120,len(assets))
                stocks_unverified=int((~day_ok[p.members]).sum().sum())
                status=('unverified_daily_close' if not day_ok.all().all() else
                        'insufficient_scenarios' if valid.sum()<60 else
                        'documented_halt_and_strict_other_marks' if halts.any().any() else 'strict_prices')
                base_fee_basis=src['reference'].notna()|halts
                assert base_fee_basis.all().all() and not (src['buy']&halts).any().any() and not (src['sell']&halts).any().any()
                cases=dict(adv_band=adv,cap_band=cap,names=n,eligible=entry['eligible'],start=str(idx[0].date()),end=str(idx[-1].date()),
                    status=status,expected_stock_dates=len(idx)*n,actual_stock_closes=int(src['raw_close'][p.members].notna().sum().sum()),
                    verified_stock_auction=int(verified.loc[idx,p.members].sum().sum()),unresolved_stock_auctions=stocks_unverified,
                    documented_halt_stock_dates=int(halts.sum().sum()),fund_auctions=int(verified.loc[idx,FUNDS].sum().sum()),stock_decisions=10*n,
                    decision_direct_1430=int(direct[p.members].sum().sum()),recent_restored=restored,
                    recent_max_age_minutes=max(ages,default=0),still_no_stock_order=unresolved,
                    verified_fund_1430=int(direct[FUNDS].sum().sum()),complete_prior_scenarios=int(valid.sum()),
                    actual_stock_distributions=int(src['events'].symbol.isin(p.members).sum()),actual_etf_distributions=1,
                    blocked_upper_stock_sides=int((~src['buy'][p.members]&~halts[p.members]).sum().sum()),
                    blocked_lower_stock_sides=int((~src['sell'][p.members]&~halts[p.members]).sum().sum()))
                assert cases['decision_direct_1430']+restored+unresolved+int(halts.loc[idx[1:]].sum().sum())==10*n
                out.append(cases);print(adv,cap,n,status,stocks_unverified,restored,unresolved,valid.sum(),flush=True)
    pd.DataFrame(out).to_csv(HERE/'china_forward_source_coverage.csv',index=False)

if __name__=='__main__':check()
