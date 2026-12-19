"""Aggregate paired ledgers in whole-book bp. One bp is CNY 30,000."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from gamma_experiment import HERE, CMS, CAPS, MODES, prev

def es(x):
    x=np.asarray(x,dtype=np.float64).ravel()
    count=len(x)*.05
    k=int(count)
    sorted_part=np.partition(x,k)
    return (sorted_part[:k].sum()+(count-k)*sorted_part[k])/count

def report():
    files=sorted((HERE/"monthly").glob("??????.npz"))
    assert [int(f.stem) for f in files]==list(prev.MONTHS)
    cash=[]
    rel=[[] for _ in CAPS]
    gross=[[] for _ in CAPS]
    picks=np.zeros(len(CAPS))
    fills=picks.copy()
    at_cap=picks.copy()
    monthly=[]
    years=[]
    coverage=0
    for filename in files:
        with np.load(filename) as f:
            ledger=f["cash"]/30000.
            w=f["we"]
            assert ledger.shape==(500,len(CAPS),5)
            cash.append(ledger)
            dates=f["dates"]
            assert len(dates)==w.shape[2]
            coverage+=w.shape[0]*len(dates)
            for j, cap in enumerate(CAPS):
                rel[j].append(w[:,j,:,0].ravel().copy())
                gross[j].append(w[:,j,:,1].ravel().copy())
                picks[j]+=w[:,j,:,2].sum(dtype=np.float64)
                fills[j]+=w[:,j,:,3].sum(dtype=np.float64)
                at_cap[j]+=(w[:,j,:,2]==cap).sum()
            for j in range(0,len(CAPS),2):
                d=ledger[:,j+1]-ledger[:,j]
                monthly.append((int(filename.stem),CAPS[j],d[:,0].mean(),d[:,1].mean(),d[:,2].mean()))
                years.append((int(filename.stem)//100,CAPS[j],d[:,0].mean()))
    table=[]
    av=np.concatenate(cash)
    print("books",len(av),"book-weekends",coverage)
    for j in range(len(CAPS)):
        w=np.concatenate(rel[j])
        p=np.concatenate(gross[j])
        table.append(dict(cap=CAPS[j],gamma=bool(MODES[j]),net_bp=av[:,j,0].mean(),
                    fee_tax_bp=av[:,j,1].mean(),impact_bp=av[:,j,2].mean(),financing_bp=av[:,j,3].mean(),
                    stock_bp=av[:,j,4].mean(),weekend_relative_es_bp=es(w),weekend_gross_marked_es_bp=es(p),
                    mean_selected=picks[j]/coverage,mean_selected_filled=fills[j]/coverage,selected_at_cap_fraction=at_cap[j]/coverage))
    tab=pd.DataFrame(table)
    zero_rel,zero_gross,zero_cash=[],[],[]
    for f in files:
        with np.load(HERE/"zero"/f.name) as zz:
            z=zz["we"]
            zero_rel.append(z[:,0,:,0].ravel().copy())
            zero_gross.append(z[:,0,:,1].ravel().copy())
            zero_cash.append(zz["cash"][:,0]/30000.)
    base=np.concatenate(zero_cash).mean(axis=0)
    zero=dict(cap=0,gamma=False,net_bp=base[0],fee_tax_bp=base[1],impact_bp=base[2],financing_bp=base[3],
               stock_bp=base[4],weekend_relative_es_bp=es(np.concatenate(zero_rel)),
               weekend_gross_marked_es_bp=es(np.concatenate(zero_gross)),mean_selected=0.,mean_selected_filled=0.,
               selected_at_cap_fraction=1.)
    daily=pd.read_csv(CMS/"studies/20261125_cn_factorial288/picks.csv").set_index("group").loc["r100","daily_mean_net_bp"]
    full=pd.concat([pd.DataFrame([zero]), tab],ignore_index=True)
    full["gain_vs_daily_bp"]=full.net_bp-daily
    full["fee_tax_and_impact_bp"]=full.fee_tax_bp+full.impact_bp
    ref=pd.read_csv(CMS/"studies/20261125_cn_factorial288/annual.csv")
    ref=ref[(ref.group=="r100")&(ref.id=="G001")].set_index("year")
    cy=np.array([int(f.stem)//100 for f in files])
    thresholds=[]
    for year in np.unique(cy):
        ix=np.flatnonzero(cy==year)
        values=np.column_stack((np.concatenate([zero_cash[x][:,0] for x in ix]),
                                np.concatenate([cash[x][:,:,0] for x in ix])))
        for k in range(len(full)):
            net=values[:,k]
            mean_gap=net.mean()-ref.loc[year,"daily_mean_net_bp"]
            es_gap=es(net)-ref.loc[year,"daily_es_bp"]
            thresholds.append(dict(year=int(year),cap=full.loc[k,"cap"],gamma=full.loc[k,"gamma"],
                                   mean_gain_bp=mean_gap,whole_book_tail_margin_bp=es_gap,passes=bool(mean_gap>=0 and es_gap>0)))
    gates=pd.DataFrame(thresholds)
    gates.to_csv(HERE/"annual_gates.csv",index=False,float_format="%.9f")
    full["years_passing"]=[gates[(gates.cap==c)&(gates.gamma==g)].passes.sum() for c,g in zip(full.cap,full.gamma)]
    full.to_csv(HERE/"all_caps.csv",index=False,float_format="%.9f")
    print(full[["cap","gamma","gain_vs_daily_bp","weekend_relative_es_bp","weekend_gross_marked_es_bp","fee_tax_and_impact_bp","mean_selected","mean_selected_filled","years_passing"]].to_string(index=False))
    tab.to_csv(HERE/"results.csv",index=False,float_format="%.9f")
    mt=pd.DataFrame(monthly,columns=["issue_month","cap","paired_net_bp","paired_fee_tax_bp","paired_impact_bp"])
    mt.to_csv(HERE/"monthly_pairs.csv",index=False,float_format="%.9f")
    row=[]
    annual=[]
    cohort_year=np.array([int(f.stem)//100 for f in files])
    for j in range(0,len(CAPS),2):
        diff=tab.iloc[j+1,2:]-tab.iloc[j,2:]
        bookdiff=av[:,j+1]-av[:,j]
        np.testing.assert_allclose(bookdiff[:,0],bookdiff[:,4]-bookdiff[:,3]-bookdiff[:,2]-bookdiff[:,1],atol=1e-9)
        v=mt[mt.cap==CAPS[j]]
        by_year=v.groupby(v.issue_month//100).paired_net_bp.mean()
        for year in np.unique(cohort_year):
            ix=np.flatnonzero(cohort_year==year)
            two=np.concatenate([cash[x][:,j:j+2] for x in ix],axis=0)
            tail=[]
            for weekly in (rel,gross):
                tail.append(es(np.concatenate([weekly[j+1][x] for x in ix]))-es(np.concatenate([weekly[j][x] for x in ix])))
            annual.append(dict(issue_year=int(year),cap=CAPS[j],paired_net_bp=(two[:,1,0]-two[:,0,0]).mean(),
                               paired_total_cost_bp=(two[:,1,1:3]-two[:,0,1:3]).sum(axis=1).mean(),
                               relative_weekend_es_change_bp=tail[0],gross_weekend_es_change_bp=tail[1]))
        row.append(dict(cap=CAPS[j],paired_net_bp=bookdiff[:,0].mean(),relative_weekend_es_change_bp=diff.weekend_relative_es_bp,
                    gross_weekend_es_change_bp=diff.weekend_gross_marked_es_bp,fee_tax_change_bp=diff.fee_tax_bp,
                    impact_change_bp=diff.impact_bp,total_cost_change_bp=diff.fee_tax_bp+diff.impact_bp,
                    paired_winning_months=int((v.paired_net_bp>0).sum()),paired_winning_years=int((by_year>0).sum())))
    paired=pd.DataFrame(row)
    pd.DataFrame(annual).to_csv(HERE/"by_issue_year.csv",index=False,float_format="%.9f")
    paired.to_csv(HERE/"gamma_pairs.csv",index=False,float_format="%.9f")
    print(tab.to_string(index=False,float_format=lambda a:f"{a:.6f}"))
    print(paired.to_string(index=False,float_format=lambda a:f"{a:.6f}"))

if __name__=="__main__":
    report()
