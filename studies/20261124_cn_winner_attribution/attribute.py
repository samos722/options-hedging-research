"""Reconcile mean and tail cash bridges and aggregate actual P&L dates separately from issuance dates."""
import argparse

import numpy as np
import pandas as pd

from trace import CACHE,HERE,METRICS,ORDER,PICKS,monthly_books
from selection import save


def measure(check):
    source = pd.read_csv(HERE.parent/"20261124_cn_portfolio_uplift/annual.csv")
    annual,calendar = [],[]
    for year in range(2013,2026):
        size = 11 if year==2025 else 12
        by_group = {g:[] for g in ORDER}
        cash = {g:[] for g in ORDER}
        for month in range(1,size+1):
            ym = year*100+month
            reference = monthly_books(ym)
            with np.load(CACHE/f"{ym}.npz") as z:
                for g in ORDER:
                    by_group[g].append(z[g])
                    cash[g].append(reference[g][:,:2,0])
                    frame = pd.DataFrame(z[g+"_realized"]/155,columns=METRICS)
                    frame["group"],frame["realized_month"] = g,z["months"]
                    calendar.append(frame)
        for g in ORDER:
            feats = np.concatenate(by_group[g])
            ledger = np.concatenate(cash[g])
            meta = source[(source.group==g)&(source.year==year)&(source.rule==PICKS.loc[g,"rule"])].iloc[0]
            unit = meta.names*300
            n = len(ledger)
            assert n==size*500==meta.books
            daily,chosen = ledger[:,0],ledger[:,1]
            k = n//20
            worst_d = np.argsort(daily,kind="stable")[:k]
            worst_s = np.argsort(chosen,kind="stable")[:k]
            row = dict(group=g,year=year,books=n,rule=meta.rule,names=meta.names,
                       daily_mean_cny=daily.mean(),chosen_mean_cny=chosen.mean(),
                       daily_tail_cny=daily[worst_d].mean(),chosen_tail_cny=chosen[worst_s].mean(),
                       tail_gain_bp=(chosen[worst_s].mean()-daily[worst_d].mean())/unit,
                       tail_resort=(chosen[worst_s].mean()-chosen[worst_d].mean())/unit)
            row.update(zip(METRICS,feats.mean(axis=0),strict=True))
            row.update(zip(["tail_"+f for f in METRICS[:4]],feats[worst_d,:4].mean(axis=0),strict=True))
            row["gain"] = sum(row[f] for f in METRICS[:4])
            row["saved"] = row["linear"]+row["impact"]
            row["residual"] = row["holding"]-row["level"]-row["lag5"]
            assert row["tail_resort"]<1e-7
            np.testing.assert_allclose(row["tail_gain_bp"],sum(row["tail_"+f] for f in METRICS[:4])+row["tail_resort"],rtol=0,atol=1e-7)
            np.testing.assert_allclose([row["gain"],row["saved"],row["tail_gain_bp"],chosen.mean(),chosen[worst_s].mean()],
                                       [meta.gain_bp,meta.saved_bp,meta.tail_gain_bp,meta.mean_cny,meta.tail_cny],rtol=0,atol=2e-6)
            annual.append(row)
    annual = pd.DataFrame(annual)
    calendar = pd.concat(calendar).groupby(["group","realized_month"],as_index=False,sort=True)[METRICS].sum()
    calendar["gain"] = calendar[METRICS[:4]].sum(axis=1)
    calendar["residual"] = calendar.holding-calendar.level-calendar.lag5
    summary = []
    for g in ORDER:
        a = annual[annual.group==g]
        cal = calendar[calendar.group==g]
        r = dict(group=g,rule=PICKS.loc[g,"rule"],books=a.books.sum())
        for col in METRICS+["residual","gain","saved","tail_gain_bp","tail_resort"]+["tail_"+f for f in METRICS[:4]]:
            r[col] = np.average(a[col],weights=a.books)
        np.testing.assert_allclose(cal[METRICS].sum(),[r[k] for k in METRICS],rtol=0,atol=1e-7)
        top = cal.nlargest(3,"gain")
        r["top3_bp"] = top.gain.sum()
        r["top3_months"] = "/".join(top.realized_month.astype(str))
        r["without_top3"] = r["gain"]-r["top3_bp"]
        r["recent_holding"] = np.average(a[a.year>=2023].holding,weights=a[a.year>=2023].books)
        r["early_holding"] = np.average(a[a.year<=2022].holding,weights=a[a.year<=2022].books)
        r["positive_holding_years"] = int((a.holding>0).sum())
        summary.append(r)
    for name,frame in (("annual",annual),("realized_months",calendar),("summary",pd.DataFrame(summary))):
        save(frame,name,check)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    measure(p.parse_args().check)
