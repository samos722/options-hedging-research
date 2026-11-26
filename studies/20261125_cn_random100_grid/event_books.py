"""Attribute the September rally in a median ledger, and trace the largest losing stock of case 463."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from cases import equity, one_event, etf, stock, OUT, UNIT, N, write


def event_book(panel, fund, m):
    z = stock.cohorts.prepare(panel,m)
    with np.load(OUT/f"{m}.npz") as f:
        bridge = np.concatenate((f["money"][:,12,0,1],f["etf_cost"][:,12,0,1]),axis=1) / UNIT
    gain = bridge[:,:6].sum(axis=1)-bridge[:,6:].sum(axis=1)
    median = np.median(gain)
    b = int(np.argmin(abs(gain-median))) if m==202403 else 462
    ids = z.books["r100"][b]
    limit = z.tape("limit")
    daily,cand = equity(z,1,False,limit),equity(z,13,False,limit)
    beta,tape = etf.old.fund_inputs(z,fund)
    dates = z.p.dates[z.ii]
    target = np.maximum(0.,((daily.plan[ids]-cand.plan[ids])*(beta[ids]*N)[:,None]).sum(axis=0))
    et = etf.etf_path(target[None,:], tape,dates[:len(tape)],details=True)
    prev = stock.prior_prices(z)
    delta = np.where(np.isfinite(prev)&np.isfinite(z.close),z.close-prev,0.)
    contributions = np.pad((cand.q[ids,:-1]-daily.q[ids,:-1])*delta[ids,1:]*N, ((0,0),(1,0)))
    allstock = contributions.sum(axis=0)
    np.testing.assert_allclose(allstock.sum()/UNIT,bridge[b,0],rtol=0,atol=1e-7)
    np.testing.assert_allclose(et.gross_cny.sum()/UNIT,bridge[b,4],rtol=0,atol=1e-7)
    items = []
    if m==202403:
        for tstamp in ["2024-09-27","2024-09-30"]:
            t=dates.get_loc(tstamp)
            eligible=np.flatnonzero(np.isfinite(z.mid[ids,t]) & np.isfinite(z.close[ids,t:t+2]).all(axis=1))
            index=eligible[np.argmax(abs(contributions[eligible,t+1]))]
            items.append((index,t))
    else:
        index=np.argmin(contributions.sum(axis=1))
        i=ids[index]
        quotes=np.flatnonzero(np.isfinite(z.close[i]) & np.isfinite(z.mid[i]))
        possible = [(t,t+1+np.flatnonzero(np.isfinite(z.close[i,t+1:]))[0])
                    for t in quotes if t>0 and t<z.fix[i]]
        t,nxt=min(possible,key=lambda pair:contributions[index,pair[1]])
        items.append((index,t))
    rows=[]
    for index,t in items:
        code=z.p.codes[z.valid[ids[index]]]
        item=SimpleNamespace(case="rally" if m==202403 else "loss",book_number=b+1)
        row=one_event(z,dates,item.case,code,dates[t],daily,cand,et,item,13,0,ids,allstock)
        nxt=dates.get_loc(str(row["next_date"]))
        row.update(book_gain_bp=gain[b],month_median_gain_bp=median,book_stock_bp=bridge[b,0],
                   book_etf_gross_bp=bridge[b,4],next_stock_neg_count=(contributions[:,nxt]<0).sum(),
                   next_stock_pos_count=(contributions[:,nxt]>0).sum(),
                   top3_losing_stock_full_life_bp=np.sort(contributions.sum(axis=1))[:3].sum()/UNIT)
        rows.append(row)
    return rows


if __name__ == "__main__":
    panel=stock.load_panel()
    fund=etf.old.fund(etf.CODE)
    write(event_book(panel,fund,202403)+event_book(panel,fund,201502),"rally_and_loss")
