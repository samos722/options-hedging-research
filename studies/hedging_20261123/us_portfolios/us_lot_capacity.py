"""Compare inferred contract allocations with actual dated listed-contract volume and open interest."""
import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_industry_study import raw as industry_raw
from us_portfolios.us_joint_data import raw as mixed_raw,starts as mixed_starts,dates_for as mixed_dates
from us_market_data.us_style_data import raw as style_raw
from us_market_data.us_style_pool import dates_for,starts


def audit(start,dates,book,options,stocks,meta):
    ids=book.permno.to_numpy()
    oids=book.optionid.to_numpy()
    stock=stocks[stocks.date.eq(start)].set_index("permno").loc[ids]
    price=((stock.dlybid+stock.dlyask)*.5).to_numpy()
    crossed=stock.dlyask.lt(stock.dlybid).to_numpy()
    if crossed.any():
        from us_portfolios.us_joint_data_close import close_quotes
        from us_portfolios.us_joint_reconciled import reconcile
        z,_=reconcile(start,len(ids),close_quotes())
        assert z is not None and np.array_equal(z.names,ids)
        assert not np.asarray(z.tradeable)[0,:len(ids)][crossed].any()
        price[crossed]=np.asarray(z.crossed_marks)[0,:len(ids)][crossed]
    assert np.all(np.isfinite(price)&(price>0))
    results=[]
    n=len(ids)
    for rule in ("one_contract","fixed_total","per_name"):
        amount=5e6/n if rule=="fixed_total" else 1e5
        lots=np.ones(n) if rule=="one_contract" else np.maximum(1,np.floor(amount/(100*price)+.5))
        base=dict(**meta,start=start,names=n,size_rule=rule,contracts=int(lots.sum()),
                  nominal_usd=100*lots@price)
        for occasion,day in [("open",dates[0]),("buyback",dates[-1])]:
            opt=options[options.date.eq(day)].set_index("optionid").reindex(oids)
            counts=lots.copy()
            # Documented 2:1 PANW split on the 2024-12 horizon end.
            if start=="2024-12-02" and occasion=="buyback" and "PANW" in book.ticker.values:
                counts[book.ticker.to_numpy()=="PANW"]*=2
            oi=opt.open_interest.to_numpy(float)
            vol=opt.volume.to_numpy(float)
            reported_oi=np.isfinite(oi)&(oi>=0)
            reported_vol=np.isfinite(vol)&(vol>=0)
            known=reported_oi&reported_vol
            max_fraction=np.max(counts[oi>0]/oi[oi>0]) if (oi>0).any() else np.nan
            results.append(base|dict(occasion=occasion,requested_contracts=int(counts.sum()),known_both=int(known.sum()),
                oi_known=int(reported_oi.sum()),vol_known=int(reported_vol.sum()),zero_volume=int((vol==0).sum()),
                zero_oi=int((oi==0).sum()),names_lots_over_oi=int((reported_oi&(counts>oi)).sum()),
                names_lots_over_volume=int((reported_vol&(counts>vol)).sum()),max_lots_fraction_positive_oi=max_fraction,
                lots_at_names_over_oi=int(counts[reported_oi&(counts>oi)].sum())))
    return results


def main():
    rows=[]
    for start in starts():
        pool,groups,options,_,_,stocks,_=style_raw(start)
        dates=dates_for(start)[0]
        for (adv,cap,n),ids in groups.items():
            if ids is not None:
                rows.extend(audit(start,dates,pool.loc[ids],options,stocks,dict(family="style",adv_band=adv,cap_band=cap)))
        p,sector,controls,options,_,_,stocks,_=industry_raw(start)
        for label,ids in [("concentrated",sector),("matched",controls)]:
            rows.extend(audit(start,dates,p.loc[ids],options,stocks,dict(family="industry",book=label)))
    for start in mixed_starts():
        _,book,options,_,_,stocks,_=mixed_raw(start)
        for n in (50,100):
            rows.extend(audit(start,mixed_dates(start)[0],book.iloc[:n],options,stocks,dict(family="mixed")))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/"us_lot_capacity.csv",index=False)
    high=result.query("family=='style' and adv_band=='high' and cap_band=='large'").copy()
    print(high.groupby(["names","size_rule","occasion"]).agg(books=("start","size"),
        over_oi=("names_lots_over_oi","sum"),over_volume=("names_lots_over_volume","sum"),
        months_any_over_oi=("names_lots_over_oi",lambda x:(x>0).sum())).to_string())


if __name__=="__main__":
    main()
