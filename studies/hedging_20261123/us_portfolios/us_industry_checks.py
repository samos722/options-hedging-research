"""Verify industry membership, stock close identity, invariance and capped integer sizing."""
import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_capacity_sizing import lots_for
from us_portfolios.us_industry_study import raw
from us_market_data.us_style_pool import dates_for,starts


def capacity_checks():
    unit=np.array([1000.,2000.,5000.])
    q,status=lots_for(unit,np.array([100.,3000.,5000.]),1.)
    assert status=="formed" and q[0]==100
    # First issuer binds at $100k; the remaining two split $4.9m evenly.
    np.testing.assert_array_equal(q,[100,1225,490])
    assert lots_for(unit,[np.nan,60,45],1.)[1]=="missing_prior_open_interest"
    assert lots_for(unit,[5,60,45],.1)[1]=="less_than_one_contract_at_named_issuer"
    assert lots_for(unit,[12,60,45],1.)[1]=="total_outside_capacity"


def main():
    capacity_checks()
    records=[]
    for start in starts():
        p,sector,control,options,om,funds,market,_=raw(start)
        assert not set(sector)&set(control) and len(set(sector))==len(set(control))==50
        assert all(p.loc[sector,v].between(7370,7379).all() for v in ("daily_sic","name_sic"))
        assert all(~p.loc[control,v].between(7370,7379).any() for v in ("daily_sic","name_sic"))
        dates=dates_for(start)[0]
        for name,ids in [("concentrated",sector),("matched",control)]:
            b=p.loc[ids]
            assert b.permco.is_unique and b.optionid.is_unique
            m=market[market.permno.isin(ids)&market.date.isin(dates)].merge(b[["secid"]],left_on="permno",right_index=True)
            x=m.merge(om,on=["date","secid"],validate="one_to_one")
            err=(x.dlyclose-x.close).abs()
            rec=dict(start=start,book=name,expected=11*len(ids),paired=err.notna().sum(),
                     over_cent=err.gt(.01000001).sum(),max_quoted_difference=err.max())
            records.append(rec)
    result=pd.DataFrame(records)
    result.to_csv(HERE/"us_industry_source_checks.csv",index=False)
    assert result.over_cent.sum()==0
    print(result.groupby("book")[["expected","paired","over_cent"]].sum())


if __name__=="__main__":
    main()
