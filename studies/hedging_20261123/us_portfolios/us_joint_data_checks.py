"""Independent shape, nesting, signal timing and June pilot input checks."""
import numpy as np
import pandas as pd

from us_portfolios.us_joint_data import load, starts
from us_option_pilot import fetch_book


def main():
    measured=0
    for s in starts():
        a,b = (load(s,n) for n in (50,100))
        assert b.names[:50]==a.names
        assert b.dates.equals(a.dates) and b.history_returns.index[-1]==b.dates[0]
        assert b.history_returns.shape==(120,102) and b.history_returns.columns.tolist()==b.names+b.funds
        pd.testing.assert_frame_equal(b.history_returns[a.names+a.funds],a.history_returns)
        pd.testing.assert_series_equal(b.optionid.iloc[:50],a.optionid)
        assert a.etf_close.notna().all().all() and (a.etf_bid>0).all().all()
        assert list(a.stock_close.index)==list(a.dates)
        for z in (a,b):
            base=z.delta.where(z.delta.ge(0)&z.delta.le(1)).ffill()
            np.testing.assert_allclose(z.signal_lag.iloc[1:],base.iloc[:-1],equal_nan=True)
            np.testing.assert_allclose(z.signal_preclose.iloc[0],z.delta.iloc[0],equal_nan=True)
            for i in range(1,len(z.dates)):
                if not z.regular_session.iloc[i]:
                    assert not z.preclose_used.iloc[i].any()
                    assert z.etf_preclose_mid.iloc[i].isna().all()
                prev=z.delta.iloc[i-1]
                prev_gamma=z.gamma.iloc[i-1]
                pm=z.stock_preclose_mid.iloc[i]
                avail=pm.notna() & prev.between(0,1) & prev_gamma.ge(0) & z.stock_close.iloc[i-1].gt(0)
                expected=(prev+prev_gamma*(pm-z.stock_close.iloc[i-1])).clip(0,1)
                expected=expected.where(avail,base.iloc[i-1])
                np.testing.assert_allclose(z.signal_preclose.iloc[i],expected,equal_nan=True)
                assert z.preclose_used.iloc[i].equals(avail)
            measured+=int(z.preclose_used.sum().sum())
    prior=fetch_book()
    june=load("2024-06-03",100)
    assert prior[1].optionid.astype(int).tolist()==june.optionid.tolist()
    for field,matrix in [("delta",june.delta),("gamma",june.gamma),("impl_volatility",june.iv),
                         ("best_bid",june.option_bid),("best_offer",june.option_ask)]:
        old=prior[2].pivot(index="date",columns="optionid",values=field)
        old=old.loc[june.dates.strftime("%Y-%m-%d"),june.optionid]
        np.testing.assert_allclose(matrix,old,equal_nan=True)
    assert june.preclose_used.sum().sum()==992
    print("Passed for 24 fixed books; actual proxy updates across nested books:",measured)


if __name__=="__main__":
    main()
