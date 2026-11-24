"""Point-in-time descriptive characteristics of every registered US book, including failed books."""
import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_joint_data import CACHE, load, raw, starts
from us_option_pilot import cached


def main():
    rows = []
    for start in starts():
        _, book, *_ = raw(start)
        ids = book.permno.astype(int).tolist()
        cross = cached("opening_style", """SELECT permno,siccd,dlycap,shrout,dlyprc FROM crsp.dsf_v2
            WHERE dlycaldt=%s AND permno=ANY(%s) ORDER BY permno""", (start, ids), CACHE/start)
        cross = cross.set_index("permno").loc[ids]
        np.testing.assert_allclose(cross.dlycap, cross.dlyprc.abs()*cross.shrout, rtol=5e-5, atol=1.)
        for n in (50,100):
            z = load(start,n)
            size = cross.iloc[:n]
            spot = z.stock_close.iloc[0].to_numpy(float)
            w = spot/spot.sum()  # one standard contract per issuer
            delta = z.delta.iloc[0].to_numpy(float)
            ca = w*spot*z.gamma.iloc[0].to_numpy(float)
            sic = pd.to_numeric(size.siccd,errors="coerce")
            valid = sic.between(100,9999)
            share = pd.Series(w,index=sic.index)
            sector = share[valid].groupby((sic[valid]//100).astype(int)).sum()
            vol = z.history_returns.iloc[:,:n].std()*np.sqrt(252)
            dv = z.history_dollar_volume.iloc[-20:,:n].mean()
            row = dict(start=start,names=n,development=z.development,
                       effective_names=1/(w@w),largest_ten_weight=np.sort(w)[-10:].sum(),
                       median_security_cap_usd_bn=size.dlycap.median()/1e6,
                       median_20d_dollar_volume_usd_mm=dv.median()/1e6,
                       median_realized_vol=vol.median(),initial_dollar_delta_fraction=w@delta,
                       initial_cash_gamma_per_notional=ca.sum(),effective_gamma_names=ca.sum()**2/(ca@ca),
                       initial_weighted_iv=w@z.iv.iloc[0].to_numpy(),
                       initial_days_to_expiry=w@(z.expiry-z.dates[0]).dt.days.to_numpy(),
                       sic2_coverage_weight=sector.sum(),largest_sic2_weight=sector.max(),
                       sic2_hhi_known_weights=sector@sector,complete_history=z.history_complete)
            if z.history_complete:
                ret = z.history_returns.to_numpy()
                corr = np.corrcoef(ret[:,:n].T)
                row["mean_stock_corr"]=(corr.sum()-n)/(n*(n-1))
                y = ret[:,:n]@(w*delta)
                y -= y.mean()
                x = ret[:,n:]-ret[:,n:].mean(axis=0)
                coef = np.linalg.lstsq(x,y,rcond=None)[0]
                row["delta_variance_explained_by_two_etfs"] = 1-np.var(y-x@coef)/np.var(y)
            rows.append(row)
    out = pd.DataFrame(rows)
    assert len(out)==24 and out.effective_names.le(out.names+1e-9).all()
    out.to_csv(HERE/"us_joint_traits.csv",index=False)
    print(out[~out.development].groupby("names")[["effective_names","largest_ten_weight","median_security_cap_usd_bn",
          "largest_sic2_weight","mean_stock_corr","delta_variance_explained_by_two_etfs"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
