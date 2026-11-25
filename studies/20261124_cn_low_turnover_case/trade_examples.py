"""Two opposite price outcomes following the same kind of simulated sell, from the January 2024 book."""
import argparse
import numpy as np
import pandas as pd

import analyze as a


def build(check):
    m = 202401
    market = a.tr.obj.market_inputs()
    quotes = a.tr.ex.Quotes(a.tr.obj.ROOT,market,a.tr.ex.verified_table)
    with np.load(a.tr.obj.base.MONTHS/"2024-01.npz",allow_pickle=True) as f:
        z = dict(f)
    books = next(b for group,b in a.tr.obj.memberships(z,m) if group=="small")
    ids,loc = np.unique(books,return_inverse=True)
    loc = loc.reshape(books.shape)
    prep = {k:z[k][ids] for k in ("S","sd","adv","lim","mk","dm")}
    s,vol,adv,lim,week,delta,width,gamma,fix,opt,day = a.tr.obj.calendar_inputs(prep,market)[4]
    dates = market.index.strftime("%Y-%m-%d").to_numpy()
    codes = z["code"][ids]
    raw = np.stack([quotes.stock(str(c))[0,np.maximum(d,0)] for c,d in zip(codes,day,strict=True)])
    paths = []
    for kind,half,folder,rule in ((0,width,"stock","daily"),(4,width*a.width_scale(),"archived",a.RULE)):
        h,_,cash = a.tr.positions(s,vol,adv,lim,week,delta,half,gamma,fix,opt,day,raw,market.easing.to_numpy(),kind)
        np.testing.assert_allclose(cash[loc].sum(axis=1),a.recorded(folder,rule,m)[:,:2],rtol=0,atol=.002)
        paths.append(h)
    base,band = paths
    # An equal starting hedge isolates the P&L of this single daily sell.
    events = []
    for i,code in enumerate(codes):
        for t in range(2,fix[i]-1):
            old = base[i,t,0]
            new = base[i,t+1,0]
            if abs(old-band[i,t,0])>1e-11 or abs(old-band[i,t+1,0])>1e-11 or new>=old-1e-9:
                continue
            if day[i,t+1]-day[i,t]!=1 or not np.isfinite(raw[i,t:t+2]).all():
                continue
            units = a.tr.ex.NOTIONAL*s[i,t:t+2]/raw[i,t:t+2]
            if not np.isclose(*units,rtol=1e-6,atol=1e-7):
                continue
            shares = round((old-new)*units[0])
            move = raw[i,t+1]-raw[i,t]
            if shares<100 or shares%100 or abs(move)<.009:
                continue
            gross = (old-new)*a.tr.ex.NOTIONAL*(s[i,t+1]-s[i,t])
            if abs(gross-shares*move)>.02:
                continue
            events.append(dict(code="SZ."+str(code),sell_close=dates[day[i,t]],next_close=dates[day[i,t+1]],
                               shares=shares,price=raw[i,t],next_price=raw[i,t+1],stock_difference_cny=gross))
    frame = pd.DataFrame(events).sort_values(["sell_close","code"])
    picked = pd.concat([frame[frame.stock_difference_cny>0].head(1),frame[frame.stock_difference_cny<0].head(1)])
    assert len(picked)==2
    a.save(picked.reset_index(drop=True),"trade_examples",check)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    build(parser.parse_args().check)
