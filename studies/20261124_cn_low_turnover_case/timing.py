"""Attribute the frozen hedge to returns after skipped trades and a within-stock timing control."""
import numpy as np
import pandas as pd
from numba import njit

METRICS = ["sell_exposure","buy_exposure","sell_cash","buy_cash","anchor_cash",
           "control_sell","control_buy","control_anchor"]


@njit(cache=True)
def displaced_trades(daily,band,ends):
    """Gross shares bought/sold by daily since the last band fill, entering each price interval."""
    sell = np.zeros(daily.shape[:2])
    buy = np.zeros(daily.shape[:2])
    for i in range(len(ends)):
        previous, sold, bought = 0.,0.,0.
        for t in range(1,ends[i]+1):
            current = daily[i,t,0]
            change = current-previous
            sold += max(0.,-change)
            bought += max(0.,change)
            sell[i,t],buy[i,t] = sold,bought
            previous = current
            if band[i,t,1]>0 and t<ends[i]:
                previous = daily[i,t+1,0]
                sold,bought = 0.,0.
    return sell[:,1:],buy[:,1:]


def timing_cash(spot,day,month_ix,weights,daily,band,ends):
    sell,buy = displaced_trades(daily,band,ends)
    valid = np.arange(1,day.shape[1])[None,:]<=ends[:,None]
    names,steps = np.where(valid)
    prior = spot[names,steps]
    returns = spot[names,steps+1]/prior-1
    spans = day[names,steps+1]-day[names,steps]
    assert np.all(spans>0)
    # Group within this issuance by contract, actual end month and quote interval length.
    keys = np.column_stack((names,month_ix[names,steps+1],spans))
    _,idx = np.unique(keys,axis=0,return_inverse=True)
    idx = idx.ravel()
    neutral = (np.bincount(idx,weights=returns)/np.bincount(idx))[idx]
    scale = prior*weights[names]
    sold,bought = sell[valid]*scale,buy[valid]*scale
    gap = (band[names,steps+1,0]-daily[names,steps+1,0])*scale
    anchor = gap-sold+bought
    return np.array([sold.sum(),bought.sum(),(sold*returns).sum()*1e4,-(bought*returns).sum()*1e4,(anchor*returns).sum()*1e4,
                     (sold*neutral).sum()*1e4,-(bought*neutral).sum()*1e4,(anchor*neutral).sum()*1e4])


def write_results(files,annual,save,check):
    months,carry = [],[]
    for f in files:
        issued = int(f.stem)
        with np.load(f) as z:
            months.append(dict(issued=issued,**dict(zip(METRICS,z["timing"],strict=True))))
            if issued//100 in (2024,2025) and issued%100<=11:
                year = issued//100+1
                actual = z["months"]
                selected = z["flows"][(actual>=year*100+1)&(actual<=year*100+10)]
                carry.append([year,issued,*selected[:,:4].sum(axis=0)])
    monthly = pd.DataFrame(months)
    table = monthly.groupby(monthly.issued//100)[METRICS].mean()
    table.index.name = "year"
    np.testing.assert_allclose(table[["sell_cash","buy_cash","anchor_cash"]],
                               annual[["skipped_sell","skipped_buy","last_fill_gap"]],rtol=0,atol=1e-7)
    table.loc[0] = monthly[METRICS].mean()
    table["post_sell_return_bp"] = table.sell_cash/table.sell_exposure
    table["post_buy_return_bp"] = -table.buy_cash/table.buy_exposure
    table["control_sell_return_bp"] = table.control_sell/table.sell_exposure
    table["control_buy_return_bp"] = -table.control_buy/table.buy_exposure
    table["holding"] = table[["sell_cash","buy_cash","anchor_cash"]].sum(axis=1)
    table["control_holding"] = table[["control_sell","control_buy","control_anchor"]].sum(axis=1)
    table["timing_difference"] = table.holding-table.control_holding
    carry = pd.DataFrame(carry,columns=["year","issued","holding","financing","linear","impact"])
    assert carry.groupby("year").issued.nunique().tolist()==[11,11]
    recent = carry.groupby("year")[["holding","financing","linear","impact"]].sum()/11
    recent["net"] = recent.sum(axis=1)
    save(table.reset_index(),"timing_control",check)
    save(recent.reset_index(),"carry_comparison",check)
