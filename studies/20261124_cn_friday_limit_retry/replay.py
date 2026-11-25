"""Replay the original books with one buy-side execution change; reconcile the cash and ticket path."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_low_turnover_case"))
import analyze as case

CACHE = case.tr.obj.ROOT / "outputs" / HERE.name
NOTIONAL = case.tr.ex.NOTIONAL


def audit_events(events, hist, ends, args, raw, fridays, to_edge=False):
    """Reconstruct pending tickets from ordinary Friday intent and independently check resolution."""
    spot, _, _, limit, week, delta, width, _, fix, _, days = args
    t = np.arange(1,days.shape[1])[None,:]
    valid = t<=ends[:,None]
    before = hist[:,1:,0]
    after = np.column_stack([hist[:,2:,0],np.zeros(len(ends))])
    fills = hist[:,1:,1]>0
    prior_fills = np.cumsum(fills,axis=1)-fills
    initial = prior_fills==0
    target = delta[:,:-1]
    ordinary_buy = np.where(initial, target-before,
                            np.where(week[:,1:], np.maximum(target-width[:,:-1]*case.width_scale()-before,0),0))
    with np.errstate(divide="ignore", invalid="ignore"):
        pu = NOTIONAL*spot[:,:-1]/raw[:,:-1]
        cu = NOTIONAL*spot[:,1:]/raw[:,1:]
        lots = np.floor(np.maximum(ordinary_buy,0)*pu/100+.5)
    friday_block = valid & (t<fix[:,None]) & fridays[days[:,1:]] & (limit[:,1:]>0) & (lots>0)
    states = events[:,1:]
    opened = states==1
    resolved = states>=3
    entering = np.cumsum(opened.astype(int)-resolved.astype(int),axis=1)-(opened.astype(int)-resolved.astype(int))
    assert np.isin(entering,[0,1]).all() and np.all(opened.sum(axis=1)==resolved.sum(axis=1))
    pending = entering.astype(bool)
    np.testing.assert_array_equal(opened,friday_block & ~pending)
    np.testing.assert_array_equal(states==5,pending & valid & (t>=fix[:,None]))
    active = pending & valid & (t<fix[:,None])
    np.testing.assert_array_equal(states==2,active & (limit[:,1:]>0))
    due = active & (limit[:,1:]<=0)
    np.testing.assert_array_equal((states==3)|(states==4),due)
    buy_target = target-width[:,:-1]*case.width_scale() if to_edge else target
    shortfall = buy_target[due]-before[due]
    fill_lots = np.floor(np.maximum(shortfall,0)*pu[due]/100+.5)
    np.testing.assert_array_equal(states[due]==3,fill_lots>0)
    actual = np.maximum((after[due]-before[due])*cu[due],0)
    np.testing.assert_allclose(actual,100*fill_lots,atol=1e-5,rtol=0)
    return np.array([(shortfall<=0).sum(),((shortfall>0)&(fill_lots==0)).sum()])


def relative_holdings(new_hist, old_hist, spot, loc):
    gap = new_hist[:,1:,0] - old_hist[:,1:,0]
    move = np.diff(spot,axis=1)
    cash = np.where(gap!=0,gap*move,0)
    funding = np.where(gap!=0,-gap*spot[:,:-1]*.02/252,0)
    amounts = [cash, funding, np.where(gap>0,cash,0), np.where(gap<0,cash,0)]
    # Contracts are equally weighted within each 100-name book.
    return np.column_stack([x.sum(axis=1) for x in amounts])[loc].mean(axis=1)*10000


def replay_block(z, month, market, quotes, to_edge=False):
    _, ids, loc, raw, args, (daily, _, daily_books), (old, _, old_books) = case.paired_month(z,month,market,quotes)
    spot,vol,adv,limit,week,delta,width,gamma,fix,option,days = args
    friday = np.asarray(market.index.dayofweek==4)
    events = np.zeros(spot.shape,dtype=np.uint8)
    h,ends,cash = case.tr.positions(spot,vol,adv,limit,week,delta,width*case.width_scale(),gamma,
                                    fix,option,days,raw,market.easing.to_numpy(),4,friday,events,to_edge)
    assert np.all(ends>0)
    cancelled = audit_events(events,h,ends,args,raw,friday,to_edge)
    # Before any pending buy changes an execution decision the paths must coincide.
    resolved = ((events==3)|(events==4)) if to_edge else (events==3)
    fired = np.cumsum(resolved,axis=1)
    np.testing.assert_array_equal(h[:,:,0][(fired-resolved)==0],old[:,:,0][(fired-resolved)==0])
    np.testing.assert_array_equal(h[:,:,1:][fired==0],old[:,:,1:][fired==0])
    total_fee = h[:,:,1:].sum(axis=(1,2))
    valid = np.arange(1,spot.shape[1])[None,:]<=ends[:,None]
    gross = np.where(valid, h[:,1:,0]*(spot[:,1:]-spot[:,:-1]),0).sum(axis=1)
    funding = np.where(valid, -h[:,1:,0]*spot[:,:-1]*.02/252,0).sum(axis=1)
    np.testing.assert_allclose(cash[:,0], (option+gross+funding-total_fee)*NOTIONAL,atol=.00001,rtol=1e-12)
    np.testing.assert_allclose(cash[:,1], total_fee*NOTIONAL,atol=.00001,rtol=1e-12)
    new_books = np.column_stack([cash,h[:,:,1].sum(axis=1)*NOTIONAL])[loc].sum(axis=1)
    books = np.stack([daily_books[:,:3],old_books[:,:3],new_books],axis=1)/case.UNIT
    assert books.shape==(500,3,3) and np.isfinite(books).all()
    attribution = relative_holdings(h,old,spot,loc)
    np.testing.assert_allclose(attribution[:,:2].sum(axis=1)+books[:,1,1]-books[:,2,1],
                               books[:,2,0]-books[:,1,0],atol=1e-7,rtol=0)
    np.testing.assert_allclose(attribution[:,2:].sum(axis=1),attribution[:,0],atol=1e-7,rtol=0)
    counts = np.bincount(events.ravel(),minlength=6)[1:]
    ticket = np.empty((0,8))
    if month==202308:
        i = np.flatnonzero(z["code"][ids].astype(str)=="300641").item()
        dates = market.index.strftime("%Y%m%d").to_numpy(int)[days[i]]
        at = np.flatnonzero((dates>=20240411)&(dates<=20240419))
        units = NOTIONAL*spot[i,at]/raw[i,at]
        ticket = np.column_stack([dates[at],limit[i,at],events[i,at],delta[i,at-1],raw[i,at],
                                  daily[i,at+1,0]*units,old[i,at+1,0]*units,h[i,at+1,0]*units])
        assert ticket[ticket[:,0]==20240412,2].item()==1
        assert ticket[ticket[:,0]==20240415,2].item()==3
        if to_edge:
            half_width = width[i,at-1]*case.width_scale()
            ticket = np.column_stack([ticket,half_width,delta[i,at-1]-half_width,
                                      (h[i,at+1,0]-h[i,at,0])*units])
    result = dict(books=books,counts=counts,ticket=ticket,attribution=attribution.mean(axis=0))
    if to_edge:
        result["cancel_reasons"] = cancelled
    return result


def save_checkpoint(folder, month, result):
    tmp = folder / f"{month}.partial.npz"
    np.savez_compressed(tmp,**result)
    tmp.replace(folder / f"{month}.npz")


def simulate(z, month, market, quotes):
    save_checkpoint(CACHE,month,replay_block(z,month,market,quotes))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="Replay every cohort even if a checkpoint exists.")
    case.tr.previous.run_months(CACHE,simulate,refresh=parser.parse_args().refresh)
