"""Trace fixed report 10 hedge positions, then aggregate the matched cash differences."""
from pathlib import Path
import sys

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"20261124_cn_book_trigger"))
from score_trigger import PICKS, ORDER, monthly_books
from portfolio_paths import correlation_ranks, previous, ex, obj
from mixing import intent, split_contracts

CACHE = obj.ROOT/"outputs"/HERE.name/"trades"
KINDS = ["daily","buy03sell08","buy02sell10","week00","ww300","policy_band","gamma_band","split_low","split_high"]
METRICS = ["holding","financing","linear","impact","level","lag5","reversal","continuation","flat",
           "last_fill_gap","skipped_1","skipped_2_5","skipped_6_plus","skipped_buy","skipped_sell"]


@njit(cache=True)
def positions(s,sd,adv,limit,week,delta,width,gamma,fix,option,day,raw,easing,kind,fridays=None,retry_events=None,retry_to_edge=False):
    hist = np.zeros((len(s),s.shape[1],3))  # entering shares, linear fee, impact
    ends = np.zeros(len(s),np.int32)
    cash = np.zeros((len(s),2))
    for i in range(len(s)):
        q,qa,qb,fees,pnl = 0.,0.,0.,0.,option[i]
        opened,oa,ob = False,False,False
        pending_buy = False
        for t in range(1,s.shape[1]):
            if day[i,t]<0:
                break
            yesterday,price = s[i,t-1],s[i,t]
            hist[i,t,0] = q
            pnl += q*(price-yesterday-.02/252*yesterday)
            expiry = t>=fix[i]
            target = 0. if expiry else delta[i,t-1]
            pu,cu = ex.NOTIONAL*yesterday/raw[i,t-1],ex.NOTIONAL*price/raw[i,t]
            if kind>=7:
                a = intent(qa,.5,target,.02,oa,expiry,pu,cu)
                b = intent(qb,.5,target,.0125 if kind==8 else .025,ob,expiry,pu,cu)
                order = a+b
                if order*limit[i,t]<=0:
                    qa += a
                    qb += b
                    oa,ob = oa or a!=0.,ob or b!=0.
                    q = qa+qb
            else:
                desired = q
                retry_due = pending_buy and not expiry and limit[i,t]<=0
                if kind==0 or expiry or not opened:
                    desired = target
                elif week[i,t]:
                    gap = target-q
                    if kind in (1,2):
                        if gap>(.03 if kind==1 else .02) or gap<-(.08 if kind==1 else .10):
                            desired = target
                    elif kind==3:
                        desired = target
                    elif kind==4 or (kind==5 and easing[day[i,t]-1]) or (kind==6 and gamma[i,t-1]):
                        desired = min(max(q,target-width[i,t-1]),target+width[i,t-1])
                    elif abs(gap)>.05:
                        desired = target
                if retry_due:
                    # Recompute the buy target at the latest observable quote; a pending
                    # buy can suppress a purchase but does not override an ordinary sale.
                    buy_target = target-width[i,t-1] if retry_to_edge else target
                    if buy_target>q:
                        desired = buy_target
                    elif desired>q:
                        desired = q
                order = desired-q
                if not expiry and order!=0.:
                    lots = np.sign(order)*np.floor(abs(order)*pu/100+.5)
                    if lots<0:
                        lots = max(lots,-np.floor(q*cu/100+1e-9))
                    order = 100*lots/cu
                    desired = q+order
                if fridays is not None and retry_events is not None:
                    if pending_buy and expiry:
                        retry_events[i,t] = 5  # expired
                        pending_buy = False
                    elif retry_due:
                        retry_events[i,t] = 3 if order>0 else 4  # filled or cancelled
                        pending_buy = False
                    elif pending_buy:
                        retry_events[i,t] = 2  # still cannot buy
                    elif not expiry and fridays[day[i,t]] and order>0 and limit[i,t]>0:
                        pending_buy = True
                        retry_events[i,t] = 1
                if order!=0. and order*limit[i,t]<=0:
                    q,opened = desired,True
            if order!=0. and order*limit[i,t]<=0:
                cost = ex.fee(order,price,sd[i,t],adv[i,t])
                linear = abs(order)*price*(.0002 if order>0 else .0007)
                hist[i,t,1],hist[i,t,2] = linear,cost-linear
                pnl -= cost
                fees += cost
            if expiry and q==0. and (kind<7 or (qa==0. and qb==0.)):
                ends[i] = t
                break
        cash[i,0],cash[i,1] = pnl*ex.NOTIONAL,fees*ex.NOTIONAL
    return hist,ends,cash


@njit(cache=True)
def components(s,months,base,chosen,ends,month_count):
    out = np.zeros((len(s),month_count,15))
    for i in range(len(s)):
        n = ends[i]
        exposure = (chosen[i,1:n+1,0]-base[i,1:n+1,0])*s[i,:n]
        lag = np.empty(n)
        for t in range(n):
            lag[t] = s[i,t]/s[i,max(t-5,0)]-1.
        xbar, lbar = exposure.mean(),lag.mean()
        denominator = np.sum((lag-lbar)**2)
        slope = np.dot(exposure-xbar,lag-lbar)/denominator if denominator>0 else 0.
        ref = 1  # pre-first-fill inventory is zero
        buys = np.zeros(n+1)
        sells = np.zeros(n+1)
        for t in range(1,n+1):
            k = t-1
            dq = base[i,t,0]-base[i,k,0]
            buys[t] = buys[k]+max(dq,0.)
            sells[t] = sells[k]+min(dq,0.)
            x = exposure[k]
            r = s[i,t]/s[i,k]-1.
            row = out[i,months[i,t]]
            row[0] += x*r
            row[1] += -x*.02/252
            row[2] += base[i,t,1]-chosen[i,t,1]
            row[3] += base[i,t,2]-chosen[i,t,2]
            row[4] += xbar*r
            row[5] += slope*(lag[k]-lbar)*r
            sign = lag[k]*r
            row[6 if sign<0 else 7 if sign>0 else 8] += x*r
            move = s[i,t]-s[i,k]
            one = max(ref,t-1)
            five = max(ref,t-5)
            row[9] += (chosen[i,t,0]-base[i,ref,0])*move
            row[10] += (base[i,one,0]-base[i,t,0])*move
            row[11] += (base[i,five,0]-base[i,one,0])*move
            row[12] += (base[i,ref,0]-base[i,five,0])*move
            row[13] -= (buys[t]-buys[ref])*move
            row[14] -= (sells[t]-sells[ref])*move
            if chosen[i,t,1]>0:
                ref = t+1
    return out


def assignments(g,z,ids):
    name = PICKS.loc[g,"rule"]
    if not name.startswith("replace_"):
        return np.full(ids.shape,KINDS.index(name))
    _,share,priority = name.split("_")
    high,low = correlation_ranks(z["history"],ids)
    n = ids.shape[1]
    k = int(share)*n//100
    if priority=="spread":
        rank = np.argsort(np.argsort(z["code"][ids],axis=1),axis=1)
        use = (rank+1)*k//n>rank*k//n
    else:
        use = (high if priority=="high" else low)<k
    assert (use.sum(axis=1)==k).all()
    prior = PICKS.loc[g,"prior_rule"]
    fallback = np.where(high<n//2,8,7) if prior=="split_A50" else KINDS.index(prior)
    return np.where(use,1,fallback)


def monthly(z,m,market,prices):
    ref = monthly_books(m)
    groups = {g:ids for g,ids in obj.memberships(z,m) if g in ORDER}
    unique = np.unique(np.concatenate([ids.ravel() for ids in groups.values()]))
    args = obj.calendar_inputs({k:z[k][unique] for k in ("S","sd","adv","lim","mk","dm")},market)[4]
    s,sd,adv,limit,week,delta,width,gamma,fix,option,day = args
    raw = np.stack([prices.stock(str(code))[0,np.maximum(d,0)] for code,d in zip(z["code"][unique],day,strict=True)])
    easing = market.easing.to_numpy()
    dates = market.index.strftime("%Y%m").to_numpy(dtype=int)
    months,nums = np.unique(dates[day[day>=0]],return_inverse=True)
    monthidx = np.zeros_like(day)
    monthidx[day>=0] = nums
    control = {}
    for kinds,bands,widths,keys in (
        ([ex.DAILY,ex.WEEK,ex.WW,ex.LPR,ex.GAMMA],[0.,0.,0.,.05,.05],width,[0,3,4,5,6]),
        ([ex.ASYMMETRIC_WEEK],[.03],np.full_like(s,.08),[1]),
        ([ex.ASYMMETRIC_WEEK],[.02],np.full_like(s,.10),[2])):
        result,_ = ex.replay_menu(s,sd,adv,limit,week,week,delta,fix,option,day,raw,raw,
                                  np.array(kinds),np.array(bands),widths,gamma,easing)
        assert (result[:,1,:,3]==1).all()
        control.update(zip(keys,result[:,1,:,:2].transpose(1,0,2),strict=True))
    split = split_contracts(s,sd,adv,limit,delta,fix,option,day,raw,np.array([.5]))
    control.update({7:split[:,0,0,:2],8:split[:,0,1,:2]})
    flows = np.zeros((len(KINDS),len(s),len(months),len(METRICS)))
    for kind in range(len(KINDS)):
        path,ends,cash = positions(s,sd,adv,limit,week,delta,width,gamma,fix,option,day,raw,easing,kind)
        assert (ends>0).all()
        np.testing.assert_allclose(cash,control[kind],rtol=0,atol=1e-5)
        if kind==0:
            daily,stop = path,ends
            continue
        flows[kind] = components(s,monthidx,daily,path,np.maximum(ends,stop),len(months))*10000
    totals = flows.sum(axis=2)
    arrays = {"months":months}
    for g in ORDER:
        ids = groups[g]
        loc = np.searchsorted(unique,ids)
        kinds = assignments(g,z,ids)
        n = ids.shape[1]
        book = totals[kinds,loc].mean(axis=1)
        net = (ref[g][:,1,0]-ref[g][:,0,0])/(n*300)
        saved = (ref[g][:,0,1]-ref[g][:,1,1])/(n*300)
        np.testing.assert_allclose(book[:,:4].sum(axis=1),net,rtol=0,atol=1e-7)
        np.testing.assert_allclose(book[:,2:4].sum(axis=1),saved,rtol=0,atol=1e-7)
        np.testing.assert_allclose(book[:,0],book[:,6:9].sum(axis=1),rtol=0,atol=1e-7)
        np.testing.assert_allclose(book[:,0],book[:,9:13].sum(axis=1),rtol=0,atol=1e-7)
        np.testing.assert_allclose(book[:,0],book[:,9]+book[:,13]+book[:,14],rtol=0,atol=1e-7)
        counts = np.bincount((kinds*len(s)+loc).ravel(),minlength=len(KINDS)*len(s)).reshape(len(KINDS),len(s))
        arrays[g] = book
        arrays[g+"_realized"] = np.einsum("ki,kitc->tc",counts,flows)/ids.size
        np.testing.assert_allclose(arrays[g+"_realized"].sum(axis=0),book.mean(axis=0),rtol=0,atol=1e-7)
    temp = CACHE/f"{m}.partial.npz"
    np.savez(temp,**arrays)
    temp.replace(CACHE/f"{m}.npz")


if __name__=="__main__":
    previous.run_months(CACHE,monthly)
