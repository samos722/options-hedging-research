"""Independent vector-account replay and explicit covariance greedy ranking on sampled whole books."""
import numpy as np
from scipy.special import ndtri

from replay_trigger import CACHE, inputs, obj, ex


def reference(ids,phase,period,grid,mode,h,actual_gamma_step):
    tick,data,wk,hists,short,fix,option = grid
    n = len(ids)
    q = np.zeros(n)
    net, fees = option[ids].copy(), np.zeros(n)
    live, opened, pending = np.ones(n,bool),np.zeros(n,bool),np.zeros(n,bool)
    carry, accumulated, last_fill = np.zeros(n), np.zeros(n), np.full(n,-1)
    g_fills = 0
    target_fix = fix[ids]
    for c in range(len(tick)):
        t, r = tick[c,ids], data[c,ids]
        act = (t>0)&live
        j = wk[c]
        target,prior,spot = r[:,0],r[:,1],r[:,2]
        expiry = t>=target_fix
        net[act] += (q*(spot-prior-.02/252*prior))[act]
        due = ((t+phase)%period[ids]==0)|pending if mode==0 else np.zeros(n,bool)
        want = act & (~opened|expiry|due)
        if mode==2:
            use = act & (t-2>=last_fill)
            accumulated[use] += actual_gamma_step[ids[use],t[use]]
            want |= act & (accumulated>=.075)
        elif j>=0:
            if mode==0:
                want |= act & (np.abs(target-q)>.075)
            want |= act & short[j,ids] & (np.abs(target-q)>.05)
        picked = np.zeros(n,bool)
        if j>=0 and mode<2:
            residual = np.where(act,(q-target)*prior,carry)
            residual[want|short[j,ids]] = 0
            cov = np.cov(hists[j,ids])
            for _ in range(10):
                prod = cov@residual
                if residual@prod<=(n*h)**2:
                    break
                score = residual*prod
                names = np.flatnonzero(act & ~want & ~picked & (score>0))
                batch = names[np.argsort(-score[names],kind="stable")[:(n+9)//10]]
                if len(batch)==0:
                    break
                picked[batch] = True
                residual[batch] = 0
        want |= picked
        for i in np.flatnonzero(want):
            order = target[i]-q[i]
            if not expiry[i]:
                lots = np.copysign(np.floor(abs(order)*r[i,3]/100+.5),order)
                shares = max(lots,-np.floor(q[i]*r[i,4]/100+1e-9))*100
                order = shares/r[i,4]
            blocked = order*r[i,7]>0
            pending[i] = due[i] and blocked
            if order and not blocked:
                charge = ex.fee(order,spot[i],r[i,5],r[i,6])
                fees[i] += charge
                net[i] -= charge
                q[i] += order
                opened[i], accumulated[i], last_fill[i] = True, 0., t[i]
                g_fills += int(picked[i])
        live &= ~(act & expiry & (q==0))
        carry[act] = np.where(live,(q-target)*spot,0.)[act]
    assert not live.any()
    return net.sum()*ex.NOTIONAL, fees.sum()*ex.NOTIONAL, g_fills


def verify(months=(201301,201712,202411)):
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT,market,ex.verified_table)
    checks = 0
    for m in months:
        with np.load(obj.base.MONTHS/f"{m//100}-{m%100:02d}.npz",allow_pickle=True) as z:
            groups = dict(obj.memberships(z,m))
            use = np.unique(np.concatenate([groups[g][[0,417]].ravel() for g in ("small","r50","ind_elec")]))
            grid,period,args,_ = inputs(z,use,market,prices,m)
            s,sd,_,_,_,delta,_,_,fix,_,day = args
            dm = z["dm"][use]
            off,cal,ann = obj.date_table(dm)
            tau = np.maximum(ann[dm[:,:1]-off]-cal[np.maximum(dm-off,0)],0)/365
            scale = s * sd * np.sqrt(252*tau)
            gamma = np.divide(np.exp(-.5*ndtri(delta)**2),np.sqrt(2*np.pi)*scale,
                              where=scale>0,out=np.zeros_like(s))
            dg = np.zeros_like(s)
            dg[:,2:] = gamma[:,:-2]*np.abs(s[:,1:-1]-s[:,:-2])
            with np.load(CACHE/f"{m}.npz") as ledger:
                assert int(ledger["signal_clock"])==2
                for g in ("small","r50","ind_elec"):
                    full = groups[g]
                    j = (m//100-2013)*12+m%100-1
                    phases = [np.random.default_rng([9000,n,j]).integers(n,size=full.shape) for n in (10,20,40)]
                    for b in (0,417):
                        ids = np.searchsorted(use,full[b])
                        phase = np.choose(np.searchsorted([10,20,40],period[ids]),[p[b] for p in phases])
                        for mode in range(3):
                            h = (.0002508591232163414 if g=="r50" else .000220669181424236)*(.5 if mode==0 else .25)
                            pnl,fee,orders = reference(ids,phase,period,grid,mode,h,dg)
                            np.testing.assert_allclose([pnl,fee],ledger[g][b,mode],atol=.001,rtol=0)
                            if mode<2:
                                assert orders==ledger[g+"_g_fills"][b,mode]
                            checks += 1
    print(f"Independent covariance, Gamma clock, fills and cash checked on {checks} book/rule paths.")


if __name__=="__main__":
    verify()
