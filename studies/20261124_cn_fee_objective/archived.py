"""Recover explicit grids from legacy WW, dollar-risk and gamma studies on the matched physical books."""
import json
import numpy as np
from numba import njit, prange, set_num_threads
from paths import CACHE, ex, obj, previous, prepared, save, N, lot_order, linear_fee
from inputs import P3

@njit(cache=True,parallel=True)
def replay(s,sd,adv,lim,w,delta,width,fix,opt,day,units,settings,phases):
    out = np.zeros((len(s),len(settings),3))
    for i in prange(len(s)):
        for r in range(len(settings)):
            mode,period,param,band = settings[r]
            q,net,fees,linear,opened,pending,closed = 0.,opt[i],0.,0.,False,False,False
            for t in range(1,len(day[i])):
                if day[i,t]<0:
                    break
                p,price = s[i,t-1],s[i,t]
                net += q*(price-p-.02/252*p)
                expiry = t>=fix[i]
                tgt = 0. if expiry else delta[i,t-1]
                gap = tgt-q
                due = period>0 and ((t+phases[i])%max(1,int(period))==0 or pending)
                check = w[i,t]
                edge = False
                h = band
                if mode==0:
                    gamma = np.sqrt(width[i,t-1]**3*300/(1.5*.00045*p))
                    check = check or gamma*(p*sd[i,t-1])**2>param
                elif mode==1:
                    h = param/max(p*sd[i,t-1],1e-15)
                elif mode==2 or mode==3:
                    edge = True
                    check = check or mode==3
                    h = width[i,t-1]*param
                if expiry or not opened or due:
                    dest = tgt
                elif check and abs(gap)>h:
                    dest = tgt-np.sign(gap)*h if edge else tgt
                else:
                    dest = q
                order = lot_order(dest-q,q,expiry,units[i,t-1],units[i,t])
                blocked = order*lim[i,t]>0
                pending = due and blocked
                if order!=0 and not blocked:
                    c = ex.fee(order,price,sd[i,t],adv[i,t])
                    net -= c
                    fees += c
                    linear += linear_fee(order,price)
                    q += order
                    opened = True
                if expiry and q==0:
                    closed = True
                    break
            if closed:
                out[i,r] = np.array([net*N,fees*N,linear*N])
            else:
                out[i,r,0] = np.nan
    return out

def menu():
    gamma = json.loads((P3/"final_gamma284/calib.json").read_text())
    risk = json.loads((P3/"final_risk282/calib.json").read_text())["h0"]
    rows = {}
    for per,band in ((0,.05),(15,.1)):
        for p,h in gamma.items():
            q = round(100*(1-float(p)))
            rows[f"gamma284_top{q}_n{per}"] = (0,per,h,band)
        for k in (.6,.8,1.,1.25,1.6):
            rows[f"risk282_x{k:g}_n{per}"] = (1,per,risk*k,0.)
    # Source WW halfwidth uses 7 bp and lambda 1000; the current engine uses 4.5 bp and lambda 300.
    for risk_aversion in (10,30,100,300,1000,3000,10000):
        rows[f"WW277_lambda{risk_aversion}"] = (2,0,(.0007*300/(.00045*risk_aversion))**(1/3),0.)
    for mode,tag in ((2,"week"),(3,"daily")):
        for k in (1,2,4,8,16):
            rows[f"branch_WW_{tag}_x{k}"] = (mode,0,k*(.0007*300/(.00045*1000))**(1/3),0.)
    for per in (5,7,10,15,20):
        for h in (.05,.075,.10):
            rows[f"period{per}_week{h:g}"] = (4,per,0.,h)
    return rows

def monthly(z,m,market,prices):
    groups,ids,cal,units = prepared(z,m,market,prices)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = cal[4]
    valid = np.flatnonzero(z["dm"][:,0]==z["first_session"])
    phase = np.random.default_rng([9100,m]).integers(0,420,len(valid))[np.searchsorted(valid,ids)]
    settings = menu()
    stocks = replay(s,sd,adv,lim,week,delta,width,fix,opt,day,units,np.array(list(settings.values())),phase)
    assert np.isfinite(stocks).all()
    packed = {g:np.stack([v[np.searchsorted(ids,books)].sum(axis=1) for v in stocks.transpose(1,0,2)],axis=1)
              for g,books in groups.items()}
    save(CACHE/"archived",m,list(settings),packed)

if __name__=="__main__":
    set_num_threads(4)
    previous.run_months(CACHE/"archived",monthly)
