"""Physical A-share hedge paths on matched books. Cash columns are net, total trading cost and linear fees, in CNY."""
from pathlib import Path
import sys
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"20261124_cn_portfolio_uplift"))
from portfolio_paths import obj, ex, old, previous
from dynamic import linear_fee, lot_order, book_risk, separate, priority
from engine import book_beta, portfolio
from replay_books import RULESET, allocations

CACHE = obj.ROOT/"outputs"/HERE.name
N = ex.NOTIONAL
NEW, HIST, SLOTS = {}, {}, {}
# settings are check type, period, band, destination (target/edge/fraction), slow side, phase
INTERVAL, DAILY, WEEK, HOLD, OLD_INTERVAL, OLD_PHASE, WW = range(7)
def put(menu, name, kind, period=1, band=0., fraction=1., side=0, phase=0):
    menu[name] = (kind,period,band,fraction,side,phase)

for period in (5,10,20,40):
    for h in (5,10,20):
        for dest,frac in (("target",1.),("edge",-1.)):
            put(NEW,f"m{period}_b{h}_{dest}",INTERVAL,period,h/100,frac)
put(NEW,"open_close",HOLD)
for h in (10,15,20,30):
    for dest,frac in (("target",1.),("edge",-1.)):
        put(NEW,f"daily_b{h}_{dest}",DAILY,1,h/100,frac)
for h in (5,10):
    for f in (25,50,75):
        put(NEW,f"week_b{h}_fill{f}",WEEK,1,h/100,f/100)
for buy,sell in ((5,15),(10,20)):
    put(NEW,f"week_edge_buy{buy}_sell{sell}",WEEK,1,buy/100,-1.,0,sell)
for label,kind,period,h in [("every"+str(n),OLD_INTERVAL,n,0.) for n in (2,3,5,7,10,15,20)]+[
    (f"band{h:02}",DAILY,1,h/100) for h in (1,2,3,5,8)]+[(f"week{h:02}",WEEK,1,h/100) for h in (3,5,8)]:
    put(HIST,label,kind,period,h)
    if label in ("every5","every10","band03","band05","week05"):
        for suffix,side in (("_slow_sells",-1),("_slow_buys",1)):
            put(HIST,label+suffix,kind,period,h,1.,side)
for p in (5,7):
    for ph in range(p):
        put(SLOTS,f"slot{p}_{ph}",OLD_PHASE,p,.05,1.,0,ph)
for h in (1,2,4,8,16):
    for mode in (0,1):
        put(HIST,("WWd" if mode else "WWw")+str(h),WW,1,h,-1,0,mode)
MIX = {f"daily{f}_{slow}":(f,slow) for f in (25,50,75) for slow in ("m20_b10_target","open_close")}
SETTINGS = {**HIST,**NEW,**SLOTS}

@njit(cache=True,parallel=True)
def paths(s,sd,adv,lim,week,delta,width,fix,opt,day,units,settings,phases):
    out = np.zeros((len(s),len(settings),4))
    for i in prange(len(s)):
        for r in range(len(settings)):
            kind,period,band,fraction,side,phase = settings[r]
            net,fee,linear,q = opt[i],0.,0.,0.
            opened,pending = False,False
            for t in range(1,s.shape[1]):
                if day[i,t]<0:
                    break
                prior,price = s[i,t-1],s[i,t]
                net += q*(price-prior-.02/252*prior)
                expiry = t>=fix[i]
                target = 0. if expiry else delta[i,t-1]
                gap = target-q
                due = False
                dest = target
                if opened and not expiry and (side==0 or side*gap>0):
                    if kind==INTERVAL:
                        due = (day[i,t]-day[i,0])%int(period)==0
                    elif kind==DAILY:
                        due = True
                    elif kind==WEEK:
                        due = week[i,t]
                    elif kind==OLD_INTERVAL:
                        due = (t+phases[i])%int(period)==0 or pending
                    elif kind==OLD_PHASE:
                        due = (t+int(phase))%int(period)==0 or pending
                    elif kind==WW:
                        due = week[i,t] or phase==1
                    trigger = due
                    threshold = band
                    if kind==WW:
                        threshold = band*width[i,t-1]
                    elif kind==WEEK and phase>0 and gap<0:
                        threshold = phase/100
                    elif kind==OLD_PHASE:
                        trigger = due or (week[i,t] and abs(gap)>.05)
                        threshold = 0.
                    if trigger and abs(gap)>threshold:
                        dest = target - np.sign(gap)*threshold if fraction<0 else q+fraction*gap
                        if fraction==1:
                            dest = target
                    else:
                        dest = q
                order = lot_order(dest-q,q,expiry,units[i,t-1],units[i,t])
                blocked = lim[i,t]*order>0
                pending = due and blocked and (kind==OLD_INTERVAL or kind==OLD_PHASE)
                if order!=0 and not blocked:
                    c = ex.fee(order,price,sd[i,t],adv[i,t])
                    linear += linear_fee(order,price)
                    fee += c
                    net -= c
                    q += order
                    opened = True
                if expiry and q==0:
                    out[i,r,3] = 1
                    break
            out[i,r,0],out[i,r,1],out[i,r,2] = net*N,fee*N,linear*N
    return out

def prepared(z,m,market,prices):
    groups = {g:a for g,a in obj.memberships(z,m) if g in obj.GROUPS}
    ids = np.unique(np.concatenate([a.ravel() for a in groups.values()]))
    args = obj.calendar_inputs({k:z[k][ids] for k in ("S","sd","adv","lim","mk","dm")},market)
    s,*_,day = args[4]
    raw = np.stack([prices.stock(str(code))[0,np.maximum(col,0)] for code,col in zip(z["code"][ids],day,strict=True)])
    units = N*s/raw
    return groups,ids,args,units

def save(folder,m,labels,payload):
    tmp = folder/f"{m}.partial.npz"
    np.savez(tmp,rules=labels,**payload)
    tmp.replace(folder/f"{m}.npz")

def monthly(z,m,market,prices):
    groups,ids,calendar,units = prepared(z,m,market,prices)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = calendar[4]
    valid = np.flatnonzero(z["dm"][:,0]==z["first_session"])
    pos = np.searchsorted(valid,ids)
    np.testing.assert_array_equal(valid[pos],ids)
    phase = np.random.default_rng([9100,m]).integers(0,420,len(valid))[pos]
    got = paths(s,sd,adv,lim,week,delta,width,fix,opt,day,units,np.array(list(SETTINGS.values())),phase)
    assert (got[:,:,3]==1).all()
    singles = dict(zip(SETTINGS,got[:,:,:3].transpose(1,0,2),strict=True))
    menu = {v[0]:v for v in obj.MENU+obj.SECOND_ROUND}
    flags = obj.check_days(market,week,day,fix)
    # The market factor and seeded periodic phases use the entire eligible vintage.
    ss = z["S"][valid].astype(float)
    dm = z["dm"][valid]
    days = np.full(dm.shape,-1,np.int32)
    mask = dm>0
    dates = calendar[5]
    days[mask] = dates.searchsorted(dm[mask])
    cum = obj.factor(ss,days,len(market))[pos]
    hist = z["history"][valid]
    beta = obj.shared.betas(hist,hist.mean(axis=0))[pos]
    tau,active = obj.tenor(dm[pos])
    d1,scale = obj.moneyness(s,sd,tau,active)
    cols = [np.array([v[i] for v in menu.values()]) for i in (1,2,3,4)]
    annual = obj.ledger(s,sd,adv,lim,flags,delta,d1,scale,cum,beta,fix,opt,day,*cols,phase,units)
    assert (annual[:,:,3]==1).all()
    historical = dict(zip(menu,(annual[:,:,[0,1,4]]*N).transpose(1,0,2),strict=True))
    for name in set(singles)&set(historical):
        np.testing.assert_allclose(singles[name],historical[name],atol=1e-5,rtol=0,err_msg=name)
    singles.update(historical)
    daily = singles["daily"]
    slots = separate(*calendar[4],market.stress.to_numpy(),market.easing.to_numpy(),True,units)
    assert (slots[:,:,3]>0).all()
    slots = slots[:,:,[0,1,4]]
    np.testing.assert_allclose(slots[:,0],daily,atol=1e-5,rtol=0)
    output = {}
    keys = [k for k in singles if k not in SLOTS]
    with np.load(old.CACHE/f"{m}.npz") as control:
        for g,books in groups.items():
            loc = np.searchsorted(ids,books)
            values = {k:singles[k][loc].sum(axis=1) for k in keys}
            high = book_risk(z["history"],books)
            rot = np.arange(books.shape[1])%3
            choices = [0,None,17,1,None,None,None,None,2,3+rot,np.where(high,0,3+rot),6+rot,9,10,
                       np.where(high,14+rot,11+rot),None,18,19,np.where(high,1,17),20,np.where(high,22,21)]
            allocated = allocations(g,books,z["history"],m)
            periodic = np.stack([singles[k] for k in SLOTS],axis=1)
            for j,slot in enumerate(choices):
                if slot is not None:
                    v = slots[loc,slot].sum(axis=1)
                elif j in (4,5,6,7):
                    a = allocated[j]
                    v = np.where((a==0)[:,:,None],daily[loc],periodic[loc,np.maximum(a-4,0)]).sum(axis=1)
                else:
                    continue
                rule = RULESET[j]
                if rule in values:
                    np.testing.assert_allclose(v,values[rule],atol=.001,rtol=0)
                values[rule] = v
            rank = np.argsort(np.argsort(z["code"][books],axis=1),axis=1)
            n = books.shape[1]
            for key,(f,slow) in MIX.items():
                k = n*f//100
                choose = (rank+1)*k//n>rank*k//n
                values[key] = np.where(choose[:,:,None],daily[loc],singles[slow][loc]).sum(axis=1)
            for k in set(values)&set(old.RULES):
                np.testing.assert_allclose(values[k][:,:2],control[g][:,old.RULES.index(k)],atol=.001,rtol=0)
            labels = list(values)
            output[g] = np.stack(list(values.values()),axis=1)
    save(CACHE/"stock",m,labels,output)

def book_month(z,m,market,prices):
    groups,ids,calendar,units = prepared(z,m,market,prices)
    data,week,due,opt,args,_,first,ticks = calendar
    s,sd,adv,lim,_,delta,_,_,fix,_,day = args
    last = np.maximum.accumulate(np.maximum(ticks,0),axis=1)
    prev = np.column_stack((last[:,0],last[:,:-1]))
    ii = np.arange(len(s))[:,None]
    tape = np.concatenate([data,np.stack([units[ii,prev].T,units[ii,last].T],axis=-1)],axis=2)
    sectors = np.unique(z["industry"][ids].astype(str),return_inverse=True)[1]
    output = {}
    labels = ["risk_rank",*RULESET[-4:]]
    with np.load(old.CACHE/f"{m}.npz") as ctl:
        for g,books in groups.items():
            loc = np.searchsorted(ids,books)
            beta = book_beta(z["history"],books)
            core = portfolio(loc,beta,sectors,tape,week,due,opt,np.arange(5))
            risk = priority(loc,book_risk(z["history"],books),ticks,s,sd,adv,lim,delta,
                            np.full(len(s),first+due,np.int32),opt,first,units)
            assert (core[:,:,3]>0).all() and (risk[:,3]>0).all()
            np.testing.assert_allclose(core[:,-1,:2],ctl[g][:,0],rtol=0,atol=.001)
            output[g] = np.concatenate([risk[:,None,:],core[:,:4]],axis=1)[:,:,[0,1,4]]
    save(CACHE/"book",m,labels,output)

if __name__=="__main__":
    set_num_threads(min(get_num_threads(),10))
    mode = sys.argv[1]
    previous.run_months(CACHE/mode,{"stock":monthly,"book":book_month}[mode])
