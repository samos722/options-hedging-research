"""Apply the electronics schedules to all ten books and reconcile the prior physical ledgers."""
import numpy as np
from numba import njit, prange, set_num_threads
from paths import CACHE, N, book_risk, ex, lot_order, linear_fee, old, obj, previous, prepared, save
from portfolio_paths import contract_paths, mix_books, NEW, correlation_ranks
from asymmetric import EXTRA, PARTS, WIDTHS, prior_choices
from mixing import SHARES, split_contracts

@njit(cache=True,parallel=True)
def rotations(s,sd,adv,lim,delta,width,gamma,fix,opt,day,units,settings):
    out = np.zeros((len(s),len(settings),3))
    for i in prange(len(s)):
        for j in range(len(settings)):
            band,period,phase,guard = settings[j]
            q,net,fee,linear,opened,closed = 0.,opt[i],0.,0.,False,False
            for t in range(1,len(s[i])):
                if day[i,t]<0:
                    break
                prior,price = s[i,t-1],s[i,t]
                net += q*(price-prior-.02/252*prior)
                expiry = t>=fix[i]
                target = 0. if expiry else delta[i,t-1]
                h = band if band>0 else min(.04,max(.01,width[i,t-1]))
                mult = 1 if (day[i,t]-day[i,0])%int(period)==phase else 2
                if guard==2 or (guard==1 and gamma[i,t-1]):
                    mult = .5
                if expiry or not opened or abs(target-q)>h*mult:
                    order = lot_order(target-q,q,expiry,units[i,t-1],units[i,t])
                    if order!=0 and order*lim[i,t]<=0:
                        c = ex.fee(order,price,sd[i,t],adv[i,t])
                        net -= c
                        fee += c
                        linear += linear_fee(order,price)
                        q += order
                        opened = True
                if expiry and q==0:
                    closed = True
                    break
            if not closed:
                out[i,j,0] = np.nan
            else:
                out[i,j] = np.array([net*N,fee*N,linear*N])
    return out

def monthly(z,m,market,prices):
    groups,ids,calendar,units = prepared(z,m,market,prices)
    args = calendar[4]
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = args
    raw = np.stack([prices.stock(str(c))[0,np.maximum(d,0)] for c,d in zip(z["code"][ids],day,strict=True)])
    wed = obj.check_days(market,week,day,fix)[obj.WED]
    def original(kinds,bands,widths):
        o,_ = ex.replay_menu(s,sd,adv,lim,week,wed,delta,fix,opt,day,raw,raw,np.array(kinds),np.array(bands),
                             widths,gamma,market.easing.to_numpy(),True)
        assert (o[:,1,:,3]==1).all()
        return o[:,1][:,:,[0,1,4]]
    base = original([k for _,k,_ in old.MENU],[b for _,_,b in old.MENU],width)
    paths = contract_paths(args,raw,market,True)
    for name,(buy,sell) in WIDTHS.items():
        paths[name] = original([ex.ASYMMETRIC_WEEK],[buy],np.full_like(s,sell))[:,0]
    settings = [(b,p,ph,v) for b in (.015,.020,.025,-1.) for p in (1,2,3) for ph in range(p) for v in (0,1)]
    settings += [(b,1,0,2) for b in (.015,.02,.025,-1.)]+[(b,1,0,0) for b in (.0225,.01625)]
    rr = rotations(s,sd,adv,lim,delta,width,gamma,fix,opt,day,units,np.array(settings))
    split = split_contracts(s,sd,adv,lim,delta,fix,opt,day,raw,np.array(SHARES),True)[:,:,:,[0,1,3]]
    prior = prior_choices()
    payload = {}
    labels = old.RULES+previous.NEW+previous.MIX+NEW+EXTRA
    with np.load(old.CACHE/f"{m}.npz") as ref, np.load(previous.CACHE/f"{m}.npz") as e1, np.load(previous.CACHE/"mix"/f"{m}.npz") as e2:
        for g,books in groups.items():
            loc = np.searchsorted(ids,books)
            rank = np.argsort(np.argsort(z["code"][books],axis=1),axis=1)
            high = book_risk(z["history"],books)
            h = high.astype(int)
            n = books.shape[1]
            baseline = base[loc].sum(axis=1)
            np.testing.assert_allclose(baseline[:,:,:2],ref[g],atol=.001,rtol=0)
            def pick(mask,a,b):
                return np.where(mask[:,:,None],a,b).sum(axis=1)
            rows = []
            for key in previous.NEW:
                band,p,guard = previous.SETTINGS[key]
                b = previous.WIDTHS[band] or -1.
                lookup = np.array([settings.index((b,p,ph,int(guard in ("gamma","either")))) for ph in range(p)])
                idx = lookup[rank%p]
                if guard in ("corr","either"):
                    idx = np.where(high,settings.index((b,1,0,2)),idx)
                rows.append(rr[loc,idx].sum(axis=1))
            a,b = split[loc,-1,0],split[loc,0,h]
            mid = rr[loc,np.where(high,settings.index((.01625,1,0,0)),settings.index((.0225,1,0,0)))]
            rows.extend([mid.sum(axis=1),pick(rank%2==0,a,b),pick(rank%2==0,b,a)])
            rows.extend([split[loc,j,h].sum(axis=1) for j in (1,2,3)])
            electronic = np.stack(rows,axis=1)
            if g==previous.GROUP:
                indices = [list(previous.SETTINGS).index(k) for k in previous.NEW]
                expected = np.concatenate([e1["cash"][:,indices,:2],e2["cash"][:,:,:2]],axis=1)
                np.testing.assert_allclose(electronic[:,:,:2],expected,atol=.001,rtol=0)
            fresh = mix_books(z,books,loc,paths)
            inc = split[loc,2,h] if g==previous.GROUP else base[loc,old.RULES.index(prior[g])]
            upper,lower = correlation_ranks(z["history"],books)
            extra = [paths[key][loc].sum(axis=1) for key in WIDTHS]
            for share,order in PARTS.values():
                k = n*share//100
                choose = (rank+1)*k//n>rank*k//n if order=="spread" else (upper if order=="high" else lower)<k
                extra.append(pick(choose,paths["buy03sell08"][loc],inc))
            payload[g] = np.concatenate([baseline,electronic,fresh,np.stack(extra,axis=1)],axis=1)
            assert np.isfinite(payload[g]).all()
    save(CACHE/"sleeves",m,labels,payload)

if __name__=="__main__":
    set_num_threads(6)
    previous.run_months(CACHE/"sleeves",monthly)
