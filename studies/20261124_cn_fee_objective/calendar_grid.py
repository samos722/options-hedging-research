"""Port the full step 255 parameter grid to the standard issuance phases under both original week calendars."""
import numpy as np
from numba import set_num_threads
from paths import CACHE, obj, previous, prepared, save
from archived import replay

def monthly(z,m,market,prices):
    groups,ids,cal,units = prepared(z,m,market,prices)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = cal[4]
    valid = np.flatnonzero(z["dm"][:,0]==z["first_session"])
    phase = np.random.default_rng([9100,m]).integers(0,420,len(valid))[np.searchsorted(valid,ids)]
    vals = [(n,h) for n in (7,10,15,20,30,0) for h in (.05,.075,.1,.15,9.) if n or h<9.]
    params = np.array([(4,n,0.,h) for n,h in vals])
    cfg = []
    runs = []
    for tag,weekly in (("Fri",market.index.dayofweek.to_numpy()[np.maximum(day,0)]==4),("End",week)):
        cfg.extend([f"grid_{tag}_n{n}_h{h:g}" for n,h in vals])
        runs.append(replay(s,sd,adv,lim,weekly,delta,width,fix,opt,day,units,params,phase))
    stock = np.concatenate(runs,axis=1)
    assert np.isfinite(stock).all()
    payload = {}
    for g,books in groups.items():
        loc = np.searchsorted(ids,books)
        payload[g] = np.stack([v[loc].sum(axis=1) for v in stock.transpose(1,0,2)],axis=1)
    with np.load(CACHE/"stock"/f"{m}.npz") as control:
        for g in groups:
            np.testing.assert_allclose(payload[g][:,cfg.index("grid_End_n0_h0.05")],
                control[g][:,control["rules"].tolist().index("week05")],atol=.001,rtol=0)
    save(CACHE/"calendar_grid",m,cfg,payload)

if __name__=="__main__":
    set_num_threads(4)
    previous.run_months(CACHE/"calendar_grid",monthly)
