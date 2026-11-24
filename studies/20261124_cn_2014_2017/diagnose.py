"""Compare frozen hedges with daily on the exact 2014 and 2017 issuance books."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"20261124_cn_winner_attribution"
sys.path.insert(0,str(PRIOR))
import trace as tr

YEARS = (2014,2017)
# Mass is summed absolute displaced exposure per quote step in units of book notional.
COL = ["mass_sell","mass_buy","sell_bp","buy_bp","gap_bp","index_sell","index_buy","index_gap",
       "mid_sell","mid_buy","mid_gap","finance","saved","observations","abs_return",
       "gap_quotes","limit_quotes","normal_quotes","gap_steps","limit_steps","normal_steps"]


@njit(cache=True)
def side_paths(s,day,limit,month_ix,base,chosen,ends,large,mid,months):
    out = np.zeros((len(s),months,21))
    for i in range(len(s)):
        previous_daily = 0.
        sell, buy, anchor = 0.,0.,0.
        for t in range(1,ends[i]+1):
            daily = base[i,t,0]
            dq = daily-previous_daily
            sell += max(-dq,0.)
            buy += max(dq,0.)
            x = chosen[i,t,0]-daily
            assert abs(x-(anchor+sell-buy))<1e-9
            a,b = day[i,t-1],day[i,t]
            price = s[i,t-1]
            move = s[i,t]-price
            lc,mc = (large[b]/large[a]-1)*price,(mid[b]/mid[a]-1)*price
            row = out[i,month_ix[i,t]]
            row[0] += sell*price
            row[1] += buy*price
            row[2] += sell*move*1e4
            row[3] -= buy*move*1e4
            row[4] += anchor*move*1e4
            row[5] += sell*lc*1e4
            row[6] -= buy*lc*1e4
            row[7] += anchor*lc*1e4
            row[8] += sell*mc*1e4
            row[9] -= buy*mc*1e4
            row[10] += anchor*mc*1e4
            row[11] -= x*price*.02/252*1e4
            row[12] += (base[i,t,1]+base[i,t,2]-chosen[i,t,1]-chosen[i,t,2])*1e4
            row[13] += 1
            row[14] += abs(move/price)
            event = 0 if b-a>1 else (1 if limit[i,t]!=0 or limit[i,t-1]!=0 else 2)
            row[15+event] += x*move*1e4
            row[18+event] += 1
            if chosen[i,t,1]>0:
                # A fill consumes both books' orders on this close. The next entering
                # positions already include them, so restart the comparison there.
                if t<ends[i]:
                    previous_daily = base[i,t+1,0]
                    anchor = chosen[i,t+1,0]-previous_daily
                sell,buy = 0.,0.
            else:
                previous_daily = daily
    return out


def replay_month(z,m,market,prices,idx300,idx500):
    groups = {g:ids for g,ids in tr.obj.memberships(z,m) if g in tr.ORDER}
    unique = np.unique(np.concatenate([ids.ravel() for ids in groups.values()]))
    args = tr.obj.calendar_inputs({k:z[k][unique] for k in ("S","sd","adv","lim","mk","dm")},market)[4]
    s,sd,adv,limit,week,delta,width,gamma,fix,opt,day = args
    codes = z["code"][unique]
    raw = np.stack([prices.stock(str(c))[0,np.maximum(d,0)] for c,d in zip(codes,day,strict=True)])
    valid=day>=0
    dates=market.index.strftime("%Y%m").to_numpy(int)
    months,inv=np.unique(dates[day[valid]],return_inverse=True)
    month_ix=np.zeros_like(day)
    month_ix[valid]=inv
    flows=np.zeros((len(tr.KINDS),len(unique),len(months),len(COL)))
    ledgers=np.empty((len(tr.KINDS),len(s)))
    payoff=np.maximum(s[np.arange(len(s)),fix]-1,0)
    for kind in range(len(tr.KINDS)):
        path,stop,cash=tr.positions(s,sd,adv,limit,week,delta,width,gamma,fix,opt,day,raw,market.easing.to_numpy(),kind)
        assert (stop>0).all()
        ledgers[kind]=cash[:,0]/tr.ex.NOTIONAL*1e4
        if kind==0:
            base,end=path,stop
        else:
            flows[kind]=side_paths(s,day,limit,month_ix,base,path,np.maximum(stop,end),idx300,idx500,len(months))
    totals=flows.sum(axis=2)
    cal, stocks=[],[]
    with np.load(tr.CACHE/f"{m}.npz") as old:
        np.testing.assert_array_equal(old["months"],months)
        for g,ids in groups.items():
            loc=np.searchsorted(unique,ids)
            kinds=tr.assignments(g,z,ids)
            book=totals[kinds,loc].mean(axis=1)
            oldbook=old[g]
            for j,name in ((2,"skipped_sell"),(3,"skipped_buy"),(4,"last_fill_gap"),(11,"financing")):
                np.testing.assert_allclose(book[:,j],oldbook[:,tr.METRICS.index(name)],rtol=0,atol=1e-7)
            np.testing.assert_allclose(book[:,12],oldbook[:,2:4].sum(axis=1),rtol=0,atol=1e-7)
            counts=np.bincount((kinds*len(unique)+loc).ravel(),minlength=len(tr.KINDS)*len(unique)).reshape(len(tr.KINDS),len(unique))
            weight=counts/ids.size
            frame=pd.DataFrame(np.einsum("ki,kimf->mf",weight,flows),columns=COL)
            # Each issuance contributes 1/12 of the annual average.
            frame.insert(0,"realized_month",months)
            frame.insert(0,"issued",m)
            frame.insert(0,"group",g)
            cal.append(frame[frame.observations>0])
            sc=pd.DataFrame(dict(code=codes,weight=weight.sum(axis=0),
                                 holding=np.einsum("ki,ki->i",weight,totals[:,:,2:5].sum(axis=2))))
            sc["premium_bp"]=sc.weight*(opt+payoff)*1e4
            sc["payoff_bp"]=sc.weight*payoff*1e4
            sc["daily_hedge_net_bp"]=sc.weight*(ledgers[0]-opt*1e4)
            sc["chosen_hedge_net_bp"]=np.einsum("ki,ki->i",weight,ledgers-opt[None,:]*1e4)
            sc["group"],sc["year"]=g,m//100
            stocks.append(sc[sc.weight>0])
    return pd.concat(cal),pd.concat(stocks)


def write(df,name,check):
    path=HERE/(name+".csv")
    if check:
        pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(path),rtol=1e-11,atol=2e-7,check_dtype=False)
    else:
        df.to_csv(path,index=False,float_format="%.10f",lineterminator="\n")


def main(check):
    market=tr.obj.market_inputs()
    prices=tr.ex.Quotes(tr.obj.ROOT,market,tr.ex.verified_table)
    def benchmark(code):
        data=pd.read_csv(tr.obj.ROOT/f"data/prices/{code}.csv",parse_dates=["date"]).set_index("date").close
        return data.reindex(market.index).to_numpy()
    lc,mc=benchmark("sh000300"),benchmark("sh000905")
    parts,stocks=[],[]
    for y in YEARS:
        for i in range(1,13):
            with np.load(tr.obj.base.MONTHS/f"{y}-{i:02}.npz",allow_pickle=True) as z:
                frame,stock=replay_month(dict(z),100*y+i,market,prices,lc,mc)
                parts.append(frame)
                stocks.append(stock)
    flows=pd.concat(parts)
    assert np.isfinite(flows[COL]).all().all()
    flows["year"]=flows.issued//100
    flows["holding"]=flows.sell_bp+flows.buy_bp+flows.gap_bp
    np.testing.assert_allclose(flows.holding,flows[["gap_quotes","limit_quotes","normal_quotes"]].sum(axis=1),rtol=0,atol=1e-7)
    np.testing.assert_allclose(flows.observations,flows[["gap_steps","limit_steps","normal_steps"]].sum(axis=1),rtol=0,atol=1e-7)
    flows["gain"]=flows.holding+flows.finance+flows.saved
    flows["index_bp"]=flows.index_sell+flows.index_buy+flows.index_gap
    flows["mid_bp"]=flows.mid_sell+flows.mid_buy+flows.mid_gap
    numeric=COL+["holding","gain","index_bp","mid_bp"]
    annual=flows.groupby(["group","year"])[numeric].sum()/12
    calendar=(flows.groupby(["group","year","realized_month"])[numeric].sum()/12).reset_index()
    cohort=flows.groupby(["group","issued"])[["gain","holding","saved"]].sum().reset_index()
    source=pd.read_csv(PRIOR/"annual.csv").set_index(["group","year"]).loc[annual.index]
    np.testing.assert_allclose(annual[["holding","gain","sell_bp","buy_bp","saved"]],source[["holding","gain","skipped_sell","skipped_buy","saved"]],rtol=0,atol=1e-7)
    annual["post_sell_bp"]=annual.sell_bp/annual.mass_sell
    annual["post_buy_bp"]=-annual.buy_bp/annual.mass_buy
    annual["avg_abs_move_pct"]=annual.abs_return/annual.observations*100
    annual=annual.join(source[["daily_mean_cny","chosen_mean_cny","daily_tail_cny","chosen_tail_cny","tail_gain_bp","names","books"]])
    stock_paths=pd.concat(stocks)
    legs=stock_paths.groupby(["group","year"])[["premium_bp","payoff_bp","daily_hedge_net_bp","chosen_hedge_net_bp"]].sum()/12
    annual=annual.join(legs)
    for strategy in ("daily","chosen"):
        np.testing.assert_allclose(annual.premium_bp-annual.payoff_bp+annual[strategy+"_hedge_net_bp"],
                                   annual[strategy+"_mean_cny"]/(annual.names*300),rtol=0,atol=1e-7)
    combined=stock_paths.groupby(["group","year","code"])[["weight","holding"]].sum()/12
    differences=[]
    for g in tr.ORDER:
        old,new=(annual.loc[g,y] for y in YEARS)
        row=dict(group=g,delta_gain=old.gain-new.gain,delta_holding=old.holding-new.holding,
                 delta_saved=old.saved-new.saved,delta_gap=old.gap_bp-new.gap_bp,
                 delta_finance=old.finance-new.finance,delta_index=old.index_bp-new.index_bp,delta_mid=old.mid_bp-new.mid_bp)
        for side,sgn in (("sell",1),("buy",-1)):
            mass,post="mass_"+side,"post_"+side+"_bp"
            row[side+"_mass_effect"]=sgn*(old[mass]-new[mass])*(old[post]+new[post])/2
            row[side+"_return_effect"]=sgn*(old[mass]+new[mass])*(old[post]-new[post])/2
        np.testing.assert_allclose(row["delta_holding"],row["delta_gap"]+sum(row[a+"_"+b+"_effect"] for a in ("buy","sell") for b in ("return","mass")),atol=1e-7)
        match=pd.concat([combined.loc[g,y].add_suffix(str(y)) for y in YEARS],axis=1,join="inner")
        overlap=match[["weight2014","weight2017"]].min(axis=1)
        row["common_names"],row["overlap_weight"]=len(match),overlap.sum()
        for y in YEARS:
            sy=str(y)
            row["matched_"+sy]=np.average(match["holding"+sy]/match["weight"+sy],weights=overlap)
        differences.append(row)
    for df,name in ((annual.reset_index(),"annual"),(calendar,"realized"),(cohort,"issuance"),(pd.DataFrame(differences),"difference")):
        write(df,name,check)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args().check)
