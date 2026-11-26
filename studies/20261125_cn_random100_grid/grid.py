"""Replay all random-100 clocks, preserve the original stock and ETF order simulators."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261125_cn_mechanisms"))
from clocks import CACHE as CLOCKS, execution, weights
import stock_paths as sp
from check_picks import LOCAL as FROZEN, old
from etf_paths import OUT as ETF27

OUT = ROOT / "outputs" / HERE.name
N = sp.N
PERIODS = 30
MONEY_COLS = ("stock_price", "stock_funding", "stock_linear_saved", "stock_impact_saved", "etf_price", "etf_funding")
LOAD_COLS = ("p95_names", "max_names", "p95_turnover_cny", "max_turnover_cny")


@njit(cache=True, parallel=True)
def stock_flows(close, daily_post, path, days):
    """Accrue yesterday's shares to the next observed close, including the financing tick."""
    names, rules, length, _ = path.shape
    flows = np.zeros((names,rules,2))
    sizes = np.zeros((names,rules,days-1))
    for i in prange(names):
        for k in range(rules):
            prior_daily = prior_path = previous_close = 0.
            for t in range(length):
                px = close[i,t]
                if not np.isfinite(px):
                    continue
                if previous_close:
                    gap = (prior_path-prior_daily)*N
                    flows[i,k,0] += gap*(px-previous_close)
                    flows[i,k,1] -= gap*(.02/252)*previous_close
                held = path[i,k,t,0]
                if 0<t<days:
                    sizes[i,k,t-1] = abs(held-prior_path)*px*N
                prior_path, prior_daily, previous_close = held, daily_post[i,t], px
    return flows,sizes


@njit(cache=True, parallel=True)
def etf_flows(goals, tape):
    """One-sided weekend overlay; use round 21/22's original round-lot/order/cash kernel."""
    books,rules,days = goals.shape
    result=np.zeros((books,rules,4))
    for b in prange(books):
        for k in range(rules):
            detail=np.zeros((days,3))
            net,paid,linear=old.fund_path(goals[b,k],tape,1.,1,detail)
            gross = detail[:,0].sum()
            funding = detail[:,1].sum()
            settled = np.isfinite(net) and abs(gross+funding-paid-net)<=.001 and abs(detail[:,2].sum()-paid)<=.001
            result[b,k,0] = gross if settled else np.nan
            result[b,k,1] = funding
            result[b,k,2] = linear
            result[b,k,3] = paid-linear
    return result


def compare(observed, expected):
    np.testing.assert_allclose(observed,expected,rtol=0,atol=.002)
    return float(np.max(abs(observed-expected)))


def month(z,fund):
    ids=z.books["r100"]
    count=len(ids)
    w=weights(ids,len(z.valid))
    sample=weights(ids[:20],len(z.valid))
    base, base_plan, base_trail=old.stock_run(z,[(2,1,0)],details=True)
    base=base[:,0]
    daily=(w @ base)[:,0]
    base_post=np.ascontiguousarray(base_trail[:,0,:,0])
    del base_trail
    beta,tape=old.fund_inputs(z,fund)
    days=len(tape)
    weeks=np.flatnonzero(tape[:,7])
    base_week=base_plan[:,0,:][:,weeks]
    del base_plan
    money=np.zeros((count,PERIODS,2,2,6))
    etf_cost=np.zeros((count,PERIODS,2,2,2))
    load=np.zeros((PERIODS,2,4))
    stock_error=0.
    for start in range(1,PERIODS+1,5):
        stop=min(start+5,PERIODS+1)
        K=2*(stop-start)
        specs=[(0 if ww else 3,p,2 if ww else 0) for p in range(start,stop) for ww in (0,1)]
        cash,plan,trail=old.stock_run(z,specs,details=True)
        flows,sizes=stock_flows(z.close,base_post,trail,z.dt-z.start)
        del trail
        saved=base[:,None,1:]-cash[:,:,1:]
        stock_error=max(stock_error,compare(flows.sum(axis=2)+saved[:,:,0],cash[:,:,0]-base[:,None,0]))
        parts=np.dstack((flows,saved[:,:,1],saved[:,:,0]-saved[:,:,1]))
        accounts=(w @ parts.reshape(len(z.valid),-1)).reshape(count,K,4)
        # Non-weekend targets are exactly zero. Project the sparse weekly marks into the books first.
        difference=(base_week[:,None,:]-plan[:,:,weeks])*(beta*N)[:,None,None]
        weekly=(w @ difference.reshape(len(z.valid),-1)).reshape(count,K,len(weeks))
        del plan
        goals=np.zeros((count,K,days))
        goals[:,:,weeks]=np.maximum(weekly,0.)
        overlay=etf_flows(goals,tape)
        if not np.isfinite(overlay).all():
            raise ValueError(f"ETF settlement or mark/funding/cost mismatch in {z.m}, period {start}-{stop-1}")
        sl=slice(start-1,stop-1)
        stocks=accounts.reshape(count,stop-start,2,4)
        money[:,sl,:,0,:4]=stocks
        money[:,sl,:,1,:4]=stocks
        overlay=overlay.reshape(count,stop-start,2,4)
        money[:,sl,:,1,4:]=overlay[:,:,:,:2]
        etf_cost[:,sl,:,1]=overlay[:,:,:,2:]
        load[sl]=execution(sample,sizes).reshape(stop-start,2,4)
    # Period 1 is the daily benchmark in all four switch combinations.
    p1_error=max(compare(money[:,0],0.), compare(etf_cost[:,0],0.))
    with np.load(FROZEN/f"{z.m}.npz") as f, np.load(sp.OUT/f"{z.m}.npz") as s, np.load(ETF27/f"{z.m}.npz") as e:
        pair=f["r100"]
        base_error=compare(daily,pair[:,0,0])
        ref=s["r100"]
        p15_stock_error=compare(money[:,14,1,0,:4],np.column_stack((ref[:,0]+ref[:,1],ref[:,2:5])))
        fund_cash=e["r100"]
        p15_etf_error=max(compare(money[:,14,1,1,4:],fund_cash[:,:2]),compare(etf_cost[:,14,1,1],
                              np.column_stack((fund_cash[:,3],fund_cash[:,2]-fund_cash[:,3]))))
        net=money[:,14,1,1].sum(axis=1)-etf_cost[:,14,1,1].sum(axis=1)
        net_error=compare(net,pair[:,1,0]-daily)
    with np.load(CLOCKS/f"{z.m}.npz") as f:
        cash28=f["r100"][:,[1,2],:]
        stock15=money[:,14,:,0,:4]
        p15_no_guard_error=compare(stock15,np.stack((cash28[:,:,1],cash28[:,:,2],cash28[:,:,4],cash28[:,:,3]-cash28[:,:,4]),axis=2))
        load_error=compare(load[14],f["r100_execution"][[1,2]])
    checks=[stock_error,base_error,p1_error,p15_stock_error,p15_no_guard_error,p15_etf_error,net_error,load_error]
    return dict(daily=daily,money=money,etf_cost=etf_cost,exec_load=load,checks=np.array(checks),
                check_names=np.array(["contract_net_cny","daily_cny","period1_cny","period15_stock27_cny",
                                      "period15_stock28_cny","period15_etf27_cny","period15_net26_cny","period15_load28"]),
                money_names=np.array(MONEY_COLS),load_names=np.array(LOAD_COLS),etf_cost_names=np.array(["etf_linear","etf_impact"]))


def check_archive():
    """Cross-check overlapping grid settings against the round-20, 21 and 22 random-100 ledgers."""
    fix = HERE.parent / "20261125_cn_factor_fix"
    changed = set(json.loads((fix/"affected_months.json").read_text()))
    refs = {"20261124_cn_963_intraday/books_final": [(f"every{p}",p,0,0) for p in (2,3,5,7,10,15,20,30)],
            "20261124_cn_tail_repair": [(f"A{p}W_100_none_0_none",p,1,0) for p in (3,5,10,15)],
            "20261124_cn_tail_frontier": [(f"all-{p}-base-{overlay}",p,1,e) for p in (3,7,15,20)
                                         for overlay,e in (("none",0),("159915_long",1))]}
    maxima = {}
    files=sorted(OUT.glob("??????.npz"))
    if len(files)!=154:
        raise ValueError(f"The archive comparison expects 154 monthly ledgers, found {len(files)}")
    for file in files:
        root=ROOT/"outputs"
        if int(file.stem) in changed:
            root=root/fix.name
        with np.load(file) as data, np.load(FROZEN/file.name) as frozen:
            money=data["money"]
            paid=data["etf_cost"]
            base=frozen["r100"][:,0]
        for study, settings in refs.items():
            with np.load(root/study/file.name) as archive:
                names=list(archive["names"])
                cash=archive["r100"]
            for name,p,ww,e in settings:
                parts=money[:,p-1,ww,e]
                cost=paid[:,p-1,ww,e]
                candidate=base.copy()
                candidate[:,0]+=parts.sum(axis=1)-cost.sum(axis=1)
                candidate[:,1]+=cost.sum(axis=1)-parts[:,2:4].sum(axis=1)
                candidate[:,2]+=cost[:,0]-parts[:,2]
                reference=cash[:,names.index(name)]
                compare(candidate,reference)
                key=(study,name,p,ww,e)
                maxima[key]=np.maximum(maxima.get(key,np.zeros(3)),abs(candidate-reference).max(axis=0))
    with (HERE/"grid_reconciliation.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("study","rule","period","ww","etf","books","max_net_error_cny","max_cost_error_cny","max_linear_error_cny"))
        for (study,name,p,ww,e),errors in maxima.items():
            writer.writerow((study,name,p,ww,e,77000,*[f"{v:.12g}" for v in errors]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months",nargs="*",type=int)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--check-archive",action="store_true",help="check complete grid against original cash caches")
    args=parser.parse_args()
    if args.check_archive:
        check_archive()
        return
    set_num_threads(args.threads)
    OUT.mkdir(parents=True,exist_ok=True)
    panel=sp.load_panel()
    fund=old.fund("159915")
    with threadpool_limits(limits=1,user_api="blas"):
        for m in args.months or panel.starts:
            dest=OUT/f"{m}.npz"
            if m==201601 or dest.exists():
                continue
            start=perf_counter()
            values=month(sp.cohorts.prepare(panel,m),fund)
            temp=dest.with_suffix(".partial.npz")
            np.savez(temp,**values)
            temp.replace(dest)
            print(f"{m} {perf_counter()-start:.2f}s",flush=True)
    if not args.months:
        check_archive()


if __name__=="__main__":
    main()
