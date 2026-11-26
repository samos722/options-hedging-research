"""Isolate weekend protection and staggered phase at a fixed 15-quote cadence, stock leg only."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261125_cn_book_cases"))
import stock_paths as original

CACHE = ROOT / "outputs" / HERE.name / "clocks"
GROUPS = ("r100", "small")
RULES = ["daily", "stagger_none", "stagger_WW", "stagger_week_delta", *[f"sync_WW_{p:02d}" for p in range(15)]]
N = 3_000_000.
UNIT = N * 100 / 10_000
SAMPLE = 20
COLS = ["net_delta", "stock_delta", "funding_delta", "total_saved", "linear_saved", "total_paid", "linear_paid",
        "week_abs_gap_sum", "week_gap_count"]
EXEC = ["p95_names", "max_names", "p95_turnover_cny", "max_turnover_cny"]


@njit(cache=True, parallel=True)
def instrument(close, limit, units, delta, width, sd, adv, fix, last, phase, week):
    stocks, days = close.shape
    modes = 19
    results = np.zeros((stocks, modes, 9))
    traded = np.zeros((stocks, modes, days), dtype=np.float64)
    for i in prange(stocks):
        q = np.zeros(modes)
        opened = np.zeros(modes, np.bool_)
        pending = np.zeros(modes, np.bool_)
        previous = 0.
        quotes = -1
        for t in range(last[i]+1):
            px = close[i, t]
            if not np.isfinite(px):
                continue
            quotes += 1
            expiry = t >= fix[i]
            valid = expiry or np.isfinite(delta[i, t])
            target = 0. if expiry else delta[i, t]
            daily_before = q[0]
            for k in range(modes):
                if previous:
                    gap = q[k] - daily_before
                    results[i,k,1] += gap * (px-previous) * N
                    results[i,k,2] -= gap * previous * .02 / 252 * N
                if not valid:
                    continue
                offset = phase[i] if k <= 3 else k-4
                due = False
                dest = q[k]
                if expiry or not opened[k] or k == 0:
                    dest = target
                else:
                    due = ((quotes+offset) % 15 == 0) or pending[k]
                    if due or (k == 3 and week[t]):
                        dest = target
                    elif k != 1 and week[t]:
                        dest = min(max(q[k],target-width[i,t]),target+width[i,t])
                order = original.lot_order(dest-q[k], q[k], expiry, units[i,t], units[i,t])
                blocked = limit[i,t]*order > 0
                pending[k] = due and blocked
                if order and not blocked:
                    results[i,k,5] += original.fee(order,px,sd[i,t],adv[i,t]) * N
                    results[i,k,6] += original.linear_fee(order,px) * N
                    traded[i,k,t] = abs(order)*px*N
                    q[k] += order
                    opened[k] = True
                if week[t] and t > 0 and not expiry:
                    results[i,k,7] += abs(target-q[k])*px*N
                    results[i,k,8] += 1
            previous = px
        for k in range(modes):
            if abs(q[k]) >= 1.e-9:
                results[i,k,0] = np.nan
                continue
            results[i,k,3] = results[i,0,5] - results[i,k,5]
            results[i,k,4] = results[i,0,6] - results[i,k,6]
            results[i,k,0] = results[i,k,1] + results[i,k,2] + results[i,k,3]
    return results, traded


def weights(ids, n):
    return csr_matrix((np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
                      shape=(len(ids), n))


def execution(weights, trades):
    stocks, modes, days = trades.shape
    sizes = weights @ trades.reshape(stocks,-1)
    names = weights @ (trades.reshape(stocks,-1) > 0)
    out = []
    for measures in (names, sizes):
        series = measures.reshape(-1,modes,days)
        out += [np.percentile(series, 95, axis=2).mean(axis=0), series.max(axis=2).mean(axis=0)]
    return np.stack(out, axis=1)


def month(z):
    sub, gross = instrument(z.close, z.tape("limit"), z.units, z.delta, z.width, z.sd, z.adv,
                            z.fix, z.last, z.phase, z.p.week[z.ii])
    assert np.isfinite(sub).all()
    result = {}
    with np.load(original.OUT / f"{z.m}.npz") as ref:
        for g in GROUPS:
            ids = z.books[g]
            accounts = (weights(ids,len(z.valid)) @ sub.reshape(len(z.valid),-1)).reshape(len(ids),len(RULES),-1)
            over, under, funding, linear, impact, _ = ref[g].T
            observed = accounts[:,2,:5]
            expected = np.column_stack([over+under+funding+linear+impact,over+under,funding,linear+impact,linear])
            difference = abs(observed-expected)
            np.testing.assert_allclose(observed, expected, atol=.002, rtol=0)
            result[g+"_check"] = difference.max(axis=0)
            result[g] = accounts
            # Keep all interior exchange sessions; exclude issuance and contractual expiry/unwind.
            result[g+"_execution"] = execution(weights(ids[:SAMPLE],len(z.valid)), gross[:,:,1:z.dt-z.start])
    return result


def es(x):
    values = x.reshape(-1)
    count = len(values)//20
    assert count * 20 == len(values)
    return np.partition(values, count-1)[:count].mean()


def csv(rows, name):
    pd.DataFrame(rows).to_csv(HERE / name, index=False, float_format="%.8f", lineterminator="\n")


def local_examples(panel):
    cases = pd.read_csv(original.HERE / "gain_cases.csv").set_index("group")
    output = []
    for group in GROUPS:
        row = cases.loc[group]
        z = original.cohorts.prepare(panel, int(row.month))
        post, _ = original.standard(z)
        selected = z.books[group][int(row.book0)]
        candidates = []
        for i in selected:
            quotes = np.flatnonzero(np.isfinite(z.close[i]))
            for j, t in enumerate(quotes[1:-1], start=1):
                if t >= z.fix[i] or not z.p.week[z.start+t] or (j+z.phase[i])%15==0:
                    continue
                q, edge = post[i,6,quotes[j-1]], post[i,6,t]
                if abs(edge-q)<1e-9 or not np.isfinite(z.delta[i,t]):
                    continue
                unit = z.units[i,t]
                target = z.delta[i,t]
                band = z.width[i,t]
                at_edge = np.clip(q,target-band,target+band)
                edge_order = original.lot_order(at_edge-q,q,False,unit,unit)
                full_order = original.lot_order(target-q,q,False,unit,unit)
                # Also excludes any full reset caused by retries or initial delayed openings.
                if abs(edge_order-full_order)<1.e-9 or abs(q+edge_order-edge)>1.e-10:
                    continue
                candidates.append((abs(edge_order)*z.close[i,t],i,t,quotes[j+1],q,edge,at_edge,full_order))
        # Select by current order size within this actual book, independent of the next price move.
        notional = np.array([entry[0] for entry in candidates])
        _,i,t,u,q,edge,at_edge,full_order = candidates[np.argmin(abs(notional-np.median(notional)))]
        unit = z.units[i,t]
        px = z.close[i,t]
        daily = post[i,0,t]
        move = z.close[i,u]-px
        results = dict(group=group,month=int(row.month),book_number=int(row.book0)+1,code=z.p.codes[z.valid[i]],
                       date=z.p.dates[z.start+t].date(),next_date=z.p.dates[z.start+u].date(),eligible_events=len(candidates),
                       signal_px_qfq=z.mid[i,t]*z.strike[i,0],close_qfq=px*z.strike[i,0],
                       next_close_qfq=z.close[i,u]*z.strike[i,0],next_return=move/px,
                       delta=z.delta[i,t],half_width=z.width[i,t],prior_delta=q,prior_shares=q*unit,
                       prior_gap=z.delta[i,t]-q,edge_target_delta=at_edge,actual_daily_after_shares=daily*unit)
        for name, quantity in [("hold",0.),("edge",edge-q),("delta",full_order)]:
            results[name+"_order_shares"]=quantity*unit
            results[name+"_post_delta"]=q+quantity
            results[name+"_cost_cny"]=original.fee(quantity,px,z.sd[i,t],z.adv[i,t])*N if quantity else 0.
            results[name+"_next_vs_daily_stock_cny"]=(q+quantity-daily)*move*N
            results[name+"_next_vs_hold_stock_cny"]=quantity*move*N
        output.append(results)
    csv(output,"clock_band_examples.csv")


def aggregate():
    files = sorted(CACHE.glob("??????.npz"))
    assert len(files) == 154
    stats, phase_table, contrasts = [], [], []
    for group in GROUPS:
        paths, execution_totals, gaps = [], [], []
        for file in files:
            with np.load(file) as f:
                paths.append(f[group])
                execution_totals.append(f[group+"_execution"])
                gaps.append(f[group+"_check"])
        arr = np.concatenate(paths,axis=0)
        assert arr.shape == (77000,len(RULES),len(COLS))
        execution_mean = np.mean(execution_totals, axis=0)
        error = np.max(gaps)
        for name, idx in [*[(name,[i]) for i,name in enumerate(RULES)], ("sync_WW_uniform",list(range(4,19)))]:
            # The mixture equally weights books AND phases; keep each outcome before computing its ES.
            cash = arr[:,idx,:].mean(axis=(0,1))
            gain = arr[:,idx,0] / UNIT
            row = dict(group=group, rule=name, ledgers=len(arr), phases=len(idx),
                       gain_bp=cash[0]/UNIT, stock_delta_bp=cash[1]/UNIT, funding_delta_bp=cash[2]/UNIT,
                       saved_bp=cash[3]/UNIT, linear_saved_bp=cash[4]/UNIT, impact_saved_bp=(cash[3]-cash[4])/UNIT,
                       cost_paid_bp=cash[5]/UNIT, linear_paid_bp=cash[6]/UNIT, impact_paid_bp=(cash[5]-cash[6])/UNIT,
                       paired_vs_daily_es_bp=es(gain), mean_phase_es_bp=np.mean([es(gain[:,k]) for k in range(len(idx))]),
                       mean_book_over_phases_es_bp=es(gain.mean(axis=1)),
                       positive_vs_daily_share=np.mean(gain>0), weekend_abs_residual_bp=cash[7]/cash[8]/N*10000,
                       execution_books=154*SAMPLE, max_ref_error_cny=error)
            row.update(zip(EXEC, execution_mean[idx].mean(axis=0)))
            if len(idx)==1 and idx[0]>=4:
                phase_table.append(row)
            else:
                stats.append(row)
        for jid, name in [(1,"stagger_none"),(3,"stagger_week_delta"),(slice(4,None),"sync_WW_uniform")]:
            reference = arr[:,jid,:]
            benchmark = reference.mean(axis=1) if reference.ndim==3 else reference
            d = arr[:,2,:] - benchmark
            across = (arr[:,2,None,0]-reference[:,:,0])/UNIT if reference.ndim==3 else d[:,0]/UNIT
            group_month = d[:,0].reshape(154,500).mean(axis=1)/UNIT
            contrasts.append(dict(group=group, contrast="stagger_WW_minus_"+name,
                                  net_bp=d[:,0].mean()/UNIT, stock_bp=d[:,1].mean()/UNIT,
                                  funding_bp=d[:,2].mean()/UNIT, cost_saved_bp=d[:,3].mean()/UNIT,
                                  paired_vs_control_es_bp=es(across), paired_vs_phase_avg_es_bp=es(d[:,0]/UNIT),
                                  positive_control_outcome_share=(across>0).mean(), negative_control_outcome_share=(across<0).mean(),
                                  positive_same_book_share=(d[:,0]>0).mean(), negative_same_book_share=(d[:,0]<0).mean(),
                                  positive_months=(group_month>0).sum(), negative_months=(group_month<0).sum()))
    csv(stats,"clock_controls.csv")
    csv(phase_table,"clock_sync_phases.csv")
    csv(contrasts,"clock_contrasts.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--months",nargs="*",type=int)
    p.add_argument("--threads",default=3,type=int)
    args=p.parse_args()
    set_num_threads(args.threads)
    CACHE.mkdir(parents=True,exist_ok=True)
    panel=original.load_panel()
    with threadpool_limits(limits=1,user_api="blas"):
        for m in args.months or panel.starts:
            dest=CACHE/f"{m}.npz"
            if m==201601 or dest.exists():
                continue
            values=month(original.cohorts.prepare(panel,m))
            tmp=dest.with_suffix(".partial.npz")
            np.savez(tmp,**values)
            tmp.replace(dest)
            if m%100==11: print(m,flush=True)
    if not args.months:
        local_examples(panel)
        aggregate()


if __name__=="__main__":
    main()
