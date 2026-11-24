"""Cost and whole-book ES after next-session recourse on the prior US 2022 fixed tape."""
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from paired_orders import candidates, us_policy
from split_policy import HERE
from us_portfolios.us_capacity_sizing import lots_for
from us_joint_hedge import BP, EQUITY_SLIPPAGE, Market, commission, full_order
from us_joint_run import Account, COST, replay
from us_risk.us_paired_style import prior_oi, synchronize
from us_market_data.us_style_data import GROUPS, load_reconciled, starts

KEY = ["start","adv_band","cap_band","names","size_rule"]
RULES = ["daily","paired_orders","forced_even","two_cost"]
TARGET = ("low","small",100)
COST_TOL_BP = 1e-10


@dataclass
class SecondSession:
    target: np.ndarray
    limit: np.ndarray
    gamma_missing: int


def forecast(signal, gamma, lots, adv, scene, *, max_adv_fraction=.01):
    valid = np.isfinite(gamma) & (gamma >= 0)
    slope = np.where(valid,gamma,0.)
    n = len(lots)
    delta = np.clip(signal[None,:] + slope*(scene.p2[:,:n]-scene.p1[:,:n]), 0., 1.)
    target = np.zeros_like(scene.p2)
    target[:,:n] = np.floor(100*lots*delta+.5)
    limit = np.floor(max_adv_fraction*adv/scene.p2)
    return SecondSession(target,limit,int((~valid).sum()))


class StudyMarket(Market):
    def __init__(self,data,counts):
        super().__init__(data,initial_lots=counts,existing_mark=True)
        self.lag_source_gamma = data.gamma.to_numpy(dtype=float,copy=True)

    def scenario(self,k,inputs):
        scene = super().scenario(k,inputs)
        scene.k = k
        if k%2 == 1:
            assert inputs[-1] and self.regular[k]
            scene.recourse = forecast(self.signals["preclose"][k],self.lag_source_gamma[k-1],
                                      self.contracts[k],self.adv[k-1],scene)
        return scene


def two_step(orders, book, scene):
    """Costs and terminal wealth in USD. Inputs are the causal two-step scenario and current account."""
    rate = scene.half+EQUITY_SLIPPAGE
    first_funding = max(-book.cash,0.)*scene.first_rate
    first_fee = abs(orders)@(scene.p1*rate).T + commission(orders)[:,None]
    first_cash = book.cash-first_funding-orders@scene.p1.T-first_fee
    second_funding = scene.second_rate*np.maximum(-first_cash,0.)
    held = book.held[None,:]+orders
    future = scene.recourse
    q = np.clip(future.target[None,:,:]-held[:,None,:], -future.limit, future.limit)
    assert np.all(held[:,None,:]+q>=0) and np.equal(q,np.rint(q)).all()
    # The recourse trade is marked at its execution midpoint. Only charges survive in end wealth.
    second_fee = np.einsum("osn,sn->os",abs(q),scene.p2*rate) + commission(q)
    wealth = first_cash - second_funding + held@scene.p2.T + book.receivable - book.origin - scene.liability - second_fee
    spend = first_funding + first_fee + second_funding + second_fee
    return top_mean(-wealth), spend.mean(axis=1), second_fee.mean(axis=1)


def new_policy(m,book,info,scene,budget,ref,ref_order):
    if scene.k%2 == 0:
        return full_order(book,info), dict(stock="full",overlay="close",infeasible=False,
                                            forecast_excess_usd=0.,pairs=0,available_pairs=0)
    spot,_,_,half,_ = info
    full = full_order(book,info)
    q = full[:m.n]
    direct = np.abs(q*spot[:m.n])*(half[:m.n]+EQUITY_SLIPPAGE) + np.maximum(.005*abs(q),.35*(q!=0))
    orders = candidates(full,q*spot[:m.n],direct,m.stock_cov)
    es, outlay, second_fee = two_step(orders,book,scene)
    ref_es = two_step(ref_order[None,:],ref,scene)[0][0]
    passing = np.flatnonzero(es<=ref_es+1e-7*m.net_notional/BP)
    pick = 0
    if len(passing):
        cutoff = outlay[passing].min()+COST_TOL_BP*m.net_notional/BP
        pick = int(passing[outlay[passing]<=cutoff][0])
    return orders[pick].copy(),dict(stock="two_cost",overlay="close",infeasible=not len(passing),pairs=pick,
        available_pairs=len(orders)-1,forecast_excess_usd=es[pick]-ref_es,
        feasible_prefixes=len(passing),predicted_daily_es_bp=ref_es*BP/m.net_notional,
        predicted_selected_es_bp=es[pick]*BP/m.net_notional,
        predicted_cost_saving_vs_own_full_bp=(outlay[0]-outlay[pick])*BP/m.net_notional,
        predicted_catchup_cost_bp=second_fee[pick]*BP/m.net_notional,gamma_missing=scene.recourse.gamma_missing)


def forced_even(m,book,info,scene,budget,ref,ref_order):
    if scene.k%2:
        return us_policy(m,book,info,scene,budget,ref,ref_order)
    return full_order(book,info),dict(stock="full",overlay="close",infeasible=False,
            forecast_excess_usd=0.,pairs=0,available_pairs=0)


def replay_one(data,counts,fallback):
    market = StudyMarket(data,counts)
    w, journal, traces = replay(market,"preclose",debug=True,fallback=fallback,
                additional={"paired_orders":us_policy,"two_cost":new_policy,"forced_even":forced_even},
                method_budgets=dict.fromkeys(RULES,0))
    # Reconstruct cash/positions from the recorded order stream independently of the strategy choices.
    books = {rule:Account(market) for rule in RULES}
    payouts = {rule:{} for rule in RULES}
    by_order = {(k,rule):order for k,rule,order in traces}
    check = journal.set_index(["k","method"])
    option_end = 100*(market.contracts[-1]@((market.option_ask[-1]+market.option_bid[-1])/2))
    source_mid = (data.option_bid.iloc[-1] + data.option_ask.iloc[-1])/2
    expected_end = -100*(market.contracts[-1]@source_mid.to_numpy())
    np.testing.assert_allclose(-option_end,expected_end,rtol=1e-12)
    for k in range(1,len(market.dates)):
        info = market.context(k,"preclose")
        prior = {rule:b.cash for rule,b in books.items()}
        for rule,b in books.items():
            b.held *= market.splits[k]
            order = by_order[k,rule]
            if fallback or rule == "daily" or (rule in ("forced_even","two_cost") and k%2==0):
                np.testing.assert_array_equal(order,full_order(b,info))
            assert np.equal(order,np.rint(order)).all() and (abs(order)<=info[2]).all() and (b.held+order>=0).all()
            expected_cash = prior[rule]
            paid = financing = 0.
            for date in pd.date_range(market.dates[k-1]+pd.Timedelta(days=1),market.dates[k]):
                carry = max(-expected_cash,0.)*.05/365
                financing += carry
                expected_cash -= carry
                for j,pay,rate in market.events.get(date,[]):
                    earned = b.held[j]*rate
                    payouts[rule][pay] = payouts[rule].get(pay,0.)+earned
                deposit = payouts[rule].pop(date,0.)
                expected_cash += deposit
                paid += deposit
            pre_cost = b.cost.copy()
            b.record(market,k,order)
            r = check.loc[(k,rule)]
            np.testing.assert_allclose([b.pnl*BP/market.net_notional,b.cash*100/market.net_notional],
                                       [r.wealth_bp,r.cash_pct],atol=1e-8)
            # Actual trade cash uses signed fills at midpoint + spread, slippage and commission.
            filled = np.where(market.tradeable[k],order,0.)
            charges = sum(b.cost[c]-pre_cost[c] for c in COST)
            spread = abs(filled)@((market.ask[k]-market.bid[k])/2)
            slippage = abs(filled)@market.mid[k]*EQUITY_SLIPPAGE
            direct = spread+slippage+commission(filled)
            np.testing.assert_allclose(expected_cash-filled@market.mid[k]-direct,b.cash,rtol=1e-12,atol=1e-6)
            np.testing.assert_allclose([financing+direct,sum(payouts[rule].values())],[charges,b.receivable],atol=1e-6)
            journal.loc[(journal.k==k)&journal.method.eq(rule),["actual_tickets","actual_funding_bp",
                "cash_dividend_paid_bp","actual_trade_cost_bp"]] = [
                np.count_nonzero(filled),(b.cost["funding"]-pre_cost["funding"])*BP/market.net_notional,
                paid*BP/market.net_notional,(charges-b.cost["funding"]+pre_cost["funding"])*BP/market.net_notional]
        if not fallback and k==1:
            np.testing.assert_array_equal(by_order[k,"paired_orders"],by_order[k,"forced_even"])
    for rule,b in books.items():
        direct = b.cash+b.receivable+b.held@market.mid[-1]-option_end-b.origin
        row = w[w.method.eq(rule)].iloc[0]
        np.testing.assert_allclose([direct*BP/market.net_notional,b.tickets],[row.alt_pnl_bp,row.tickets],atol=1e-8)
    pairs = journal.groupby("method").pairs.sum() if "pairs" in journal else pd.Series(dtype=float)
    w["deferred_pairs"] = w.method.map(pairs).fillna(0)
    choices = journal.stock.isin(["paired","two_cost"]).groupby(journal.method).sum()
    w["discretionary_decisions"] = w.method.map(choices).astype(int)
    w["initial_contracts"] = int(market.contracts[0].sum())
    w["option_mark_change_bp"] = (100*(market.contracts[0]@market.option_mid[0])-option_end)*BP/market.net_notional
    return w,journal


def sizes(data,oi):
    n = len(data.names)
    unit = 100*data.stock_mid.iloc[0].to_numpy()
    for label, cost in [("one_contract",None),("fixed_total",5e6/n),("per_name",100e3)]:
        yield label,(np.ones(n) if cost is None else np.maximum(1,np.floor(cost/unit+.5))),"formed"
    counts,status = lots_for(unit,oi,.10)
    yield "oi_10pct",counts,status


def study_group(adv,cap,n):
    from provider_audit import OUT
    window, journal, coverage = [], [], []
    for start in starts():
        meta = dict(start=start,adv_band=adv,cap_band=cap,names=n)
        z = load_reconciled(start,n,adv,cap)
        if not z.reconciled_ready:
            coverage.append(meta | dict(status="market_or_contract_unverified",reason=z.status))
            continue
        assert z.preclose_ready and z.etf_preclose_ready and z.regular_session.iloc[1:].all()
        strict = not z.history_complete
        synchronized_days = synchronize(start,z)
        fallback = not z.history_complete
        assert not fallback or strict
        z.block_unknown_capacity = strict or z.block_unknown_capacity
        oi = prior_oi(start).reindex(z.names).to_numpy()
        cache = {}
        for label,counts,status in sizes(z,oi):
            base = meta | dict(size_rule=label,status=status,strict_fallback=strict,
                            fallback=fallback,synchronized_days=synchronized_days,
                            preclose_used=int(z.preclose_used.iloc[1:].sum().sum()))
            if counts is not None:
                base.update(known_prior_oi=int(np.isfinite(oi).sum()),names_over_prior_oi=int((counts>oi).sum()),
                            names_over_tenth_prior_oi=int((counts>.10*oi).sum()))
            coverage.append(base)
            if counts is None:
                continue
            for variant, f in [("synchronized",fallback),("strict",strict)]:
                key = tuple(counts),f
                if key not in cache:
                    cache[key] = replay_one(z,counts,f)
                w,j = cache[key]
                window.append(w.assign(**base,history_rule=variant,daily_fallback=f))
                # Daily records for the fixed-notional book retain the actual transaction and cash audit.
                if label=="fixed_total":
                    journal.append(j.assign(**meta,history_rule=variant,daily_fallback=f))
    root = OUT/"us_two_session_2022"
    root.mkdir(exist_ok=True)
    for name,rows in [("windows",window),("journal",journal),("coverage",coverage)]:
        f = pd.DataFrame(rows) if name == "coverage" else pd.concat(rows,ignore_index=True)
        f.to_pickle(root/f"{adv}_{cap}_{n}_{name}.pkl")
    print(adv,cap,n,"completed",len(coverage),"capacity records",flush=True)
    return pd.concat(window,ignore_index=True)


def aggregate():
    from provider_audit import OUT
    root = OUT/"us_two_session_2022"
    def table(field):
        frames = [pd.read_pickle(root/f"{a}_{c}_{n}_{field}.pkl") for a,c in GROUPS for n in (50,100)]
        return pd.concat(frames,ignore_index=True)
    w,j,c = (table(name) for name in ("windows","journal","coverage"))
    assert not w.duplicated(KEY+["method","history_rule"]).any()
    assert not c.duplicated(KEY).any()
    oldcov = pd.read_csv(HERE/"us_paired_style_synchronized_coverage.csv")
    match = oldcov.merge(c,on=KEY,how="outer",validate="one_to_one",indicator=True)
    assert match._merge.eq("both").all() and match.status_x.eq(match.status_y).all()
    for col in ("strict_fallback","fallback","known_prior_oi","names_over_prior_oi","names_over_tenth_prior_oi","synchronized_days"):
        pd.testing.assert_series_equal(match[col+"_x"],match[col+"_y"],check_names=False,check_dtype=False)
    for label,suffix in [("synchronized","_synchronized"),("strict","")]:
        prior=pd.read_csv(HERE/f"us_paired_style{suffix}_windows.csv.gz")
        ow=w[w.history_rule.eq(label) & w.method.isin(["daily","paired_orders"])]
        both=prior.merge(ow,on=KEY+["method"],validate="one_to_one",how="outer",indicator=True)
        assert both._merge.eq("both").all()
        assert both.fallback_x.eq(both.daily_fallback).all()
        for col in ("daily_pnl_bp","alt_pnl_bp","net_gain_bp","tickets","cost_saved_bp","gross_holding_gain_bp",
                    "deferred_pairs","daily_peak_debt_pct","alt_peak_debt_pct",*[v+"_bp" for v in COST]):
            np.testing.assert_allclose(both[col+"_x"],both[col+"_y"],atol=1e-7,rtol=1e-10,err_msg=col)
    np.testing.assert_allclose(w.net_gain_bp,w.alt_pnl_bp-w.daily_pnl_bp,atol=1e-8)
    np.testing.assert_allclose(w[w.daily_fallback].net_gain_bp,0.,atol=1e-8)
    old = w[w.method.eq("paired_orders")].set_index(KEY+["history_rule"]).alt_pnl_bp
    control = w[w.method.eq("forced_even")].set_index(KEY+["history_rule"]).alt_pnl_bp
    w = w.join(old.rename("old_pnl_bp"),on=KEY+["history_rule"]).join(control.rename("forced_pnl_bp"),on=KEY+["history_rule"])
    w["gain_vs_paired_bp"] = w.alt_pnl_bp - w.old_pnl_bp
    w["gain_vs_forced_bp"] = w.alt_pnl_bp - w.forced_pnl_bp
    summaries = []
    groups = ["history_rule","adv_band","cap_band","names","size_rule","method"]
    for key,g in w.groupby(groups):
        for sample,data in [("all_formed",g),("full_history",g[~g.daily_fallback]),("actually_deferred",g[g.deferred_pairs>0])]:
            if data.empty:
                continue
            a,b = top_mean(-np.stack([data.daily_pnl_bp,data.alt_pnl_bp]))
            summaries.append(dict(zip(groups,key))|dict(sample=sample,windows=len(data),fallback=int(data.daily_fallback.sum()),
                actual_deferral_windows=int(data.deferred_pairs.gt(0).sum()),gain_bp=data.net_gain_bp.mean(),
                gain_vs_old_bp=data.gain_vs_paired_bp.mean(),gain_vs_forced_bp=data.gain_vs_forced_bp.mean(),
                gross_bp=data.gross_holding_gain_bp.mean(),cost_saved_bp=data.cost_saved_bp.mean(),
                daily_tail_loss_bp=a,alt_tail_loss_bp=b,es_change_bp=b-a,tail_mass=.05*len(data),
                daily_worst_start=data.loc[data.daily_pnl_bp.idxmin(),"start"],alt_worst_start=data.loc[data.alt_pnl_bp.idxmin(),"start"],
                daily_tickets=data.daily_tickets.mean(),alt_tickets=data.tickets.mean(),
                deferred_pairs=data.deferred_pairs.mean(),infeasible=data.infeasible.sum(),
                discretionary_decisions=data.discretionary_decisions.sum(),
                max_names_over_prior_oi=data.names_over_prior_oi.max(),
                max_names_over_tenth_prior_oi=data.names_over_tenth_prior_oi.max()))
    for file,frame in [("coverage.csv",c),("summary.csv",pd.DataFrame(summaries)),("windows.csv.gz",w),("journal.csv.gz",j)]:
        opts = {"compression":{"method":"gzip","mtime":0}} if file.endswith("gz") else {}
        frame.to_csv(HERE/("us_two_session_"+file),index=False,float_format="%.12g",**opts)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--group",nargs=3,metavar=("ADV","CAP","N"))
    parser.add_argument("--aggregate",action="store_true")
    args=parser.parse_args()
    # A changed or missing licensed cache must stop execution rather than launch a new WRDS job.
    with patch("us_option_pilot.connect",side_effect=RuntimeError("Required 2022 cache absent or changed")):
        if args.aggregate:
            aggregate()
        elif args.group:
            adv,cap,n=args.group
            assert (adv,cap) in GROUPS and n in ("50","100")
            study_group(adv,cap,int(n))
        else:
            for a,c,n in [TARGET,*[(a,c,n) for a,c in GROUPS for n in (50,100) if (a,c,n)!=TARGET]]:
                study_group(a,c,n)
            aggregate()
