"""Calendar-day financed, dividend-pay-date equity and listed-call ledgers for 2023."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from provider_audit import OUT
from split_policy import HERE
from us_market_data.us_forward import ROOT, WINDOWS, calendar
from us_option_pilot import cached, fetch_book

CACHE = OUT/"us_cost_2023"


@dataclass(frozen=True)
class Costs:
    funding: float = .05
    commission: bool = True
    stock_slippage_bp: float = 1.
    option_slippage_per_share: float = .01


SCENARIOS = {
    "zero_added": Costs(0,False,0,0),
    "illustrative": Costs(),
    "funding_0": Costs(funding=0),
    "funding_2p5": Costs(funding=.025),
    "funding_10": Costs(funding=.10),
    "no_commission": Costs(commission=False),
    "no_extra_slippage": Costs(stock_slippage_bp=0,option_slippage_per_share=0),
    "higher_slippage": Costs(stock_slippage_bp=3,option_slippage_per_share=.02),
}
COST_FIELDS = ["stock_spread","option_spread","stock_commission","option_commission",
               "stock_slippage","option_slippage","financing"]
ECONOMIC_FIELDS = ["stock_price_gain","option_mid_gain","dividend_earned"]
DIST_SQL = """SELECT d.permno,d.disexdt,d.disseqnbr,d.disdivamt,d.dispaydt,d.dispaymenttype,d.distype
 FROM unnest(%s::integer[],%s::date[]) AS k(permno,exdate)
 JOIN crsp.stkdistributions d ON d.permno=k.permno AND d.disexdt=k.exdate
 ORDER BY d.disexdt,d.permno,d.disseqnbr"""


def payment_dates(bundles):
    keys = []
    for start,(_,_,_,stocks,_) in bundles.items():
        amount = stocks.dlyorddivamt.fillna(0)+stocks.dlynonorddivamt.fillna(0)
        keys.append(stocks.loc[amount.ne(0)&stocks.date.gt(start),["permno","date"]])
    keys = pd.concat(keys).drop_duplicates().sort_values(["date","permno"])
    events = cached("known_exdate_payments",DIST_SQL,
                    (keys.permno.astype(int).tolist(),keys.date.tolist()),CACHE)
    assert events.dispaymenttype.eq("USD").all() and events.dispaydt.notna().all()
    assert events.dispaydt.ge(events.disexdt).all()
    return events


def previous_reference():
    strict = pd.read_csv(HERE/"us_forward_windows.csv")
    added = pd.read_csv(HERE/"us_forward_actions_windows.csv")
    return pd.concat([strict.loc[~strict.start.isin(added.start)],added]).set_index(["start","names"])


def holdings_flows(bundle, dates, n, h, boundary, events):
    _,book,options,stocks,_ = bundle
    members = book.iloc[:n]
    def stock(field):
        return stocks.pivot(index="date",columns="permno",values=field).loc[dates,members.permno].to_numpy()
    def call(field):
        return options.pivot(index="date",columns="optionid",values=field).loc[dates,members.optionid].to_numpy()
    bid,ask = stock("dlybid"),stock("dlyask")
    mids = (bid+ask)/2
    ob,oa = call("best_bid"),call("best_offer")
    om = (oa+ob)/2
    delta = pd.DataFrame(call("delta"))
    signals = delta.where(delta.ge(0)&delta.le(1)).ffill()
    targets = np.floor(100*signals.shift(1)+.5)
    targets.iloc[0] = np.floor(100*signals.iloc[0]+.5)
    targets.loc[(np.arange(len(dates))%h!=0)&(np.arange(len(dates))!=len(dates)-1)] = np.nan
    held = targets.ffill().to_numpy()
    assert (held>=0).all()
    flat = boundary=="flat_to_flat"
    if flat:
        held[-1] = 0
    transfer = 0 if flat else held[0]@mids[0]
    initial_order = held[:1] if flat else np.zeros((1,n))
    orders = np.concatenate([initial_order,np.diff(held,axis=0)])
    notion = 100*mids[0].sum()
    div = np.nan_to_num(stock("dlyorddivamt"))+np.nan_to_num(stock("dlynonorddivamt"))
    dates = pd.to_datetime(dates)
    private_positions = pd.DataFrame({
        "start": str(dates[0].date()),"names":n,"frequency":h,"boundary":boundary,
        "date":np.repeat(dates,n),"permno":np.tile(members.permno,len(dates)),
        "optionid":np.tile(members.optionid,len(dates)),"shares_at_close":held.ravel().astype(int),
        "signed_stock_order":orders.ravel().astype(int),
    })
    flows = []
    payments = defaultdict(float)
    share_index = {int(p):i for i,p in enumerate(members.permno)}
    local = events.loc[events.permno.isin(members.permno)&events.disexdt.gt(str(dates[0].date()))
                       &events.disexdt.le(str(dates[-1].date()))]
    for k,d in enumerate(dates):
        amt = np.zeros(n)
        for e in local.loc[local.disexdt.eq(str(d.date()))].itertuples():
            j = share_index[e.permno]
            amt[j] += e.disdivamt
            payments[pd.Timestamp(e.dispaydt)] += held[k-1,j]*e.disdivamt
        if k:
            np.testing.assert_allclose(amt,div[k],atol=1e-8)
        order = orders[k]
        q = abs(order)
        opt_flow = 100*(ob[0].sum() if k==0 else -oa[-1].sum() if k==len(dates)-1 else 0)
        opt_spread = 100*((om[0]-ob[0]).sum() if k==0 else (oa[-1]-om[-1]).sum() if k==len(dates)-1 else 0)
        flows.append(dict(date=d,stock_mid_cash=-order@mids[k],stock_valuation=held[k]@mids[k],
            stock_price_gain=held[k-1]@(mids[k]-mids[k-1]) if k else 0,
            option_mid_gain=100*(om[k-1]-om[k]).sum() if k else 0,option_cash=opt_flow,
            option_valuation=-100*om[k].sum() if k<len(dates)-1 else 0,
            dividend_earned=held[k-1]@amt if k else 0,
            stock_spread=q@((ask[k]-bid[k])/2),option_spread=opt_spread,
            stock_turnover=q@mids[k],stock_tickets=np.count_nonzero(q),shares_traded=q.sum(),
            stock_commission_basis=np.maximum(.005*q,.35*(q>0)).sum(),
            option_contract_sides=n if k in (0,len(dates)-1) else 0,
            capital_transfer=transfer if k==0 else 0,stock_shares=held[k].sum(),
            stock_names_held=np.count_nonzero(held[k])))
    flows = pd.DataFrame(flows).set_index("date")
    daily = flows.reindex(pd.date_range(dates[0],dates[-1],freq="D"))
    state = ["stock_valuation","option_valuation","stock_shares","stock_names_held"]
    daily[state] = daily[state].ffill()
    daily["market_open"] = daily.index.isin(dates)
    daily = daily.fillna(0)
    daily["dividend_paid"] = [payments[d] for d in daily.index]
    return daily,notion,private_positions


def ledger(flows,nominal,costs,keys):
    cash = receivable = previous_pnl = 0.
    journal = []
    for step,r in enumerate(flows.itertuples()):
        funding_base = max(-cash,0) if step else 0
        financing = funding_base*costs.funding/365
        sc = r.stock_commission_basis if costs.commission else 0
        oc = .65*r.option_contract_sides if costs.commission else 0
        ss = costs.stock_slippage_bp*1e-4*r.stock_turnover
        os = costs.option_slippage_per_share*100*r.option_contract_sides
        receivable += r.dividend_earned-r.dividend_paid
        cash += (r.stock_mid_cash-r.stock_spread +r.option_cash+r.dividend_paid
                 -r.capital_transfer-sc-oc-ss-os-financing)
        pnl = cash+receivable+r.stock_valuation+r.option_valuation
        net_change = (r.stock_price_gain+r.option_mid_gain+r.dividend_earned-r.stock_spread
                      -r.option_spread-sc-oc-ss-os-financing)
        np.testing.assert_allclose(pnl-previous_pnl,net_change,atol=1e-8)
        previous_pnl = pnl
        journal.append(dict(**keys,date=r.Index.date().isoformat(),market_open=r.market_open,
            notional_usd=nominal,stock_names_held=r.stock_names_held,stock_shares_held=r.stock_shares,
            stock_tickets=r.stock_tickets,shares_traded=r.shares_traded,stock_turnover=r.stock_turnover,
            option_contract_sides=r.option_contract_sides,stock_valuation=r.stock_valuation,
            option_valuation=r.option_valuation,stock_mid_trade_cash=r.stock_mid_cash,option_trade_cash=r.option_cash,
            inherited_inventory_transfer=r.capital_transfer,stock_price_gain=r.stock_price_gain,
            option_mid_gain=r.option_mid_gain,dividend_earned=r.dividend_earned,dividend_paid=r.dividend_paid,
            receivable=receivable,trade_date_cash_usd=cash,funding_base=funding_base,
            stock_spread=r.stock_spread,option_spread=r.option_spread,stock_commission=sc,
            option_commission=oc,stock_slippage=ss,option_slippage=os,stock_borrow=0.,financing=financing,
            cumulative_pnl_usd=pnl,cumulative_pnl_bp=pnl*1e4/nominal))
    day = pd.DataFrame(journal)
    w = dict(**keys,notional_usd=nominal,calendar_days=len(day)-1,
             cumulative_pnl_usd=pnl,cumulative_pnl_bp=pnl*1e4/nominal,
             stock_tickets=int(day.stock_tickets.sum()),stock_shares_traded=int(day.shares_traded.sum()),
             option_contract_sides=int(day.option_contract_sides.sum()),
             stock_turnover_notional=day.stock_turnover.sum()/nominal,
             avg_borrow_usd=day.funding_base.iloc[1:].mean(),peak_borrow_usd=day.funding_base.max(),
             peak_borrow_notional=day.funding_base.max()/nominal,avg_borrow_notional=day.funding_base.iloc[1:].mean()/nominal,
             peak_end_of_day_borrow_notional=max(0,-day.trade_date_cash_usd.min())/nominal,
             stock_borrow_bp=0.,end_cash_usd=cash,end_receivable_usd=receivable,end_stock_usd=day.stock_valuation.iloc[-1])
    for item in COST_FIELDS+ECONOMIC_FIELDS+["dividend_paid"]:
        w[item+"_bp"] = day[item].sum()*1e4/nominal
    return day,w


def paired_windows(windows):
    cols = ["start","names","boundary","scenario"]
    daily = windows.query("frequency==1").set_index(cols).sort_index()
    alternate = windows.query("frequency==2").set_index(cols).sort_index()
    assert daily.index.equals(alternate.index)
    pair = pd.DataFrame(index=daily.index)
    pair["relative_pnl_bp"] = alternate.cumulative_pnl_bp-daily.cumulative_pnl_bp
    pair["relative_pnl_usd"] = alternate.cumulative_pnl_usd-daily.cumulative_pnl_usd
    pair["gross_stock_advantage_bp"] = alternate.stock_price_gain_bp-daily.stock_price_gain_bp
    pair["dividend_advantage_bp"] = alternate.dividend_earned_bp-daily.dividend_earned_bp
    for field in COST_FIELDS:
        pair[field+"_saved_bp"] = daily[field+"_bp"]-alternate[field+"_bp"]
    np.testing.assert_allclose(pair.relative_pnl_bp,
        pair.gross_stock_advantage_bp+pair.dividend_advantage_bp+pair.filter(like="_saved_bp").sum(axis=1),atol=1e-8)
    pair["tickets_saved"] = daily.stock_tickets-alternate.stock_tickets
    pair["shares_saved"] = daily.stock_shares_traded-alternate.stock_shares_traded
    pair["turnover_saved_notional"] = daily.stock_turnover_notional-alternate.stock_turnover_notional
    pair["average_borrow_reduction_usd"] = daily.avg_borrow_usd-alternate.avg_borrow_usd
    return pair.reset_index()


def summarize(windows,pairs):
    out=[]
    sizes = windows[["start","names"]].drop_duplicates()
    both = sizes.groupby("start").size().loc[lambda x:x.eq(2)].index
    for sample,frame in [("available",windows),("common_dates",windows.loc[windows.start.isin(both)])]:
        for (n,b,s),g in frame.groupby(["names","boundary","scenario"]):
            q = pairs.loc[pairs.names.eq(n)&pairs.boundary.eq(b)&pairs.scenario.eq(s)&pairs.start.isin(g.start)]
            row = dict(sample=sample,names=n,boundary=b,scenario=s,complete_windows=len(q),
                positive_relative_windows=int(q.relative_pnl_bp.gt(0).sum()),
                mean_relative_bp=q.relative_pnl_bp.mean(),sum_relative_bp=q.relative_pnl_bp.sum(),
                worst_relative_bp=q.relative_pnl_bp.min(),worst_relative_start=q.loc[q.relative_pnl_bp.idxmin(),"start"])
            for col in ["gross_stock_advantage_bp","dividend_advantage_bp"]+[f+"_saved_bp" for f in COST_FIELDS]:
                row["mean_"+col]=q[col].mean()
            for h,label in [(1,"daily"),(2,"alternate")]:
                t = g.loc[g.frequency.eq(h)]
                row[label+"_sum_window_pnl_bp"] = t.cumulative_pnl_bp.sum()
                row[label+"_pooled_pnl_bp"] = t.cumulative_pnl_usd.sum()*1e4/t.notional_usd.sum()
                row[label+"_worst_pnl_bp"] = t.cumulative_pnl_bp.min()
                row[label+"_worst_start"] = t.loc[t.cumulative_pnl_bp.idxmin(),"start"]
                for col in ["cumulative_pnl_bp","stock_tickets","stock_shares_traded","stock_turnover_notional",
                            "avg_borrow_notional","peak_borrow_notional"]+[x+"_bp" for x in COST_FIELDS]:
                    row[label+"_mean_"+col] = t[col].mean()
                row[label+"_absolute_peak_borrow_notional"] = t.peak_borrow_notional.max()
            out.append(row)
    return pd.DataFrame(out)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    dates = calendar()
    bundles = {s:fetch_book(s,e,ROOT/s) for s,e in WINDOWS}
    events = payment_dates(bundles)
    reference = previous_reference()
    day_frames,pos_frames,window_rows = [],[],[]
    for start,_ in WINDOWS:
        for n in [50,100]:
            ref = reference.loc[(start,n)]
            if ref.status!="complete":
                continue
            for h,label in [(1,"daily"),(2,"alternate")]:
                for boundary in ["inherited_marked","flat_to_flat"]:
                    base,nominal,pos = holdings_flows(bundles[start],dates[start],n,h,boundary,events)
                    pos_frames.append(pos)
                    for scenario,costs in SCENARIOS.items():
                        keys = dict(start=start,names=n,frequency=h,boundary=boundary,scenario=scenario)
                        day,w = ledger(base,nominal,costs,keys)
                        day_frames.append(day)
                        window_rows.append(w)
                        if scenario=="zero_added" and boundary=="inherited_marked":
                            np.testing.assert_allclose(w["cumulative_pnl_bp"],ref[f"carry_{label}_buyback_pnl_bp"],atol=1e-9)
                            np.testing.assert_allclose(w["stock_spread_bp"],ref[f"carry_{label}_spread_bp"],atol=1e-9)
                            assert w["stock_tickets"]==ref[f"carry_{label}_tickets"]
                        if boundary=="flat_to_flat":
                            assert w["end_stock_usd"]==0
    pd.concat(pos_frames,ignore_index=True).to_csv(CACHE/"position_ledger.csv.gz",index=False)
    pd.concat(day_frames,ignore_index=True).to_csv(HERE/"us_cost_daily.csv.gz",index=False)
    windows = pd.DataFrame(window_rows)
    pairs = paired_windows(windows)
    summary = summarize(windows,pairs)
    windows.to_csv(HERE/"us_cost_windows.csv.gz",index=False)
    pairs.to_csv(HERE/"us_cost_pairs.csv.gz",index=False)
    summary.to_csv(HERE/"us_cost_summary.csv",index=False)
    print(summary.query("sample=='available' and scenario=='illustrative'")[[
        "names","boundary","complete_windows","mean_relative_bp","worst_relative_bp","worst_relative_start",
        "daily_mean_cumulative_pnl_bp","alternate_mean_cumulative_pnl_bp","alternate_worst_pnl_bp"]].to_string(index=False))


if __name__=="__main__":
    main()
