"""Two 2015 registered books under an explicit split-preserving model call."""
from dataclasses import dataclass, replace
import hashlib

import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_action_audit import sources, verify
from china_historical import inputs
from china_transfer_lots import LotExecution
from conditional_tail_policy import RATE, Selector, replay, scenarios
from provider_audit import OUT
from size_execution import CAPITALS, FUNDS, call_price, compare, matched_groups, prepared_books
from split_policy import HERE

CAPITAL = CAPITALS["fixed_total"]
CACHE = OUT / "china_split_terms"


@dataclass(frozen=True)
class Terms:
    code: str
    announced: str
    record: str
    ex: str
    credit: str
    listed: str
    cash: float
    path: str
    sha: str


EVENTS = {
    "2015-06-24": Terms("002579","2015-06-18","2015-06-25","2015-06-26","2015-06-26",
                        "2015-06-26",.03,"2015-06-18/1201164466.PDF",
                        "63c49b591ea5d541dbd55e25d5a0666444bc3ee52f3e37af8f8190e7d7192adb"),
    "2015-07-08": Terms("002352","2015-07-10","2015-07-15","2015-07-16","2015-07-16",
                        "2015-07-16",0.,"2015-07-10/1201267623.PDF",
                        "b9b88d658c11e5579f59573881930b7d4351117de56c668fa8afe7a4c811b4c2"),
}


def announcement(event):
    f = CACHE / f"{event.code}.pdf"
    CACHE.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        import requests
        response = requests.get("https://static.cninfo.com.cn/finalpage/" + event.path, timeout=30)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == event.sha
        f.write_bytes(response.content)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == event.sha


class DatedLots(LotExecution):
    def __init__(self, p, a):
        super().__init__(p, CAPITAL)
        self.units = self.units/a

    def round_order(self, q, held, cap):
        proposed = np.sign(q) * np.floor(abs(q)/self.units + .5)
        capacity = np.floor(cap/self.units)
        # The exact number of shares can end in 50 following a 1.5:1 conversion.
        shares = np.rint(100*held/self.units).astype(int)
        return np.clip(proposed, -np.minimum(shares//100,capacity), capacity)*self.units


def check_contract(p, multiplier):
    n = len(p.members)
    s0 = p.raw_prices[0,:n]
    m = CAPITAL / (n*s0)
    # Check actual marks, and arbitrary simultaneous market shocks at every date.
    for age, (row, a) in enumerate(zip(p.raw_prices[:,:n],multiplier[:,:n])):
        for shock in [.80,1.,1.20]:
            s = shock*row
            normalized = a*s/s0
            per_share = call_price(s, p.sigma[:n], p.expiry_days-age, s0/a)
            np.testing.assert_allclose(p.option_value(normalized,age)*CAPITAL, (m*a)@per_share, rtol=2e-13)
            scale = p.sigma[:n]*np.sqrt(p.expiry_days-age)
            raw_delta = m*a*ndtr(np.log(s/(s0/a))/scale+.5*scale)
            np.testing.assert_allclose(p.delta(normalized,age)*CAPITAL*a/s0, raw_delta, rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(call_price(a*s, p.sigma[:n],p.expiry_days-age,s0),
                                       a*per_share, rtol=1e-11,atol=1e-13)


def ledger(p, cov, terms, cash_per_share, scale, asset, reference=None):
    raw, economic = p.raw_prices, p.prices
    T, n = len(raw)-1, len(p.members)
    unit = raw[0]/CAPITAL
    lots = [DatedLots(p,a) for a in scale]
    initial_delta = np.r_[p.delta(economic[0,:n],0),np.zeros(len(FUNDS))]
    initial = lots[0].initial(initial_delta)
    shares = np.rint(initial/unit).astype(int)
    premium = p.option_value(economic[0,:n],0)
    cash = premium - shares@raw[0]/CAPITAL
    states = [(initial.copy(),cash)]
    assessed = None
    if reference is not None:
        scene = [replace(s, sell_tax=np.r_[np.full(n,.001),0.,0.], execution=lots[k+1], decision=k+1,
                         first_rate=RATE*p.calendar_days[k],second_rate=RATE*p.calendar_days[k+1])
                 for k,s in enumerate(scenarios(p))]
        assessed = Selector(cov,CAPITAL,scene,reference,"paired_orders")
    fees = dict(commission=0.,spread=0.,impact=0.,stamp_tax=0.,funding=0.)
    gross = 0.
    count = dict(fills=0,requested=0,clipped=0,rejected=0)
    pending = 0
    locked = 0
    opening_cash = cash
    records = []
    for k in range(1,T+1):
        old = shares.copy()
        prior_cash = cash
        day = str(p.dates[k].date())
        award = 0
        if terms and day == terms.ex:
            assert str(p.dates[k-1].date()) == terms.record
            assert terms.announced <= terms.record and terms.ex == terms.credit == terms.listed
            assert shares[asset]%100 == 0
            award = int(shares[asset])//2
            pending += award
        credited = 0
        if terms and day == terms.credit:
            credited, pending = pending, 0
            shares[asset] += credited
            locked += credited
        if terms and day == terms.listed:
            locked = 0
        # The two published schedules give no outstanding or locked shares at the execution close.
        assert pending == 0 and locked == 0
        held = shares*unit/scale[k]
        np.testing.assert_allclose(held, states[-1][0], atol=1e-13,rtol=0)
        interest = max(-cash,0.)*.03*p.calendar_days[k-1]/365
        dividends = old@cash_per_share[k]/CAPITAL
        cash -= interest
        cash += dividends
        fees['funding'] += interest
        holding_move = (shares@raw[k] - old@raw[k-1])/CAPITAL
        np.testing.assert_allclose(holding_move,held@(economic[k]-economic[k-1]),atol=2e-14)
        gross += holding_move + dividends
        spot = economic[k-1]
        delta = p.delta(spot[:n],k-1)
        cap = .01*p.adv[k-1]/(CAPITAL*spot)
        desired = np.r_[delta-held[:n],-held[n:]] if assessed is None else assessed(
            k,T,spot,held,delta,cap,p.adv[k-1],prior_cash)
        desired[abs(desired)<1e-14] = 0.
        rounded = lots[k].round_order(np.clip(desired,-cap,cap),held,cap)
        orders = np.rint(rounded*scale[k]/unit).astype(int)
        assert (orders%100 == 0).all() and (shares+orders >= 0).all()
        count['requested'] += np.count_nonzero(desired)
        count['clipped'] += np.count_nonzero(abs(desired-rounded)>1e-14)
        blocked = (orders>0)&~p.buy[k] | (orders<0)&~p.sell[k]
        count['rejected'] += np.count_nonzero(blocked)
        proposed_lot_shares = int(orders[asset])
        orders[blocked] = 0
        q = orders*unit/scale[k]
        tickets = lots[k].tickets(q,k)
        count['fills'] += tickets
        value = orders*raw[k]/CAPITAL
        np.testing.assert_allclose(value,q*economic[k],atol=1e-14)
        dollars = abs(value)
        cost = dict(commission=dollars@np.r_[np.full(n,.0001),.00005,.00005]
                         + lots[k].extra(q[None,:],economic[k:k+1],k)[0,0],
                    spread=dollars@np.r_[np.full(n,.0004),.00005,.00005],
                    impact=dollars@(.2*p.sigma*np.sqrt(dollars*CAPITAL/p.adv[k-1])),
                    stamp_tax=.001*np.maximum(-value[:n],0.).sum())
        cash -= value.sum() + sum(cost.values())
        for name, charge in cost.items():
            fees[name] += charge
        shares += orders
        wealth = cash + shares@raw[k]/CAPITAL - p.option_value(economic[k,:n],k)
        np.testing.assert_allclose(wealth,gross+premium-p.option_value(economic[k,:n],k)-sum(fees.values()),atol=3e-14)
        states.append((shares*unit/scale[k],cash))
        records.append(dict(date=day, shares_before=int(old[asset]), credited=credited, pending=pending,
            locked=locked, sellable_before_execution=int(old[asset]+credited-locked),
            affected_requested_shares=proposed_lot_shares, affected_rejected=bool(blocked[asset]),
            affected_order=int(orders[asset]), shares_after=int(shares[asset]), tickets=tickets,
            stock_trade_cash_cny=-orders@raw[k], gross_holding_change_cny=holding_move*CAPITAL,
            **{name+"_cny":amount*CAPITAL for name,amount in cost.items()},
            issuer_cash_cny=old[asset]*cash_per_share[k,asset], all_dividends_cny=dividends*CAPITAL,
            cash_before_cny=prior_cash*CAPITAL, cash_after_cny=cash*CAPITAL,
            financing_cny=interest*CAPITAL, cumulative_seller_pnl_bp=wealth*1e4))
    net = cash + shares@raw[-1]/CAPITAL - p.option_value(economic[-1,:n],T)
    return (dict(gross=gross,net=net,exposure=shares*raw[-1]/CAPITAL,**fees,**count),states,records,
            opening_cash, sum(r["pairs"] for r in assessed.log) if assessed is not None else 0)


def replay_checks(p, cov, cash_per_share, asset):
    # An algebra check only: switch off all share transformations in BOTH implementations of
    # the same two paths. The deliberately unadjusted P&L is never used in the results.
    p.prices = p.raw_prices/p.raw_prices[0]
    cash = cash_per_share/p.raw_prices[0]
    p.cash_dividends = cash
    original_lots = LotExecution(p,CAPITAL)
    rates = np.full(len(p.dates),.001)
    scene = [replace(s,sell_tax=np.r_[np.full(len(p.members),.001),0.,0.],execution=original_lots,
                     decision=k+1,first_rate=RATE*p.calendar_days[k],second_rate=RATE*p.calendar_days[k+1])
             for k,s in enumerate(scenarios(p))]
    reference = replay(cov,p,CAPITAL,["paired_orders"],scenes=scene,sell_tax=rates,execution=original_lots)[0]
    a = np.ones_like(p.prices)
    base, states, *_ = ledger(p,cov,None,cash_per_share,a,asset)
    alt, _, _, _, pairs = ledger(p,cov,None,cash_per_share,a,asset,states)
    derived = compare(base,alt)
    for field, x in derived.items():
        np.testing.assert_allclose(x,reference[field],atol=2e-8,rtol=1e-11,err_msg=field)
    assert reference["deferred_pairs"] == pairs


def main():
    stock, fund = sources(0)
    source = inputs()
    def target(adv, caps, day):
        return (g for g in matched_groups(adv,caps,day) if g[:3] == ("low","small",100))
    output, full_daily = [], []
    for start, terms in EVENTS.items():
        announcement(terms)
        book = list(prepared_books(phase=0 if start=="2015-06-24" else 10,cash_inputs=True,group_builder=target,
                                   fixed_signals=[start],synchronize_2015_halt=True,**source))
        assert len(book) == 1
        e, cov, p = book[0]
        assert p is not None and e["status"] == "evaluated"
        j = p.members.index(terms.code)
        verified, rows, _, schedule = verify(p,stock,fund)
        assert verified["positive_sd"] == 1 and verified["reasons"] == "positive_sd"
        noncash = [r for r in rows if r["shares"]]
        assert len(noncash) == 1
        ev = noncash[0]
        assert (ev["asset"],ev["day"],ev["shares"],ev["ex_cash"]) == (terms.code,terms.ex,.5,terms.cash)
        observed_actions = stock[stock.asset.eq(terms.code) & stock.ex.eq(pd.Timestamp(terms.ex))]
        assert len(observed_actions) == (2 if terms.cash else 1)
        assert observed_actions[observed_actions.type.eq("SD")].pay.eq(pd.Timestamp(terms.credit)).all()
        assert observed_actions[observed_actions.type.eq("CA")].pay.eq(pd.Timestamp(terms.ex)).all()
        cash = np.zeros_like(p.raw_prices)
        for k, col, pay, amount in schedule:
            assert pay == p.dates[k]
            cash[k,col] += amount*p.raw_prices[0,col]
        replay_checks(p,cov,cash,j)
        scale = np.ones_like(p.raw_prices)
        scale[p.dates>=pd.Timestamp(terms.ex),j] = 1.5
        p.prices = p.raw_prices*scale/p.raw_prices[0]
        p.cash_dividends = None
        check_contract(p,scale)
        daily, base, detail_base, initial_base, _ = ledger(p,cov,terms,cash,scale,j)
        alt, other, detail_alt, initial_alt, pairs = ledger(p,cov,terms,cash,scale,j,base)
        assert initial_base == initial_alt
        np.testing.assert_array_equal(base[0][0],other[0][0])
        pair = compare(daily,alt)
        for name, book_result, details in [("daily",daily,detail_base),("paired_orders",alt,detail_alt)]:
            for d in details:
                full_daily.append(dict(signal=start,method=name,issuer=terms.code)|d)
            record = next(d for d in details if d["date"] == terms.record)
            ex = next(d for d in details if d["date"] == terms.ex)
            assert record["shares_after"] == ex["shares_before"]
            assert ex["credited"]*2 == record["shares_after"]
            assert ex["shares_after"] == record["shares_after"] + ex["credited"] + ex["affected_order"]
            assert ex["issuer_cash_cny"] == record["shares_after"]*terms.cash
            output.append(dict(signal=start,terminal=str(p.dates[-1].date()),method=name,issuer=terms.code,
                record_shares=record["shares_after"],credited_shares=ex["credited"],ex_order=ex["affected_order"],
                ex_after_shares=ex["shares_after"],terminal_shares=details[-1]["shares_after"],
                initial_cash_cny=initial_base*CAPITAL, terminal_cash_cny=details[-1]["cash_after_cny"],
                issuer_distribution_cny=ex["issuer_cash_cny"],all_stock_distributions_cny=sum(d["all_dividends_cny"] for d in details),
                net_pnl_bp=book_result["net"]*1e4, naked_call_change_bp=(p.option_value(p.prices[0,:100],0)-
                    p.option_value(p.prices[-1,:100],len(p.dates)-1))*1e4,
                gross_hedge_bp=book_result["gross"]*1e4,
                **{c+"_bp":book_result[c]*1e4 for c in ("commission","spread","impact","funding","stamp_tax")},
                tickets=book_result["fills"],rejected=book_result["rejected"],deferred_pairs=(pairs if name=="paired_orders" else 0),
                paired_net_gain_bp=pair["net_gain_bp"],paired_cost_saved_bp=pair["cost_saved_bp"],
                paired_gross_change_bp=-pair["D_bp"]))
    result = pd.DataFrame(output)
    for _,g in result.groupby("signal"):
        cols = ["commission_bp","spread_bp","impact_bp","funding_bp","stamp_tax_bp"]
        np.testing.assert_allclose(g.net_pnl_bp,g.gross_hedge_bp+g.naked_call_change_bp-g[cols].sum(axis=1),atol=1e-8)
        np.testing.assert_allclose(g.net_pnl_bp.iloc[1]-g.net_pnl_bp.iloc[0],g.paired_net_gain_bp,atol=1e-8)
    result.to_csv(HERE/"china_split_terms_windows.csv",index=False,float_format="%.12g")
    daily_frame = pd.DataFrame(full_daily)
    cash_costs = daily_frame[["commission_cny","spread_cny","impact_cny","stamp_tax_cny","financing_cny"]].sum(axis=1)
    np.testing.assert_allclose(daily_frame.cash_after_cny-daily_frame.cash_before_cny,
        daily_frame.stock_trade_cash_cny+daily_frame.all_dividends_cny-cash_costs, atol=1e-6,rtol=1e-11)
    daily_frame.to_csv(HERE/"china_split_terms_daily.csv",index=False,float_format="%.12g")
    print(result[["signal","method","net_pnl_bp","tickets","record_shares","credited_shares",
                 "terminal_shares","paired_cost_saved_bp","paired_gross_change_bp","paired_net_gain_bp"]].to_string(index=False))


if __name__ == "__main__":
    main()
