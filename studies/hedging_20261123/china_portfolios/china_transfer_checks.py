"""Independent tax, local shock and disjoint-ten-day checks."""
import numpy as np
import pandas as pd
from conditional_tail_policy import Scenarios,top_mean
from size_execution import account,MarketPath
from split_policy import HERE
from china_transfer_lots import LotExecution
from types import SimpleNamespace
from china_cash_distributions import CashDistributions
from paired_orders import candidates,select


def checks():
    p1=np.array([[10.,30.,50.,70.],[8.,26.,52.,72.]])
    p2=np.array([[9.,32.,49.,76.],[8.,27.,52.,69.]])
    tax=np.array([.001,.001,0.,0.])
    s=Scenarios(p1,p2,np.array([.1,.2]),.0004*p1,.0001*p1, tax,.0002,.0004)
    h=np.array([10.,20.,30.,40.]);cash=-4000.
    orders=np.array([[-2.,3.,-5.,0.],[1.,-2.,0.,6.]])
    results=[]
    for order in orders:
        path=[]
        for j in range(2):
            bank=cash-.0002*max(-cash,0)
            spread=.0004*abs(order)@p1[j]
            impact=.0001*(abs(order)**1.5)@p1[j]*np.sqrt(30)
            stamp=np.maximum(-order,0)@(p1[j]*tax)
            bank-=order@p1[j]+spread+impact+stamp
            bank-=.0004*max(-bank,0)
            path.append(bank+(h+order)@p2[j]-s.option_value[j])
        results.append(path)
    risk,mean,_=s.score(orders,h,cash,30.)
    np.testing.assert_allclose(risk,top_mean(-np.array(results)))
    np.testing.assert_allclose(mean,np.mean(results,axis=1))

    dates=np.array([1,3])
    pr=np.array([[1.,1.,1.,1.],[.92,1.05,1.02,.99],[1.02,.84,.93,1.1]])
    m=MarketPath(pr,np.full((3,4),1e9),np.ones((3,4),bool),np.ones((3,4),bool),dates,np.full(4,.025))
    requested=[np.array([-.12,.05,0.,.02]),np.array([.03,-.10,0.,-.02])]
    a=[]
    book=account(m,10000.,1,np.zeros((2,2)),"lag_limits_long",joint_policy=lambda k,*_:requested[k-1].copy(),
                 sell_tax=np.array([.001,.001,.0005]),audit=a)
    np.testing.assert_allclose(book["stamp_tax"],.12*.92*.001+.10*.84*.0005)
    assert (a[1][1]==requested[1]).all()
    u,u0=orders[0],orders[1]
    spot=p1[0]
    def cost(q):
        return np.abs(q)@(spot*.0004)+np.maximum(-q,0)@(spot*tax)+.0001*abs(q)**1.5@spot
    worst=min((h+u-h-u0)@(spot*(1+r))-(u-u0)@spot+cost(u0)-cost(u) for r in (-.1,.1))
    np.testing.assert_allclose(worst,cost(u0)-cost(u)-.10*abs((u-u0)@spot))
    print("Verified signed stock-only taxes, scenario cash, funded ledger and common-shock identity.")


def overlap():
    frames=[pd.read_csv(HERE/f"china_transfer_phase{i}_windows.csv.gz") for i in (0,10)]
    samples=[f[["signal","terminal"]].drop_duplicates() for f in frames]
    assert all(max(x.signal,y.signal)>=min(x.terminal,y.terminal) for x in samples[0].itertuples() for y in samples[1].itertuples())
    print("No shared realized return intervals:",*(len(v) for v in samples))


def physical():
    capital=150e6
    path=SimpleNamespace(raw_prices=np.array([[8.,11.,2.5,3.]]),members=["300001","000001"],
                         dates=pd.to_datetime(["2020-08-21","2020-08-24"]))
    ex=LotExecution(path,capital)
    held=np.array([3,100,10,0])*ex.units
    cap=np.array([2.7,2,1.9,1.5])*ex.units
    q=np.array([4,-6,-15,-4])*ex.units
    np.testing.assert_allclose(ex.round_order(q,held,cap)/ex.units,[2,-2,-1,0])
    lots=np.array([[3001,0,1,0],[0,10001,0,1],[0,0,0,0]])
    prices=np.array([[1.,1.,1.,1.],[.6,.8,1.5,1.2]])
    for k,caps in enumerate(([10000]*4,[3000,10000,10000,10000])):
        extra=ex.extra(lots*ex.units,prices,k)
        for i,order in enumerate(lots):
            expected=np.zeros(len(prices))
            tickets=0
            for j,total in enumerate(order):
                for start in range(0,total,caps[j]):
                    part=min(total-start,caps[j])
                    fee=part*100*path.raw_prices[0,j]*prices[:,j]*ex.rate[j]
                    expected+=np.maximum(5.-fee,0.)
                    tickets+=1
            np.testing.assert_allclose(capital*extra[i],expected,atol=1e-8)
            assert ex.tickets(order*ex.units,k)==tickets
    print("Verified physical orders, settled-stock bounds, dated board caps and per-ticket minimums.")


def dividend_checks():
    dates=pd.date_range("2022-02-07",periods=3)
    raw=np.array([[10.,20.,2.,3.],[9.5,20.,2.,3.],[9.6,20.,2.,3.]])
    tr=np.array([[1.,1.,1.,1.],[1.,1.,1.,1.],[9.6/9.5,1.,1.,1.]])
    p=MarketPath(tr.copy(),np.full((3,4),1e9),np.ones((3,4),bool),np.ones((3,4),bool),
                 np.ones(2),np.full(4,.025))
    p.members=["000001","300001"]
    p.dates,p.raw_prices=dates,raw
    p.reported_total=np.vstack([np.zeros(2),tr[1:,:2]/tr[:-1,:2]-1])
    p.reported_price=np.vstack([np.zeros(2),raw[1:,:2]/raw[:-1,:2]-1])
    eq=pd.DataFrame([dict(stkcd="000001",exdistdt=dates[1],paydt=20220208,disttyp="CA",amount=.5)])
    funds=pd.DataFrame({"exdate":pd.Series(dtype=int)})
    cash=CashDistributions(eq,funds)
    assert cash.reconcile(p)[0]=="complete"
    np.testing.assert_allclose(p.cash_dividends[1],[.05,0.,0.,0.])
    assert CashDistributions(eq.assign(paydt=20220209),funds).reconcile(p)[0]=="share_rights_or_payment_timing"
    assert CashDistributions(eq.assign(amount=.4),funds).reconcile(p)[0]=="daily_returns_unreconciled"
    p.prices=raw/raw[0]
    states=[]
    def hold(k,t,spot,h,*_):
        return -h if k==1 else np.zeros_like(h)
    led=account(p,10000.,1,np.zeros((2,2)),"lag_limits_long",joint_policy=hold,state_history=states)
    # Prior inventory earned the distribution before the same-close sale. The raw
    # ex-price fall is exactly offset, and the post-sale price move accrues to nobody.
    np.testing.assert_allclose(led["gross"],0.,atol=1e-12)
    assert states[1][0].max()==0.
    base=pd.read_csv(HERE/"china_transfer_lot_windows.csv.gz")
    extended=pd.read_csv(HERE/"china_transfer_lot_cash_windows.csv.gz")
    joined=base.merge(extended,on=["signal","phase","names","method"],validate="one_to_one")
    assert len(joined)==len(base)
    for field in ("daily_loss_bp","alt_loss_bp","cost_saved_bp","net_gain_bp"):
        np.testing.assert_allclose(joined[field+"_x"],joined[field+"_y"],atol=1e-9)
    print("Verified cash entitlement before execution, rejected misdated or incorrect amounts, and reproduced every no-event book.")


def paired_checks():
    cov=np.diag([.02,.02,.03,.03,.02])**2
    cov[0,1]=cov[1,0]=.00036
    value=np.array([100.,-101.,200.,-202.,-20.])
    fee=np.array([.3,.3,.5,.5,.2])
    full=np.r_[value,0.,0.]
    choices=candidates(full,value,fee,cov)
    np.testing.assert_array_equal(choices,np.stack([full,[0.,0.,200.,-202.,-20.,0.,0.],[0.,0.,0.,0.,-20.,0.,0.]]))
    for order in choices:
        omitted=(order!=full)[:5]
        for shock in [-.10,.10]:
            assert (fee[omitted]-shock*value[omitted]).sum()>=-1e-12
    assert select(np.array([1.2,.9,1.1]),1.,0.)==(1,False)
    assert select(np.array([1.1,1.4]),1.,0.)==(0,True)
    unpaired=candidates(np.array([2.,3.,0.,0.]),np.array([2.,3.]),np.ones(2),np.eye(2))
    assert len(unpaired)==1
    ex=LotExecution(SimpleNamespace(raw_prices=np.array([[12.,20.,3.,2.]]),members=["300001","000001"],
                                    dates=pd.to_datetime(["2022-01-05"])),150e6)
    q=np.array([3001,-10001,1,0])*ex.units
    spot=np.array([1.,.8,1.1,1.])
    np.testing.assert_allclose(ex.per_asset_supplement(q,spot,0).sum(),ex.extra(q[None,:],spot[None,:],0)[0,0])
    print("Verified signed, disjoint pairs, common shocks, cost selection and ticket supplements.")


if __name__=="__main__":
    checks()
    physical()
    paired_checks()
    if (HERE/"china_transfer_phase0_windows.csv.gz").exists():
        overlap()
    if (HERE/"china_transfer_lot_cash_windows.csv.gz").exists():
        dividend_checks()
