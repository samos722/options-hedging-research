"""Numerical checks for ES weights, ETF bounds, cash-flow timing and stock/ETF orders."""
from dataclasses import replace
import numpy as np
from scipy.optimize import linprog, minimize
from conditional_tail_policy import etf_cover, replay, scenarios, top_mean
from portfolio_methods.conditional_tail_terms import variants
from size_execution import MarketPath, tail
from tail_attribution import tail_weights


def check_no_trade_condition(rng):
    # Use a separate scenario LP to maximize mean net gain minus the ES penalty.
    # Variables are nonnegative buy/sell amounts, an unrestricted VaR and ES excesses.
    markets, tools = 80, 4
    r = rng.normal(0, .012, (markets, tools))
    loss = rng.normal(0, .018, markets)
    penalty = 2.
    mu = r.mean(axis=0)
    marginal = mu + penalty * (tail_weights(loss) @ r)
    boundary = abs(marginal) / (1 + penalty)
    A = np.column_stack([-r, r, -np.ones(markets), -np.eye(markets)])
    bounds = [(0, 1)] * (2*tools) + [(None, None)] + [(0, None)] * markets
    for ratio, should_trade in [(1.1, False), (.9, True)]:
        cost = ratio * boundary
        c = np.r_[(1+penalty)*cost-mu, (1+penalty)*cost+mu, penalty,
                  np.full(markets, penalty/(.05*markets))]
        result = linprog(c, A_ub=A, b_ub=-loss, bounds=bounds, method="highs")
        assert result.success
        improvement = penalty * tail(loss) - result.fun
        if should_trade:
            assert improvement > 1e-9
        else:
            np.testing.assert_allclose(improvement, 0., atol=1e-10)
            np.testing.assert_allclose(result.x[:2*tools], 0., atol=1e-10)


def main():
    rng = np.random.default_rng(834)
    check_no_trade_condition(np.random.default_rng(5137))
    np.testing.assert_allclose(top_mean([1., 3., 8.], p=1.), [4.])
    for n in [3,20,36,86,122]:
        for loss in [rng.normal(size=n),rng.integers(-2,3,size=n),np.zeros(n)]:
            w = tail_weights(loss)
            np.testing.assert_allclose(w.sum(),1)
            assert min(w)>=0 and max(w)<=1/(.05*n)+1e-12
            np.testing.assert_allclose([w@loss,top_mean(loss)[0]],tail(loss))
            gain = rng.normal(size=n)
            v = tail_weights(loss-gain)
            assert (v-w)@(loss-gain)>=-1e-12
            assert -w@gain<=tail(loss-gain)-tail(loss)+1e-12
    for _ in range(40):
        mix = rng.normal(size=(8,6))
        cov = mix@mix.T+np.eye(8)*.3
        g = rng.normal(size=6)
        lo,hi = rng.uniform(0,.2,2),rng.uniform(.6,.95,2)
        x = etf_cover(g,cov[:6,6:],cov[6:,6:],lo,hi)
        obj = lambda z:z@cov[6:,6:]@z-2*g@cov[:6,6:]@z
        sol = minimize(obj,(lo+hi)/2,bounds=list(zip(lo,hi)),method="L-BFGS-B",tol=1e-12)
        np.testing.assert_allclose(obj(x),sol.fun,atol=2e-8)
    n = 12
    hist = rng.normal(size=(120,n+2))*.022
    cov = np.cov(hist,rowvar=False)
    p = np.exp(np.vstack([np.zeros(n+2),rng.normal(0,.021,(10,n+2)).cumsum(0)]))
    path = MarketPath(p,np.full(p.shape,2e8),rng.random(p.shape)>.1,rng.random(p.shape)>.15,
                      np.array([1,1,3,1,1,1,1,3,1,1]),np.sqrt(np.diag(cov)),hist)
    ss = scenarios(path)
    u = rng.normal(0,.004,(8,n+2)); h = rng.normal(0,.03,n+2); cash = -.35
    scene,wealth = ss[3],[]
    for order in u:
        vals = []
        for i in range(len(scene.first_prices)):
            first,second = scene.first_prices[i],scene.second_prices[i]
            amount = abs(order)*first
            cost = amount@np.r_[np.full(n,.0005),.0001,.0001]
            cost += amount@(.2*path.sigma*np.sqrt(amount*150e6/path.adv[3]))
            bank = cash*(1+.03/365)-order@first-cost
            bank -= .03/365*max(-bank,0)
            vals.append(bank+(h+order)@second-scene.option_value[i])
        wealth.append(vals)
    risk,avg,_ = scene.score(u,h,cash,150e6)
    np.testing.assert_allclose(avg,np.mean(wealth,axis=1))
    np.testing.assert_allclose(risk,[tail(-np.array(w)) for w in wealth])
    from portfolio_methods.terminal_tail import terminal_scenes, terminal_wealth
    far = terminal_scenes(path)[2]
    # First three scenarios evaluated with an independent vector account and all
    # future daily orders. Check both constrained shares and incurred charges.
    end_w,end_cost=terminal_wealth(u[:2],h,cash,150e6,far.p,far.delta,far.adv,far.sigma,far.final_call)
    for m,order0 in enumerate(u[:2]):
        for j in range(3):
            inventory = h.copy()
            bank,charges = cash,0.
            for t in range(1,len(far.p)):
                px,prev=far.p[t,j],far.p[t-1,j]
                interest=.03/365*max(-bank,0)
                bank-=interest
                charges+=interest
                cap=.01*far.adv/(150e6*prev)
                target=np.r_[far.delta[t-1,j],0.,0.]
                order=order0 if t==1 else np.clip(target-inventory,-cap,cap)
                amt=abs(order)*px
                fees=amt@(np.r_[np.full(n,.0005),.0001,.0001]+.2*far.sigma*np.sqrt(amt*150e6/far.adv))
                bank-=order@px+fees
                charges+=fees
                inventory+=order
            np.testing.assert_allclose([end_w[m,j],end_cost[m,j]],
                [bank+inventory@far.p[-1,j]-far.final_call[j],charges],atol=1e-13)
    before = {}
    replay(cov,path,150e6,audits=before)
    for k in range(1,len(p)):
        px,b,s,a = path.prices.copy(),path.buy.copy(),path.sell.copy(),path.adv.copy()
        px[k:] *= np.linspace(.86,1.14,n+2)
        b[k:] = ~b[k:]; s[k:] = ~s[k:]; a[k:] *= .04
        after = {}
        replay(cov,replace(path,prices=px,buy=b,sell=s,adv=a),150e6,audits=after)
        for name in before:
            for j in range(k):
                np.testing.assert_array_equal(before[name][j][0],after[name][j][0])
    entry = {"names":n,"signal":"2020-05-13","adv_band":"high","cap_band":"large"}
    for _,v in variants(path,entry):
        spot = np.ones(n)
        numeric = []
        for i in range(n):
            bump = np.zeros(n);bump[i]=1e-5
            numeric.append((v.option_value(spot+bump,0)-v.option_value(spot-bump,0))/2e-5)
        np.testing.assert_allclose(numeric,v.delta(spot,0),rtol=1e-6)
    print("Verified the no-trade condition against a full scenario LP, fractional/tied ES, independent two-ETF box optimum and cash ledger, causal orders, strike/tenor/weight delta.")


if __name__=="__main__":
    main()
