"""Map the two industrial case moves into a market component and a remainder."""
import numpy as np
import pandas as pd

from industrial import HERE, PREVIOUS, residual_rho, sp


def run():
    panel = sp.load_panel()
    cases = pd.read_csv(PREVIOUS / "case_trades.csv",dtype={"code":str}).query("group == 'C03'")
    rows = []
    for event in cases.itertuples():
        z = sp.cohorts.prepare(panel,event.month)
        j, = np.flatnonzero(z.p.codes[z.valid] == event.code)
        t = panel.ret_dates.get_loc(event.date)
        t1 = panel.ret_dates.get_loc(event.next_date)
        assert t1 == t+1
        h = panel.ret[t-60:t,z.valid].T
        rho,beta = residual_rho(h-h.mean(axis=1,keepdims=True))
        fwd = panel.ret[t1,z.valid]
        r_market = fwd.mean()
        r_stock = fwd[j]
        np.testing.assert_allclose(r_stock,event.next_close_qfq/event.close_qfq-1,rtol=0,atol=1e-7)
        market_part = beta[j]*r_market
        rest = r_stock-market_part
        np.testing.assert_allclose(event.gap_value_cny*(market_part+rest),event.next_stock_cny,atol=.02)
        rows.append(dict(month=event.month,book=event.book_number,code=event.code,date=event.date,next_date=event.next_date,
                         rho_known=rho[j],beta_known=beta[j],factor_return=r_market,stock_return=r_stock,
                         market_part=market_part,rest=rest,market_cny=event.gap_value_cny*market_part,
                         rest_cny=event.gap_value_cny*rest))
    pd.DataFrame(rows).to_csv(HERE/"industrial_market_cases.csv",index=False,float_format="%.9f",lineterminator="\n")


if __name__=="__main__":
    run()
