"""Hold rejected orders and account for the two documented terminal OCC adjustments."""
import numpy as np
import pandas as pd

from us_portfolios.us_joint_data import load, raw, starts
from us_portfolios.us_joint_data_close import close_quotes
from us_joint_hedge import Market
from us_joint_run import HERE, replay, summarize


def reconcile(start, n, evidence):
    z = load(start, n)
    if z.market_status == "complete":
        return z, []
    # The fixed November 100-name book has an unmarked listed contract as well as stock issues.
    if start == "2024-11-01":
        return None, []
    _, book, options, om, funds, stock, _ = raw(start)
    b = book.iloc[:n]
    codes = b.permno.astype(int).tolist()
    funds = funds.set_index("ticker").loc[z.funds].permno.astype(int).tolist()
    combined = codes + funds
    dates = z.dates.strftime("%Y-%m-%d").tolist()
    records = stock[stock.date.isin(dates) & stock.permno.isin(combined)]
    assert len(records) == len(combined)*len(dates)
    assert records.tradingstatusflg.eq("A").all() and records.dlyvol.gt(0).all()
    assert records.dlycumfacpr.notna().all() and records.dlycumfacpr.gt(0).all()
    check = set(z.market_status.split("|"))
    if check - {"stock_quote_activity", "contract_or_row", "stock_factor_change"}:
        return None, []
    audit = []
    bid = np.column_stack((z.stock_bid, z.etf_bid))
    ask = np.column_stack((z.stock_ask, z.etf_ask))
    assert np.isfinite(bid).all() and np.isfinite(ask).all() and (bid>0).all() and (ask>0).all()
    z.tradeable = ask >= bid
    z.crossed_marks = np.zeros_like(ask)
    prior = stock[stock.permno.isin(combined) & stock.date.le(dates[-1])]
    qbid, qask = [prior.pivot(index="date",columns="permno",values=col).reindex(columns=combined)
                  for col in ("dlybid","dlyask")]
    recent = ((qask-qbid)/(qbid+qask)).where(qbid.gt(0) & qask.ge(qbid)).ffill()
    z.half_forecast = recent.loc[dates].to_numpy()
    for k, j in np.argwhere(~z.tradeable):
        ticker = z.tickers.iloc[j]
        proof = evidence[(pd.to_datetime(evidence.date)==z.dates[k]) & evidence.permno.eq(codes[j])]
        assert len(proof)==1 and proof.ticker.iloc[0]==ticker and not proof.usable.iloc[0]
        assert proof.status.iloc[0] == "latest_nbbo_crossed" and proof.taq_matches_crsp_both_sides.iloc[0]
        official, external = z.stock_close.iloc[k,j], z.om_stock_close.iloc[k,j]
        np.testing.assert_allclose(official, external, atol=.01, rtol=0)
        assert np.isfinite(official) and official>0
        z.crossed_marks[k,j] = official
        audit.append(f"rejected_close_{ticker}")
    z.block_unknown_capacity = start=="2024-12-02" and n==100
    z.contract_counts = np.ones((len(dates),n))
    for j, member in enumerate(b.itertuples()):
        options_j = options[options.optionid.eq(member.optionid)].set_index("date").loc[dates]
        assert len(options_j)==11 and options_j.secid.eq(member.secid).all() and options_j.cp_flag.eq("C").all()
        assert options_j.contract_size.eq(100).all() and options_j.ss_flag.astype(str).eq("0").all()
        assert options_j.exdate.eq(member.exdate).all()
        factor = records[records.permno.eq(member.permno)].set_index("date").loc[dates].dlycumfacpr.to_numpy()
        expected_strike = np.full(11, member.strike_price, dtype=float)
        if start=="2024-02-01" and member.ticker=="F":
            assert dates[-1]=="2024-02-15" and expected_strike[0]==12000
            expected_strike[-1] -= 180
            cash = z.distributions[z.distributions.asset.eq(member.permno)]
            assert len(cash)==2 and cash.ex_date.eq(z.dates[-1]).all()
            assert cash.pay_date.eq(pd.Timestamp("2024-03-01")).all()
            np.testing.assert_allclose(sorted(cash.amount), [.15,.18])
            audit.append("OCC_54075")
        if start=="2024-12-02" and member.ticker=="PANW":
            assert dates[-1]=="2024-12-16" and expected_strike[0]==400000
            expected_strike[-1] /= 2
            z.contract_counts[-1,j] = 2
            np.testing.assert_allclose(factor[:-1]/factor[-1], 2.)
            om_factor = om[om.secid.eq(member.secid)].set_index("date").loc[dates].cfadj.to_numpy()
            np.testing.assert_allclose(om_factor[-1]/om_factor[:-1],2.)
            p0,p1 = z.stock_close.iloc[-2:,j]
            raw_return = records.loc[records.permno.eq(member.permno)&records.date.eq(dates[-1]),"dlyretx"].iloc[0]
            np.testing.assert_allclose(2*p1/p0-1, raw_return, atol=1e-5)
            if z.preclose_used.iloc[-1,j]:
                ds = 2*z.stock_preclose_mid.iloc[-1,j]-p0
                z.signal_preclose.iloc[-1,j] = np.clip(z.delta.iloc[-2,j]+z.gamma.iloc[-2,j]*ds,0,1)
            audit.append("OCC_55607")
        else:
            np.testing.assert_allclose(factor, factor[0])
        np.testing.assert_allclose(options_j.strike_price,expected_strike)
    assert audit
    return z, audit


def main():
    proof = close_quotes()
    rows, coverage, accuracy = [], [], []
    for start in starts():
        for n in (50,100):
            z, repairs = reconcile(start,n,proof)
            coverage.append(dict(start=start,names=n,complete=z is not None,
                                 repairs="|".join(repairs),fallback=z is not None and not z.history_complete))
            if z is None:
                continue
            market = Market(z)
            fallback = not z.history_complete
            if z.preclose_ready and z.etf_preclose_ready:
                truth = z.delta.to_numpy()[1:]
                use = np.isfinite(truth) & (truth >= 0) & (truth <= 1) & market.regular[1:,None]
                lag = np.abs(truth[use]-market.signals["prior"][1:][use])
                proxy = np.abs(truth[use]-market.signals["preclose"][1:][use])
                accuracy.append(dict(start=start,names=n,development=z.development,asset_days=len(lag),
                    proxy_updated=int(np.asarray(z.preclose_used)[1:][use].sum()),
                    lag_abs_error_sum=lag.sum(),proxy_abs_error_sum=proxy.sum(),lag_mae=lag.mean(),
                    proxy_mae=proxy.mean(),lag_p95=np.quantile(lag,.95),proxy_p95=np.quantile(proxy,.95)))
            for clock in ("prior","preclose"):
                if clock=="preclose" and not (z.preclose_ready and z.etf_preclose_ready):
                    continue
                w, _, _ = replay(market,clock,fallback=fallback)
                w = w.assign(start=start,names=n,clock=clock,development=z.development,
                             normal_closes=z.regular_session.iloc[1:].all(),fallback=fallback,
                             repairs="|".join(repairs), capacity_unknown_asset_days=int(market.capacity_unknown[:-1].sum()))
                rows.append(w)
    pd.DataFrame(accuracy).to_csv(HERE/"us_joint_signal_accuracy.csv",index=False)
    pd.DataFrame(coverage).to_csv(HERE/"us_joint_reconciled_coverage.csv", index=False)
    data = pd.concat(rows,ignore_index=True)
    data.to_csv(HERE/"us_joint_reconciled_windows.csv",index=False)
    summary = summarize(data)
    summary.to_csv(HERE/"us_joint_reconciled_summary.csv", index=False)
    strict = pd.read_csv(HERE/"us_joint_windows.csv")
    keys = ["start","names","clock","method"]
    merged = strict.merge(data,on=keys,suffixes=("_old","_new"),validate="one_to_one")
    assert len(merged)==len(strict)
    for field in ["net_gain_bp","gross_holding_gain_bp","alt_pnl_bp","cost_saved_bp","tickets","daily_tickets"]:
        np.testing.assert_allclose(merged[field+"_new"],merged[field+"_old"],atol=1e-8)
    print(summary.query("sample=='heldout_with_fallback' and method=='joint'")[
        ["names","clock","windows","mean_net_gain_bp","mean_cost_saved_bp","worst_loss_change_bp","rejected"]].round(3))


if __name__ == "__main__":
    main()
