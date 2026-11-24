"""Causal 15:45 US stock NBBO delta proxy on the June 2024 listed-call pilot."""
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

from provider_audit import OUT, connect
from split_policy import HERE
from us_option_pilot import cached, fetch_book

ROOT = OUT/"us_preclose_202406"
BEGIN,END = "2024-06-04","2024-06-17"
LINK = """SELECT date,permno,sym_root,sym_suffix,cusip,ncusip,shrcls,ticker,match_lvl FROM wrdsapps.taqmclink WHERE date BETWEEN %s AND %s AND permno=ANY(%s) ORDER BY date,permno,sym_root,sym_suffix"""
IDENTITY = """SELECT dlycaldt AS date,permno,cusip,ticker FROM crsp.dsf_v2 WHERE dlycaldt BETWEEN %s AND %s AND permno=ANY(%s) ORDER BY dlycaldt,permno"""


def access_check():
    """Store field names and actual bounded read outcomes without retaining raw rows."""
    path = ROOT/"source_access.json"
    if path.exists():
        return
    evidence = {}
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL statement_timeout = '8s'")
        for table in ["taqm_2024.complete_nbbo_20240603", "taqm_2024.ctm_20240603"]:
            cur.execute("SELECT has_schema_privilege('taqm_2024','USAGE'),has_table_privilege(%s,'SELECT')",(table,))
            schema_ok, table_ok = cur.fetchone()
            cur.execute("SELECT * FROM "+table+" LIMIT 1")
            evidence[table] = dict(schema_usage=schema_ok,table_select=table_ok,
                                   readable_row=cur.fetchone() is not None,
                                   columns=[desc.name for desc in cur.description])
    ROOT.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(checked_utc=datetime.now(timezone.utc).isoformat(),tables=evidence),indent=2))


def identities(book):
    ids = book.permno.astype(int).tolist()
    l = cached("link",LINK,(BEGIN,END,ids),ROOT)
    base = cached("stock_identity",IDENTITY,(BEGIN,END,ids),ROOT)
    assert not base.duplicated(["permno","date"]).any()
    # Identity mismatches and ambiguous links are ineligible even for the expanded mapping.
    l["ambiguous"] = l.duplicated(["permno","date"],keep=False)
    l = l.drop_duplicates(["permno","date"])
    out = []
    for dt,stocks in base.groupby("date"):
        datecode = pd.Timestamp(dt).strftime("%Y%m%d")
        master = cached("master_"+datecode, f"""SELECT date,symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag FROM taqm_2024.mastm_{datecode} WHERE left(cusip,8)=ANY(%s) ORDER BY symbol_15""",
                        (stocks.cusip.tolist(),),ROOT)
        master["cusip8"] = master.cusip.str[:8]
        master["master_unique"] = ~(master.cusip8.duplicated(keep=False)|master.symbol_15.duplicated(keep=False))
        day = stocks.merge(master.drop_duplicates("cusip8"),left_on=["date","cusip"],right_on=["date","cusip8"],
                           how="left",suffixes=["","_taq"],validate="one_to_one")
        day = day.merge(l,how="left",on=["date","permno"],suffixes=["","_link"],validate="one_to_one")
        has_link = day.sym_root.notna()
        # All 100 pilot symbols are suffix-free; never strip a suffix or guess a share class.
        master_ok = (day.master_unique.eq(True) & day.ticker.eq(day.symbol_15) &
                     day.ticker.eq(day.cta_symbol) & day.ticker.str.fullmatch("[A-Z]+") &
                     day.sec_type.eq("A") & day.test_symbol_flag.eq("N") & day.cusip_taq.str.len().eq(9))
        link_ok = (has_link & day.ambiguous.eq(False) & day.sym_root.eq(day.symbol_15) &
                   day.sym_suffix.fillna("").eq("") & day.cusip.eq(day.ncusip) &
                   day.ticker.eq(day.ticker_link))
        day["strict_map"] = master_ok & link_ok
        day["verified_map"] = master_ok & (link_ok | ~has_link)
        out.append(day[["date","permno","symbol_15","strict_map","verified_map"]])
    return pd.concat(out,ignore_index=True)


def last_nbbo(date, mapping):
    tag = pd.Timestamp(date).strftime("%Y%m%d")
    roots = sorted(mapping.loc[mapping.verified_map,"symbol_15"])
    # The columnar layout pushes the short time range and names into each day.
    # The final aggregation never picks an arbitrary price among unresolved ties.
    sql = f"""WITH recent AS (
      SELECT sym_root,time_m,time_m_nano,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
        trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
        dense_rank() OVER (PARTITION BY sym_root ORDER BY time_m DESC,time_m_nano DESC NULLS FIRST) AS r
      FROM taqm_2024.complete_nbbo_{tag}
      WHERE sym_root=ANY(%s) AND sym_suffix IS NULL AND time_m >= '15:44:00' AND
        (time_m < '15:45:00' OR (time_m='15:45:00' AND time_m_nano=0)))
      SELECT sym_root,max(time_m) time_m,max(time_m_nano) time_m_nano,min(best_bid) bid,min(best_ask) ask,
        min(best_bidsizeshares) bid_size,min(best_asksizeshares) ask_size,min(qu_cond) qu_cond,
        min(nbbo_qu_cond) nbbo_qu_cond,min(qu_source) qu_source,min(natbbo_ind) natbbo_ind,
        count(*) records,count(distinct row(best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
          qu_cond,nbbo_qu_cond,qu_source,natbbo_ind)) states
      FROM recent WHERE r=1 GROUP BY sym_root ORDER BY sym_root"""
    quotes = cached("nbbo_"+tag,sql,(roots,),ROOT)
    frame = mapping.merge(quotes,left_on="symbol_15",right_on="sym_root",how="left",validate="one_to_one")
    tm = pd.to_timedelta(frame.time_m)
    frame["age_sec"] = (pd.Timedelta(hours=15,minutes=45)-tm).dt.total_seconds()-frame.time_m_nano*1e-9
    frame["mid"] = (frame.bid+frame.ask)/2
    cond = frame.qu_cond.fillna("").str.strip().eq("R")
    nbbo = frame.nbbo_qu_cond.fillna("").astype(str).str.strip()
    frame["condition_ok"] = cond & nbbo.isin(["","R","RR"])
    frame["price_ok"] = ((frame.bid>0)&(frame.ask>=frame.bid)&(frame.bid_size>0)&(frame.ask_size>0)&
                         ((frame.ask-frame.bid)/frame.mid<=.02))
    frame["eligible_quote"] = (frame.verified_map & frame.states.eq(1) & frame.age_sec.between(0,60) &
                               frame.condition_ok & frame.price_ok)
    return frame


def build_signals(delta,gamma,previous_stock,quote_mid,quote_ok):
    valid_delta = delta.where(delta.ge(0)&delta.le(1))
    fallback = valid_delta.ffill().shift(1)
    lag_delta, lag_gamma = valid_delta.shift(1), gamma.shift(1)
    use = (quote_ok & lag_delta.notna() & lag_gamma.ge(0) & np.isfinite(lag_gamma) &
           previous_stock.shift(1).gt(0) & np.isfinite(quote_mid))
    raw = lag_delta + lag_gamma*(quote_mid-previous_stock.shift(1))
    proxy = raw.clip(0,1).where(use,fallback)
    return fallback,proxy,use,use & (raw.lt(0)|raw.gt(1))


def account(signal,n,frequency,options,stocks,book,dates):
    members = book.iloc[:n]
    def panel(frame, label, key):
        return frame.pivot(index="date",columns=key,values=label).loc[dates,members[key]].to_numpy()
    ask,bid = (panel(stocks,k,"permno") for k in ["dlyask","dlybid"])
    mid = (ask+bid)/2
    call_ask,call_bid = (panel(options,k,"optionid") for k in ["best_offer","best_bid"])
    div = sum(np.nan_to_num(panel(stocks,k,"permno")) for k in ["dlyorddivamt","dlynonorddivamt"])
    initial_delta = panel(options,"delta","optionid")[0]
    targets = np.floor(100*signal.loc[dates,members.permno].to_numpy()+.5)
    targets[0] = np.floor(100*initial_delta+.5)
    dates_to_trade = (np.arange(len(dates))%frequency==0)
    dates_to_trade[-1] = True
    targets[~dates_to_trade] = np.nan
    shares = pd.DataFrame(targets).ffill().to_numpy()
    trades = np.diff(shares,axis=0)
    gross = np.sum(shares[:-1]*(np.diff(mid,axis=0)+div[1:]))
    spread = np.sum(abs(trades)*(ask[1:]-bid[1:])/2)
    premium = 100*call_bid[0].sum()
    notional = 100*mid[0].sum()
    cash = premium-shares[0]@mid[0]
    cash += np.sum(shares[:-1]*div[1:] - trades*mid[1:] - abs(trades)*(ask[1:]-bid[1:])/2)
    wealth = cash+shares[-1]@mid[-1]
    np.testing.assert_allclose(wealth,premium+gross-spread,atol=1e-7)
    return dict(names=n,frequency=frequency,notional_usd=notional,tickets=int(np.count_nonzero(trades)),
                stock_spread_bp=spread*1e4/notional,
                terminal_marked_pnl_bp=(wealth-50*(call_bid[-1]+call_ask[-1]).sum())*1e4/notional,
                terminal_buyback_pnl_bp=(wealth-100*call_ask[-1].sum())*1e4/notional,
                final_inventory_shares=shares[-1].sum()),shares[-1]


def main():
    access_check()
    _,book,options,stocks,_ = fetch_book()
    dates = sorted(stocks.date.unique())
    identity = identities(book)
    quotes = pd.concat([last_nbbo(d,m) for d,m in identity.groupby("date")],ignore_index=True)
    assert len(quotes)==1000 and not quotes.duplicated(["date","permno"]).any()
    ids = book.permno.to_list()
    def quote_panel(field):
        return quotes.pivot(index="date",columns="permno",values=field).reindex(index=dates,columns=ids)
    def option_panel(field):
        p = options.pivot(index="date",columns="optionid",values=field).loc[dates,book.optionid]
        p.columns = ids
        return p
    delta,gamma = option_panel("delta"),option_panel("gamma")
    stock_close = stocks.pivot(index="date",columns="permno",values="dlyclose").loc[dates,ids]
    signal_panels = {}
    coverage,accounts = [],[]
    book_reference = pd.read_csv(HERE/"us_option_pilot_summary.csv").set_index("names")
    for scheme in ["strict_map","verified_map"]:
        map_ok = quote_panel(scheme).eq(True)
        quote_ok = quote_panel("eligible_quote").eq(True)&map_ok
        fallback,proxy,used,clipped = build_signals(delta,gamma,stock_close,quote_panel("mid"),quote_ok)
        assert fallback.iloc[1:].notna().all().all() and proxy.iloc[1:].notna().all().all()
        signal_panels["prior_close"] = fallback
        signal_panels[scheme] = proxy
        # Same-day and later closing fields must never affect today's 15:45 estimate.
        for j in range(1,len(dates)):
            changed = []
            for series in [delta,gamma,stock_close]:
                copy = series.copy()
                copy.iloc[j:] = 0
                changed.append(copy)
            trial = build_signals(*changed,quote_panel("mid"),quote_ok)[1]
            pd.testing.assert_frame_equal(proxy.iloc[:j+1],trial.iloc[:j+1])
        for n in [50,100]:
            cols = ids[:n]
            for d in dates[1:]:
                mask = used.loc[d,cols]
                realized = delta.loc[d,cols].where(delta.loc[d,cols].between(0,1))
                comparable = mask & realized.notna()
                live = quotes.loc[quotes.date.eq(d)&quotes.permno.isin(cols)&quotes[scheme]]
                coverage.append(dict(date=d,names=n,mapping=scheme,expected=n,mapped=int(map_ok.loc[d,cols].sum()),
                    fresh_regular_nbbo=int(quote_ok.loc[d,cols].sum()),proxy_updates=int(mask.sum()),
                    fallback=int(n-mask.sum()),clipped=int(clipped.loc[d,cols].sum()),
                    quote_oldest_sec=live.loc[live.eligible_quote,"age_sec"].max(),
                    quote_median_sec=live.loc[live.eligible_quote,"age_sec"].median(),
                    same_day_delta_pairs=int(comparable.sum()),prior_abs_error_sum=(fallback.loc[d,cols]-realized).abs()[comparable].sum(),
                    proxy_abs_error_sum=(proxy.loc[d,cols]-realized).abs()[comparable].sum()))
    for n in [50,100]:
        for scheme,signal in signal_panels.items():
            ending = []
            for freq in [1,2]:
                row,held = account(signal,n,freq,options,stocks,book,dates)
                row["signal"] = scheme
                if scheme=="prior_close":
                    prefix = "carry_daily_" if freq==1 else "carry_alternate_"
                    for key,bench in [("tickets","tickets"),("stock_spread_bp","spread_bp"),
                            ("terminal_marked_pnl_bp","marked_pnl_bp"),("terminal_buyback_pnl_bp","buyback_pnl_bp")]:
                        np.testing.assert_allclose(row[key],book_reference.loc[n,prefix+bench],atol=1e-9)
                accounts.append(row)
                ending.append(held)
            np.testing.assert_array_equal(*ending)
    rows = pd.DataFrame(accounts)
    base = rows.query("signal=='prior_close'").set_index(["names","frequency"])
    daily = rows.loc[rows.frequency.eq(1)].set_index(["names","signal"])
    rows["gain_vs_prior_same_frequency_bp"] = [r.terminal_marked_pnl_bp-base.loc[(r.names,r.frequency),"terminal_marked_pnl_bp"] for r in rows.itertuples()]
    rows["gain_vs_daily_same_signal_bp"] = [r.terminal_marked_pnl_bp-daily.loc[(r.names,r.signal),"terminal_marked_pnl_bp"] for r in rows.itertuples()]
    rows.to_csv(HERE/"us_preclose_results.csv",index=False)
    pd.DataFrame(coverage).to_csv(HERE/"us_preclose_coverage.csv",index=False)
    print(rows.round(4).to_string(index=False))


if __name__=="__main__":
    main()
