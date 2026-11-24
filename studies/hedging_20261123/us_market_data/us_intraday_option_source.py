"""Audit WRDS entitlements, fixed option identities and end-of-day calibration."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
import psycopg2
import requests

from provider_audit import OUT, connect
from split_policy import HERE
from us_market_data.us_forward import ROOT as FORWARD
from us_market_data.us_long_validation import load
from us_option_pilot import cached, fetch_book

ROOT = OUT/'us_intraday_option_source'
ROOT.mkdir(exist_ok=True)
CLOCK_CATALOG = """SELECT n.nspname,count(DISTINCT c.oid)
FROM pg_namespace n JOIN pg_class c ON c.relnamespace=n.oid
JOIN pg_attribute a ON a.attrelid=c.oid AND a.attnum>0 AND NOT a.attisdropped
WHERE c.relkind IN ('r','p','v','m','f') AND
(a.attname IN ('delta','optionid','cp_flag','opraticker','osi_symbol','put_call','strike','strike_price')
 OR c.relname ~* 'option') AND EXISTS (SELECT 1 FROM pg_attribute x WHERE x.attrelid=c.oid
 AND x.attnum>0 AND NOT x.attisdropped AND (x.atttypid IN (1083,1114,1184,1266)
 OR x.attname ~ '(^timestamp|quote_time|^time$|hhmm|^bid_?(1545|345)|^asof_time|^snap_time)'))
GROUP BY 1 ORDER BY 1"""


def probe():
    relations = ['cboe.optprice_2025','cboe.ivlisted_2025','cboe_eod.optprice_2025',
                 'cboe_eod.ivlisted_2025','cboe.optcontract','cboe_all.cboe',
                 'cboe_sample.optprice','cboe_sample.ivlisted','optionm_all.opprcd2025',
                 'taqm_2025.complete_nbbo_20250103','optionm.tick_option_price_2023']
    audit = {}
    with connect() as db, db.cursor() as c:
        for table in relations:
            c.execute("""SELECT has_schema_privilege(n.oid,'USAGE'),has_table_privilege(t.oid,'SELECT')
                FROM pg_namespace n JOIN pg_class t ON t.relnamespace=n.oid
                WHERE n.nspname=%s AND t.relname=%s""", table.split('.'))
            flags = c.fetchone()
            try:
                c.execute('SELECT 1 FROM '+table+' LIMIT 1')
                status = dict(rows=len(c.fetchall()),sqlstate='00000')
            except psycopg2.Error as e:
                status = dict(sqlstate=e.pgcode,reason=e.diag.message_primary)
                db.rollback()
            audit[table] = dict(schema_usage=flags[0],relation_select=flags[1]) | status
        c.execute(CLOCK_CATALOG)
        audit['clock_field_search'] = dict(c.fetchall())
        c.execute("""SELECT n.nspname,c.relname,array_agg(a.attname ORDER BY a.attnum)
            FROM pg_namespace n JOIN pg_class c ON c.relnamespace=n.oid JOIN pg_attribute a ON a.attrelid=c.oid
            WHERE a.attnum>0 AND NOT a.attisdropped AND (n.nspname='optionm_all' AND c.relname='opprcd2025'
            OR n.nspname='cboe_eod' AND c.relname IN ('optprice_2025','ivlisted_2025'))
            GROUP BY 1,2""")
        audit['columns'] = {s+'.'+t: cols for s,t,cols in c.fetchall()}
        c.execute("""SELECT 'option',min(date),max(date) FROM optionm_all.opprcd2025
            UNION ALL SELECT 'underlying',min(date),max(date) FROM optionm_all.secprd2025""")
        audit['ivydb_2025_observed_dates'] = {name:(first,last) for name,first,last in c.fetchall()}
        c.execute("""SELECT min(date),max(date) FROM phlx.coph""")
        audit['phlx_trade_dates'] = c.fetchone()
    return audit


def read(tag, query, args=()):
    return cached(tag, query, args, ROOT)


def osi(symbol, expiry, flag, strike_mills):
    # OptionMetrics uses a variable-width numeric strike. OCC pads the strike to eight digits.
    root, ymd, typ, k = re.fullmatch(r'([\w.\-/]+)\s+(\d{6})([CP])(\d+)', symbol.strip()).groups()
    assert ymd==pd.Timestamp(expiry).strftime('%y%m%d') and typ==flag and int(k)==strike_mills
    return f'{root:<6}{ymd}{typ}{int(k):08d}'


def fixed_crosscheck():
    start, end = '2023-12-01','2023-12-15'
    _, book, _, _, _ = fetch_book(start,end,FORWARD/start)
    fixed = read('december_fixed',"""SELECT o.optionid,o.date,o.symbol,o.exdate,o.cp_flag,o.strike_price,
        o.secid,o.contract_size,o.ss_flag,o.best_bid,o.best_offer,o.delta,o.gamma,s.cusip,s.ticker
        FROM optionm_all.opprcd2023 o JOIN LATERAL (SELECT cusip,ticker FROM optionm_all.secnmd
        WHERE secid=o.secid AND effect_date<=o.date ORDER BY effect_date DESC LIMIT 1) s ON true
        WHERE o.optionid=ANY(%s) AND o.date BETWEEN %s AND %s ORDER BY o.optionid,o.date""",
        (book.optionid.astype(int).tolist(),start,end))
    assert set(fixed.optionid)==set(book.optionid) and not fixed.duplicated(['optionid','date']).any()
    fixed['osi'] = [osi(r.symbol,r.exdate,r.cp_flag,r.strike_price) for r in fixed.itertuples()]
    sample = read('cboe_sample_matched',"""SELECT c.ositicker,c.eqid,e.ticker,e.cusip,c.optid,c.putcall,c.strike,
        c.expdate,c.exercise,c.udltype,c.multiplier,c.units,c.opttype,p.date_ AS date,p.bid,p.ask,g.delta,g.gamma
        FROM cboe_sample.optcontract c JOIN cboe_sample.eqmaster e USING(eqid)
        JOIN cboe_sample.optprice p USING(optid) JOIN cboe_sample.ivlisted g USING(optid,date_)
        WHERE c.ositicker=ANY(%s) AND p.date_ BETWEEN %s AND %s ORDER BY c.optid,p.date_""",
        (sorted(fixed.osi.unique()),start,end))
    both = fixed.merge(sample,left_on=['osi','date'],right_on=['ositicker','date'],suffixes=('_om','_cb'),
                       validate='one_to_one')
    assert both.cusip_om.str.zfill(8).eq(both.cusip_cb.str.zfill(9).str[:8]).all()
    assert both.ticker_om.eq(both.ticker_cb).all() and both.exdate.eq(both.expdate).all()
    assert both.strike_price.eq(both.strike*1000).all() and both.cp_flag.eq('C').all() and both.putcall.eq('C').all()
    assert both.exercise.eq('A').all() and both.udltype.eq('E').all() and both.opttype.eq('STAN').all()
    assert both.units.eq(100).all() and both.multiplier.eq(100).all() and both.contract_size.eq(100).all()
    assert both.ss_flag.astype(str).eq('0').all()
    dates = read('sample_dates',"""SELECT p.date_,count(*) AS pairs,count(DISTINCT p.optid) AS contracts
        FROM cboe_sample.optprice p JOIN cboe_sample.ivlisted g USING(optid,date_) GROUP BY 1 ORDER BY 1""")
    market = read('december_calendar',"""SELECT date FROM crsp.dsi WHERE date BETWEEN %s AND %s ORDER BY date""",
                  ('2023-12-01','2023-12-31'))
    assert np.array_equal(dates.date_,market.date)
    stats = read('sample_metadata',"""SELECT count(*) AS contracts,count(DISTINCT oc.eqid) AS underlying,
        count(DISTINCT ds.permno) FILTER (WHERE ds.sharetype='NS' AND ds.securitytype='EQTY'
        AND ds.securitysubtype='COM') AS crsp_common,count(*) FILTER(WHERE oc.putcall='C' AND oc.udltype='E'
        AND oc.exercise='A' AND oc.opttype='STAN' AND oc.multiplier=100 AND oc.units=100) AS std_calls,
        count(*) FILTER(WHERE oc.putcall='C' AND oc.units=84) AS adjusted_calls
        FROM cboe_sample.optcontract oc JOIN cboe_sample.eqmaster e USING(eqid)
        LEFT JOIN crsp.dsf_v2 ds ON ds.dlycaldt='2023-12-01' AND ds.cusip=left(e.cusip,8) AND ds.ticker=e.ticker""")
    q = both[both.bid.gt(0)&both.ask.ge(both.bid)&both.best_bid.gt(0)&both.best_offer.ge(both.best_bid)&
             both.delta_om.between(0,1)&both.delta_cb.between(0,1)&both.gamma_om.ge(0)&both.gamma_cb.ge(0)]
    audit = dict(stats.iloc[0]) | dict(sample_dates=len(dates),sample_option_dates=int(dates.pairs.sum()),
        sample_first=dates.date_.iloc[0],sample_last=dates.date_.iloc[-1],matching_contracts=q.optionid.nunique(),
        matching_first50=q.optionid.isin(book.iloc[:50].optionid).groupby(q.optionid).any().sum(),
        matching_days=len(q),matching_rows=len(both),bid_equal=int(np.isclose(q.best_bid,q.bid).sum()),
        ask_equal=int(np.isclose(q.best_offer,q.ask).sum()),delta_mae=(q.delta_om-q.delta_cb).abs().mean(),
        delta_max_error=(q.delta_om-q.delta_cb).abs().max(),gamma_mae=(q.gamma_om-q.gamma_cb).abs().mean())
    return audit


def live_endpoints():
    results = []
    for start in ('2025-01-02','2025-07-14'):
        z, _ = load(start,100,'preclose')
        days = z.dates[:2].strftime('%Y-%m-%d').to_list()
        chosen = z.optionid.sort_values().iloc[:3]
        sql = """SELECT optionid,date,symbol,secid,cp_flag,ss_flag,strike_price,exdate,contract_size,
            best_bid,best_offer,delta,gamma FROM optionm_all.opprcd2025
            WHERE optionid=ANY(%s) AND date=ANY(%s::date[]) ORDER BY date,optionid"""
        rows = read('actual_daily_'+start,sql,(chosen.astype(int).tolist(),days))
        assert len(rows)==6 and not rows.duplicated(['optionid','date']).any()
        assert rows.cp_flag.eq('C').all() and rows.contract_size.eq(100).all() and rows.ss_flag.astype(str).eq('0').all()
        for r in rows.itertuples():
            t, stock = pd.Timestamp(r.date), int(chosen[chosen.eq(r.optionid)].index.item())
            osi(r.symbol,r.exdate,r.cp_flag,r.strike_price)
            assert r.strike_price==round(z.strike[stock]*1000) and pd.Timestamp(r.exdate)==z.expiry[stock]
            for field,panel in [('best_bid',z.option_bid),('best_offer',z.option_ask),('delta',z.delta),('gamma',z.gamma)]:
                np.testing.assert_allclose(getattr(r,field),panel.at[t,stock],rtol=0,atol=1e-12)
        results.append(dict(start=start,dates=len(days),contracts=len(chosen),daily_rows=len(rows),
                            passed_quote_greek_comparisons=4*len(rows)))
    return results


def endpoint():
    schedule = pd.read_csv(HERE/'us_long_2025_preclose_coverage.csv')
    selected = schedule[schedule.status.eq('complete') & schedule.oi_10pct.eq('formed')]
    rows=[]
    for entry in selected.itertuples():
        z,_ = load(entry.start,entry.names,'preclose')
        d=z.delta.where(z.delta.ge(0)&z.delta.le(1))
        lag=d.ffill().shift()
        update=(d.shift().notna() & z.gamma.shift().ge(0) & np.isfinite(z.gamma.shift()) &
                z.stock_close.shift().gt(0) & z.stock_preclose_mid.notna())
        proxy=(d.shift()+z.gamma.shift()*(z.stock_preclose_mid-z.stock_close.shift())).clip(0,1).where(update,lag)
        regular=z.regular_session.iloc[1:]
        days=regular.index[regular]
        np.testing.assert_allclose(lag.loc[days],z.signal_lag.loc[days],equal_nan=True)
        np.testing.assert_allclose(proxy.loc[days],z.signal_preclose.loc[days],equal_nan=True)
        for scope, flag in [('available_with_fallback',lag.notna()),('fresh_update',update)]:
            ok=(d.notna() & flag).loc[days]
            err_lag=(lag-d).abs().loc[days].where(ok)
            err_pre=(proxy-d).abs().loc[days].where(ok)
            rows.append(dict(start=entry.start,names=entry.names,scope=scope,cells=int(ok.size),
                             pairs=int(ok.to_numpy().sum()),lag_abs=err_lag.sum().sum(),
                             proxy_abs=err_pre.sum().sum()))
    frame=pd.DataFrame(rows)
    out=frame.groupby(['names','scope']).agg(windows=('start','count'),cells=('cells','sum'),
                pairs=('pairs','sum'),lag_abs=('lag_abs','sum'),proxy_abs=('proxy_abs','sum')).reset_index()
    for label in ('lag','proxy'):
        out[label+'_mae']=out.pop(label+'_abs')/out.pairs
    return out


def public_samples():
    results = {}
    for code in (215,217):
        path=ROOT/f'cboe_{code}.zip'
        meta=path.with_suffix('.json')
        url=f'https://datashop.cboe.com/download/sample/{code}'
        if not path.is_file() or not meta.is_file():
            response=requests.get(url,timeout=(10,35))
            response.raise_for_status()
            path.write_bytes(response.content)
            meta.write_text(json.dumps(dict(url=url,sha256=sha256(response.content).hexdigest())))
        record=json.loads(meta.read_text())
        expected_sha={215:'7645a6cc94f1a984e98264a4b494f748e373c30ecde85de25ceadb83a5c56782',
                      217:'981be1aafe6970e798d5be42f049e6c5b6e507f01cb1509ab513e9bc2e08da24'}
        assert record['url']==url and sha256(path.read_bytes()).hexdigest()==record['sha256']==expected_sha[code]
        with ZipFile(path) as archive:
            if code==217:
                name=next(s for s in archive.namelist() if 'no_cgi' in s and s.endswith('.csv'))
                q=pd.read_csv(archive.open(name))
                assert {'bid_1545','ask_1545','delta_1545','gamma_1545'}.issubset(q)
                _,b,*_=fetch_book('2023-08-01','2023-08-15',FORWARD/'2023-08-01')
                common=set(b.ticker)&set(q.underlying_symbol)
                results['timed_eod_demo']=dict(dates=sorted(q.quote_date.unique()),symbols=sorted(q.underlying_symbol.unique()),
                                               matching_august_tickers=sorted(common))
            else:
                stamps=set()
                for nested in archive.namelist():
                    if not nested.endswith('.zip') or '__MACOSX' in nested:
                        continue
                    with ZipFile(BytesIO(archive.read(nested))) as inner:
                        for name in inner.namelist():
                            if not name.endswith('.csv') or '__MACOSX' in name:
                                continue
                            table=pd.read_csv(inner.open(name),usecols=['quote_datetime'])
                            stamps.update(pd.to_datetime(table.quote_datetime.unique()))
                results['interval_demo']=dict(dates=sorted({str(t.date()) for t in stamps}),
                                              timestamps_at_1545=sum(t.hour==15 and t.minute==45 for t in stamps))
    return results


def tesla():
    from us_market_data.us_delta_signal import transport
    from us_portfolios.us_joint_data_taq import latest
    from us_market_data.us_preclose import LINK

    prev, day = pd.Timestamp('2023-08-24'), pd.Timestamp('2023-08-25')
    stock=read('tsla_stock_identity',"""SELECT permno,cusip,ticker,dlycaldt AS date,
CASE WHEN dlycaldt='2023-08-24' THEN dlyclose END AS dlyclose,dlycumfacpr,sharetype,
securitytype,securitysubtype FROM crsp.dsf_v2 WHERE dlycaldt IN ('2023-08-24','2023-08-25')
AND ticker='TSLA' ORDER BY date""")
    assert stock.date.tolist()==[str(prev.date()),str(day.date())] and stock.cusip.nunique()==stock.permno.nunique()==1
    assert stock.securitytype.eq('EQTY').all() and stock.securitysubtype.eq('COM').all() and stock.sharetype.eq('NS').all()
    assert stock.dlycumfacpr.nunique()==1 and stock.dlycumfacpr.gt(0).all()
    cus=stock.cusip.iloc[0]
    name=read('tsla_vendor_identity',"""SELECT n.secid,n.cusip,n.ticker,n.effect_date,i.exercise_style
FROM (SELECT DISTINCT ON(secid) secid,cusip,ticker,effect_date FROM optionm_all.secnmd
WHERE secid IN (SELECT secid FROM optionm_all.secnmd WHERE cusip=%s) AND effect_date<=date '2023-08-24'
ORDER BY secid,effect_date DESC) n JOIN optionm_all.opinfd i USING(secid) WHERE n.cusip=%s AND n.ticker='TSLA'""",(cus,cus))
    assert len(name)==1 and name.exercise_style.item()=='A'
    stock_prev=read('tsla_om_stock',"""SELECT secid,date,CASE WHEN date='2023-08-24' THEN close END AS close,cfadj FROM optionm_all.secprd2023
        WHERE secid=%s AND date BETWEEN '2023-08-24' AND '2023-08-25' ORDER BY date""",(int(name.secid.item()),))
    assert stock_prev.date.tolist()==stock.date.tolist() and stock_prev.cfadj.nunique()==1
    np.testing.assert_allclose(stock_prev.close.iloc[0],stock.dlyclose.iloc[0],rtol=0,atol=1e-8)
    master=read('tsla_taq_master',"""SELECT date,symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag
FROM taqm_2023.mastm_20230825 WHERE left(cusip,8)=%s""",(cus,))
    link=read('tsla_taq_link',LINK,('2023-08-25','2023-08-25',[int(stock.permno.iloc[0])]))
    assert len(master)==len(link)==1 and master.cusip.item()[:8]==cus and len(master.cusip.item())==9
    assert link.ncusip.item()==cus and master.sec_type.item()=='A' and master.test_symbol_flag.item()=='N'
    assert link.date.item()==master.date.item()=='2023-08-25' and link.sym_suffix.isna().item()
    assert master.symbol_15.item()==master.cta_symbol.item()==link.sym_root.item()==link.ticker.item()=='TSLA'
    quote=latest('2023-08-25',master.assign(verified_map=True),ROOT)
    assert len(quote)==1 and quote.sym_root.item()=='TSLA'
    q=quote.iloc[0]
    timestamp_ns=pd.Timedelta(q.time_m).value+int(q.time_m_nano)
    age=(pd.Timedelta(hours=15,minutes=45).value-timestamp_ns)/1e9
    qualified=(q.states==1 and 0<=age<=60 and q.qu_cond=='R' and (pd.isna(q.nbbo_qu_cond) or q.nbbo_qu_cond in ('R','RR'))
               and q.ask>=q.bid>0 and min(q.bid_size,q.ask_size)>0 and (q.ask-q.bid)/((q.ask+q.bid)/2)<=.02)
    with ZipFile(ROOT/'cboe_217.zip') as z:
        member=next(s for s in z.namelist() if 'no_cgi' in s and s.endswith('.csv'))
        df=pd.read_csv(z.open(member))
    sampled=df[df.underlying_symbol.eq('TSLA')&df.option_type.eq('C')].copy()
    # A regular, unadjusted root and the matching OptionMetrics standard settlement and multiplier
    # are required. Blank delivery_code by itself does not establish a 100-share deliverable.
    assert sampled.quote_date.eq('2023-08-25').all()
    regular=sampled[sampled.root.eq('TSLA') & sampled.delivery_code.isna()].copy()
    under=regular[['underlying_bid_1545','underlying_ask_1545']].drop_duplicates()
    assert len(under)==1
    bid,ask=under.iloc[0]
    assert np.isfinite([bid,ask]).all() and ask>=bid>0
    marks={'cboe_underlying':(bid+ask)/2}
    if qualified:
        marks={'taq_underlying':(q.bid+q.ask)/2}
        if not np.allclose([bid,ask],[q.bid,q.ask],rtol=0,atol=1e-8):
            marks['cboe_underlying']=(bid+ask)/2
    prior=read('tsla_previous_chain',"""SELECT secid,optionid,date,symbol,exdate,cp_flag,strike_price,ss_flag,contract_size,
delta,gamma FROM optionm_all.opprcd2023 WHERE secid=%s AND date='2023-08-24' AND cp_flag='C' ORDER BY optionid""",
               (int(name.secid.item()),))
    terms=prior[prior.contract_size.eq(100)&prior.ss_flag.astype(str).eq('0')].copy()
    terms['osi']=[osi(r.symbol,r.exdate,r.cp_flag,r.strike_price) for r in terms.itertuples()]
    terms=terms[terms.osi.str[:6].str.strip().eq('TSLA')].copy()
    terms['days']=(pd.to_datetime(terms.exdate)-day).dt.days
    regular['days']=(pd.to_datetime(regular.expiration)-day).dt.days
    regular['osi']=[f"{r.root:<6}{pd.Timestamp(r.expiration):%y%m%d}{r.option_type}{int(round(1000*r.strike)):08d}"
                    for r in regular.itertuples()]
    assert terms.osi.is_unique and regular.osi.is_unique and terms.optionid.is_unique
    term_band=terms[terms.days.between(30,60)]
    vendor_band=regular[regular.days.between(30,60)]
    eligible=term_band[term_band.delta.between(.30,.70)]
    matched=eligible.merge(vendor_band,on='osi',suffixes=('','_cboe'),validate='one_to_one')
    assert matched.strike_price.eq(matched.strike*1000).all() and matched.exdate.eq(matched.expiration).all()
    quote_ok=matched.bid_1545.gt(0)&matched.ask_1545.ge(matched.bid_1545)&matched.bid_size_1545.gt(0)&matched.ask_size_1545.gt(0)
    label_ok=matched.delta_1545.between(0,1)&np.isfinite(matched.delta_1545)
    inputs_ok=matched.gamma.ge(0)&np.isfinite(matched.gamma)
    m=matched[quote_ok&label_ok&inputs_ok].copy()
    coverage=dict(cboe_tsla_calls=len(sampled),cboe_unadjusted_roots=len(regular),cboe_in_band=len(vendor_band),
             om_prior_calls=len(prior),om_standard=len(terms),om_in_band=len(term_band),eligible=len(eligible),
             matched=len(matched),new_or_unmatched_vendor_band=int((~vendor_band.osi.isin(term_band.osi)).sum()),
             missing_vendor_rows=len(eligible)-len(matched),bad_option_quote=int((~quote_ok).sum()),
             bad_model_label=int((~label_ok).sum()),bad_previous_gamma=int((~inputs_ok).sum()),
             usable=len(m),expirations=m.expiration.nunique(),taq_good=bool(qualified),taq_age_seconds=age,
             stock_bidask_agree=bool(qualified and np.allclose([bid,ask],[q.bid,q.ask],rtol=0,atol=1e-8)))
    if m.empty:
        coverage['other_tenors']=terms.groupby('days').agg(standard=('osi','size')).to_dict()
        return coverage,pd.DataFrame()
    audit=[]
    for source,spot in marks.items():
        days=m.days.to_numpy()
        estimates,updated=transport(m.delta.to_numpy(),m.gamma.to_numpy(),stock.dlyclose.iloc[0],spot,
                         m.strike.to_numpy(),(days+15/1440)/(days+1),m.delta.to_numpy())
        assert np.all(updated)
        for method,estimate in estimates.items():
            err=estimate-m.delta_1545.to_numpy()
            audit.append(dict(source=source,method=method,pairs=len(err),mae=np.abs(err).mean(),
                              rmse=np.sqrt(np.square(err).mean()),bias=err.mean(),max_abs=np.abs(err).max()))
            m[source+'_'+method]=estimate
    m.to_csv(ROOT/'tesla_contract_checks.csv',index=False)
    # Check the second published version after scoring the registered primary file.
    # Keep its model labels out of the primary estimates and out of the frozen book.
    with ZipFile(ROOT/'cboe_217.zip') as z:
        historical=next(s for s in z.namelist() if 'cgi_or_historical' in s and s.endswith('.csv'))
        other=pd.read_csv(z.open(historical)).query("underlying_symbol=='TSLA'")
    keys=['expiration','option_type','strike']
    compare=m.merge(other,on=keys,validate='one_to_one',suffixes=('','_sibling'))
    assert len(compare)==len(m)
    for field in ('bid_1545','ask_1545','bid_size_1545','ask_size_1545','underlying_bid_1545','underlying_ask_1545'):
        np.testing.assert_array_equal(compare[field],compare[field+'_sibling'])
    difference=(compare.delta_1545-compare.delta_1545_sibling).abs()
    coverage.update(sibling_changed_labels=int(difference.gt(1e-12).sum()),sibling_max_label_difference=difference.max())
    scores=pd.DataFrame(audit)
    scores['sibling_label_mae']=[(compare[r.source+'_'+r.method]-compare.delta_1545_sibling).abs().mean()
                                 for r in scores.itertuples()]
    return coverage,scores


def main():
    result=dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),wrds=probe(),
                sample_2023=fixed_crosscheck(),daily_2025=live_endpoints(),public_cboe=public_samples())
    output=endpoint()
    result['endpoint']=output.to_dict('records')
    result['tesla_coverage'],scores=tesla()
    result['tesla_scores']=scores.to_dict('records')
    scores.to_csv(HERE/'us_intraday_option_source.csv',index=False)
    print(result['tesla_coverage'])
    print(scores.to_string(index=False))
    (ROOT/'evidence.json').write_text(json.dumps(result,indent=2,default=str))
    print('Catalog matches',result['wrds']['clock_field_search'])
    print(result['sample_2023'])
    print(output.to_string(index=False))


if __name__=='__main__':
    main()
