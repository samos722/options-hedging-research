"""Audit permissions, historical identities and coverage; keep raw WRDS rows private."""
import json

import pandas as pd
import requests

from delta_bands import DATA
from provider_audit import OUT,connect

ROOT=OUT/"us_band_borrow"
SCHEMA="markit_msf_analytics_eqty_amer"
IDS={"SPY":("78462F103","US78462F1030"),"QQQ":("46090E103","US46090E1038")}


def query(con,sql,params=()):
    with con.cursor() as cur:
        cur.execute("set local statement_timeout='180s'")
        cur.execute(sql,params)
        return pd.DataFrame(cur.fetchall(),columns=[v[0] for v in cur.description])


def check_units(con):
    # A four-day aggregate check on ordinary US stocks tests numeric encoding;
    # it supplies no rate or inventory for either ETF.
    records=[]
    api="https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
    for date in ("2020-01-02","2020-06-03","2025-01-02","2025-06-03"):
        local=ROOT/("effr_"+date+".json")
        if not local.exists():
            resp=requests.get(api,params=dict(startDate=date,endDate=date),timeout=20)
            resp.raise_for_status()
            local.write_bytes(resp.content)
        entries=json.loads(local.read_text())["refRates"]
        assert len(entries)==1 and entries[0]["effectiveDate"]==date
        pct=float(entries[0]["percentRate"])
        r=query(con,f"""select count(*) as compared,
            count(*) filter (where abs(indicativefee+indicativerebate-%s)<0.000002) as within_tolerance
            from {SCHEMA}.amereqty{date[:4]} where datadate=%s and marketarea='US Equity (S&P500)'
            and indicativefee is not null and indicativerebate is not null""",(pct/100,date)).iloc[0]
        assert r.compared==r.within_tolerance and r.compared>=500
        records.append(dict(date=date,nyfed_effr_percent=pct,**r.to_dict()))
    pd.DataFrame(records).to_csv(DATA/"us_band_borrow_unit_checks.csv",index=False)


def audit():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=[]
    with connect() as con:
        def get(sql,params=()):
            return query(con,sql,params)
        evidence=get("""select distinct permno,ticker,cusip9,securitysubtype,secinfostartdt,secinfoenddt
                from crsp.stksecurityinfohist where ticker in ('SPY','QQQ') and secinfostartdt<='2025-12-31'
                and secinfoenddt>='2020-01-01' order by 2,5""")
        evidence.to_csv(ROOT/"crsp_ids.csv",index=False)
        for sym,(cusip,_) in IDS.items():
            sec=evidence[evidence.ticker.eq(sym)]
            assert set(sec.cusip9)=={cusip} and sec.permno.nunique()==1
            for date in ("2020-01-02","2020-12-31","2025-01-02","2025-12-31"):
                assert ((pd.to_datetime(sec.secinfostartdt)<=date)&(pd.to_datetime(sec.secinfoenddt)>=date)).any()
        check_units(con)
        field=get("""select a.attname as name, col_description(t.oid,a.attnum) as label
              from pg_class t join pg_namespace n on n.oid=t.relnamespace join pg_attribute a on a.attrelid=t.oid
              where n.nspname=%s and t.relname='amereqty2025' and a.attnum>0 order by a.attnum""",(SCHEMA,))
        field.to_csv(ROOT/"wrds_labels.csv",index=False)
        for yr in (2020,2025):
            tab=f"{SCHEMA}.amereqty{yr}"
            summary=get(f"select count(*) as rows,count(distinct datadate) as dates,min(datadate) as first,max(datadate) as last from {tab}").iloc[0]
            z=get(f"""select datadate,dxlid,isin,cusip,sedol,bbgid,bb_ticker,instrumentname,marketarea,
                  activeavailablequantity,lendablequantity,indicativefee,indicativerebate
                  from {tab} where isin=any(%s) or cusip=any(%s) order by datadate,dxlid""",
                  ([v[1] for v in IDS.values()],[y for v in IDS.values() for y in [v[0],v[0][:8]]]))
            z.to_parquet(ROOT/f"exact_{yr}.parquet",index=False)
            broad=get(f"""select dxlid,isin,cusip,bbgid,bb_ticker,instrumentname,marketarea,
                count(*) as obs,min(datadate) as first,max(datadate) as last from {tab}
                where bb_ticker ~* '^(SPY|QQQ)([ /.:]|$)' or instrumentname ilike '%%QQQ%%'
                or instrumentname ilike '%%SPDR%%500%%' or instrumentname ilike '%%SPDR%%S&P%%'
                or instrumentname ilike '%%PowerShares%%100%%' or instrumentname ilike '%%Nasdaq%%100%%trust%%'
                group by 1,2,3,4,5,6,7 order by 1,2,3""")
            broad.to_csv(ROOT/f"broad_{yr}.csv",index=False)
            rows.append(dict(year=yr,table=tab,**summary.to_dict(),exact_target_rows=len(z),
                             broad_distinct_security_keys=broad.dxlid.nunique(),
                             broad_us_security_keys=broad[broad.marketarea.str.startswith("US",na=False)].dxlid.nunique()))
        tab=f"{SCHEMA}.msfa_amer_chars"
        count=get(f"select count(*) as rows,count(datadate) as dates from {tab}").iloc[0]
        rows.append(dict(table=tab,**count.to_dict()))
        # Ordinary catalog entry points only. Restore the transaction after a denied query.
        for tab in ("markit_msf_analytics_eqty_other.othereqty2025","msfanly.othereqty2025",
                    "markit_msf_inst_eqty_amer.amereqty2025"):
            try:
                x=get(f"select datadate from {tab} limit 1")
                rows.append(dict(table=tab,access="read "+str(len(x))))
            except Exception as ex:
                con.rollback()
                rows.append(dict(table=tab,access=str(ex).splitlines()[0]))
    frame=pd.DataFrame(rows)
    frame.to_csv(DATA/"us_band_borrow_source.csv",index=False)
    print(frame.to_string(index=False),flush=True)
    for yr in (2020,2025):
        x=pd.read_csv(ROOT/f"broad_{yr}.csv")
        print(yr,x[["isin","bb_ticker","instrumentname","marketarea"]].drop_duplicates().to_string(index=False),flush=True)


if __name__=="__main__":
    audit()
