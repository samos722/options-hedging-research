"""Independently retrieve WRDS traded ETF close, volume and total-return marks."""
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from provider_audit import connect, OUT
from split_policy import HERE

CODES = ["159845","159915","159928","159939","510050","510210","510300","510500","512010","588000"]
FILE = OUT/"csmar_etf_quotation.csv"


def fetch():
    manifest = FILE.with_suffix(".json")
    if not FILE.exists() or not manifest.exists():
        query = """SELECT symbol, fundclassid, tradingdate, filling, closeprice, volume, amount,
            returndaily, comparableprice FROM csmar_funds.fund_mkt_quotation
            WHERE symbol=ANY(%s) AND tradingdate BETWEEN '2013-01-01' AND '2025-12-31'
            ORDER BY symbol,tradingdate"""
        with connect() as c, c.cursor() as q:
            sql = q.mogrify(query,(CODES,)).decode()
            temp = FILE.with_suffix(".staging")
            with temp.open("w") as f:
                q.copy_expert("COPY ("+sql+") TO STDOUT WITH CSV HEADER",f)
        check = pd.read_csv(temp,dtype={"symbol":str})
        assert not check.duplicated(["symbol","tradingdate"]).any() and set(check.symbol)==set(CODES)
        temp.replace(FILE)
        manifest.write_text(json.dumps(dict(query=sql, retrieved_utc=datetime.now(timezone.utc).isoformat(),
            provider="CSMAR via WRDS", source_vintage="current snapshot", use="local licensed academic research",
            parser="pandas CSV; prices CNY, returns decimal, volume as reported",
            sha256=hashlib.sha256(FILE.read_bytes()).hexdigest()),indent=2)+"\n")
    assert hashlib.sha256(FILE.read_bytes()).hexdigest()==json.loads(manifest.read_text())["sha256"]
    return pd.read_csv(FILE,dtype={"symbol":str},parse_dates=["tradingdate"])


def main():
    all_quotes = fetch()
    rows = []
    for code, g in all_quotes.groupby("symbol"):
        traded = g[(g.volume>0)&(g.closeprice>0)&(g.comparableprice>0)].set_index("tradingdate")
        rc = traded.comparableprice.pct_change(fill_method=None)
        row = dict(symbol=code, traded_marks=len(traded), first=str(traded.index.min().date()),last=str(traded.index.max().date()),
            internal_return_p99_abs_diff_bp=(rc-traded.returndaily).abs().quantile(.99)*1e4)
        suffix = ".SZ" if code[:2]=="15" else ".SS"
        yahoo = OUT/("yahoo_"+code+suffix+".csv")
        if yahoo.exists():
            y = pd.read_csv(yahoo,index_col=0,parse_dates=True)
            y.index = y.index.tz_localize(None)
            j = traded[["closeprice","comparableprice"]].join(y[["Close","Adj Close","Volume"]],how="left")
            gap = j["Adj Close"].isna() | j.Volume.le(0)
            pair = ~gap & (~gap).shift(1,fill_value=False)
            err = (j["Adj Close"].pct_change(fill_method=None)-j.comparableprice.pct_change(fill_method=None))*1e4
            row.update(missing_yahoo=int(gap.sum()), yahoo_return_pairs=int((pair&err.notna()).sum()),
                yahoo_errors_over_10bp=int((pair&(err.abs()>10)).sum()),max_abs_error_bp=err[pair].abs().max(),
                largest_diff_date=str(err[pair].abs().idxmax().date()))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(HERE/"etf_source_summary.csv",index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
