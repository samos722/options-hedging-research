"""Cache archived A-share ETF tickers' daily raw and forward-adjusted bars and audit the returned histories."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/"outputs"/HERE.name/"fund_quotes"
ENDPOINT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
CODES = ("159915","510300","510500","159845","159939","159928")

def fetch(task):
    code,year,style = task
    symbol = ("sh" if code.startswith("5") else "sz")+code
    target = DATA/f"{code}_{year}_{style or 'raw'}.csv"
    if target.exists():
        return
    for attempt in range(4):
        try:
            end = f"{year}-12-31" if year<2026 else "2026-11-20"
            response = requests.get(ENDPOINT,params={"param":f"{symbol},day,{year}-01-01,{end},400,{style}"},timeout=20)
            response.raise_for_status()
            payload = response.json()
            if payload.get("code")!=0:
                raise ValueError(str(payload)[:100])
            body = payload["data"]
            v = body.get(symbol,{}) if isinstance(body,dict) else {}
            bars = v.get(style+"day",v.get("day",[]))
            rows = [b[:6] for b in bars]
            f = pd.DataFrame(rows,columns=["date","open","close","high","low","lots"])
            if len(f):
                assert f.date.between(f"{year}-01-01",end).all() and f.date.is_unique
            tmp = target.with_suffix(".partial")
            f.to_csv(tmp,index=False,lineterminator="\n")
            tmp.replace(target)
            return
        except (ValueError,KeyError,requests.RequestException):
            if attempt==3:
                raise
            time.sleep(.4*(attempt+1))

# First trade with the new unit denomination, and new units per old unit.
SPLITS = {"510500":{"2015-04-15":.28032483,"2022-08-26":1.145397},
          "159845":{"2022-08-02":1/2.83868,"2023-03-01":1/1.337535},
          "159939":{"2023-02-16":2.},"159928":{"2021-06-25":4.}}
HALTS = {"159915":["2021-02-08"],"510500":["2015-04-13","2015-04-14"]}

def total_return_prices(code):
    target = DATA/f"{code}_yahoo.json"
    if not target.exists():
        ticker = code+(".SS" if code.startswith("5") else ".SZ")
        url = "https://query1.finance.yahoo.com/v8/finance/chart/"+ticker
        params = {"period1":"1325376000","period2":"1795305600","interval":"1d","events":"div,splits"}
        r = requests.get(url,params=params,headers={"User-Agent":"Mozilla/5.0"},timeout=20)
        r.raise_for_status()
        target.write_bytes(r.content)
    j = json.loads(target.read_bytes())["chart"]["result"][0]
    idx = pd.to_datetime(j["timestamp"],unit="s",utc=True).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
    bar = j["indicators"]["quote"][0]
    return pd.DataFrame({"adjusted":j["indicators"]["adjclose"][0]["adjclose"],"close":bar["close"],
                         "volume":bar["volume"]},index=idx).loc[:"2026-11-20"]

def main():
    DATA.mkdir(parents=True,exist_ok=True)
    years = range(2012,2027)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,[(c,y,s) for c in CODES for y in years for s in ("","qfq")]))
    manifest = []
    for c in CODES:
        def merge(kind):
            files = [pd.read_csv(DATA/f"{c}_{y}_{kind}.csv") for y in years]
            return pd.concat([f for f in files if len(f)],ignore_index=True).set_index("date").sort_index()
        r,a = merge("raw"),merge("qfq")
        assert r.index.equals(a.index) and r.index.is_unique and (r.close>0).all() and (a.close>0).all()
        f = pd.DataFrame(dict(raw=r.close,adjusted=a.close,volume=r.lots*100))
        f["amount"] = f.volume*f.raw
        # Check the daily scale and share-volume convention against independent local copies.
        ref = HERE.parents[1]/"outputs/data_validation_20261123"/f"yahoo_{c}.{'SS' if c.startswith('5') else 'SZ'}.csv"
        overlap,med_ret,p99_ret,volume_ratio = 0,np.nan,np.nan,np.nan
        if ref.exists():
            yahoo = pd.read_csv(ref)
            yahoo.index = yahoo.Date.str[:10]
            paired = pd.concat([f.adjusted.pct_change(fill_method=None),yahoo["Adj Close"].pct_change(fill_method=None),f.amount,yahoo.Volume*yahoo.Close],axis=1,join="inner").dropna()
            overlap = len(paired)
            err = abs(paired.iloc[:,0]-paired.iloc[:,1])*10000
            med_ret,p99_ret = err.median(),err.quantile(.99)
            active = paired.iloc[:,3]>0
            volume_ratio = (paired.loc[active].iloc[:,2]/paired.loc[active].iloc[:,3]).median()
            assert overlap>2500 and med_ret<12 and .9<volume_ratio<1.1,(c,med_ret,volume_ratio)
        # Yahoo adjusts for both cash and splits. Backfill isolated holes on the raw tape only
        # where the two adjacent known conversion factors agree (no intervening corporate action).
        y = total_return_prices(c).reindex(f.index)
        factor = y.adjusted/f.raw
        near = factor.ffill()/factor.bfill()
        recovered = y.adjusted.isna() & near.between(.998,1.002)
        joined = y.adjusted.where(y.adjusted.notna(),(f.raw*factor.ffill()).where(recovered))
        # Leave any unverified gaps missing. The cohort screen requires an uninterrupted price history.
        returns = joined.pct_change(fill_method=None)
        ratio = pd.Series(1.,index=f.index)
        for date,k in SPLITS.get(c,{}).items():
            ratio.loc[date] = k
            at = f.index.get_loc(date)
            window = f.index[max(1,at-2):at+3]
            returns.loc[window] = ((f.raw/f.raw.shift())*ratio-1).loc[window]
        if c.startswith("159"):
            events = json.loads((DATA/f"{c}_yahoo.json").read_bytes())["chart"]["result"][0].get("events",{})
            assert not events.get("dividends")
            returns = f.raw*ratio/f.raw.shift()-1
        assert returns.iloc[1:].notna().all() and returns.abs().max()<.23,(c,returns.abs().nlargest(5))
        f["adjusted"] = joined.iloc[0]*(1+returns.fillna(0)).cumprod()
        f["split"] = ratio
        for date in HALTS.get(c,[]):
            assert date not in f.index
            prev = f.loc[f.index<date].iloc[-1].copy()
            prev[["amount","volume"]] = 0.
            prev["split"] = 1.
            f.loc[date] = prev
            f.sort_index(inplace=True)
        path = DATA/f"{c}.csv"
        f.to_csv(path,float_format="%.9f",lineterminator="\n")
        manifest.append(dict(code=c,first=f.index[0],last=f.index[-1],trading_rows=len(joined),halt_rows=len(HALTS.get(c,[])),valued_dates=int(f.adjusted.notna().sum()),yahoo_gap_repairs=int(recovered.sum()),overlap=overlap,
                             tencent_qfq_vs_local_median_bp=med_ret,tencent_qfq_vs_local_p99_bp=p99_ret,
                             median_cash_turnover_proxy_ratio=volume_ratio,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(manifest).to_csv(HERE/"fund_sources.csv",index=False,float_format="%.8f",lineterminator="\n")
    print(pd.DataFrame(manifest).drop(columns="sha256").to_string(index=False))

if __name__=="__main__":
    main()
