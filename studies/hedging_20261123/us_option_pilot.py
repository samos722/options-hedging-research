"""Locked US option pilot, June 3–17 2024. Licensed records stay local."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
from provider_audit import OUT, connect
from split_policy import HERE

ROOT = OUT/"us_option_pilot_20240603"
START, END = "2024-06-03", "2024-06-17"


# Numeric-looking CUSIPs can contain E followed by digits or start with zero.
IDENTIFIER_TYPES = dict.fromkeys(("cusip", "ncusip"), str)


_source_connection = ContextVar("wrds_source_connection",default=None)


@contextmanager
def source_connection():
    """Use one read-only WRDS connection for a batch of ordinary, request-hashed cache reads."""
    conn=connect()
    try:
        conn.set_session(readonly=True)
        token=_source_connection.set(conn)
        try:
            yield
        finally:
            _source_connection.reset(token)
    finally:
        conn.close()


def cached(tag, query, args, root=ROOT, timeout_seconds=120):
    root.mkdir(parents=True,exist_ok=True)
    path, meta = root/(tag+".csv"), root/(tag+".json")
    request = hashlib.sha256((query+repr(args)).encode()).hexdigest()
    if path.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m["request"]==request and hashlib.sha256(path.read_bytes()).hexdigest()==m["sha256"]:
            return pd.read_csv(path, dtype=IDENTIFIER_TYPES)
    with (_source_connection.get() or connect()) as c,c.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = %s",(str(int(timeout_seconds))+"s",))
        sql = cursor.mogrify(query,args).decode()
        with NamedTemporaryFile(mode="wb",dir=root,delete=False) as f:
            stage = Path(f.name)
            try:
                cursor.copy_expert("COPY ("+sql+") TO STDOUT WITH CSV HEADER",f)
            except Exception:
                stage.unlink(missing_ok=True)
                raise
    frame = pd.read_csv(stage, dtype=IDENTIFIER_TYPES)
    sha = hashlib.sha256(stage.read_bytes()).hexdigest()
    stage.replace(path)
    meta.write_text(json.dumps(dict(sql=sql,request=request,sha256=sha,rows=len(frame),
        retrieved=datetime.now(timezone.utc).isoformat(),vintage="current WRDS research snapshot"),indent=2))
    return frame


def fetch_book(start=START, end=END, root=ROOT):
    year = pd.Timestamp(start).year
    if pd.Timestamp(end).year != year or year not in (2023, 2024):
        raise ValueError("This study uses single-year 2023 or 2024 OptionMetrics tables")
    def read(tag, sql, args):
        return cached(tag, sql, args, root)

    query = f"""WITH names AS (
        SELECT DISTINCT ON (secid) secid,cusip FROM optionm_all.secnmd
        WHERE effect_date<=%s ORDER BY secid,effect_date DESC),
    linked AS (SELECT cusip,min(secid) secid FROM names WHERE cusip<>'' GROUP BY cusip HAVING count(*)=1),
    underlying AS (SELECT s.permno,s.permco,s.dlycap,l.secid,s.ticker
        FROM crsp.dsf_v2 s JOIN linked l ON l.cusip=s.cusip
        WHERE s.dlycaldt=%s AND s.sharetype='NS' AND s.securitytype='EQTY'
        AND s.securitysubtype='COM' AND s.usincflg='Y' AND s.issuertype IN ('CORP','ACOR')
        AND s.primaryexch IN ('N','A','Q') AND s.conditionaltype='RW' AND s.tradingstatusflg='A'
        AND s.dlyclose BETWEEN 5 AND 500 AND s.dlycap>0),
    calls AS (SELECT DISTINCT ON (u.permno) u.*,o.optionid,o.exdate,o.strike_price,o.delta,
        (o.best_offer-o.best_bid)/(.5*(o.best_offer+o.best_bid)) rel_spread
        FROM underlying u JOIN optionm_all.opprcd{year} o USING(secid)
        WHERE o.date=%s AND o.exdate-o.date BETWEEN 28 AND 42 AND o.cp_flag='C'
        AND o.contract_size=100 AND o.ss_flag='0' AND o.open_interest>=50 AND o.delta BETWEEN .35 AND .65
        AND o.gamma>0 AND o.best_bid>0 AND o.best_offer>=o.best_bid
        AND (o.best_offer-o.best_bid)<=.30*.5*(o.best_offer+o.best_bid)
        ORDER BY u.permno,abs(o.delta-.5),abs((o.exdate-o.date)-35),
        (o.best_offer-o.best_bid)/(.5*(o.best_offer+o.best_bid)),o.optionid)
    SELECT DISTINCT ON (permco) * FROM calls ORDER BY permco,dlycap DESC,permno"""
    pool = read("eligible",query,(start,start,start)).sort_values("permno").reset_index(drop=True)
    assert pool.permco.is_unique and pool.permno.is_unique and pool.secid.is_unique and pool.optionid.is_unique
    n = 100 if len(pool) >= 100 else 50 if len(pool) >= 50 else 0
    if not n:
        return pool, pool.iloc[:0].copy(), None, None, None
    book = pool.iloc[np.random.default_rng(2026112309).choice(len(pool),n,replace=False)].copy()
    def keys(c):
        return book[c].astype(int).tolist()
    opt = read("calls",f"""SELECT secid,optionid,date,exdate,cp_flag,ss_flag,strike_price,contract_size,
        best_bid,best_offer,delta,gamma,impl_volatility,volume,open_interest FROM optionm_all.opprcd{year}
        WHERE optionid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,optionid""",(keys("optionid"),start,end))
    stock = read("crsp","""SELECT permno,dlycaldt AS date,dlyclose,dlybid,dlyask,dlyvol,
        dlyorddivamt,dlynonorddivamt,dlyfacprc,dlycumfacpr,dlyret,dlyretx,tradingstatusflg FROM crsp.dsf_v2
        WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s ORDER BY dlycaldt,permno""",(keys("permno"),start,end))
    omstock = read("om_stock",f"""SELECT secid,date,close,cfadj,volume FROM optionm_all.secprd{year}
        WHERE secid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,secid""",(keys("secid"),start,end))
    return pool,book,opt,stock,omstock


def book_summary(pool,book,options,stock,omstock,dates,expected_strikes=None):
    """One intact fixed-book result per requested size, including explicit skips."""
    for frame,key in [(options,"optionid"),(stock,"permno"),(omstock,"secid")]:
        if frame is not None:
            assert not frame.duplicated(["date",key]).any()
    assert len(dates)==11 and list(dates)==sorted(set(dates))
    rows = []
    for n in [50,100]:
        if len(book) < n:
            rows.append(dict(names=n,issuer_pool=len(pool),dates=len(dates),
                             complete_for_marked_replay=False,status="insufficient_eligible_issuers"))
            continue
        b = book.iloc[:n]
        def panel(frame,field,code):
            return frame.pivot(index="date",columns=code,values=field).reindex(index=dates,columns=b[code]).to_numpy()
        def o(field): return panel(options,field,"optionid")
        def s(field): return panel(stock,field,"permno")
        cb,ca,delta,gamma = [o(c) for c in ["best_bid","best_offer","delta","gamma"]]
        sb,sa,close = [s(c) for c in ["dlybid","dlyask","dlyclose"]]
        om = panel(omstock,"close","secid")
        secids, strikes = o("secid"), o("strike_price")
        present = np.isfinite(secids)
        expected = (b.strike_price.to_numpy() if expected_strikes is None else
                    expected_strikes.loc[dates, b.optionid].to_numpy())
        strike_same = strikes==expected
        listed = ((o("contract_size")==100)&strike_same
                  &(o("exdate")==b.exdate.to_numpy())&(o("cp_flag")=="C")
                  &np.isin(o("ss_flag"), np.array([0,"0"], dtype=object))&(secids==b.secid.to_numpy()))
        call_valid = np.isfinite(cb)&np.isfinite(ca)&(cb>=0)&(ca>0)&(ca>=cb)
        greek_valid = (delta>=0)&(delta<=1)&(gamma>=0)
        stock_quote = np.isfinite(sb)&np.isfinite(sa)&(sb>0)&(sa>=sb)
        stock_active = (s("dlyvol")>0)&(s("tradingstatusflg")=="A")
        spot_valid = stock_quote & stock_active
        factor = s("dlycumfacpr")
        known_factor = np.isfinite(factor) & (factor>0)
        changes = known_factor[1:] & known_factor[:-1] & (factor[1:]!=factor[:-1])
        div = np.nan_to_num(s("dlyorddivamt"))+np.nan_to_num(s("dlynonorddivamt"))
        match = np.isfinite(om)&np.isfinite(close)
        diff = abs(om[match]-close[match])
        row = dict(names=n,issuer_pool=len(pool),dates=len(dates),expected_option_dates=n*len(dates),
            valid_call_quotes=call_valid.sum(),valid_greeks=greek_valid.sum(),contract_metadata_ok=listed.sum(),
            valid_underlying_quotes=spot_valid.sum(),close_pairs=len(diff),close_diff_over_cent=(diff>.01000001).sum(),
            close_max_abs_usd=diff.max() if len(diff) else np.nan,stock_factor_changes=changes.sum(),dividend_stock_dates=(div[1:]!=0).sum(),
            zero_call_bid=(cb==0).sum(),option_relative_spread_median=np.nanmedian((ca-cb)/(.5*(ca+cb))))
        observed = np.isfinite(delta)&(delta>=0)&(delta<=1)
        implied = (s("dlyret")[1:]-s("dlyretx")[1:])*close[:-1]
        cash_diff = abs(implied-div[1:])
        blockers = {
            "contract_or_row": ~listed, "call_quote": ~call_valid,
            "stock_quote_activity": ~spot_valid, "stock_factor_missing": ~known_factor,
            "stock_factor_change": changes, "initial_delta": ~observed[:1],
            "cash_distribution_check": ~np.isfinite(cash_diff) | (cash_diff>=.001),
        }
        reasons = [reason for reason, mask in blockers.items() if mask.any()]
        for reason, mask in blockers.items():
            row["blocked_names_"+reason] = int(mask.any(axis=0).sum())
        details = {
            "option_row_missing": ~present, "strike_changed": present & ~strike_same,
            "other_terms_or_link": present & strike_same & ~listed,
            "stock_bid_ask_invalid": ~stock_quote, "stock_inactive_or_zero_volume": ~stock_active,
            "cash_difference_over_tolerance": np.isfinite(cash_diff) & (cash_diff>=.001),
            "cash_check_missing": ~np.isfinite(cash_diff),
        }
        for reason, mask in details.items():
            row["audit_names_"+reason] = int(mask.any(axis=0).sum())
            row["audit_asset_days_"+reason] = int(mask.sum())
        complete = not reasons
        row["status"] = "|".join(reasons) if reasons else "complete"
        row["full_greeks_observed"] = greek_valid.all()
        row["complete_for_marked_replay"] = complete
        if complete:
            mid, opt_mid = (sb+sa)/2, (cb+ca)/2
            last_delta = pd.DataFrame(np.where(observed,delta,np.nan)).ffill().to_numpy()
            notional = 100*mid[0].sum()
            initial = np.floor(100*delta[0]+.5)
            row.update(notional_usd=notional,missing_input_delta_asset_days=(~observed[:-1]).sum(),
                stale_delta_names=(~observed).any(0).sum())
            # Closing returns independently validate the cash distributions used by the ledger.
            row["dividend_return_check_max_abs_usd"] = cash_diff.max()
            for policy in ["carry","skip"]:
                outcomes = {}
                for h in [1,2]:
                    held = initial.copy()
                    premium = 100*cb[0].sum()
                    cash = premium-held@mid[0]
                    costs = tickets = gross = 0.
                    for k in range(1,len(dates)):
                        gross += held@(mid[k]-mid[k-1]+div[k])
                        cash += held@div[k]
                        target = held
                        if k%h==0 or k==len(dates)-1:
                            desired = np.floor(100*last_delta[k-1]+.5)
                            target = np.where(observed[k-1],desired,held) if policy=="skip" else desired
                        order = target-held
                        fees = abs(order)@((sa[k]-sb[k])/2)
                        tickets += np.count_nonzero(order)
                        cash -= order@mid[k]+fees
                        costs += fees
                        held = target.copy()
                    marked = cash+held@mid[-1]-100*opt_mid[-1].sum()
                    np.testing.assert_allclose(marked,gross+premium-100*opt_mid[-1].sum()-costs,atol=1e-8)
                    outcomes[h] = dict(marked=marked,cover=cash+held@mid[-1]-100*ca[-1].sum(),
                                       fees=costs,tickets=tickets,held=held)
                a,z = outcomes[1],outcomes[2]
                if policy=="carry":
                    np.testing.assert_array_equal(a["held"],z["held"])
                np.testing.assert_allclose(a["cover"]-z["cover"],a["marked"]-z["marked"],atol=1e-8)
                stats = dict(daily_tickets=a["tickets"],alternate_tickets=z["tickets"],
                    daily_spread_bp=a["fees"]*1e4/notional,alternate_spread_bp=z["fees"]*1e4/notional,
                    spread_saved_bp=(a["fees"]-z["fees"])*1e4/notional,
                    relative_net_gain_bp=(z["marked"]-a["marked"])*1e4/notional,
                    daily_marked_pnl_bp=a["marked"]*1e4/notional,alternate_marked_pnl_bp=z["marked"]*1e4/notional,
                    daily_buyback_pnl_bp=a["cover"]*1e4/notional,alternate_buyback_pnl_bp=z["cover"]*1e4/notional,
                    residual_bp=abs(a["held"]-z["held"])@mid[-1]*1e4/notional)
                row.update({policy+"_"+key:value for key,value in stats.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def audit_and_replay(pool,book,options,stock,omstock):
    dates = sorted(stock.date.unique())
    assert dates[0]==START and dates[-1]==END
    out = book_summary(pool,book,options,stock,omstock,dates)
    out = out.drop(columns=["status", *[c for c in out if c.startswith(("blocked_names_", "audit_"))]])
    out.to_csv(HERE/"us_option_pilot_summary.csv",index=False)
    print(out.T.round(3).to_string())


if __name__=="__main__":
    audit_and_replay(*fetch_book())
