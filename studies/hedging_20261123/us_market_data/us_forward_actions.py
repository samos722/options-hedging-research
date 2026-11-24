"""Supplementary 2023 replay with three independently documented OCC strike adjustments."""
import hashlib

import numpy as np
import pandas as pd
import requests

from split_policy import HERE
from us_market_data.us_forward import ROOT, WINDOWS, calendar, summarize
from us_option_pilot import book_summary, cached, fetch_book

# Only these three actions are admitted. The event dates, price changes and
# unchanged deliverable are from the contemporary OCC notices, before seeing
# the supplementary P&L. The initial books and all market observations stay fixed.
ACTIONS = [
    ("F", "2023-02-10", .65, .80, "51906", "https://www.miaxglobal.com/sites/default/files/alert-files/F_Distribution_51906.pdf"),
    ("MOS", "2023-03-14", .25, .25, "52014", "https://www.miaxglobal.com/sites/default/files/alert-files/MOS_Dividend_52014.pdf"),
    ("EOG", "2023-03-15", 1.00, 1.00, "52018", "https://www.miaxglobal.com/sites/default/files/alert-files/EOG_Dividend_52018.pdf"),
]
ACTION_CACHE = ROOT/"actions"


def supporting_rows(books):
    # An issuer can be selected in both windows. Extract only its event-month contract.
    entries = [(books[dt[:7]].loc[books[dt[:7]].ticker.eq(ticker)].iloc[0],dt)
               for ticker,dt,*_ in ACTIONS]
    issuers = [int(row.permno) for row,_ in entries]
    secids = [int(row.secid) for row,_ in entries]
    contracts = [int(row.optionid) for row,_ in entries]
    crsp = cached("crsp_distributions","""SELECT permno,disexdt,disseqnbr,disdivamt,disfreqtype,
        distype,dispaymenttype,disfacpr,disfacshr,disrecorddt,dispaydt FROM crsp.stkdistributions
        WHERE permno=ANY(%s) AND disexdt BETWEEN %s AND %s ORDER BY 1,2,3""",
        (issuers,"2023-02-01","2023-03-15"),ACTION_CACHE)
    om = cached("om_distributions","""SELECT secid,ex_date,seq_num,amount,adj_factor,distr_type,
        frequency,currency,cancel_flag,liquid_flag,record_date,payment_date FROM optionm_all.distrd
        WHERE secid=ANY(%s) AND ex_date BETWEEN %s AND %s ORDER BY 1,2,3""",
        (secids,"2023-02-01","2023-03-15"),ACTION_CACHE)
    terms = cached("om_option_terms","""SELECT optionid,date,secid,root,symbol,strike_price,contract_size,
        cp_flag,cfadj,ss_flag,am_settlement,exdate FROM optionm_all.opprcd2023 WHERE optionid=ANY(%s)
        AND date BETWEEN %s AND %s ORDER BY 1,2""",
        (contracts,"2023-02-01","2023-03-15"),ACTION_CACHE)
    return crsp,om,terms

MEMO_HASHES = {
    "51906": "3f7d2792679dc559d4bdfdb7260f35a52a250b5341291ed9b6ca90a335a10654",
    "52014": "d683138b1782537bcdf4474455118e18d31102bbc77e1298af76a3fa9a4b6cdc",
    "52018": "97e0f3221e4ffa868a246f1c8acc14e757a5331b70e003f98e9e4f92ea482337",
}


def expected_terms(bundle,dates,distributions):
    _, book, _, stocks, omstocks = bundle
    crsp, om, option_terms = distributions
    expected = pd.DataFrame(np.tile(book.strike_price, (len(dates),1)),index=dates,columns=book.optionid)
    for ticker, exdate, special, total, memo, url in ACTIONS:
        if exdate not in dates:
            continue
        memo_path = ACTION_CACHE/f"occ_{memo}.pdf"
        if not memo_path.exists():
            response = requests.get(url,timeout=20)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=MEMO_HASHES[memo]:
                raise ValueError(f"OCC memo {memo} differs from the reviewed document")
            memo_path.write_bytes(response.content)
        assert hashlib.sha256(memo_path.read_bytes()).hexdigest()==MEMO_HASHES[memo]
        names = book.loc[book.ticker.eq(ticker)]
        assert len(names)==1
        member = names.iloc[0]
        cs = crsp.loc[crsp.permno.eq(member.permno)&crsp.disexdt.eq(exdate)]
        md = om.loc[om.secid.eq(member.secid)&om.ex_date.eq(exdate)]
        assert len(cs) and len(md) and md.cancel_flag.eq(0).all()
        np.testing.assert_allclose(cs.loc[cs.distype.eq("SD"),"disdivamt"].sum(), special)
        np.testing.assert_allclose(cs.disdivamt.sum(),total)
        np.testing.assert_allclose(sorted(md.amount),sorted(cs.disdivamt))
        assert cs.dispaymenttype.eq("USD").all() and md.currency.eq("USD").all()
        assert cs.disfacpr.eq(0).all() and cs.disfacshr.eq(0).all() and md.adj_factor.eq(1).all()
        underlying = stocks.loc[stocks.permno.eq(member.permno)].set_index("date").loc[dates]
        second = omstocks.loc[omstocks.secid.eq(member.secid)].set_index("date").loc[dates]
        assert underlying.dlycumfacpr.notna().all() and underlying.dlycumfacpr.nunique()==1
        assert second.cfadj.notna().all() and second.cfadj.nunique()==1
        day = underlying.loc[exdate]
        np.testing.assert_allclose(day.dlyorddivamt+day.dlynonorddivamt,total)
        expected.loc[exdate:,member.optionid] -= round(1000*special)
        vt = option_terms.loc[option_terms.optionid.eq(member.optionid)].set_index("date").loc[dates]
        assert (vt.secid==member.secid).all() and vt.contract_size.eq(100).all()
        assert vt.cp_flag.eq("C").all() and vt.ss_flag.eq(0).all() and vt.cfadj.eq(1).all()
        assert vt.exdate.eq(member.exdate).all() and vt.am_settlement.eq(0).all()
        np.testing.assert_array_equal(vt.strike_price,expected[member.optionid])
    return expected


def main():
    dates = calendar()
    bundles = {start: fetch_book(start,end,ROOT/start) for start,end in WINDOWS[1:3]}
    sources = supporting_rows({start[:7]:b[1] for start,b in bundles.items()})
    added = []
    for start,bundle in bundles.items():
        terms = expected_terms(bundle,dates[start],sources)
        result = book_summary(*bundle,dates[start],expected_strikes=terms)
        assert result.status.eq("complete").all()
        result.insert(0,"end",dates[start][-1])
        result.insert(0,"start",start)
        added.append(result)
    adjusted = pd.concat(added,ignore_index=True)
    strict = pd.read_csv(HERE/"us_forward_windows.csv")
    assert strict.loc[strict.start.isin(bundles),"status"].eq("contract_or_row").all()
    expanded = pd.concat([strict.loc[~strict.start.isin(bundles)],adjusted],ignore_index=True)
    assert len(expanded)==24 and not expanded.duplicated(["start","names"]).any()
    adjusted.to_csv(HERE/"us_forward_actions_windows.csv",index=False)
    summary = summarize(expanded.sort_values(["start","names"]).reset_index(drop=True))
    summary.to_csv(HERE/"us_forward_actions_summary.csv",index=False)
    print(adjusted[["start","names","carry_relative_net_gain_bp","carry_spread_saved_bp"]].to_string(index=False))
    print(summary.query("sample=='all_complete' and missing_delta_policy=='carry'").T.to_string(header=False))


if __name__=="__main__":
    main()
