"""Check the two outstanding August 2019 underlying closes against original listing-market prints."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from delta_bands import DATA
from us_calendar.us_calendar_source_recovery import PRIVATE
from us_option_pilot import cached
from us_risk.us_tail_fee_source_2019 import load_book

ROOT = PRIVATE / "nyse2019"
SYMBOLS = ["BAH", "ED"]
START = "2019-08-07"
DAY = "2019-08-12"


def check():
    master = cached(
        "master",
        """SELECT symbol_15 AS symbol,cusip,listed_exchange FROM taqm_2019.mastm_20190812
        WHERE symbol_15=ANY(%s) ORDER BY symbol_15""",
        (SYMBOLS,),
        ROOT,
    )
    trades = cached(
        "official_conditions",
        """SELECT sym_root,ex,tr_scond,tr_corr,price,size,time_m FROM taqm_2019.ctm_20190812
        WHERE sym_root=ANY(%s) AND (sym_suffix IS NULL OR trim(sym_suffix)='')
          AND (tr_scond LIKE '%%M%%' OR tr_scond LIKE '%%6%%' OR tr_scond LIKE '%%9%%')
        ORDER BY sym_root,time_m,tr_seqnum""",
        (SYMBOLS,),
        ROOT,
    )
    linked = cached(
        "linked_trades",
        """WITH official AS (
        SELECT DISTINCT sym_root,ex,tr_id FROM taqm_2019.ctm_20190812
        WHERE sym_root=ANY(%s) AND ex='N' AND (sym_suffix IS NULL OR trim(sym_suffix)='')
        AND (tr_scond LIKE '%%M%%' OR tr_scond LIKE '%%6%%' OR tr_scond LIKE '%%9%%'))
        SELECT o.sym_root,count(*) AS linked_messages,
        count(*) FILTER(WHERE trim(t.tr_corr) <> '00' OR t.tr_corr IS NULL) AS altered_messages
        FROM official o JOIN taqm_2019.ctm_20190812 t
        ON t.sym_root=o.sym_root AND t.ex=o.ex AND t.tr_id=o.tr_id AND (t.sym_suffix IS NULL OR trim(t.sym_suffix)='')
        GROUP BY o.sym_root ORDER BY o.sym_root""",
        (SYMBOLS,),
        ROOT,
    ).set_index("sym_root")
    z, book, qty, status = load_book(START, 100, supplemental=True)
    # The existing source adapter may withhold lots for failed checks. Recover original sizing only after certification.
    assert status == "underlying_close_not_verified" and z is not None
    changed = (z.stock_close - z.om_stock_close).abs().gt(0.01000001).stack()
    offending = {(str(d.date()), z.tickers.loc[i]) for d, i in changed.index[changed]}
    assert offending == {(DAY, sym) for sym in SYMBOLS}
    crsp_identity = cached(
        "dated_crsp_identity",
        """SELECT permno,ticker,cusip,dlyclose FROM crsp.dsf_v2
        WHERE dlycaldt=%s AND permno=ANY(%s) ORDER BY permno""",
        (DAY, sorted(int(i) for i in z.tickers[z.tickers.isin(SYMBOLS)].index)),
        ROOT,
    ).set_index("permno")
    rows = []
    for sym in SYMBOLS:
        b = book[book.ticker.eq(sym)].squeeze()
        identity = master[master.symbol.eq(sym)]
        assert len(identity) == 1
        m = identity.iloc[0]
        dated = crsp_identity.loc[b.name]
        assert dated.ticker == sym and str(m.cusip)[:8] == str(dated.cusip)[:8]
        assert np.isclose(
            dated.dlyclose,
            z.stock_close.at[pd.Timestamp(DAY), b.name],
            atol=1e-8,
            rtol=0,
        )
        g = trades[(trades.sym_root == sym) & (trades.ex == m.listed_exchange)].copy()
        official = g[g.tr_scond.str.contains("M")]
        closing = g[g.tr_scond.str.contains("6")]
        corrected = g[g.tr_scond.str.contains("9")]
        flags = pd.to_numeric(g.tr_corr, errors="coerce")
        unique = (
            len(official) > 0
            and official.price.nunique() == 1
            and official.price.gt(0).all()
        )
        matched = unique and (
            not len(closing) or closing.price.eq(official.price.iloc[0]).all()
        )
        same_corrected = unique and corrected.price.eq(official.price.iloc[0]).all()
        linked_ok = (
            linked.at[sym, "linked_messages"] >= len(g)
            and linked.at[sym, "altered_messages"] == 0
        )
        original = len(flags) > 0 and flags.eq(0).all() and linked_ok

        def matches(field):
            return bool(
                unique and np.isclose(official.price.iloc[0], field, atol=1e-8, rtol=0)
            )

        crsp = matches(z.stock_close.at[pd.Timestamp(DAY), b.name])
        om = matches(z.om_stock_close.at[pd.Timestamp(DAY), b.name])
        rows.append(
            dict(
                start=START,
                day=DAY,
                ticker=sym,
                listing=m.listed_exchange,
                official_prints=len(official),
                closing_prints=len(closing),
                correction_prints=len(corrected),
                original_flags=original,
                unique_original_official=unique and original,
                closing_agrees=matched,
                corrected_price_agrees=same_corrected,
                linked_alterations=int(linked.at[sym, "altered_messages"]),
                agrees_crsp=crsp,
                agrees_optionmetrics=om,
                accepted=bool(
                    unique and matched and same_corrected and original and crsp
                ),
            )
        )
    return z, qty, pd.DataFrame(rows)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.offline:
        with patch(
            "us_option_pilot.connect",
            side_effect=AssertionError("cached evidence required"),
        ):
            _, _, f = check()
    else:
        _, _, f = check()
    f.to_csv(DATA.parent / "us_calendar_source_nyse_checks.csv", index=False)
    print(f.to_string(index=False))
