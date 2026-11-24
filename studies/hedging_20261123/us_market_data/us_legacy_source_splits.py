"""Verified standard forward splits for the registered 2013–2015 fixed US call books."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from us_market_data.us_later_source_2023 import clear_issue
from us_option_pilot import cached


@dataclass(frozen=True)
class ForwardSplit:
    ticker: str
    optionid: int
    cusip9: str
    old_strike: float
    new_strike: float
    ratio: int
    notice: str
    effective: str
    memo: int


# The two strikes are actual listed terms. OCC 34520 (updated in 34698) tabulates $625 -> $89.29.
SPLITS = {
    "2013-05-13": ForwardSplit("CL", 100801245, "194162103", 120, 60, 2, "2013-03-26", "2013-05-16", 32447),
    "2014-05-28": ForwardSplit(
        "AAPL", 103443961, "037833100", 625, 89.29, 7, "2014-04-25", "2014-06-09", 34520
    ),
    "2014-09-05": ForwardSplit("CLR", 105000584, "212015101", 160, 80, 2, "2014-08-27", "2014-09-11", 35172),
    "2015-12-15": ForwardSplit(
        "NKE", 110003147, "654106103", 129, 64.5, 2, "2015-12-09", "2015-12-24", 37971
    ),
}


def adjust_forward(z, b, base, raw):
    a = SPLITS[z.start]
    assert a.notice < z.start < a.effective and a.ratio >= 2
    ids = b.index[b.optionid.eq(a.optionid) & b.ticker.eq(a.ticker)]
    assert len(ids) == 1
    i = int(ids[0])
    assert z.strike.at[i] == a.old_strike and z.optionid.at[i] == a.optionid
    _, _, opt, om, _, cr, _ = raw(z.start)
    days = z.dates.strftime("%Y-%m-%d")
    after = days >= a.effective
    strike = np.where(after, a.new_strike, a.old_strike)
    factor = np.where(after, a.ratio, 1)
    opt = opt[opt.optionid.eq(a.optionid)].set_index("date").sort_index()
    assert opt.index.equals(pd.Index(days)) and opt.exdate.eq(b.at[i, "exdate"]).all()
    assert opt.secid.eq(b.at[i, "secid"]).all() and opt.contract_size.eq(100).all()
    assert opt.cp_flag.eq("C").all() and opt.ss_flag.astype(int).eq(0).all()
    assert (opt.best_offer.ge(opt.best_bid) & opt.best_offer.gt(0) & opt.best_bid.ge(0)).all()
    np.testing.assert_equal(opt.strike_price.to_numpy() / 1000, strike)

    dest = base / "contract_evidence"
    listed = cached(
        f"split_series_{a.optionid}",
        f"""SELECT date,optionid,secid,symbol,symbol_flag,
        am_settlement,cfadj FROM optionm_all.opprcd{int(z.start[:4])}
        WHERE optionid=%s AND date BETWEEN %s AND %s ORDER BY date""",
        (a.optionid, z.start, days[-1]),
        dest,
    )
    expiry = z.expiry.at[i].strftime("%y%m%d")
    assert listed.date.tolist() == list(days) and listed.optionid.eq(a.optionid).all()
    assert listed.secid.eq(b.at[i, "secid"]).all() and listed.am_settlement.eq(0).all()
    assert listed.symbol_flag.eq(1).all()
    assert listed.symbol.tolist() == [f"{a.ticker} {expiry}C{k}" for k in opt.strike_price]
    np.testing.assert_allclose(listed.cfadj / listed.cfadj.iloc[0], factor, rtol=1e-7)
    event = cached(
        f"split_distribution_{i}",
        """SELECT permno,disexdt,distype,dispaymenttype,
        disdetailtype,disfacpr,disfacshr,disdeclaredt,disrecorddt,dispaydt,disdivamt
        FROM crsp.stkdistributions WHERE permno=%s AND disexdt=%s ORDER BY disseqnbr""",
        (i, a.effective),
        dest,
    )
    assert len(event) == 1
    e = event.iloc[0]
    assert e.permno == i and e.disexdt == a.effective
    assert e.disdeclaredt <= a.notice and e.disrecorddt <= e.dispaydt <= a.effective
    if a.ticker == "CLR":
        # CIZ labels both dates Sep 11; the issuer and OCC say Sep 3 / Sep 10.
        # The sources agree on Sep 11 as first ex trading date and on whole-share rights.
        assert e.disrecorddt == e.dispaydt == a.effective
    else:
        assert e.dispaydt < a.effective
    assert (e.distype, e.dispaymenttype, e.disdetailtype) == ("FRS", "SS", "STKSPL")
    assert e.disfacshr == e.disfacpr == a.ratio - 1
    assert pd.isna(e.disdivamt) or e.disdivamt == 0
    cr = cr[cr.permno.eq(i)].set_index("date").loc[days]
    om = om[om.secid.eq(b.at[i, "secid"])].set_index("date").loc[days]
    assert cr.cusip.eq(a.cusip9[:8]).all()
    np.testing.assert_allclose(cr.dlycumfacpr.iloc[0] / cr.dlycumfacpr, factor, rtol=1e-6)
    np.testing.assert_allclose(om.cfadj / om.cfadj.iloc[0], factor, rtol=1e-6)
    np.testing.assert_allclose(om.close, cr.dlyclose, atol=0.01000001, rtol=0)
    assert z.stock_div.at[pd.Timestamp(a.effective), i] == 0
    assert z.issue_counts["contract_or_row"] == sum(after) and z.issue_counts["stock_factor_change"] == 1

    z.strike_path = pd.DataFrame(np.tile(z.strike, (len(days), 1)), index=z.dates, columns=z.names)
    z.strike_path[i] = strike
    z.contract_counts = pd.DataFrame(1, index=z.dates, columns=z.names)
    z.contract_counts[i] = factor
    day = pd.Timestamp(a.effective)
    prev = z.dates[z.dates.get_loc(day) - 1]
    if z.preclose_used.at[day, i]:
        s = z.stock_preclose_mid.at[day, i]
        change = a.ratio * s - z.stock_close.at[prev, i]
        z.signal_preclose.at[day, i] = np.clip(z.delta.at[prev, i] + z.gamma.at[prev, i] * change, 0, 1)
        # Independent equivalent calculation with both spot and gamma expressed per new share.
        expected = z.delta.at[prev, i] + (a.ratio * z.gamma.at[prev, i]) * (
            s - z.stock_close.at[prev, i] / a.ratio
        )
        np.testing.assert_allclose(z.signal_preclose.at[day, i], np.clip(expected, 0, 1), rtol=0, atol=1e-12)
    else:
        assert z.signal_preclose.at[day, i] == z.signal_lag.at[day, i]
    for label in ("contract_or_row", "stock_factor_change"):
        clear_issue(z, label)
    z.forward_split = a
    return a.memo
