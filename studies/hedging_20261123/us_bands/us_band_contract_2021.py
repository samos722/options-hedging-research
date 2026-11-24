"""Point-in-time adjustments on the five preregistered 2021 books. Raw observations stay local."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from provider_audit import OUT
from us_market_data.us_long_validation import raw
from us_option_pilot import cached


@dataclass(frozen=True)
class Action:
    ticker: str
    permno: int
    optionid: int
    expiry: str
    strike: float
    effective: str
    ratio: float
    cash: float
    memo: int


ACTIONS = {
    "2021-03-03": Action("APH", 84769, 135564031, "2021-04-16", 125.0, "2021-03-05", 2.0, 0.0, 48325),
    "2021-06-25": Action("CSGP", 86288, 140824566, "2021-08-20", 890.0, "2021-06-28", 10.0, 0.0, 48814),
    "2021-07-26": Action("GE", 12060, 141197694, "2021-08-27", 13.0, "2021-08-02", 0.125, 0.0, 48921),
    "2021-09-07": Action("ORI", 59396, 138700420, "2021-10-15", 25.0, "2021-09-14", 1.0, 1.5, 49143),
}
BOOKS = [(day, n) for day in ACTIONS for n in ([50, 100] if day == "2021-09-07" else [100])]
ROOT = OUT / "us_band_contract_2021"


def evidence(z, listing):
    a = ACTIONS[z.start]
    assert (z.start, z.requested) in BOOKS and list(listing.index) == z.names
    i = a.permno
    assert listing.loc[i, "ticker"] == a.ticker and z.optionid[i] == a.optionid
    assert z.strike[i] == a.strike and z.expiry[i] == pd.Timestamp(a.expiry)
    _, _, panel, underlying, _, market, _ = raw(z.start)
    o = panel[panel.optionid.eq(a.optionid)].set_index("date").sort_index()
    dates = z.dates.strftime("%Y-%m-%d")
    assert list(o.index) == list(dates)
    after = dates >= a.effective
    assert after.sum() == z.issue_counts["contract_or_row"]
    assert z.issue_counts["stock_factor_change"] == int(a.ratio != 1)
    assert (
        o.secid.eq(listing.loc[i, "secid"]).all() and o.exdate.eq(a.expiry).all() and o.cp_flag.eq("C").all()
    )
    assert z.issue_counts["option_quote"] == 0
    expected_strike = np.where(after, a.strike / max(1.0, a.ratio) - a.cash, a.strike)
    np.testing.assert_equal(o.strike_price.to_numpy() / 1000, expected_strike)
    reverse = after & (a.ratio < 1)
    np.testing.assert_equal(o.contract_size.to_numpy(), np.where(reverse, 12, 100))
    np.testing.assert_equal(o.ss_flag.astype(int).to_numpy(), reverse.astype(int))
    rights = cached(
        f"rights_{a.optionid}",
        "SELECT date, secid, optionid, symbol, symbol_flag, cfadj, am_settlement, contract_size, ss_flag FROM optionm_all.opprcd2021 WHERE optionid=%s AND date BETWEEN %s AND %s ORDER BY date",
        (a.optionid, z.start, dates[-1]),
        ROOT,
    )
    assert list(rights.date) == list(dates) and rights.optionid.eq(a.optionid).all()
    assert rights.secid.eq(listing.loc[i, "secid"]).all() and rights.am_settlement.eq(0).all()
    expected_symbols = [
        f"{a.ticker}{'1' if is_reverse else ''} {z.expiry[i]:%y%m%d}C{int(1000 * strike)}"
        for is_reverse, strike in zip(reverse, expected_strike)
    ]
    assert list(rights.symbol) == expected_symbols
    np.testing.assert_equal(rights.cfadj.to_numpy(), np.where(after, max(1.0, a.ratio), 1.0))
    event = cached(
        f"distribution_{i}",
        "SELECT permno, disexdt, disseqnbr, distype, dispaymenttype, disdetailtype, disdivamt, disfacpr, disfacshr, disdeclaredt, disrecorddt, dispaydt FROM crsp.stkdistributions WHERE permno=%s AND disexdt=%s ORDER BY disseqnbr",
        (i, a.effective),
        ROOT,
    )
    assert len(event) == 1 and event.disexdt.iloc[0] == a.effective and event.disdeclaredt.iloc[0] < z.start
    e = event.iloc[0]
    assert e.disfacshr == e.disfacpr == a.ratio - 1
    if a.cash:
        assert (e.distype, e.dispaymenttype, e.disdivamt, e.dispaydt) == ("SD", "USD", a.cash, "2021-10-06")
        assert z.stock_div.at[pd.Timestamp(a.effective), i] == a.cash
        de = z.distributions.loc[
            z.distributions.asset.eq(i) & z.distributions.ex_date.eq(pd.Timestamp(a.effective))
        ]
        assert (
            len(de) == 1 and de.pay_date.iloc[0] == pd.Timestamp(e.dispaydt) and de.amount.iloc[0] == a.cash
        )
    else:
        assert (e.distype, e.dispaymenttype, e.disdetailtype) == ("FRS", "SS", "STKSPL")
    um = underlying[underlying.secid.eq(listing.loc[i, "secid"])].set_index("date").loc[dates]
    cr = market[market.permno.eq(i)].set_index("date").loc[dates]
    np.testing.assert_allclose(um.cfadj / um.cfadj.iloc[0], np.where(after, a.ratio, 1.0), rtol=1e-7)
    np.testing.assert_allclose(
        cr.dlycumfacpr.iloc[0] / cr.dlycumfacpr, np.where(after, a.ratio, 1.0), rtol=1e-5
    )
    np.testing.assert_allclose(um.close, cr.dlyclose, atol=0.01000001, rtol=0)
    if reverse.any():
        assert cr.loc[after, "cusip"].eq("36960430").all() and cr.loc[~after, "cusip"].eq("36960410").all()
        assert o.loc[after, ["delta", "gamma", "impl_volatility"]].isna().all().all()
    return a, o, e, expected_strike


def repair_contract(z, listing):
    """Mutate only contract state and affected effective-day proxy. Return z; GE stays unresolved.

    contract_counts contains standard listed contracts per original lot, before sizing.
    Source status counts for independent quote deficiencies are preserved.
    """
    a, _, _, strikes = evidence(z, listing)
    if a.ratio < 1:
        z.contract_recovery = "ge_fractional_common_stock_cash_unverified"
        return z
    i, day = a.permno, pd.Timestamp(a.effective)
    z.contract_counts = pd.DataFrame(1.0, index=z.dates, columns=z.names)
    z.contract_counts.loc[day:, i] = a.ratio
    z.strike_path = pd.DataFrame(
        np.broadcast_to(z.strike.to_numpy(), (len(z.dates), len(z.names))).copy(),
        index=z.dates,
        columns=z.names,
    )
    z.strike_path[i] = strikes
    k = z.dates.get_loc(day)
    prev = z.dates[k - 1]
    if z.preclose_used.at[day, i]:
        # Express today's ex-action spot in yesterday's units and strike coordinate.
        change = a.ratio * z.stock_preclose_mid.at[day, i] + a.cash - z.stock_close.at[prev, i]
        z.signal_preclose.at[day, i] = np.clip(z.delta.at[prev, i] + z.gamma.at[prev, i] * change, 0.0, 1.0)
    else:
        assert z.signal_preclose.at[day, i] == z.signal_lag.at[day, i]
    z.issue_counts["contract_or_row"] = z.issue_counts["stock_factor_change"] = 0
    excluded = {"contract_or_row", "stock_factor_change"}
    for key in ("market_status", "status"):
        original = getattr(z, key).split("|")
        setattr(z, key, "|".join(item for item in original if item not in excluded) or "complete")
    z.contract_recovery = "verified_standard_adjustment"
    return z
