"""Licensed-data checks for the five preregistered early US complex delivery events."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
from unittest.mock import patch
import argparse
import json
from contextlib import closing
import psycopg2

import numpy as np
import pandas as pd

from provider_audit import OUT, connect
from split_policy import HERE
from us_market_data.us_earlier_source import load_book
from us_market_data.us_later_source_2023 import source_fingerprint
from us_portfolios.us_industry_impact import past_volatility
from us_band import band_trade
from us_market_data.us_long_validation import raw, EARLY_BY_YEAR
from us_market_data.us_legacy_sip import collect, audit_tape
from us_portfolios.us_joint_data_taq import read_snapshot
from us_option_pilot import cached, source_connection
from us_bands.us_complex_delivery_documents import document, DOCUMENTS


@dataclass(frozen=True)
class Event:
    ticker: str
    effective: str
    new_root: str
    other: str
    other_cusip: str
    shares: str


EVENTS = {
    "2013-10-17": Event("KMR", "2013-10-29", "KMR", "KMR", "49455U100", "0.017610"),
    "2013-10-31": Event("NYX", "2013-11-13", "ICE1", "ICE", "45866F104", "0.1703"),
    "2015-04-15": Event("GOOG", "2015-04-27", "GOOG1", "GOOG", "38259P706", "0.0027455"),
    "2015-05-28": Event("PPL", "2015-06-02", "PPL1", "TLN", "87422J105", "0.124906"),
    "2015-06-25": Event("MAS", "2015-07-01", "MAS1", "BLD", "89055F103", "1/9"),
}
ROOT = OUT / "us_complex_delivery_early"


def source(start):
    """Return original source, listing, lots, metadata and independent supplementary source frames."""
    e = EVENTS[start]
    z, b, lots, meta = load_book(start)
    i = int(b.index[b.ticker.eq(e.ticker)].item())
    sid, oid = int(b.at[i, "secid"]), int(b.at[i, "optionid"])
    strike, expiry = int(b.at[i, "strike_price"]), str(b.at[i, "exdate"])
    end = meta["terminal"]
    folder = ROOT / start
    opts = cached(
        "original_series",
        f"""SELECT date,secid,optionid,symbol,symbol_flag,cfadj,cp_flag,
        strike_price,exdate,am_settlement,ss_flag,contract_size,best_bid,best_offer,delta,gamma,
        impl_volatility,volume,open_interest FROM optionm_all.opprcd{int(start[:4])}
        WHERE optionid=%s AND date BETWEEN %s AND %s ORDER BY date""",
        (oid, start, end),
        folder,
    )
    ev = cached(
        "stock_distributions",
        """SELECT permno,disexdt,disdeclaredt,disrecorddt,dispaydt,
        distype,dispaymenttype,disdetailtype,disfacpr,disfacshr,disdivamt,dispermno,
        disamountsourcetype FROM crsp.stkdistributions WHERE permno=%s AND disexdt=%s
        ORDER BY disseqnbr""",
        (i, e.effective),
        folder,
    )
    om = cached(
        "ivy_distributions",
        """SELECT secid,ex_date,declare_date,record_date,payment_date,
        amount,adj_factor,link_secid,distr_type,frequency,approx_flag,cancel_flag
        FROM optionm_all.distrd WHERE secid=%s AND ex_date=%s ORDER BY seq_num""",
        (sid, e.effective),
        folder,
    )
    sec = cached(
        "delivered_stock",
        """SELECT permno,dlycaldt AS date,cusip,ticker,dlyask,dlybid,
        dlyclose,dlyvol,dlyprcvol,tradingstatusflg,dlycumfacpr
        FROM crsp.dsf_v2 WHERE (cusip=%s OR ticker=%s) AND dlycaldt BETWEEN %s AND %s
        ORDER BY dlycaldt,permno""",
        (e.other_cusip[:8], e.other, e.effective, end),
        folder,
    )
    # Check any competing legal-symbol quote on days the locked optionid does not have a vendor row.
    absent = sorted(set(z.dates.strftime("%Y-%m-%d")) - set(opts.date))
    proof_tags = ["original_series", "stock_distributions", "ivy_distributions", "delivered_stock"]
    alt = pd.DataFrame()
    if absent:
        leg = f"{e.new_root} {pd.Timestamp(expiry):%y%m%d}C{strike}"
        alt = cached(
            "absent_legal_series",
            f"""SELECT date,secid,optionid,symbol,exdate,cp_flag,
            strike_price,best_bid,best_offer,ss_flag,contract_size,delta,gamma
            FROM optionm_all.opprcd{int(start[:4])} WHERE date=ANY(%s::date[])
            AND (optionid=%s OR symbol=%s OR (secid=%s AND exdate=%s AND cp_flag='C' AND strike_price=%s))
            ORDER BY date,secid,optionid""",
            (absent, oid, leg, sid, expiry, strike),
            folder,
        )
        proof_tags.append("absent_legal_series")
    assert not opts.date.duplicated().any() and opts.optionid.eq(oid).all()
    assert opts.exdate.eq(expiry).all() and opts.strike_price.eq(strike).all() and opts.cp_flag.eq("C").all()
    assert opts.symbol_flag.eq(1).all() and opts.am_settlement.eq(0).all()
    assert (opts.best_bid.ge(0) & opts.best_offer.ge(opts.best_bid) & opts.best_offer.gt(0)).all()
    prior = opts.date.lt(e.effective)
    assert opts.loc[prior, "secid"].eq(sid).all()
    assert opts.loc[~prior, "secid"].eq(125175 if e.ticker == "NYX" else sid).all()
    expected = [
        f"{sym} {pd.Timestamp(expiry):%y%m%d}C{strike}" for sym in np.where(prior, e.ticker, e.new_root)
    ]
    assert opts.symbol.tolist() == expected
    original_days = pd.DatetimeIndex(opts.date)
    for field, key in [
        ("best_bid", "option_bid"),
        ("best_offer", "option_ask"),
        ("delta", "delta"),
        ("gamma", "gamma"),
    ]:
        np.testing.assert_allclose(
            opts[field], getattr(z, key).loc[original_days, i], equal_nan=True, atol=0, rtol=0
        )
    assert ev.permno.eq(i).all() and len(ev) > 0
    return (
        z,
        b,
        lots,
        meta,
        dict(
            i=i,
            option=opts,
            distribution=ev,
            ivy_distribution=om,
            other_equity=sec,
            alternative=alt,
            source_sha256=source_fingerprint(folder, proof_tags),
        ),
    )


def nyx_catalog():
    return cached(
        "nyx_option_sources",
        """SELECT n.nspname,c.relname,
        has_schema_privilege(n.oid,'USAGE') AS schema_usage,has_table_privilege(c.oid,'SELECT') AS table_select
        FROM pg_namespace n JOIN pg_class c ON c.relnamespace=n.oid
        WHERE (n.nspname IN ('cboe','cboe_eod','cboe_sample')
        AND c.relname IN ('optprice_2013','ivlisted_2013','optprice','ivlisted'))
        OR (n.nspname LIKE %s AND c.relname LIKE %s) ORDER BY 1,2""",
        ("%opra%", "%20131113%"),
        ROOT,
    )


def child_tape(start, *, fetch=False):
    """Independent 15:45 history of the actual successor or spinoff security while held."""
    e = EVENTS[start]
    if e.other == e.ticker:
        raise ValueError("The original signed stock tape covers the same security")
    z, _, _, _, f = source(start)
    sec = f["other_equity"]
    assert sec.cusip.eq(e.other_cusip[:8]).all() and sec.ticker.eq(e.other).all()
    ids = sec.permno.unique()
    assert len(ids) == 1
    idx = z.dates.get_loc(pd.Timestamp(e.effective))
    days = z.dates[idx - 1 :].strftime("%Y-%m-%d").tolist()
    listing = pd.DataFrame(index=[int(ids[0])])
    tape_root = ROOT / "child_tapes"
    action = collect if fetch else audit_tape
    proof = action(start, days, listing, [], EARLY_BY_YEAR[int(start[:4])], tape_root)
    return read_snapshot(start, tape_root), proof


def kmr_entitlement(old_shares):
    """KMR share receivable, exactly once per account; do not round individual orders."""
    if not np.isfinite(old_shares) or int(old_shares) != old_shares or old_shares < 0:
        raise ValueError("KMR requires nonnegative whole shares held at the cum close")
    return (Decimal(int(old_shares)) * Decimal("0.017610")).quantize(
        Decimal("0.000001"), rounding=ROUND_FLOOR
    )


def load_kmr():
    """Original ten-session tape, lots and a separate restricted share-receivable specification."""
    start = "2013-10-17"
    z, b, lots, meta, f = source(start)
    i = f["i"]
    j = z.names.index(i)
    q, c = f["option"], f["distribution"].iloc[0]
    assert meta["status"] == "stock_factor_change"
    assert (c.distype, c.dispaymenttype, c.disdetailtype, c.disrecorddt, c.dispaydt) == (
        "FRS",
        "SS",
        "STKDIV",
        "2013-10-31",
        "2013-11-14",
    )
    assert c.disfacpr == c.disfacshr == 0.017611
    assert f["ivy_distribution"].iloc[0].adj_factor == 1.017611
    assert len(q) == 11 and q.ss_flag.eq(0).all() and q.contract_size.eq(100).all() and q.cfadj.nunique() == 1
    prior_closes = raw(start)[5]
    prior_closes = prior_closes.loc[
        prior_closes.permno.eq(i) & prior_closes.date.between("2013-10-15", "2013-10-28")
    ]
    assert len(prior_closes) == 10
    average = Decimal(str(round(prior_closes.dlyclose.mean(), 3)))
    assert average == Decimal("76.659")
    ratio = (Decimal("1.35") / average).quantize(Decimal("0.000001"), rounding=ROUND_FLOOR)
    assert ratio == Decimal("0.017610")
    current = z.stock_close[i]
    assert np.isfinite(current).all() and np.allclose(current, z.om_stock_close[i], atol=0.01, rtol=0)
    equity_ok = z.stock_bid[i].gt(0) & z.stock_ask[i].ge(z.stock_bid[i]) & z.stock_volume[i].gt(0)
    option_ok = z.option_bid[i].ge(0) & z.option_ask[i].gt(0) & z.option_ask[i].ge(z.option_bid[i])
    assert equity_ok.all() and option_ok.all() and z.stock_preclose_mid[i].iloc[1:].notna().all()
    return (
        z,
        lots,
        dict(
            start=start,
            permno=i,
            column=j,
            ticker="KMR",
            ex=pd.Timestamp(c.disexdt),
            record=pd.Timestamp(c.disrecorddt),
            pay=pd.Timestamp(c.dispaydt),
            ratio=ratio,
            decimal_places=6,
            rounding="ROUND_FLOOR",
            entitlement=kmr_entitlement,
            other_issue_counts={k: v for k, v in z.issue_counts.items() if v and k != "stock_factor_change"},
            stock_mark_ok=equity_ok,
            option_mark_ok=option_ok,
            stock_tradeable=equity_ok.copy(),
            original_series_unchanged=True,
            source_sha256=f["source_sha256"],
            source_status="verified_share_receivable_pending_beyond_terminal",
        ),
    )


def inventory(z, lots, permno, through):
    """Causal single-name order tape for the two original rules; no option marks, cash or outcomes."""
    j = z.names.index(permno)
    units = 100 * int(lots[j])
    previous = np.floor(units * z.signal_lag.iat[0, j] + 0.5)
    held = np.array([previous, previous], int)
    hist = pd.concat([z.history_dollar_volume[permno], z.stock_dollar_volume[permno].iloc[1:]])
    rolling = hist.rolling(20, min_periods=20).mean()
    vol = past_volatility(z)
    orders = []
    for k in range(1, z.dates.get_loc(through) + 1):
        day = z.dates[k]
        spot = z.stock_preclose_mid.iat[k, j]
        if pd.isna(spot):
            spot = z.stock_mid.iat[k - 1, j]
        sig = z.signal_preclose.iat[k, j]
        center = int(np.floor(units * sig + 0.5))
        adv = rolling.at[z.dates[k - 1]]
        cap = (
            int(np.floor(0.01 * adv / spot)) if np.isfinite(vol[k, j]) and np.isfinite(adv) and adv > 0 else 0
        )
        trades = np.clip(center - held, -cap, cap)
        if k != len(z.dates) - 1:
            trades[1] = band_trade(sig, units, held[1], trades[1], 0.02)
        # Close-side availability is consulted only after orders have been computed.
        allow = (
            z.stock_bid.iat[k, j] > 0
            and z.stock_ask.iat[k, j] >= z.stock_bid.iat[k, j]
            and z.stock_volume.iat[k, j] > 0
        )
        if hasattr(z, "tradeable"):
            allow = z.tradeable.iat[k, j]
        if allow:
            held = held + trades
        orders.append(
            dict(
                date=day,
                center=center,
                capacity=cap,
                tradeable=allow,
                daily=int(held[0]),
                band02=int(held[1]),
            )
        )
    return pd.DataFrame(orders).set_index("date")


def load_goog(coordinate="original_stock"):
    """GOOG1 paired identification conditional on the named rule for the adjusted day's signal.

    original_stock is the frozen mechanical signal. occ_basket expresses the spot move in OCC's
    interim basket price, keeping the declared 100 share multiplier. occ_chain additionally
    converts a basket delta to stock units while the cash-in-lieu price remains floating.
    None estimates a missing vendor Greek. All paths explicitly exclude stock CIL from cash.
    """
    start = "2015-04-15"
    z, b, lots, meta, f = source(start)
    i = f["i"]
    j = z.names.index(i)
    c = f["distribution"].iloc[0]
    q = f["option"]
    ex = pd.Timestamp(EVENTS[start].effective)
    k = z.dates.get_loc(ex)
    lag = z.dates[k - 1]
    assert z.dates[-1] < pd.Timestamp(c.dispaydt) and c.disrecorddt == "2015-04-02"
    assert c.disfacshr == 0.002746
    frac = Decimal("0.0027455")
    r = 1 + float(frac)
    assert q.contract_size.eq(100).all() and len(q) == len(z.dates) and q.cfadj.nunique() == 1
    post = q[q.date.ge(str(ex.date()))]
    assert post.ss_flag.eq(1).all() and post[["delta", "gamma"]].isna().all().all()
    assert z.stock_preclose_mid[i].iloc[1:].notna().all()
    assert z.preclose_used.at[ex, i] and not z.preclose_used.loc[z.dates[k + 1] :, i].any()
    pre = inventory(z, lots, i, lag)
    assert pre.iloc[-1][["daily", "band02"]].to_list() == [157, 157]
    if coordinate in ("occ_basket", "occ_chain"):
        scale = r if coordinate == "occ_chain" else 1.0
        v = z.delta.at[lag, i] + z.gamma.at[lag, i] * (
            r * z.stock_preclose_mid.at[ex, i] - z.stock_close.at[lag, i]
        )
        z.signal_preclose.at[ex, i] = np.clip(scale * v, 0, 1)
        if coordinate == "occ_chain":
            z.signal_preclose.loc[z.dates[k + 1] :, i] = np.clip(
                scale * z.signal_lag.loc[z.dates[k + 1] :, i], 0, 1
            )
    elif coordinate != "original_stock":
        raise ValueError(coordinate)
    return (
        z,
        lots,
        dict(
            start=start,
            column=j,
            permno=i,
            ex=ex,
            pay=pd.Timestamp(c.dispaydt),
            due_bill_start=pd.Timestamp("2015-04-03"),
            due_bill_settlement=pd.Timestamp("2015-04-29"),
            beneficial_owner_cash_election_open=pd.Timestamp("2015-04-30"),
            dtc_notice="DTC B#0775-15",
            dtc_notice_sha256=document("goog_dtc_0775")["sha256"],
            stock_ratio=frac,
            old_shares_daily=157,
            old_shares_band02=157,
            common_stock_cil_share_equivalent=157 * frac,
            stock_cil_cash_in_window=0.0,
            option_physical_shares=100,
            option_cil_share_equivalent=100 * frac,
            option_mark_ok=z.option_bid[i].ge(0)
            & z.option_ask[i].ge(z.option_bid[i])
            & z.option_ask[i].gt(0),
            option_bid_ask_multiplier=100,
            terminal_common_cil_value=None,
            other_issue_counts={
                k: v
                for k, v in z.issue_counts.items()
                if v and k not in ("contract_or_row", "stock_factor_change")
            },
            coordinate=coordinate,
            source_status="paired_only_given_signal_coordinate",
            source_sha256=f["source_sha256"],
        ),
    )


def nyx_access(fetch=False):
    path = ROOT / "nyx_option_access.json"
    if fetch:
        findings = {}
        with closing(connect()) as conn, conn.cursor() as cur:
            conn.set_session(readonly=True)
            for table in ("cboe.optprice_2013", "cboe_eod.optprice_2013"):
                try:
                    cur.execute("SELECT 1 FROM " + table + " LIMIT 1")
                    findings[table] = dict(row=cur.fetchone()[0])
                except psycopg2.Error as e:
                    findings[table] = dict(sqlstate=e.pgcode, reason=e.diag.message_primary)
                    conn.rollback()
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(findings))
        temp.replace(path)
    return json.loads(path.read_text())


def audit():
    rows = []
    for start, e in EVENTS.items():
        z, b, lots, meta, f = source(start)
        i = f["i"]
        j = z.names.index(i)
        q = f["option"]
        ex = pd.Timestamp(e.effective)
        k = z.dates.get_loc(ex)
        through = z.dates[k - 1]
        h = inventory(z, lots, i, through).iloc[-1]
        received = f["other_equity"]
        other_ok = (
            received.dlyvol.gt(0)
            & received.dlybid.gt(0)
            & received.dlyask.ge(received.dlybid)
            & received.tradingstatusflg.eq("A")
        )
        post = q[q.date.ge(e.effective)]
        if e.other == e.ticker:
            tape = z.stock_preclose_mid.loc[ex:, i]
            usable = tape.count()
            sip_hash = meta["source_sha256"]
        else:
            tape, proof = child_tape(start)
            usable = int(tape.mid.notna().sum())
            sip_hash = proof["source_sha256"]
        if e.ticker == "KMR":
            _, _, r = load_kmr()
            assert r["other_issue_counts"] == {}
        if e.ticker == "GOOG":
            for clock in ("original_stock", "occ_basket", "occ_chain"):
                panel, ls, r = load_goog(clock)
                assert r["other_issue_counts"] == {} and r["option_mark_ok"].all()
        if e.ticker == "NYX":
            assert len(f["alternative"]) == 0 and q.date.tolist() == [
                str(d.date()) for d in z.dates if d != ex
            ]
            a = nyx_access()
            assert all(x.get("sqlstate") == "42501" for x in a.values())
            assert len(nyx_catalog()) >= 4
        flags = {
            "KMR": "same_share_receivable",
            "GOOG": "paired_only_given_clock",
            "NYX": "missing_interim_option_and_successor_rule",
            "PPL": "two_equity_rule_needed",
            "MAS": "two_equity_rule_needed",
        }
        rows.append(
            dict(
                start=start,
                terminal=meta["terminal"],
                ticker=e.ticker,
                optionid=int(z.optionid.at[i]),
                original_lots=int(lots[j]),
                effective=e.effective,
                ex_day_column=j,
                old_daily_shares=int(h.daily),
                old_band02_shares=int(h.band02),
                original_series_quote_days=len(q),
                after_ex_market_days=len(z.dates) - k,
                after_ex_option_quote_days=len(post),
                after_ex_valid_greek_days=int((post.delta.notna() & post.gamma.notna()).sum()),
                other_equity=e.other,
                after_ex_equity_close_days=int(other_ok.sum()),
                after_ex_equity_1545_days=usable,
                status=flags[e.ticker],
                source_sha256=f["source_sha256"],
                equity_sip_sha256=sip_hash,
            )
        )
    frame = pd.DataFrame(rows)
    assert list(zip(frame.old_daily_shares, frame.old_band02_shares)) == [
        (576, 584),
        (683, 683),
        (157, 157),
        (1530, 1537),
        (33, 33),
    ]
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        for key in DOCUMENTS:
            document(key, True)
        with source_connection():
            nyx_catalog()
            for start, event in EVENTS.items():
                source(start)
                if event.other != event.ticker:
                    child_tape(start, fetch=True)
        nyx_access(fetch=True)
    with patch("us_option_pilot.connect", side_effect=RuntimeError("Missing licensed source")):
        out = audit()
    out.to_csv(HERE / "us_complex_delivery_coverage.csv", index=False)
    print(out[["start", "ticker", "original_series_quote_days", "status"]].to_string(index=False))
