"""Verify older WRDS complete-NBBO files which have one native SIP time and a CQS security master."""

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from us_portfolios.us_joint_data_taq import read_snapshot
from us_option_pilot import cached
from us_market_data.us_preclose import LINK
from us_market_data.us_style_checks import source_csv


def issue_inputs(start, dates, listing, fundids, base):
    ids = list(map(int, listing.index)) + list(map(int, fundids))
    assert len(ids) == len(set(ids))
    root = Path(base) / start / "legacy_taq"
    security = cached(
        "crsp_identity",
        """SELECT dlycaldt AS date,permno,ticker,cusip,securitytype,
        securitysubtype,sharetype,issuertype,usincflg,primaryexch,tradingstatusflg FROM crsp.dsf_v2
        WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s ORDER BY dlycaldt,permno""",
        (ids, dates[1], dates[-1]),
        root,
    )
    links = cached("link", LINK, (dates[1], dates[-1], ids), root)
    assert not security.duplicated(["date", "permno"]).any()
    return ids, root, security, links


def dated_master(day, security, root):
    tag = day.replace("-", "")
    assert re.fullmatch(r"[0-9]{8}", tag)
    cusips = sorted(security.cusip.dropna().unique().tolist())
    tickers = sorted(security.ticker.dropna().unique().tolist())
    return cached(
        "master_" + tag,
        f"""SELECT date,symbol_15,cqs_symbol,symbol_root,symbol_suffix,
        cusip,sec_desc,listed_market,tape FROM taqm_{tag[:4]}.mastm_{tag}
        WHERE left(cusip,8)=ANY(%s) OR symbol_15=ANY(%s) ORDER BY symbol_15,cusip""",
        (cusips, tickers),
        root,
    )


def mapping(day, ids, fundids, security, master, links):
    sec = security[security.date.eq(day)].set_index("permno").reindex(ids)
    unique = ~(master.cusip.str[:8].duplicated(keep=False) | master.symbol_15.duplicated(keep=False))
    m = (
        master.assign(c8=master.cusip.str[:8], unique=unique)
        .drop_duplicates("c8")
        .set_index("c8")
        .reindex(sec.cusip)
    )
    m.index = sec.index
    ll = links[links.date.eq(day)]
    link_row = (
        ll.assign(unique=~ll.permno.duplicated(keep=False))
        .drop_duplicates("permno")
        .set_index("permno")
        .reindex(ids)
    )
    ordinary = (
        sec.securitytype.eq("EQTY")
        & sec.securitysubtype.eq("COM")
        & sec.usincflg.eq("Y")
        & sec.issuertype.isin(["CORP", "ACOR"])
        & sec.primaryexch.isin(["N", "A", "Q"])
    )
    fund = sec.securitytype.eq("FUND") & sec.securitysubtype.eq("ETF")
    correct_class = (ordinary & ~sec.index.isin(fundids)) | (fund & sec.index.isin(fundids))
    match = (
        correct_class
        & sec.tradingstatusflg.eq("A")
        & sec.sharetype.eq("NS")
        & sec.ticker.str.fullmatch("[A-Z]+", na=False)
        & sec.cusip.str.len().eq(8)
        & ~sec.cusip.duplicated(keep=False)
        & m.unique.eq(True)
        & m.date.eq(day)
        & m.cusip.str.len().eq(9)
        & m.symbol_15.eq(sec.ticker)
        & m.cqs_symbol.eq(sec.ticker)
        & m.symbol_root.eq(sec.ticker)
        & m.symbol_suffix.fillna("").eq("")
        & link_row.unique.eq(True)
        & link_row.sym_root.eq(sec.ticker)
        & link_row.ticker.eq(sec.ticker)
        & link_row.ncusip.eq(sec.cusip)
        & link_row.sym_suffix.fillna("").eq("")
    )
    return pd.DataFrame(dict(ticker=sec.ticker, verified_map=match.fillna(False)), index=sec.index)


def quote_states(day, symbols, root, cutoff="15:45:00"):
    tag = day.replace("-", "")
    assert re.fullmatch(r"[0-9]{8}", tag) and cutoff in ("15:45:00", "16:00:00", "13:00:00")
    end = pd.Timestamp(day + " " + cutoff)
    lower = (end - pd.Timedelta(minutes=1)).strftime("%H:%M:%S")
    query = f"""WITH recent AS (
      SELECT sym_root,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
      trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
      dense_rank() OVER (PARTITION BY sym_root ORDER BY time_m DESC) AS r
      FROM taqm_{tag[:4]}.complete_nbbo_{tag} WHERE sym_root=ANY(%s) AND sym_suffix IS NULL
      AND time_m >= %s AND time_m < %s)
      SELECT sym_root,max(time_m) time_m,min(best_bid) bid,min(best_ask) ask,
      min(best_bidsizeshares) bid_size,min(best_asksizeshares) ask_size,min(qu_cond) qu_cond,
      min(nbbo_qu_cond) nbbo_qu_cond,count(*) records,count(distinct row(best_bid,best_ask,
      best_bidsizeshares,best_asksizeshares,qu_cond,nbbo_qu_cond,qu_source,natbbo_ind)) states
      FROM recent WHERE r=1 GROUP BY sym_root ORDER BY sym_root"""
    return cached(
        "states_" + tag + "_" + cutoff.replace(":", ""),
        query,
        (sorted(set(symbols)), lower, cutoff),
        root,
        timeout_seconds=180,
    )


def marks(day, mapped, quotes, cutoff="15:45:00"):
    assert quotes.sym_root.is_unique
    row = mapped.join(quotes.set_index("sym_root"), on="ticker")
    age = (pd.Timedelta(cutoff) - pd.to_timedelta(row.time_m)).dt.total_seconds()
    mid = (row.bid + row.ask) / 2
    usable = (
        row.verified_map
        & row.states.eq(1)
        & row.qu_cond.eq("R")
        & row.nbbo_qu_cond.fillna("").isin(["", "R", "RR"])
        & row.bid.gt(0)
        & row.ask.ge(row.bid)
        & row.bid_size.gt(0)
        & row.ask_size.gt(0)
        & ((row.ask - row.bid) / mid).le(0.02)
        & age.gt(0)
        & age.le(60)
    )
    return pd.DataFrame(
        dict(
            date=day,
            permno=row.index,
            strict_map=row.verified_map.to_numpy(),
            verified_map=row.verified_map.to_numpy(),
            age_sec=age.to_numpy(),
            mid=mid.where(usable).to_numpy(),
            time_m=row.time_m.to_numpy(),
            states=row.states.to_numpy(),
        )
    )


def collect(start, dates, listing, fundids, early, base):
    """One stop-bounded SIP query per regular date for at most the fixed targets, plus dated identity."""
    ids, root, security, links = issue_inputs(start, dates, listing, fundids, base)
    regular = [day for day in dates[1:] if day not in early]
    if read_snapshot(start, base) is None:
        frames = []
        for day in regular:
            master = dated_master(day, security[security.date.eq(day)], root)
            mapped = mapping(day, ids, fundids, security, master, links)
            symbols = mapped.loc[mapped.verified_map, "ticker"].tolist()
            frames.append(marks(day, mapped, quote_states(day, symbols, root)))
        combined = pd.concat(frames, ignore_index=True)
        path = Path(base) / start / "preclose.csv"
        stage = path.with_suffix(".tmp")
        combined.to_csv(stage, index=False)
        stage.replace(path)
        jsonpath = path.with_suffix(".json")
        stage = jsonpath.with_suffix(".tmp")
        stage.write_text(
            json.dumps(
                dict(
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    rows=len(combined),
                    regular_days=len(regular),
                    source="legacy_cqs_sip_time",
                )
            )
        )
        stage.replace(jsonpath)
    proof = audit_tape(start, dates, listing, fundids, early, base)
    signed = Path(base) / start / "preclose_checked.json"
    stage = signed.with_suffix(".tmp")
    stage.write_text(json.dumps(proof))
    stage.replace(signed)
    return proof


def audit_tape(start, dates, listing, fundids, early, base):
    """Recreate every mapping, quote and time from hashed raw rows independently of the vectorized collector."""
    ids = list(map(int, listing.index)) + list(map(int, fundids))
    root = Path(base) / start / "legacy_taq"
    security = source_csv(root, "crsp_identity")
    links = source_csv(root, "link")
    tape = read_snapshot(start, base)
    assert tape is not None and not tape.duplicated(["date", "permno"]).any()
    regular = [day for day in dates[1:] if day not in early]
    grid = pd.MultiIndex.from_product([regular, ids], names=["date", "permno"])
    actual = tape.set_index(["date", "permno"])
    assert actual.index.sort_values().equals(grid.sort_values())
    for day in regular:
        tag = day.replace("-", "")
        s = security[security.date.eq(day)].set_index("permno")
        assert s.index.is_unique
        refs = source_csv(root, "master_" + tag)
        q = source_csv(root, "states_" + tag + "_154500").set_index("sym_root")
        assert q.index.is_unique
        by_symbol = {k: v for k, v in refs.groupby("symbol_15")}
        by_cusip = {k: v for k, v in refs.groupby(refs.cusip.str[:8])}
        daily_links = {k: v for k, v in links[links.date.eq(day)].groupby("permno")}
        repeated = set(s.cusip[s.cusip.duplicated(keep=False)])
        verified_names = set()
        for i in ids:
            got = actual.loc[(day, i)]
            mapped = False
            if i in s.index:
                cr = s.loc[i]
                t = cr.ticker
                m = by_cusip.get(cr.cusip)
                ms = by_symbol.get(t)
                link_row = daily_links.get(i)
                if (
                    m is not None
                    and len(m) == 1
                    and ms is not None
                    and len(ms) == 1
                    and link_row is not None
                    and len(link_row) == 1
                ):
                    m, link_row = m.iloc[0], link_row.iloc[0]
                    common = (
                        cr.securitytype == "EQTY"
                        and cr.securitysubtype == "COM"
                        and cr.issuertype in ("CORP", "ACOR")
                        and cr.usincflg == "Y"
                        and cr.primaryexch in ("N", "A", "Q")
                    )
                    kind = (
                        (cr.securitytype == "FUND" and cr.securitysubtype == "ETF")
                        if i in fundids
                        else common
                    )
                    mapped = bool(
                        kind
                        and cr.tradingstatusflg == "A"
                        and cr.sharetype == "NS"
                        and re.fullmatch("[A-Z]+", t)
                        and len(cr.cusip) == 8
                        and len(m.cusip) == 9
                        and m.cusip.startswith(cr.cusip)
                        and cr.cusip not in repeated
                        and m.date == day
                        and m.symbol_15 == m.cqs_symbol == m.symbol_root == t
                        and pd.isna(m.symbol_suffix)
                        and link_row.sym_root == link_row.ticker == t
                        and link_row.ncusip == cr.cusip
                        and pd.isna(link_row.sym_suffix)
                    )
            assert bool(got.verified_map) == bool(got.strict_map) == mapped
            expected = np.nan
            if mapped:
                verified_names.add(t)
                if t in q.index:
                    r = q.loc[t]
                    age = (
                        pd.Timestamp(day + " 15:45:00") - pd.Timestamp(day + " " + r.time_m)
                    ).total_seconds()
                    assert (
                        0 < age <= 60
                        and abs(got.age_sec - age) < 1e-8
                        and got.time_m == r.time_m
                        and got.states == r.states
                    )
                    mid = (r.bid + r.ask) * 0.5
                    if (
                        r.states == 1
                        and r.qu_cond == "R"
                        and (pd.isna(r.nbbo_qu_cond) or r.nbbo_qu_cond in ("R", "RR"))
                        and 0 < r.bid <= r.ask
                        and min(r.ask_size, r.bid_size) > 0
                        and (r.ask - r.bid) / mid <= 0.02
                    ):
                        expected = mid
            assert (pd.isna(got.mid) and pd.isna(expected)) or abs(got.mid - expected) < 1e-9
        assert set(q.index) <= verified_names
    path = Path(base) / start / "preclose.csv"
    return dict(
        source_sha256=sha256(path.read_bytes()).hexdigest(),
        validated_rows=len(tape),
        valid_quotes=int(tape.mid.notna().sum()),
        regular_days=len(regular),
    )
