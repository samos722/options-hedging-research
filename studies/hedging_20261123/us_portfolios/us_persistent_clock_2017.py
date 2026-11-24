"""Verify a native-time bucket against original UTP/CTA national-change messages."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from us_option_pilot import cached, source_connection
from us_portfolios.us_persistent_source_2017 import DATES, OPEN, END, private_root, snapshot
from us_market_data.us_style_checks import source_csv


def resolve(start, r, folder=None):
    """Return a unique native economic state only when the original SIP proves its ordering."""
    rt = private_root(start)
    folder = rt if folder is None else folder
    out = rt / "original_sip"
    date = r.date
    tag = date.replace("-", "")
    stem = r.root
    ext = None if pd.isna(r.suffix) or r.suffix == "" else r.suffix
    t = r.native_time
    args = (stem, ext, t)
    condition = (
        " WHERE sym_root=%s AND sym_suffix IS NOT DISTINCT FROM %s AND time_m >= %s::time-interval '2 microseconds' "
        " AND (time_m < '15:45:00' OR (time_m='15:45:00' AND time_m_nano=0)) AND natbbo_ind<>'0' "
    )
    label = tag + "_" + stem + ("_" + ext if ext else "")
    cq = cached(
        "cq_until_cutoff_" + label,
        f"""SELECT time_m,time_m_nano,qu_seqnum,qu_source,natbbo_ind,bid,ask,bidsiz,asksiz,qu_cond
        FROM taqm_2017.cqm_{tag}"""
        + condition
        + " ORDER BY time_m_nano,qu_seqnum",
        args,
        out,
        timeout_seconds=240,
    )
    nb = cached(
        "nb_until_cutoff_" + label,
        f"""SELECT time_m,time_m_nano,qu_seqnum,qu_source,natbbo_ind,best_bid,best_ask,best_bidsiz,best_asksiz,
        qu_cond,nbbo_qu_cond FROM taqm_2017.nbbom_{tag}"""
        + condition
        + " ORDER BY time_m_nano,qu_seqnum",
        args,
        out,
        timeout_seconds=240,
    )
    full = source_csv(folder, "nbbo_" + tag)
    full = full[full.sym_root.eq(stem) & full.sym_suffix.fillna("").eq(ext or "")]
    assert full.time_m.eq(t).all() and len(full) == r.states
    base = pd.Timedelta(t)
    assert OPEN <= base <= END
    change = cq[cq.natbbo_ind.ne(0)]
    if change.empty or change.time_m_nano.isna().any():
        return None
    times = pd.to_timedelta(change.time_m) + pd.to_timedelta(
        change.time_m_nano, unit="ns"
    )
    inside = times.between(OPEN, END)
    if not inside.any():
        return None
    last = times[inside].max()
    if abs(last.value - base.value) >= 1000:
        return None
    latest = change[times.eq(last)]
    nano = int(latest.time_m_nano.max())
    values = set()
    for m in latest.itertuples():
        source = m.qu_source
        flag = int(m.natbbo_ind)
        assert source in ("C", "N") and 0 <= nano < 1000
        if (source == "C" and flag in (4, 6)) or (source == "N" and flag in (2, 3)):
            match = nb[
                nb.time_m.eq(m.time_m)
                & nb.qu_seqnum.eq(m.qu_seqnum)
                & nb.time_m_nano.eq(nano)
                & nb.qu_source.eq(source)
                & nb.natbbo_ind.eq(flag)
            ]
            if len(match) != 1:
                return None
            q = match.iloc[0]
            obs = (
                q.best_bid,
                q.best_ask,
                int(q.best_bidsiz) * 100,
                int(q.best_asksiz) * 100,
                q.qu_cond,
                "" if pd.isna(q.nbbo_qu_cond) else q.nbbo_qu_cond,
                source,
                flag,
            )
        elif (source == "C" and flag == 1) or (source == "N" and flag == 4):
            obs = (
                m.bid,
                m.ask,
                int(m.bidsiz) * 100,
                int(m.asksiz) * 100,
                m.qu_cond,
                "",
                source,
                flag,
            )
        else:
            return None  # Absent NBBO or an unsupported appendage.
        values.add(obs)
    if len(values) != 1:
        return None
    bid, ask, bs, os, qc, nc, source, flag = values.pop()
    check = full[
        full.best_bid.eq(bid)
        & full.best_ask.eq(ask)
        & full.best_bidsizeshares.eq(bs)
        & full.best_asksizeshares.eq(os)
        & full.qu_cond.eq(qc)
        & full.nbbo_qu_cond.fillna("").isin(["", "R", "RR"])
        & full.qu_source.eq(source)
        & full.natbbo_ind.eq(flag)
    ]
    if len(check) != 1:
        return None
    mid = (bid + ask) / 2
    if not (
        0 < bid <= ask
        and min(bs, os) > 0
        and qc == "R"
        and nc in ("", "R", "RR")
        and (ask - bid) / mid <= 0.02
    ):
        return None
    age = (END.value - last.value) / 1e9
    assert 0 <= age <= 60
    return dict(
        nano=nano,
        age=age,
        mid=mid,
        native_minus_raw_ns=base.value - last.value,
        source=source,
        source_messages=len(cq),
    )


def original_checks(start):
    rt = private_root(start)
    t = snapshot(start)
    # One reproducible native-to-original control per quarter: first day's SPY.
    day = t.date.min()
    control = t[t.date.eq(day) & t.root.eq("SPY") & t.mid.notna()]
    assert len(control) == 1
    rows = []
    for r in pd.concat(
        [control, t[t.reason.isin(["clock_boundary", "multiple_latest_states"])]],
        ignore_index=True,
    ).itertuples():
        found = resolve(start, r)
        if found:
            if pd.notna(r.mid):
                np.testing.assert_allclose(found["mid"], r.mid, atol=1e-12, rtol=0)
            rows.append(
                dict(
                    start=start,
                    date=r.date,
                    permno=r.permno,
                    ticker=r.root,
                    native_time=r.native_time,
                    nano=found["nano"],
                    native_minus_raw_ns=found["native_minus_raw_ns"],
                    mid=found["mid"],
                    age=found["age"],
                    source=found["source"],
                    state="control" if pd.notna(r.mid) else "clock_resolved",
                )
            )
        else:
            rows.append(
                dict(
                    start=start,
                    date=r.date,
                    permno=r.permno,
                    ticker=r.root,
                    native_time=r.native_time,
                    nano=np.nan,
                    mid=np.nan,
                    age=np.nan,
                    source="",
                    state="unverified",
                )
            )
    return pd.DataFrame(rows)


def apply(start, t):
    receipt = original_checks(start)
    updated = t.copy()
    updated["raw_clock"] = False
    # The complete file can round the original nanosecond to a microsecond.
    # Use an age upper bound on positions retained from an interior 1-us bin.
    priced = updated.mid.notna()
    updated.loc[priced, "age_sec"] += 1e-6
    assert updated.loc[priced, "age_sec"].between(0, 60).all()
    for r in receipt[receipt.state.eq("clock_resolved")].itertuples():
        at = updated.index[updated.date.eq(r.date) & updated.permno.eq(r.permno)]
        assert len(at) == 1 and updated.loc[at, "reason"].item() in (
            "multiple_latest_states",
            "clock_boundary",
        )
        updated.loc[at, ["raw_clock", "mid", "age_sec", "reason"]] = [
            True,
            r.mid,
            r.age,
            "verified",
        ]
    return updated


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("action", choices=["acquire", "verify"])
    ap.add_argument("--starts", nargs="+", choices=DATES, default=DATES)
    args = ap.parse_args()
    with (
        source_connection()
        if args.action == "acquire"
        else patch(
            "us_option_pilot.connect", side_effect=AssertionError("local checks only")
        )
    ):
        for start in args.starts:
            t = original_checks(start)
            print(start, t.state.value_counts().to_dict(), flush=True)
