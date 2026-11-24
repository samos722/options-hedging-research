"""Downstream of the order cutoff, verify exceptional CIZ closing quotes on the contemporaneous SIP."""

from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from us_bands.us_band_close_2021 import verified_close
from us_market_data.us_legacy_sip import issue_inputs, dated_master, mapping, quote_states
from us_market_data.us_later_source_2023 import clear_issue, source_fingerprint


def crossed(z):
    bids = pd.concat([z.stock_bid, z.etf_bid], axis=1)
    asks = pd.concat([z.stock_ask, z.etf_ask], axis=1)
    q = asks.lt(bids).stack()
    return list(q[q].index)


def gather(days, base, early, load, raw):
    by_day = defaultdict(dict)
    for start in days:
        z, b = load(start, 50, "prior")
        if z is None:
            continue
        source = raw(start)[5].set_index(["date", "permno"])
        for when, asset in crossed(z):
            pid = int(z.etf_permno[asset]) if asset in z.funds else int(asset)
            day = str(when.date())
            cr = source.loc[(day, pid)]
            by_day[day][pid] = (asset, z, when, cr)
    for day, targets in by_day.items():
        make(day, targets, base, early)


def make(day, targets, base, early):
    dest = base / "legacy_close"
    funds = [k for k, (a, z, _, _) in targets.items() if a in z.funds]
    book = pd.DataFrame(index=sorted(set(targets) - set(funds)))
    ids, root, security, links = issue_inputs(day, [day, day], book, funds, dest)
    ref = dated_master(day, security, root)
    mapped = mapping(day, ids, funds, security, ref, links)
    cutoff = "13:00:00" if day in early else "16:00:00"
    states = quote_states(day, mapped.loc[mapped.verified_map, "ticker"].tolist(), root, cutoff).set_index(
        "sym_root"
    )
    out = []
    for pid, (asset, z, when, cr) in targets.items():
        assert cr.dlybid > cr.dlyask > 0 and cr.dlyvol > 0 and cr.tradingstatusflg == "A"
        ok = bool(mapped.at[pid, "verified_map"])
        row = dict(
            permno=pid,
            ticker=cr.ticker,
            day=day,
            cutoff=cutoff,
            verified_map=ok,
            matched_close=False,
            use="unresolved",
            age_sec=np.nan,
            bid=np.nan,
            ask=np.nan,
            mark=np.nan,
            time_m=None,
        )
        if ok and cr.ticker in states.index:
            q = states.loc[cr.ticker]
            age = (pd.Timestamp(day + " " + cutoff) - pd.Timestamp(day + " " + q.time_m)).total_seconds()
            sound = (
                q.states == 1
                and 0 < age <= 60
                and q.qu_cond == "R"
                and (pd.isna(q.nbbo_qu_cond) or q.nbbo_qu_cond in ("R", "RR"))
                and q.ask_size > 0
                and q.bid_size > 0
                and q.ask > 0
                and q.bid > 0
            )
            mark = verified_close(z, when, asset, cr, root)
            verified = sound and q.bid <= q.ask and 2 * (q.ask - q.bid) / (q.ask + q.bid) <= 0.02
            blocked = (
                sound
                and q.bid > q.ask
                and np.isclose(q.bid, cr.dlybid, atol=1e-8, rtol=0)
                and np.isclose(q.ask, cr.dlyask, atol=1e-8, rtol=0)
                and mark
            )
            row.update(
                age_sec=age,
                time_m=q.time_m,
                matched_close=mark,
                use="verified_nbbo" if verified else "blocked_verified_mark" if blocked else "unresolved",
                bid=q.bid,
                ask=q.ask,
                mark=cr.dlyclose,
            )
        out.append(row)
    folder = dest / day
    file = folder / "evidence.csv"
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(out).sort_values("permno").to_csv(tmp, index=False)
    tmp.replace(file)
    tags = sorted(p.stem for p in root.glob("*.json"))
    manifest = dict(
        evidence_sha256=sha256(file.read_bytes()).hexdigest(),
        underlying_raw_sha256=source_fingerprint(root, tags),
        tags=tags,
    )
    tmp = folder / "checked.tmp"
    tmp.write_text(json.dumps(manifest))
    tmp.replace(folder / "checked.json")


def apply(z, base, raw):
    targets = crossed(z)
    if not targets:
        return {}
    bids = pd.concat([z.stock_bid, z.etf_bid], axis=1).copy()
    asks = pd.concat([z.stock_ask, z.etf_ask], axis=1).copy()
    mids = (asks + bids) / 2
    blocked = pd.DataFrame(False, index=bids.index, columns=bids.columns)
    counts = {"crossed_qualified": 0, "crossed_blocked": 0, "crossed_unresolved": 0}
    resolved = {"stock_quote_activity": 0, "etf_quote_activity": 0}
    rows = []
    for when, asset in targets:
        day = str(when.date())
        pid = int(z.etf_permno[asset]) if asset in z.funds else int(asset)
        folder = base / "legacy_close" / day
        if not (folder / "checked.json").is_file():
            return dict(pending_closes=True)
        meta = json.loads((folder / "checked.json").read_text())
        file = folder / "evidence.csv"
        assert sha256(file.read_bytes()).hexdigest() == meta["evidence_sha256"]
        assert source_fingerprint(folder / "legacy_taq", meta["tags"]) == meta["underlying_raw_sha256"]
        r = pd.read_csv(file).set_index("permno").loc[pid]
        rows.append(f"{r.ticker} {day} {r.use}")
        key = "etf_quote_activity" if asset in z.funds else "stock_quote_activity"
        if r.use == "verified_nbbo":
            bids.at[when, asset], asks.at[when, asset] = r.bid, r.ask
            mids.at[when, asset] = 0.5 * (r.ask + r.bid)
            counts["crossed_qualified"] += 1
            resolved[key] += 1
        elif r.use == "blocked_verified_mark":
            mids.at[when, asset] = r.mark
            blocked.at[when, asset] = True
            counts["crossed_blocked"] += 1
            resolved[key] += 1
        else:
            counts["crossed_unresolved"] += 1
    counts["close_checks"] = "|".join(rows)
    if counts["crossed_unresolved"]:
        return counts
    half = ((asks - bids) / (asks + bids)).mask(blocked)
    for asset in half.columns[half.iloc[0].isna()]:
        pid = int(z.etf_permno[asset]) if asset in z.funds else int(asset)
        history = raw(z.start)[5]
        prev = history[history.permno.eq(pid) & history.date.lt(z.start)].sort_values("date")
        prev = prev[
            prev.dlybid.gt(0)
            & prev.dlyask.ge(prev.dlybid)
            & prev.dlyvol.gt(0)
            & prev.tradingstatusflg.eq("A")
        ]
        if prev.empty:
            return counts | dict(close_history_unavailable=True)
        r = prev.iloc[-1]
        half.iat[0, half.columns.get_loc(asset)] = (r.dlyask - r.dlybid) / (r.dlyask + r.dlybid)
    half = half.ffill()
    assert np.isfinite(half).all().all() and half.ge(0).all().all()
    z.stock_bid, z.stock_ask, z.stock_mid = bids[z.names], asks[z.names], mids[z.names]
    z.etf_bid, z.etf_ask, z.etf_mid = bids[z.funds], asks[z.funds], mids[z.funds]
    z.tradeable = ~blocked
    z.crossed_marks = mids.where(blocked, 0.0)
    z.half_forecast = half
    for flag, number in resolved.items():
        if number:
            z.issue_counts[flag] -= number
            if z.issue_counts[flag] == 0:
                clear_issue(z, flag)
    return counts
