"""Signed 2017 quarterly fixed books at the registered 15:45 clock, no outcome scoring."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import sleep
from unittest.mock import patch

import numpy as np
import pandas as pd
import psycopg2
from delta_bands import DATA
from split_policy import HERE
from us_portfolios.us_joint_data import panel
from us_market_data.us_long_pool import CACHE, calendar, dates_for, starts
from us_market_data.us_long_validation import raw, sized
from us_option_pilot import cached, source_connection
from us_market_data.us_preclose import LINK
from us_market_data.us_style_checks import source_csv
from us_risk.us_tail_fee_source_2019 import strict_status, verify_clock, verify_initial_oi

BASE = CACHE / "2017"
DATES = ("2017-01-03", "2017-04-13", "2017-07-11", "2017-10-04")
EARLY = {"2017-07-03", "2017-11-24"}
OPEN = pd.Timedelta("15:44:00")
END = pd.Timedelta("15:45:00")


def universe(start):
    orig = pd.Series(pd.to_datetime(starts(2017)))
    assert tuple(orig.groupby(orig.dt.quarter).first().dt.strftime("%Y-%m-%d")) == DATES
    if start not in DATES:
        raise ValueError(start)
    days, hist = dates_for(start)
    assert (
        len(days) == 11
        and len(hist) == 120
        and hist[-1] == start
        and not EARLY.intersection(days)
    )
    pool, draw, op, om, funds, market, events = raw(start)
    assert set(draw[50]) <= set(draw[100]) and sorted(funds.ticker) == ["QQQ", "SPY"]
    return days, hist, pool, draw, op, om, funds, market, events


def mappings(master, crsp, links, ids, fundids, day):
    master = master.assign(
        c8=master.cusip.str[:8],
        plain=master.symbol_15.str.replace(" ", "", regex=False),
    )
    assets = crsp.loc[crsp.date.eq(day) & crsp.permno.isin(ids)].set_index("permno")
    assert assets.index.is_unique
    dated = links.loc[links.date.eq(day)]
    out = []
    for permno in ids:
        rec = dict(
            date=day,
            permno=permno,
            verified_map=False,
            strict_map=False,
            class_source=False,
            root="",
            suffix="",
            reason="missing_crsp",
        )
        if permno not in assets.index:
            out.append(rec)
            continue
        row = assets.loc[permno]
        symbol = row.ticker
        matches = master[
            master.c8.eq(row.cusip)
            | master.cta_symbol.eq(symbol)
            | master.plain.eq(symbol)
        ]
        rec["reason"] = "identity"
        if len(matches) != 1 or sum(assets.cusip.eq(row.cusip)) != 1:
            out.append(rec)
            continue
        m = matches.iloc[0]
        bits = m.symbol_15.split()
        ct = m.cta_symbol
        if (
            len(bits) not in (1, 2)
            or not all(b.isalpha() and b.isupper() for b in bits)
            or m.c8 != row.cusip
            or len(m.cusip) != 9
            or m.test_symbol_flag != "N"
            or m.sec_type != ("ETF" if permno in fundids else "A")
            or ct != symbol
            or "".join(bits) != symbol
            or (len(bits) == 2 and permno in fundids)
        ):
            out.append(rec)
            continue
        stem, ext = bits[0], bits[1] if len(bits) == 2 else ""
        if (
            str(m.sym_root).strip() != stem
            or ("" if pd.isna(m.sym_suffix) else m.sym_suffix.strip()) != ext
        ):
            out.append(rec)
            continue
        link = dated.loc[dated.permno.eq(permno)]
        if len(link) and not (
            len(link) == 1
            and link.iloc[0].sym_root == stem
            and link.sym_suffix.fillna("").item() == ext
            and link.iloc[0].ncusip == row.cusip
            and link.iloc[0].ticker == symbol
        ):
            out.append(rec)
            continue
        out.append(
            rec
            | dict(
                verified_map=True,
                strict_map=len(link) == 1,
                class_source=len(bits) == 2,
                root=stem,
                suffix=ext,
                reason="pending_quote",
            )
        )
    return pd.DataFrame(out)


def request_day(day, market, links, ids, fundids, root):
    tag = day.replace("-", "")
    d = market[market.date.eq(day) & market.permno.isin(ids)]
    tickers = sorted(d.ticker.dropna().unique())
    master = cached(
        "master_" + tag,
        f"""SELECT date,symbol_15,cta_symbol,sym_root,sym_suffix,cusip,sec_type,test_symbol_flag
        FROM taqm_2017.mastm_{tag} WHERE left(cusip,8)=ANY(%s) OR cta_symbol=ANY(%s)
        OR replace(symbol_15,' ','')=ANY(%s) ORDER BY symbol_15""",
        (sorted(d.cusip.dropna().unique()), tickers, tickers),
        root,
    )
    mapping = mappings(master, market, links, ids, fundids, day)
    good = mapping[mapping.verified_map]
    pairs = sorted(set(zip(good.root, good.suffix)))
    syms = sorted({t[0] for t in pairs})
    qt = cached(
        "nbbo_" + tag,
        f"""WITH recent AS (
        SELECT sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
        trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
        dense_rank() OVER (PARTITION BY sym_root,sym_suffix ORDER BY time_m DESC) AS r
        FROM taqm_2017.complete_nbbo_{tag} WHERE sym_root=ANY(%s)
        AND (sym_suffix IS NULL OR sym_suffix=ANY(%s)) AND time_m>='15:44:00' AND time_m<='15:45:00')
        SELECT sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
        qu_cond,nbbo_qu_cond,qu_source,natbbo_ind,count(*) records FROM recent WHERE r=1
        GROUP BY sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
                 qu_cond,nbbo_qu_cond,qu_source,natbbo_ind ORDER BY sym_root,sym_suffix,time_m,best_bid,best_ask""",
        (syms, sorted({t[1] for t in pairs if t[1]})),
        root,
        timeout_seconds=300,
    )
    return mapping, qt


def bind(mapping, qt):
    qt = qt.assign(suffix=qt.sym_suffix.fillna(""))
    grouped = {(key[0], key[1]): g for key, g in qt.groupby(["sym_root", "suffix"])}
    out = []
    for i, row in mapping.iterrows():
        r = row.to_dict() | dict(age_sec=np.nan, mid=np.nan, native_time="", states=0)
        q = grouped.get((row.root, row.suffix))
        if not row.verified_map:
            pass
        elif q is None:
            r["reason"] = "no_quote_within_60s"
        else:
            assert q.time_m.nunique() == 1
            native = pd.Timedelta(q.time_m.iloc[0])
            age = (END.value - native.value) / 1e9
            r.update(
                native_time=q.time_m.iloc[0],
                age_sec=age,
                states=len(q),
                reason="multiple_latest_states",
            )
            if native in (OPEN, END):
                r["reason"] = "clock_boundary"
            elif len(q) == 1:
                ob = q.iloc[0]
                bid, ask = ob.best_bid, ob.best_ask
                mid = (bid + ask) / 2
                if ob.qu_cond != "R" or (
                    not pd.isna(ob.nbbo_qu_cond) and ob.nbbo_qu_cond not in ("R", "RR")
                ):
                    r["reason"] = "nonregular_condition"
                elif not (
                    0 < bid <= ask
                    and min(ob.best_bidsizeshares, ob.best_asksizeshares) > 0
                    and (ask - bid) / mid <= 0.02
                ):
                    r["reason"] = "price_size_or_spread"
                else:
                    assert 0 < age < 60
                    r.update(reason="verified", mid=mid)
        out.append(r)
    return pd.DataFrame(out)


def reconstruct(start):
    days, hist, p, draw, op, om, funds, market, events = universe(start)
    ids = list(map(int, draw[100])) + funds.permno.astype(int).to_list()
    assert len(ids) == len(set(ids)) == 102
    root = BASE / start / "persistent_taq_2017"
    links = cached("link", LINK, (days[1], days[-1], ids), root)
    blocks = []
    for day in days[1:]:
        mapping, raw_quote = request_day(
            day, market, links, ids, set(funds.permno), root
        )
        blocks.append(bind(mapping, raw_quote))
        print("2017 source", day, flush=True)
    return pd.concat(blocks, ignore_index=True)


def obtain(start):
    for attempt in range(3):
        try:
            with source_connection():
                t = reconstruct(start)
            break
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled):
            if attempt == 2:
                raise
            sleep(2**attempt)
    root = BASE / start / "persistent_taq_2017"
    path = root / "snapshot.csv"
    temp = path.with_suffix(".tmp")
    t.to_csv(temp, index=False)
    temp.replace(path)
    gaps = t.loc[t.mid.isna(), "reason"].value_counts().to_dict()
    stamp = dict(
        sha256=sha256(path.read_bytes()).hexdigest(),
        rows=len(t),
        gaps=gaps,
        start=start,
    )
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(stamp, indent=2))
    tmp.replace(root / "manifest.json")
    print("Signed", start, gaps, flush=True)


def private_root(start):
    return BASE / start / "persistent_taq_2017"


def snapshot(start):
    root = private_root(start)
    path = root / "snapshot.csv"
    manifest = json.loads((root / "manifest.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
    t = pd.read_csv(
        path, keep_default_na=True, dtype={"root": "string", "suffix": "string"}
    )
    assert (
        len(t) == manifest["rows"] == 1020
        and not t.duplicated(["date", "permno"]).any()
    )
    return t


def bundle_sha(start, supplemental=False):
    blobs = {}
    for root in (
        BASE,
        BASE / start,
        BASE / start / "market",
        private_root(start),
        private_root(start) / "original_sip",
        *((private_root(start) / "slash_class",) if supplemental else ()),
    ):
        for meta in sorted(root.glob("*.json")):
            if root.name == "original_sip" and "_until_cutoff_" not in meta.name:
                continue
            bundled = meta.with_suffix(".csv")
            if not bundled.exists():
                continue
            record = json.loads(meta.read_text())
            digest = sha256(bundled.read_bytes()).hexdigest()
            assert record["sha256"] == digest
            blobs[str(bundled.relative_to(BASE))] = (
                digest,
                sha256(meta.read_bytes()).hexdigest(),
            )
    rt = private_root(start)
    blobs["native_snapshot"] = sha256((rt / "manifest.json").read_bytes()).hexdigest()
    if supplemental:
        blobs["slash_class_manifest"] = sha256(
            (rt / "slash_class" / "manifest.json").read_bytes()
        ).hexdigest()
    return sha256(json.dumps(blobs, sort_keys=True).encode()).hexdigest()


def clock_tape(start, supplemental):
    from us_portfolios.us_persistent_class_2017 import read
    from us_portfolios.us_persistent_clock_2017 import apply

    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("source receipts incomplete"),
    ):
        t = read(start) if supplemental else snapshot(start).assign(slash_class=False)
        return apply(start, t)


def source_book(start, n, *, supplemental=False):
    """Strict fixed-book data and formation quantities, including any source gaps."""
    if n not in (50, 100):
        raise ValueError(n)
    days, hist, p, draw, op, om, funds, market, events = universe(start)
    b = p.loc[draw[n]]
    t = clock_tape(start, supplemental)
    z = panel(
        start,
        n,
        days,
        hist,
        p,
        b,
        op,
        om,
        funds,
        market,
        events,
        calendar(2017),
        EARLY,
        lambda _: t,
    )
    _, lots, formation = next(row for row in sized(z, b) if row[0] == "oi_10pct")
    verify_initial_oi(start, b, hist[-2], BASE)
    verify_clock(z)
    assert z.preclose_ready and z.etf_preclose_ready and z.regular_session.all()
    z.block_unknown_capacity = True
    stat = strict_status(z)
    state = [] if stat == "complete" else [stat]
    if formation != "formed" or lots is None:
        state.append(formation)
    stock = z.stock_preclose_mid.iloc[1:]
    fund = z.etf_preclose_mid.iloc[1:]
    names = set(b.permno.astype(int)) | set(funds.permno.astype(int))
    sub = t[t.permno.isin(names)]
    gaps = sub[sub.mid.isna()]
    if len(gaps):
        state.append("missing_verified_1545")
    assert stock.notna().sum().sum() + fund.notna().sum().sum() + len(gaps) == 10 * (
        n + 2
    )
    options = (
        z.option_bid.notna()
        & z.option_ask.notna()
        & z.option_bid.ge(0)
        & z.option_ask.ge(z.option_bid)
    )
    info = dict(
        start=start,
        terminal=days[-1],
        names=n,
        status="|".join(state) or "complete",
        strict_market_status=stat,
        prior_oi_date=hist[-2],
        regular_days=10,
        stock_quotes=int(stock.count().sum()),
        stock_slots=stock.size,
        etf_quotes=int(fund.count().sum()),
        etf_slots=fund.size,
        fixed_option_quotes=int(options.to_numpy().sum()),
        option_slots=options.size,
        history_complete=z.history_complete,
        missing_history_names=int(z.history_counts.iloc[:n].lt(120).sum()),
        min_stock_history_days=int(z.history_counts.iloc[:n].min()),
        spy_history=int(z.history_counts["SPY"]),
        actual_preclose_updates=int(z.preclose_used.iloc[1:].to_numpy().sum()),
        greek_fallback_with_quote=int(
            (stock.notna() & ~z.preclose_used.iloc[1:]).to_numpy().sum()
        ),
        prior_oi_capped_lots=int(lots.sum()) if lots is not None else None,
        class_usable=int((sub.class_source & sub.mid.notna()).sum()),
        supplemental=supplemental,
        slash_class_usable=int((sub.slash_class & sub.mid.notna()).sum()),
        original_sip_resolved=int(sub.raw_clock.sum()),
        max_age_s=sub.age_sec.where(sub.mid.notna()).max(),
        master_without_link_usable=int((sub.mid.notna() & ~sub.strict_map).sum()),
        missing_quotes=len(gaps),
        reason_counts=json.dumps(gaps.reason.value_counts().to_dict(), sort_keys=True),
    )
    return z, b, lots, info


def verify_tape(start):
    old = snapshot(start)
    rebuilt = reconstruct(start)
    cols = [
        "date",
        "permno",
        "verified_map",
        "strict_map",
        "class_source",
        "reason",
        "states",
    ]
    pd.testing.assert_frame_equal(rebuilt[cols], old[cols], check_dtype=False)
    for col in ("mid", "age_sec"):
        np.testing.assert_allclose(
            rebuilt[col], old[col], rtol=1e-14, atol=1e-12, equal_nan=True
        )
    for col in ("root", "suffix", "native_time"):
        assert (
            old[col].fillna("").astype(str).to_list()
            == rebuilt[col].fillna("").astype(str).to_list()
        )
    days, _, p, draw, _, _, funds, market, _ = universe(start)
    grid = pd.MultiIndex.from_product(
        [days[1:], list(draw[100]) + funds.permno.tolist()], names=["date", "permno"]
    )
    assert (
        old.set_index(["date", "permno"]).index.sort_values().equals(grid.sort_values())
    )
    # Independent dated joins and state validity, operating only on original raw receipts.
    for day, g in old.groupby("date"):
        rt = private_root(start)
        tag = day.replace("-", "")
        mm = source_csv(rt, "master_" + tag).assign(
            flat=lambda f: f.symbol_15.str.replace(" ", "", regex=False)
        )
        raw_quote = source_csv(rt, "nbbo_" + tag).fillna({"sym_suffix": ""})
        assert (
            raw_quote.empty
            or pd.to_timedelta(raw_quote.time_m).between(OPEN, END).all()
        )
        stocks = market[market.date.eq(day)].set_index("permno")
        for r in g[g.mid.notna()].itertuples():
            s = stocks.loc[r.permno]
            m = mm[
                mm.cusip.str[:8].eq(s.cusip)
                | mm.flat.eq(s.ticker)
                | mm.cta_symbol.eq(s.ticker)
            ]
            assert (
                len(m) == 1
                and m.cta_symbol.item() == s.ticker
                and m.cusip.item()[:8] == s.cusip
            )
            assert m.flat.item() == s.ticker and m.test_symbol_flag.item() == "N"
            suffix = "" if pd.isna(r.suffix) else r.suffix
            assert (
                str(m.sym_root.item()) == r.root
                and m.sym_suffix.fillna("").item() == suffix
            )
            assert m.sec_type.item() == (
                "ETF" if r.permno in funds.permno.to_list() else "A"
            )
            quotes = raw_quote[
                raw_quote.sym_root.eq(r.root) & raw_quote.sym_suffix.eq(suffix)
            ]
            assert len(quotes) == 1 and r.states == 1
            q = quotes.iloc[0]
            assert q.qu_cond == "R" and (
                pd.isna(q.nbbo_qu_cond) or q.nbbo_qu_cond in ("R", "RR")
            )
            assert (
                q.best_bid > 0
                and q.best_ask >= q.best_bid
                and min(q.best_bidsizeshares, q.best_asksizeshares) > 0
            )
            assert q.best_ask - q.best_bid <= r.mid * 0.02
            np.testing.assert_allclose(r.mid, (q.best_ask + q.best_bid) / 2, atol=1e-12)
            at = pd.Timedelta(q.time_m)
            assert OPEN < at < END and abs((END - at).value / 1e9 - r.age_sec) < 1e-10
    return old


def audit():
    from us_portfolios.us_persistent_class_2017 import verify as verify_class
    from us_portfolios.us_persistent_clock_2017 import original_checks

    rows, missing, checks = [], [], []
    prior = pd.read_csv(HERE / "us_long_2017_prior_coverage.csv").set_index(
        ["start", "names"]
    )
    for start in DATES:
        native = verify_tape(start)
        verify_class(start)
        precision = original_checks(start)
        checks.extend(
            precision[
                ["start", "date", "ticker", "state", "native_minus_raw_ns"]
            ].to_dict("records")
        )
        for supplemental in (False, True):
            t = clock_tape(start, supplemental)
            sig = bundle_sha(start, supplemental)
            for n in (50, 100):
                z, b, lots, meta = source_book(start, n, supplemental=supplemental)
                fund = raw(start)[4]
                ids = set(z.names) | set(fund.permno)
                sub = native[native.permno.isin(ids)]
                rows.append(
                    meta
                    | dict(
                        prior_status=prior.loc[(start, n), "status"],
                        bundle_sha256=sig,
                        native_gaps=int(sub.mid.isna().sum()),
                    )
                )
                for r in t[t.mid.isna() & t.permno.isin(ids)].itertuples():
                    code = z.tickers.get(r.permno)
                    if code is None:
                        code = fund.loc[fund.permno.eq(r.permno), "ticker"].item()
                    missing.append(
                        dict(
                            start=start,
                            names=n,
                            supplemental=supplemental,
                            date=r.date,
                            symbol=code,
                            reason=r.reason,
                        )
                    )
    cov = pd.DataFrame(rows)
    cov.to_csv(
        DATA / "us_persistent_source_2017_coverage.csv",
        index=False,
        float_format="%.12g",
    )
    pd.DataFrame(
        missing, columns=["start", "names", "supplemental", "date", "symbol", "reason"]
    ).to_csv(DATA / "us_persistent_source_2017_gaps.csv", index=False)
    pd.DataFrame(checks).to_csv(
        DATA / "us_persistent_source_2017_clock_checks.csv", index=False
    )
    print(
        cov[
            [
                "start",
                "names",
                "supplemental",
                "status",
                "missing_quotes",
                "history_complete",
            ]
        ].to_string(index=False)
    )


def stream(*, supplemental=False):
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline signed inputs only"),
    ):
        cov = pd.read_csv(DATA / "us_persistent_source_2017_coverage.csv")
        coverage = cov[cov.supplemental.eq(supplemental)].set_index(["start", "names"])
        for start in DATES:
            digest = bundle_sha(start, supplemental)
            for n in (50, 100):
                z, b, lots, meta = source_book(start, n, supplemental=supplemental)
                signed = coverage.loc[(start, n)]
                assert (
                    signed.bundle_sha256 == digest and signed.status == meta["status"]
                )
                yield start, n, z, lots, meta | dict(bundle_sha256=digest)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("mode", choices=["acquire", "audit"])
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    args = ap.parse_args()
    if args.mode == "acquire":
        with ThreadPoolExecutor(args.workers) as executor:
            list(executor.map(obtain, DATES))
    else:
        with patch(
            "us_option_pilot.connect",
            side_effect=AssertionError("offline source audit"),
        ):
            audit()
