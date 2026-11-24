"""Source-only stream for each complete ten-trading-session grid of the registered early US cohort."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from time import sleep
from unittest.mock import patch

import numpy as np
import pandas as pd
import psycopg2

from split_policy import HERE
from us_market_data.us_legacy_sip import collect, audit_tape
from us_market_data.us_legacy_source_splits import SPLITS, adjust_forward
from us_market_data.us_legacy_source_close import gather as gather_closes, apply as apply_closes, crossed
from us_market_data.us_long_pool import CACHE, dates_for, opening, starts, source_limits
from us_market_data.us_long_validation import EARLY_BY_YEAR, raw, load, sized
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_later_source_2023 import (
    source_fingerprint,
    verify_history_and_draw,
    adjust_special,
    verify_adjusted_panel,
)
from us_option_pilot import source_connection
from us_risk.us_tail_fee_source_2019 import strict_status, verify_clock, verify_initial_oi

_DATES = {
    2013: "01-02 01-16 01-31 02-14 03-01 03-15 04-01 04-15 04-29 05-13 05-28 06-11 06-25 07-10 07-24 08-07 08-21 09-05 09-19 10-03 10-17 10-31 11-14 11-29 12-13",
    2015: "01-02 01-16 02-02 02-17 03-03 03-17 03-31 04-15 04-29 05-13 05-28 06-11 06-25 07-10 07-24 08-07 08-21 09-04 09-21 10-05 10-19 11-02 11-16 12-01 12-15",
    2014: "01-02 01-16 01-31 02-14 03-03 03-17 03-31 04-14 04-29 05-13 05-28 06-11 06-25 07-10 07-24 08-07 08-21 09-05 09-19 10-03 10-17 10-31 11-14 12-01 12-15",
}
REGISTRY = {year: tuple(f"{year}-{md}" for md in dates.split()) for year, dates in _DATES.items()}


SPECIAL = {
    "2013-12-13": (("PCAR", 100173861, 55.0, 0.90, 0.0, "2013-12-13", "2013-12-18", "2014-01-07", 33733),),
    "2014-08-21": (("HFC", 104939662, 49.50, 0.50, 0.0, "2014-08-12", "2014-08-25", "2014-09-15", 35095),),
    "2014-11-14": (("HFC", 103628570, 43.0, 0.50, 0.0, "2014-11-17", "2014-11-25", "2014-12-17", 35629),),
    "2014-01-31": (("MWV", 101345737, 35.0, 1.0, 0.25, "2014-02-03", "2014-02-04", "2014-03-03", 34049),),
    "2014-03-03": (("HOT", 102814859, 80.0, 0.65, 0.35, "2014-02-25", "2014-03-07", "2014-03-28", 34207),),
}
NOTES = {
    "2013-05-13": "CL standard two-for-one stock and contract split from 2013-05-16, OCC 32447",
    "2013-10-17": "KMR fractional 0.017610-share distribution, ex Oct 29 and payable Nov 14",
    "2013-10-31": "NYX delisting Nov 13 in the stock and cash acquisition by IntercontinentalExchange",
    "2014-09-05": "CLR two-for-one contract and inventory split from 2014-09-11, OCC 35172",
    "2015-04-15": "GOOG fractional stock distribution and cash in lieu from 2015-04-27, OCC 36629",
    "2015-05-28": "PPL/TLN multiple-stock deliverable from 2015-06-02, OCC 36769",
    "2015-06-25": "MAS/BLD multiple-stock deliverable from 2015-07-01, OCC 36919",
    "2015-12-15": "NKE two-for-one contract and inventory split on early close 2015-12-24, OCC 37971",
    "2014-05-28": "AAPL seven-for-one contract and inventory split from 2014-06-09",
}


def supplement(start, z, b, base):
    if start in NOTES and z.market_status != "complete":
        z.source_event_note = NOTES[start]
    memos = [str(adjust_forward(z, b, base, raw))] if start in SPLITS else []
    for terms in SPECIAL.get(start, ()):
        memo = adjust_special(z, b, terms, base=base)
        if memo is not None:
            memos.append(str(memo))
    return "|".join(memos)


def collect_extras(year):
    days = planned_starts(year)
    base = CACHE / str(year)
    with source_connection():
        gather_closes(days, base, EARLY_BY_YEAR[year], load, raw)
        for start in sorted(set(days) & (set(SPECIAL) | set(SPLITS))):
            z, b = load(start, 50, "preclose")
            supplement(start, z, b, base)


def planned_starts(year):
    assert tuple(starts(year)) == REGISTRY[year] and len(REGISTRY[year]) == 25
    return REGISTRY[year]


def ready(start):
    year = int(start[:4])
    base = CACHE / str(year)
    if start not in REGISTRY[year]:
        raise ValueError(start)
    folder = base / start
    for name in ("preclose_checked", "unformed_checked"):
        p = folder / (name + ".json")
        if not p.exists():
            continue
        proof = json.loads(p.read_text())
        if name == "preclose_checked":
            meta = json.loads((folder / "preclose.json").read_text())
            assert (
                proof["source_sha256"]
                == meta["sha256"]
                == sha256((folder / "preclose.csv").read_bytes()).hexdigest()
            )
            assert proof["validated_rows"] == meta["rows"] and proof["regular_days"] == meta["regular_days"]
        else:
            assert proof["source_sha256"] == source_fingerprint(folder, proof["opening_tags"])
        return proof
    return None


def collect_start(start):
    year = int(start[:4])
    base = CACHE / str(year)
    early = EARLY_BY_YEAR[year]
    if start not in REGISTRY[year]:
        raise ValueError(start)
    existing = ready(start)
    if existing is not None:
        return existing
    dates, _ = dates_for(start)
    for attempt in range(5):
        try:
            with source_connection():
                records = raw(start)
                if records is not None:
                    p, draw, _, _, funds, _, _ = records
                    assert draw[100] is None
                    proof = collect(start, dates, p.loc[draw[50]], funds.permno.to_list(), early, base)
                else:
                    folder = base / start
                    tags = [
                        tag
                        for tag in ("eligible", "prior_oi", "adv20")
                        if (folder / (tag + ".json")).exists()
                    ]
                    proof = dict(
                        status="insufficient_issuers",
                        opening_tags=tags,
                        source_sha256=source_fingerprint(folder, tags),
                        validated_rows=0,
                        valid_quotes=0,
                        regular_days=0,
                    )
                    stage = folder / "unformed_checked.tmp"
                    stage.write_text(json.dumps(proof))
                    stage.replace(folder / "unformed_checked.json")
            print("Verified", start, proof["valid_quotes"], "/", proof["validated_rows"], flush=True)
            return proof
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled):
            if attempt == 4:
                raise
            print("Retrying transient WRDS read", start, attempt + 1, flush=True)
            sleep(min(30, 3 * 2**attempt))


def load_book(start, n=50, supplemental=True):
    base = CACHE / start[:4]
    if n != 50:
        raise ValueError("These source stages register only 50 names")
    proof = ready(start)
    dates, hist = dates_for(start)
    meta = dict(
        start=start,
        terminal=dates[-1],
        names=n,
        prior_oi_date=hist[-2],
        history_start=hist[0],
        source_ready=proof is not None,
        source_stage="pending",
        status="pending_signature",
        strict_status="pending_signature",
        formation_status="pending",
    )
    if proof is None:
        return None, None, None, meta
    _, counts = opening(start)
    meta.update(counts, source_sha256=proof["source_sha256"], source_stage="strict")
    z, b = load(start, n, "preclose")
    if z is None:
        meta.update(
            status="insufficient_issuers",
            strict_status="insufficient_issuers",
            formation_status="insufficient_issuers",
        )
        return None, None, None, meta
    assert z.names == list(b.index) and z.preclose_ready and z.etf_preclose_ready
    strict = strict_status(z)
    _, lots, formed = next(x for x in sized(z, b) if x[0] == "oi_10pct")
    verify_initial_oi(start, b, hist[-2], base=base)
    verify_clock(z)
    if lots is not None:
        assert np.all(lots >= 1) and np.all(lots <= np.floor(0.1 * b.prior_oi.to_numpy()))
        values = lots * 100 * z.stock_mid.iloc[0].to_numpy()
        meta.update(
            contracts=int(lots.sum()),
            nominal_usd=values.sum(),
            max_fraction_prior_oi=(lots / b.prior_oi).max(),
        )
    regular = z.dates[1:][z.regular_session.iloc[1:]]
    early = z.dates[1:][~z.regular_session.iloc[1:]]
    assert len(regular) == proof["regular_days"]
    assert (
        z.etf_preclose_mid.loc[early].isna().all().all()
        and z.stock_preclose_mid.loc[early].isna().all().all()
    )
    if len(early):
        np.testing.assert_allclose(z.signal_preclose.loc[early], z.signal_lag.loc[early])
    if strict != "complete" and start in NOTES:
        meta["reason"] = NOTES[start]
    if supplemental:
        memos = supplement(start, z, b, base)
        if memos:
            meta.update(occ_memos=memos, source_stage="supplemental")
        checks = apply_closes(z, base, raw)
        meta.update(checks)
        if checks:
            meta["source_stage"] = "pending_close_audit" if checks.get("pending_closes") else "supplemental"
    if hasattr(z, "forward_split"):
        meta["split_ratio"] = z.forward_split.ratio
        meta["split_effective"] = z.forward_split.effective
    z.block_unknown_capacity = not z.history_complete
    status = strict_status(z)
    if formed != "formed":
        status = formed if status == "complete" else status + "|" + formed
    meta.update(
        strict_status=strict,
        status=status,
        formation_status=formed,
        regular_days=len(regular),
        early_close_dates="|".join(early.strftime("%Y-%m-%d")),
        min_history_days=int(z.history_counts.min()),
        short_history_names=len(z.history_short_names),
        history_complete=z.history_complete,
        stock_cells=len(regular) * n,
        stock_1545_usable=int(z.stock_preclose_mid.loc[regular].count().sum()),
        linear_updates=int(z.preclose_used.loc[regular].sum().sum()),
        previous_delta_fallback=len(regular) * n - int(z.preclose_used.loc[regular].sum().sum()),
        early_previous_delta_cells=len(early) * n,
        etf_cells=len(regular) * 2,
        etf_1545_usable=int(z.etf_preclose_mid.loc[regular].count().sum()),
    )
    return z, b, lots, meta


def stream(year, supplemental=True, only_ready=False):
    for start in planned_starts(year):
        if only_ready and ready(start) is None:
            continue
        z, _, lots, meta = load_book(start, 50, supplemental)
        yield start, 50, z, lots, meta


def audit(year, only_ready=False, write=True):
    base = CACHE / str(year)
    early = EARLY_BY_YEAR[year]
    books = []
    snapshots = []
    first, last = source_limits(year)
    for start in planned_starts(year):
        proof = ready(start)
        if proof is None:
            if only_ready:
                continue
            raise FileNotFoundError(start)
        z, b, _, meta = load_book(start)
        dates, hist = dates_for(start)
        assert first <= start <= dates[-1] <= last and len(hist) == 120
        snap = dict(start=start, terminal=dates[-1], prior_oi_date=hist[-2], **proof)
        if z is not None:
            pool, _, _, _, funds, market, _ = raw(start)
            verify_history_and_draw(start, z, b, market, pool)
            if hasattr(z, "special_cash_proofs"):
                verify_adjusted_panel(z)
                snap["cash_terms_sha256"] = source_fingerprint(
                    base / "contract_evidence",
                    sorted("occ_series_" + str(row["optionid"]) for row in z.special_cash_proofs.values()),
                )
            if meta.get("close_checks"):
                # The raw stock panel retains the CIZ crossed cells even after verified-close replacement.
                original, _ = load(start, 50, "prior")
                close_days = sorted({str(when.date()) for when, _ in crossed(original)})
                receipts = [
                    [day, json.loads((base / "legacy_close" / day / "checked.json").read_text())]
                    for day in close_days
                ]
                snap["close_evidence_sha256"] = sha256(
                    json.dumps(receipts, sort_keys=True).encode()
                ).hexdigest()
            if hasattr(z, "forward_split"):
                i = int(b.index[b.optionid.eq(z.forward_split.optionid)][0])
                snap["split_evidence_sha256"] = source_fingerprint(
                    base / "contract_evidence",
                    [
                        f"split_series_{z.forward_split.optionid}",
                        f"split_distribution_{i}",
                    ],
                )
            assert audit_tape(start, dates, b, funds.permno.to_list(), early, base) == proof
            tape = read_snapshot(start, base)
            good = tape.mid.notna()
            assert meta["stock_1545_usable"] + meta["etf_1545_usable"] == good.sum()
            tags = ["eligible", "prior_oi", "adv20"]
            root = base / start
            snap.update(
                eligible_inputs_sha256=source_fingerprint(root, tags),
                daily_inputs_sha256=source_fingerprint(
                    root / "market",
                    ["options", "om_stock", "distributions", "fund_identity", "asset_quotes_history"],
                ),
                sip_inputs_sha256=source_fingerprint(
                    root / "legacy_taq", sorted(p.stem for p in (root / "legacy_taq").glob("*.json"))
                ),
                mapped=int(tape.verified_map.sum()),
                stocks_usable=int((good & tape.permno.isin(z.names)).sum()),
                funds_usable=int((good & tape.permno.isin(funds.permno)).sum()),
                conflicting_final_states=int(tape.states.gt(1).sum()),
                latest_maximum_age_sec=tape.loc[good, "age_sec"].max(),
            )
        books.append(meta)
        snapshots.append(snap)
    a, t = pd.DataFrame(books), pd.DataFrame(snapshots)
    if write and not only_ready:
        if a.source_stage.eq("pending_close_audit").any():
            raise FileNotFoundError("Unverified closing evidence; run --fetch-closes first")
        assert len(a) == len(t) == 25
        a.to_csv(HERE / f"us_earlier_source_{year}_coverage.csv", index=False)
        t.to_csv(HERE / f"us_earlier_source_{year}_snapshots.csv", index=False)
    return a, t


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("year", type=int, choices=sorted(REGISTRY))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--fetch-closes", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--start")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    year = args.year
    base = CACHE / str(year)
    if args.fetch or args.fetch_closes:
        with source_connection():
            source_limits(year)
            planned_starts(year)
    if args.start and args.start not in REGISTRY[year]:
        raise ValueError(args.start)
    if args.fetch:
        days = [args.start] if args.start else planned_starts(year)
        with ThreadPoolExecutor(args.workers) as pool:
            tasks = {pool.submit(collect_start, d): d for d in days}
            for f in as_completed(tasks):
                f.result()
    if args.fetch_closes or args.fetch and not args.start:
        collect_extras(year)
    with patch("us_option_pilot.connect", side_effect=RuntimeError("requested offline raw source missing")):
        a, t = audit(year, only_ready=args.progress or args.start is not None)
    print(len(t), "/25 signed", flush=True)
    if len(a):
        print(a.groupby(["strict_status", "status"]).size().to_string())
