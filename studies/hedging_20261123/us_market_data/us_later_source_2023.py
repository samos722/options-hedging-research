"""Registered 2023 source stream. No order simulation, payoff or strategy-return input."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from split_policy import HERE
from us_bands.us_band_close_2021 import repair_quotes
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_long_pool import CACHE, calendar, dates_for, draws, opening, source_limits, starts
from us_market_data.us_long_validation import EARLY_BY_YEAR, load, raw, sized
from us_option_pilot import cached
from us_market_data.us_style_checks import source_csv, verify_sources
from us_risk.us_tail_fee_source_2019 import strict_status, verify_clock, verify_initial_oi

YEAR = 2023
BASE = CACHE / str(YEAR)
REGISTERED = tuple(
    "2023-" + s
    for s in (
        "01-03",
        "02-01",
        "03-02",
        "04-14",
        "05-12",
        "06-12",
        "07-12",
        "08-09",
        "09-07",
        "10-05",
        "11-02",
        "12-01",
    )
)
# All amounts in unadjusted dollars per share. Each entry has a published OCC memo.
# ticker, original optionid, prior strike, special, ordinary, memo date, ex, pay, memo number
SPECIAL = {
    "2023-01-03": (("WRB", 151502949, 75.0, 0.50, 0.0, "2023-01-04", "2023-01-12", "2023-01-24", 51719),),
    "2023-12-01": (
        ("PCAR", 152514758, 95.0, 3.20, 0.0, "2023-12-06", "2023-12-14", "2024-01-04", 53691),
        ("WRB", 154607579, 74.50, 0.50, 0.11, "2023-12-11", "2023-12-15", "2023-12-27", 53717),
    ),
}
CLOSE_ROOT = BASE / "crossed_close_checks"


def planned_starts():
    grid = starts(YEAR)
    days = tuple(next(s for s in grid if int(s[5:7]) == month) for month in range(1, 13))
    assert days == REGISTERED
    return days


def ready(start):
    """Verify a local signed tape, or signed opening inputs if neither stock book can form."""
    if start not in REGISTERED:
        raise ValueError(f"Unregistered 2023 opening date {start}")
    return signed_receipt(start)


def signed_receipt(start):
    root = BASE / start
    signed = root / "preclose_checked.json"
    if signed.exists():
        proof = json.loads(signed.read_text())
        meta = json.loads((root / "preclose.json").read_text())
        assert (
            proof["source_sha256"]
            == meta["sha256"]
            == sha256((root / "preclose.csv").read_bytes()).hexdigest()
        )
        assert proof["validated_rows"] == meta["rows"] and proof["regular_days"] == meta["regular_days"]
        return proof | dict(kind="signed_taq")
    excluded = root / "unformed_checked.json"
    if excluded.exists():
        proof = json.loads(excluded.read_text())
        for tag, digest in proof["opening_inputs"]:
            assert sha256((root / (tag + ".csv")).read_bytes()).hexdigest() == digest
        assert sha256(json.dumps(proof["opening_inputs"]).encode()).hexdigest() == proof["source_sha256"]
        return proof
    return None


def clear_issue(z, label):
    z.issue_counts[label] = 0
    for attr in ("market_status", "status"):
        setattr(z, attr, "|".join(s for s in getattr(z, attr).split("|") if s != label) or "complete")


def adjust_special(z, b, terms, base=BASE):
    """Exact standard-cash continuation independently checked against actual quotes, CRSP and OCC."""
    ticker, optionid, strike, special, ordinary, announced, ex, pay, memo = terms
    held = b.index[b.optionid.eq(optionid)]
    if not len(held):
        return None
    assert len(held) == 1
    i = held[0]
    assert b.at[i, "ticker"] == ticker and b.at[i, "strike_price"] == 1000 * strike
    op = raw(z.start)[2]
    r = op[op.optionid.eq(optionid)].set_index("date").sort_index()
    dates = z.dates.strftime("%Y-%m-%d")
    assert r.index.tolist() == dates.tolist() and r.secid.eq(b.at[i, "secid"]).all()
    assert r.exdate.eq(b.at[i, "exdate"]).all() and r.cp_flag.eq("C").all()
    assert r.contract_size.eq(100).all() and r.ss_flag.astype(int).eq(0).all()
    actual = r.strike_price.to_numpy() / 1000
    np.testing.assert_allclose(actual, np.where(dates >= ex, strike - special, strike), rtol=0, atol=1e-10)
    affected = int(sum(dates >= ex))
    assert z.issue_counts["contract_or_row"] >= affected
    listed = cached(
        "occ_series_" + str(optionid),
        f"SELECT date, optionid, symbol, symbol_flag, contract_size, strike_price FROM optionm_all.opprcd{int(z.start[:4])} WHERE optionid=%s AND date BETWEEN %s AND %s ORDER BY date",
        (optionid, z.start, dates[-1]),
        base / "contract_evidence",
    )
    expiry = pd.Timestamp(b.at[i, "exdate"]).strftime("%y%m%d")
    assert listed.date.tolist() == dates.tolist() and listed.contract_size.eq(100).all()
    expected_symbol = [f"{ticker} {expiry}C{int(k)}" for k in r.strike_price]
    assert listed.symbol.tolist() == expected_symbol and listed.symbol_flag.eq(1).all()
    assert ((r.best_offer >= r.best_bid) & (r.best_offer > 0) & (r.best_bid >= 0)).all()
    day = pd.Timestamp(ex)
    assert pd.Timestamp(announced) < day
    events = z.distributions.loc[z.distributions.asset.eq(i) & z.distributions.ex_date.eq(day)]
    assert events.dispaymenttype.eq("USD").all() and events.pay_date.eq(pd.Timestamp(pay)).all()
    assert len(events) == 1 + int(ordinary > 0) and events.loc[
        events.distype.eq("SD"), "amount"
    ].tolist() == [special]
    assert events.loc[events.distype.eq("CD"), "amount"].sum() == ordinary
    np.testing.assert_allclose(z.stock_div.at[day, i], special + ordinary, atol=1e-9, rtol=0)
    if not hasattr(z, "strike_path"):
        z.strike_path = pd.DataFrame(
            np.tile(z.strike.to_numpy(), (len(dates), 1)), index=z.dates, columns=z.names
        )
        z.special_cash_proofs = {}
    z.strike_path[i] = actual
    if z.preclose_used.at[day, i]:
        prev = z.dates[z.dates.get_loc(day) - 1]
        move = z.stock_preclose_mid.at[day, i] - (z.stock_close.at[prev, i] - special)
        z.signal_preclose.at[day, i] = np.clip(z.delta.at[prev, i] + z.gamma.at[prev, i] * move, 0.0, 1.0)
    z.issue_counts["contract_or_row"] -= affected
    if z.issue_counts["contract_or_row"] == 0:
        clear_issue(z, "contract_or_row")
    z.special_cash_proofs[ticker] = dict(
        ticker=ticker,
        optionid=optionid,
        occ_memo=memo,
        notice_date=announced,
        effective=ex,
        payment_date=pay,
        strike_change=-special,
    )
    return memo


def collect_date(start):
    from us_market_data.us_long_preclose import obtain

    root = BASE / start
    pool, _ = opening(start)
    if all(ids is None for ids in draws(start, pool).values()):
        inputs = []
        for tag in ("eligible", "prior_oi", "adv20"):
            if (root / (tag + ".json")).is_file():
                source_csv(root, tag)
                inputs.append((tag, json.loads((root / (tag + ".json")).read_text())["sha256"]))
        digest = sha256(json.dumps(inputs).encode()).hexdigest()
        proof = dict(
            kind="unformed_opening",
            source_sha256=digest,
            opening_inputs=inputs,
            validated_rows=0,
            valid_quotes=0,
            regular_days=0,
        )
        (root / "unformed_checked.json").write_text(json.dumps(proof))
    else:
        obtain(start)


def crossed_only(z):
    count = z.issue_counts["stock_quote_activity"] + z.issue_counts["etf_quote_activity"]
    crossed = (z.stock_ask < z.stock_bid).sum().sum() + (z.etf_ask < z.etf_bid).sum().sum()
    return count if count and count == crossed else 0


def close_manifest(start):
    path = CLOSE_ROOT / (start + "_checked.json")
    if not path.is_file():
        return None
    proof = json.loads(path.read_text())
    for name, digest in proof["inputs"]:
        assert sha256((CLOSE_ROOT / (name + ".csv")).read_bytes()).hexdigest() == digest
    return proof


def collect_closes(start):
    if close_manifest(start) is not None:
        return
    examined = set()
    affected = {}
    for n in (100, 50):
        z, b = load(start, n, "prior")
        if z is not None and z.issue_counts["contract_or_row"]:
            absent_contract_rows(start, z, b, fetch=True)
        if z is None or not crossed_only(z):
            continue
        records = repair_quotes(z, b, root=CLOSE_ROOT)
        affected[str(n)] = len(records)
        for r in records:
            day = str(r["date"].date())
            tag = day.replace("-", "") + "_" + r["ticker"]
            for name in ("master_" + tag, "link_" + tag, "nbbo_" + tag, "fund_" + r["ticker"] + "_" + day):
                if (CLOSE_ROOT / (name + ".json")).exists():
                    examined.add(name)
    if affected:
        inputs = []
        for name in sorted(examined):
            source_csv(CLOSE_ROOT, name)
            inputs.append((name, json.loads((CLOSE_ROOT / (name + ".json")).read_text())["sha256"]))
        path = CLOSE_ROOT / (start + "_checked.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(affected=affected, inputs=inputs)))
        tmp.replace(path)


def absent_contract_rows(start, z, b, fetch=False):
    """Check missing dates by full economic series identity, preserving the original fixed liability."""
    missing = {}
    opt = raw(start)[2]
    for issuer, series in b.iterrows():
        rows = opt.loc[opt.optionid.eq(series.optionid), "date"]
        missing_dates = sorted(set(z.dates.strftime("%Y-%m-%d")).difference(rows))
        for date in missing_dates:
            tag = f"{series.ticker}_{date.replace('-', '')}_exact"
            root = BASE / "contract_evidence"
            count = None
            if fetch or (root / (tag + ".json")).exists():
                rows = cached(
                    tag,
                    """SELECT secid, optionid, date, exdate, cp_flag, strike_price, contract_size, ss_flag, best_bid, best_offer, delta, gamma FROM optionm_all.opprcd2023 WHERE secid=%s AND date=%s AND exdate=%s AND cp_flag='C' AND strike_price=%s ORDER BY optionid""",
                    (int(series.secid), date, series.exdate, int(series.strike_price)),
                    root,
                )
                count = len(rows)
            missing[(str(series.ticker), date)] = count
    return missing


def load_book(start, n, supplemental=True):
    """Return (panel, fixed listing, lots, status dict). status='complete' marks a usable book."""
    return book_from_receipt(start, n, supplemental, ready(start), SPECIAL)


def book_from_receipt(start, n, supplemental, proof, special_terms):
    if n not in (50, 100):
        raise ValueError("Registered books contain 50 or 100 issuers")
    days, hist = dates_for(start)
    meta = dict(
        start=start,
        names=n,
        terminal=days[-1],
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
    meta.update(
        counts,
        source_sha256=proof["source_sha256"],
        source_stage="strict",
        regular_days=sum(day not in EARLY_BY_YEAR[YEAR] for day in days[1:]),
    )
    z, b = load(start, n, "preclose")
    if z is None:
        meta.update(
            status="insufficient_issuers",
            strict_status="insufficient_issuers",
            formation_status="insufficient_issuers",
        )
        return None, None, None, meta
    assert list(b.index) == z.names and z.preclose_ready and z.etf_preclose_ready
    verify_clock(z)
    verify_initial_oi(start, b, hist[-2], base=BASE)
    _, lots, formation = next(rule for rule in sized(z, b) if rule[0] == "oi_10pct")
    strict = strict_status(z)
    meta.update(
        strict_status=strict,
        formation_status=formation,
        occ_memo=None,
        crossed_qualified=0,
        crossed_blocked=0,
        crossed_unresolved=0,
    )
    if lots is not None:
        assert np.all((lots >= 1) & (lots <= np.floor(0.1 * b.prior_oi)))
        weights = lots * (100 * z.stock_mid.iloc[0].to_numpy())
        meta.update(
            nominal_usd=weights.sum(),
            contracts=int(lots.sum()),
            max_fraction_prior_oi=float((lots / b.prior_oi).max()),
            effective_names=float(weights.sum() ** 2 / (weights @ weights)),
        )
    if z.issue_counts["contract_or_row"]:
        missing = absent_contract_rows(start, z, b)
        meta["missing_contract_dates"] = "|".join(f"{t} {d}" for t, d in missing)
        meta["exact_series_rows_on_missing_dates"] = "|".join(
            "pending" if v is None else str(v) for v in missing.values()
        )
    if supplemental and z.issue_counts["contract_or_row"]:
        memos = [adjust_special(z, b, terms) for terms in special_terms.get(z.start, ())]
        used = [str(memo) for memo in memos if memo is not None]
        if used:
            meta.update(occ_memo="|".join(used), source_stage="supplemental")
    if supplemental:
        bad = crossed_only(z)
        evidence = close_manifest(start) if bad else None
        if bad and evidence is None:
            meta.update(source_stage="pending_close_audit", crossed_unresolved=int(bad))
        if evidence is not None:
            assert evidence["affected"][str(n)] == bad
            rows = repair_quotes(z, b, root=CLOSE_ROOT)
            assert len(rows) == bad
            meta.update(
                crossed_qualified=sum(r["use"] == "verified_nbbo" for r in rows),
                crossed_blocked=sum(r["use"] == "blocked_verified_mark" for r in rows),
                crossed_unresolved=sum(r["use"] == "unresolved" for r in rows),
            )
            if not meta["crossed_unresolved"]:
                for flag in ("stock_quote_activity", "etf_quote_activity"):
                    if z.issue_counts[flag]:
                        clear_issue(z, flag)
                meta["source_stage"] = "supplemental"
    z.block_unknown_capacity = not z.history_complete
    regular = z.dates[1:][z.regular_session.iloc[1:]]
    rows = z.stock_preclose_mid.loc[regular]
    status = strict_status(z)
    if formation != "formed":
        status = formation if status == "complete" else status + "|" + formation
    meta.update(
        status=status,
        history_complete=z.history_complete,
        min_history_days=int(z.history_counts.min()),
        short_history_names=len(z.history_short_names),
        stock_cells=rows.size,
        stock_1545_usable=int(rows.count().sum()),
        linear_updates=int(z.preclose_used.loc[regular].sum().sum()),
        previous_delta_fallback=int(rows.size - z.preclose_used.loc[regular].sum().sum()),
        etf_cells=len(regular) * 2,
        etf_1545_usable=int(z.etf_preclose_mid.loc[regular].count().sum()),
    )
    return z, b, lots, meta


def stream(supplemental=True, only_ready=False):
    """Yield (start,n,z,lots,meta), including gaps. only_ready omits dates awaiting signature."""
    for start in planned_starts():
        if only_ready and ready(start) is None:
            continue
        for n in (50, 100):
            z, _, lots, meta = load_book(start, n, supplemental)
            yield start, n, z, lots, meta


def source_fingerprint(root, tags):
    """Bind the licensed files and query requests without publishing their records or SQL."""
    inputs = []
    for tag in tags:
        data = root / (tag + ".csv")
        meta = json.loads((root / (tag + ".json")).read_text())
        assert sha256(data.read_bytes()).hexdigest() == meta["sha256"]
        inputs.append([tag, meta["request"], meta["sha256"]])
    return sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()


def verify_history_and_draw(start, z, b, market, pool):
    days, hist = dates_for(start)
    before = calendar(int(start[:4]))
    pairs = dict(zip(before[1:], before[:-1]))
    relevant = market.loc[market.permno.isin(z.names + z.etf_permno.tolist()) & market.date.isin(hist)].copy()
    assert not relevant.duplicated(["date", "permno"]).any() and relevant.date.max() == start
    relevant["v"] = relevant.dlyret.where(
        relevant.dlyprevdt.eq(relevant.date.map(pairs)) & np.isfinite(relevant.dlyret)
    )
    expected = relevant.pivot(index="date", columns="permno", values="v").reindex(
        index=hist, columns=z.names + z.etf_permno.tolist()
    )
    np.testing.assert_allclose(
        z.history_returns.to_numpy(), expected.to_numpy(), equal_nan=True, atol=0, rtol=0
    )
    observed = (
        relevant[relevant.date.isin(hist[-20:]) & relevant.permno.isin(z.names)].groupby("permno").dlyprcvol
    )
    assert observed.count().reindex(b.index).eq(20).all()
    np.testing.assert_allclose(observed.mean().reindex(b.index).to_numpy(), b.adv.to_numpy(), rtol=1e-10)
    eligible = pool.sort_values("adv", kind="stable")
    own = set(b.index)
    for idx in np.array_split(np.arange(len(eligible)), 10)[5:]:
        block = eligible.iloc[idx].sort_values("dlycap", kind="stable")
        upper = block.iloc[len(block) - len(block) // 2 :]
        assert len(own.intersection(upper.index)) == z.requested // 5
    assert b.permco.is_unique and b.optionid.is_unique and b.secid.is_unique
    assert b.exdate.ge(days[-1]).all()


def verify_adjusted_panel(z):
    """Replay just the source transformation from the untouched clock and original option series."""
    original, listing = load(z.start, z.requested, "preclose")
    pd.testing.assert_frame_equal(z.option_bid, original.option_bid)
    pd.testing.assert_frame_equal(z.option_ask, original.option_ask)
    pd.testing.assert_frame_equal(z.signal_lag, original.signal_lag)
    expected = original.signal_preclose.copy()
    strikes = np.tile(original.strike.to_numpy(), (len(z.dates), 1))
    for row in z.special_cash_proofs.values():
        column = listing.index[listing.optionid.eq(row["optionid"])][0]
        j = z.names.index(column)
        day = pd.Timestamp(row["effective"])
        k = z.dates.get_loc(day)
        strikes[k:, j] += row["strike_change"]
        if z.preclose_used.iat[k, j]:
            previous_spot = original.stock_close.iat[k - 1, j]
            price_change = original.stock_preclose_mid.iat[k, j] - previous_spot - row["strike_change"]
            estimate = original.delta.iat[k - 1, j] + original.gamma.iat[k - 1, j] * price_change
            expected.iat[k, j] = max(0, min(1, estimate))
    np.testing.assert_allclose(strikes, z.strike_path.to_numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(expected.to_numpy(), z.signal_preclose.to_numpy(), rtol=0, atol=1e-12)


def audit(*, only_ready=False, write=True):
    a, b = audit_sources(planned_starts(), ready, load_book, only_ready=only_ready)
    if write and not only_ready:
        assert len(a) == 24 and len(b) == 12
        if a.source_stage.eq("pending_close_audit").any():
            raise FileNotFoundError("Closing evidence pending; run --fetch-closes before publishing coverage")
        a.to_csv(HERE / "us_later_source_2023_coverage.csv", index=False)
        b.to_csv(HERE / "us_later_source_2023_snapshots.csv", index=False)
    return a, b


def audit_sources(dates_to_check, receipt, load_one, *, only_ready=False):
    """Rebuild the regular-session grid, signals, OI and opening composition for these fixed dates."""
    snapshots, books = [], []
    first, last = source_limits(YEAR)
    for start in dates_to_check:
        proof = receipt(start)
        if proof is None:
            if only_ready:
                continue
            raise FileNotFoundError(f"Pending 2023 source {start}")
        dates, hist = dates_for(start)
        assert (
            len(hist) == 120
            and hist[-1] == start
            and len(dates) == 11
            and first <= start <= dates[-1] <= last
        )
        snapshot = dict(start=start, terminal=dates[-1], prior_oi_date=hist[-2], **proof)
        if proof["kind"] == "signed_taq":
            pool, draw, _, _, funds, market, _ = raw(start)
            ids = draw[100] if draw[100] is not None else draw[50]
            root = BASE / start
            snapshot["opening_inputs_sha256"] = source_fingerprint(root, ["eligible", "prior_oi", "adv20"])
            snapshot["daily_inputs_sha256"] = source_fingerprint(
                root / "market",
                ["fund_identity", "options", "om_stock", "asset_quotes_history", "distributions"],
            )
            regular = [d for d in dates[1:] if d not in EARLY_BY_YEAR[YEAR]]
            tape = read_snapshot(start, BASE)
            grid = pd.MultiIndex.from_product(
                [regular, list(ids) + funds.permno.tolist()], names=["date", "permno"]
            )
            assert tape.set_index(["date", "permno"]).index.sort_values().equals(grid.sort_values())
            verify_sources(start, tape, BASE, (funds, market))
            usable = tape.mid.notna()
            assert usable.sum() == proof["valid_quotes"] and len(tape) == proof["validated_rows"]
            assert len(regular) == proof["regular_days"] and tape.loc[usable, "age_sec"].between(0, 60).all()
            snapshot.update(
                stocks=len(ids),
                stock_good=int((usable & tape.permno.isin(ids)).sum()),
                etf_good=int((usable & tape.permno.isin(funds.permno)).sum()),
                identity_failed=int((~tape.verified_map).sum()),
                master_only_used=int((usable & ~tape.strict_map).sum()),
                max_age_sec=tape.loc[usable, "age_sec"].max(),
            )
        snapshots.append(snapshot)
        for n in (50, 100):
            z, b, lots, meta = load_one(start, n)
            if z is not None:
                verify_history_and_draw(start, z, b, market, pool)
                if hasattr(z, "special_cash_proofs"):
                    verify_adjusted_panel(z)
                assert list(z.history_returns.index.strftime("%Y-%m-%d")) == hist
                assert list(z.history_returns.columns) == z.names + ["SPY", "QQQ"]
                assert z.stock_close.shape == (11, n) and z.option_bid.shape == (11, n)
                assert meta["stock_1545_usable"] + meta["etf_1545_usable"] == int(
                    tape.loc[tape.permno.isin(z.names + funds.permno.tolist()), "mid"].count()
                )
            books.append(meta)
    return pd.DataFrame(books), pd.DataFrame(snapshots)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--progress", action="store_true")
    parser.add_argument(
        "--fetch", action="store_true", help="Collect and sign the registered source dates only"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument(
        "--fetch-closes", action="store_true", help="Collect closing evidence after the regular source run"
    )
    parser.add_argument("--start", choices=REGISTERED, help="Limit collection to one registered start")
    parser.add_argument("--offline", action="store_true", help="Reject any network request")
    args = parser.parse_args()
    dates = (args.start,) if args.start else planned_starts()
    if args.fetch:
        with ThreadPoolExecutor(args.workers) as pool:
            for _ in pool.map(collect_date, dates):
                pass
    if args.fetch or args.fetch_closes:
        for start in dates:
            collect_closes(start)
    from contextlib import nullcontext

    with (
        patch("us_option_pilot.connect", side_effect=RuntimeError("uncached source request"))
        if args.offline
        else nullcontext()
    ):
        books, tapes = audit(only_ready=args.progress or args.start is not None)
    print(f"{len(tapes)}/12 signatures; {len(books)}/24 signed book statuses")
    if len(books):
        print(books.groupby(["names", "status"]).size().to_string())
