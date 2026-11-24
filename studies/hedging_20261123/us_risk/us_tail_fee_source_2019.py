"""Source/coverage only. Reads fixed 2019 OptionMetrics, CRSP and verified TAQ observations."""

from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_long_pool import CACHE, dates_for, source_limits, starts
from us_market_data.us_long_validation import EARLY_BY_YEAR, load, raw, sized
from us_risk.us_tail_fee_source_2019_close import (
    ROOT as CLOSE_ROOT,
    START as CROSS_START,
    apply as apply_close,
    checks as close_evidence,
)
from us_market_data.us_style_checks import source_csv, verify_sources

YEAR = 2019
BASE = CACHE / str(YEAR)
SPECIAL = {
    "2019-08-21": (
        "ORI",
        59396,
        129799780,
        22.50,
        1.00,
        0.20,
        "2019-08-28",
        "2019-09-05",
        "2019-09-16",
        45564,
    ),
    "2019-12-13": (
        "PCAR",
        60506,
        131356612,
        82.50,
        2.30,
        0.0,
        "2019-12-12",
        "2019-12-19",
        "2020-01-08",
        46150,
    ),
}
SOURCE_NOTES = {
    "2019-05-13": "VFC delivers an additional security; non-USD stock distribution",
    "2019-08-07": "2019-08-12 crossed stock closes; 100 also has BAH and ED closing-price disagreement",
    "2019-08-21": "ORI special distribution; separate dated contract adjustment",
    "2019-09-05": "TSS merger/delisting; nonstandard deliverable and missing original stock close",
    "2019-11-29": "STI merger/delisting; nonstandard deliverable and missing original stock close",
    "2019-12-13": "PCAR special distribution; separate dated contract adjustment",
}


def ready(start):
    """Return a verified manifest, or None while acquisition is still under way."""
    if start not in starts(YEAR):
        raise ValueError("Unknown 2019 opening date")
    base = BASE / start
    path = base / "preclose_checked.json"
    if not path.is_file():
        return None
    proof = json.loads(path.read_text())
    meta = json.loads((base / "preclose.json").read_text())
    assert (
        proof["source_sha256"] == meta["sha256"] == sha256((base / "preclose.csv").read_bytes()).hexdigest()
    )
    assert proof["validated_rows"] == meta["rows"] and proof["regular_days"] == meta["regular_days"]
    return proof


def strict_status(z):
    diff = (z.stock_close - z.om_stock_close).abs()
    flags = list(filter(lambda s: s != "complete", z.market_status.split("|")))
    if diff.count().sum() != z.requested * len(z.dates) or diff.gt(0.01000001).any().any():
        flags.append("underlying_close_not_verified")
    return "|".join(flags) or "complete"


def special_cash(z, listing):
    """Reconcile the two standard calls with a published special-dividend strike reduction."""
    ticker, i, optionid, strike, special, ordinary, ann, ex, pay, memo = SPECIAL[z.start]
    if i not in z.names:
        return False
    assert z.issue_counts["contract_or_row"] > 0 and z.market_status == "contract_or_row"
    assert z.optionid[i] == optionid and z.strike[i] == strike and z.tickers[i] == ticker
    _, _, op, _, _, _, _ = raw(z.start)
    series = op.loc[op.optionid.eq(optionid)].sort_values("date")
    dates = z.dates.strftime("%Y-%m-%d")
    assert list(series.date) == list(dates) and series.secid.eq(listing.at[i, "secid"]).all()
    assert series.exdate.eq(str(z.expiry[i].date())).all() and series.cp_flag.eq("C").all()
    assert series.contract_size.eq(100).all() and series.ss_flag.astype(int).eq(0).all()
    assert z.issue_counts["contract_or_row"] == sum(dates >= ex)
    proposed = np.where(dates >= ex, strike - special, strike)
    np.testing.assert_allclose(series.strike_price / 1000, proposed, rtol=0, atol=1e-10)
    exday = pd.Timestamp(ex)
    assert pd.Timestamp(ann) < exday and z.stock_div.at[exday, i] == special + ordinary
    events = z.distributions.loc[z.distributions.asset.eq(i) & z.distributions.ex_date.eq(exday)]
    assert events.dispaymenttype.eq("USD").all() and events.pay_date.eq(pd.Timestamp(pay)).all()
    assert events.loc[events.distype.eq("SD"), "amount"].tolist() == [special]
    assert events.loc[events.distype.eq("CD"), "amount"].sum() == ordinary and len(events) == 1 + int(
        ordinary > 0
    )
    z.strike_path = pd.DataFrame(
        np.broadcast_to(z.strike.to_numpy(), (len(dates), z.requested)).copy(), index=z.dates, columns=z.names
    )
    z.strike_path[i] = proposed
    # Only the special cash lowers the strike. Ordinary dividends stay in the original proxy coordinates.
    prev = z.dates[z.dates.get_loc(exday) - 1]
    if z.preclose_used.at[exday, i]:
        change = z.stock_preclose_mid.at[exday, i] - (z.stock_close.at[prev, i] - special)
        z.signal_preclose.at[exday, i] = np.clip(z.delta.at[prev, i] + z.gamma.at[prev, i] * change, 0.0, 1.0)
    z.special_cash_proof = dict(
        ticker=ticker,
        optionid=optionid,
        occ_memo=memo,
        notice_date=ann,
        effective=ex,
        payment_date=pay,
        strike_change=-special,
    )
    z.issue_counts["contract_or_row"] = 0
    z.market_status = "complete"
    z.status = "complete" if z.history_complete else "history_incomplete"
    return True


def load_book(start, n, supplemental=False):
    """(panel, original listing, lots, status), after source signature; retained missing books have status.

    With supplemental=True, documented standard special-distribution strikes (and their effective-day
    signal) are permitted, without changing the strict WRDS panels, the group or original lots.
    """
    if n not in (50, 100):
        raise ValueError("Use registered 50 or 100")
    if ready(start) is None:
        raise FileNotFoundError(f"2019 decision-time tape not yet signed: {start}")
    z, b = load(start, n, "preclose")
    if z is None:
        return None, None, None, "insufficient_issuers"
    status = strict_status(z)
    if supplemental and status == "contract_or_row" and start in SPECIAL:
        assert special_cash(z, b)
        status = strict_status(z)
    if supplemental and start == CROSS_START:
        if not (CLOSE_ROOT / "last_clock_states.json").is_file():
            raise FileNotFoundError("Independent 16:00 source not yet available for 2019-08-12")
        z.close_source_proof = apply_close(z, close_evidence())
        status = strict_status(z)
    _, lots, size = next(r for r in sized(z, b) if r[0] == "oi_10pct")
    assert list(b.index) == z.names and z.preclose_ready and z.etf_preclose_ready
    if lots is not None:
        assert np.all((lots >= 1) & (lots <= np.floor(0.1 * b.prior_oi.to_numpy())))
    z.block_unknown_capacity = not z.history_complete
    return z, b, lots, (status if size == "formed" else status + "|" + size)


def verify_initial_oi(start, b, expected, base=BASE):
    prev = source_csv(base / start, "prior_oi").set_index("optionid").loc[b.optionid]
    assert prev.date.eq(expected).all() and prev.index.is_unique
    for key in ("secid", "exdate", "strike_price"):
        np.testing.assert_array_equal(prev[key].to_numpy(), b[key].to_numpy())
    assert (
        prev.cp_flag.eq("C").all()
        and prev.ss_flag.astype(int).eq(0).all()
        and prev.contract_size.eq(100).all()
    )
    np.testing.assert_array_equal(prev.open_interest.to_numpy(), b.prior_oi.to_numpy())
    meta = json.loads((base / start / "prior_oi.json").read_text())
    assert "optionm_all.opprcd" + expected[:4] in meta["sql"]


def verify_clock(z):
    close = z.stock_close.to_numpy()
    live = z.stock_preclose_mid.to_numpy()
    delta = z.delta.to_numpy()
    gamma = z.gamma.to_numpy()
    valid = np.isfinite(delta) & (delta >= 0) & (delta <= 1)
    previous = delta[0].copy()
    assert valid[0].all()
    np.testing.assert_allclose(z.signal_lag.iloc[0], previous)
    np.testing.assert_allclose(z.signal_preclose.iloc[0], previous)
    for k in range(1, len(close)):
        previous = np.where(valid[k - 1], delta[k - 1], previous)
        use = (
            valid[k - 1]
            & np.isfinite(live[k])
            & np.isfinite(close[k - 1])
            & (close[k - 1] > 0)
            & np.isfinite(gamma[k - 1])
            & (gamma[k - 1] >= 0)
        )
        if not z.regular_session.iloc[k]:
            assert not np.isfinite(live[k]).any() and not use.any()
        expected = previous.copy()
        expected[use] = np.clip(
            delta[k - 1, use] + gamma[k - 1, use] * (live[k, use] - close[k - 1, use]), 0, 1
        )
        np.testing.assert_equal(use, z.preclose_used.iloc[k].to_numpy())
        np.testing.assert_allclose(previous, z.signal_lag.iloc[k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(expected, z.signal_preclose.iloc[k], rtol=0, atol=1e-12)


def audit(only_ready=False):
    prior = pd.read_csv(HERE / "us_long_2019_prior_coverage.csv").set_index(["start", "names"])
    capacities = (
        pd.read_csv(HERE / "us_long_2019_capacity.csv")
        .query("size_rule=='oi_10pct'")
        .set_index(["start", "names"])
    )
    first, last = source_limits(YEAR)
    cases = []
    snapshots = []
    for start in starts(YEAR):
        days, hist = dates_for(start)
        assert first <= start and days[-1] <= last
        proof = ready(start)
        if proof is None:
            if only_ready:
                continue
            raise FileNotFoundError(start)
        tape = read_snapshot(start, BASE)
        p, draw, _, _, funds, market, _ = raw(start)
        ids = draw[100] if draw[100] is not None else draw[50]
        regular = [d for d in days[1:] if d not in EARLY_BY_YEAR[YEAR]]
        assert proof["regular_days"] == len(regular) and tape.mid.count() == proof["valid_quotes"]
        grid = pd.MultiIndex.from_product(
            [regular, list(ids) + funds.permno.to_list()], names=["date", "permno"]
        )
        assert tape.set_index(["date", "permno"]).index.sort_values().equals(grid.sort_values())
        verify_sources(start, tape, BASE, (funds, market))
        good = tape.mid.notna()
        assert tape.loc[good, "age_sec"].between(0, 60).all()
        snap = dict(
            start=start,
            terminal=days[-1],
            prior_oi_date=hist[-2],
            history_start=hist[0],
            regular_days=len(regular),
            half_days="|".join(d for d in days[1:] if d not in regular),
            fixed_stock_names=len(ids),
            unique_rows=len(tape),
            usable=int(good.sum()),
            stocks_usable=int((good & tape.permno.isin(ids)).sum()),
            funds_usable=int((good & tape.permno.isin(funds.permno)).sum()),
            identity_failed=int((~tape.verified_map).sum()),
            usable_master_only=int((good & ~tape.strict_map).sum()),
            max_age_sec=tape.loc[good, "age_sec"].max(),
            source_sha256=proof["source_sha256"],
        )
        snapshots.append(snap)
        for n in (50, 100):
            old = prior.loc[start, n]
            cap = capacities.loc[start, n]
            z, b, lots, status = load_book(start, n)
            record = dict(
                start=start,
                terminal=days[-1],
                names=n,
                prior_oi_date=hist[-2],
                source_ready=True,
                regular_days=len(regular),
                half_days=len(days) - 1 - len(regular),
                strict_status=status,
            )
            if z is None:
                assert status == old.status == cap.status
                cases.append(
                    record | dict(supplemental_status=status, reason="predefined bucket issuer count")
                )
                continue
            assert status == old.status and cap.status == "formed"
            verify_clock(z)
            verify_initial_oi(start, b, hist[-2])
            np.testing.assert_allclose(lots @ (100 * z.stock_mid.iloc[0]), cap.nominal_usd, rtol=0, atol=1e-6)
            assert z.history_complete == old.full_history
            dayslive = z.dates[1:][z.regular_session.iloc[1:]]
            allstock = z.stock_preclose_mid.loc[dayslive]
            greeks = z.preclose_used.loc[dayslive]
            complete = (z.stock_close - z.om_stock_close).abs() <= 0.01000001
            status2 = status
            special = False
            if status == "contract_or_row" and start in SPECIAL:
                original_signal = z.signal_preclose.copy()
                special = special_cash(z, b)
                assert special
                _, issuer, _, _, reduced_by, _, _, effective, _, _ = SPECIAL[start]
                event_day = pd.Timestamp(effective)
                previous_day = z.dates[z.dates.get_loc(event_day) - 1]
                old_row = original_signal.at[event_day, issuer]
                if z.preclose_used.at[event_day, issuer]:
                    relative_move = (
                        z.stock_preclose_mid.at[event_day, issuer] - z.stock_close.at[previous_day, issuer]
                    )
                    revised = np.clip(
                        z.delta.at[previous_day, issuer]
                        + z.gamma.at[previous_day, issuer] * (relative_move + reduced_by),
                        0.0,
                        1.0,
                    )
                    np.testing.assert_allclose(
                        z.signal_preclose.at[event_day, issuer], revised, atol=1e-12, rtol=0
                    )
                else:
                    assert z.signal_preclose.at[event_day, issuer] == old_row
                original_signal.at[event_day, issuer] = z.signal_preclose.at[event_day, issuer]
                pd.testing.assert_frame_equal(z.signal_preclose, original_signal)
                status2 = strict_status(z)
            close_counts = {}
            if start == CROSS_START:
                if (CLOSE_ROOT / "last_clock_states.json").is_file():
                    rows = apply_close(z, close_evidence())
                    close_counts = dict(
                        crossed_quotes=len(rows),
                        close_quote_replaced=int(rows.usable.sum()),
                        crossed_orders_blocked=int(rows.blocked_with_mark.sum()),
                        unresolved_close_states=int(rows.unresolved.sum()),
                    )
                    status2 = strict_status(z)
                elif only_ready:
                    status2 = "pending_1600_source_check"
                else:
                    raise FileNotFoundError("Missing independent 2019-08-12 closing checks")
            note = SOURCE_NOTES.get(start, "") if status != "complete" else ""
            records_used = tape[tape.permno.isin(z.names + list(z.etf_permno))]
            np.testing.assert_equal(
                int(records_used.mid.notna().sum()),
                int(allstock.count().sum() + z.etf_preclose_mid.loc[dayslive].count().sum()),
            )
            cases.append(
                record
                | dict(
                    supplemental_status=status2,
                    reason=note,
                    corporate_action_adjusted=special,
                    history_complete=z.history_complete,
                    short_history_names=len(z.history_short_names),
                    minimum_history_days=z.history_counts.min(),
                    nominal_usd=cap.nominal_usd,
                    contracts=int(sum(lots)),
                    eligible_stock_cells=allstock.size,
                    stock_1545_usable=int(allstock.count().sum()),
                    stock_linear_updates=int(greeks.sum().sum()),
                    regular_lag_fallback=int(allstock.size - greeks.sum().sum()),
                    halfday_prior_stock_cells=(len(days) - 1 - len(regular)) * n,
                    eligible_etf_cells=2 * len(regular),
                    etf_1545_usable=int(z.etf_preclose_mid.loc[dayslive].count().sum()),
                    source_close_expected=int(complete.size),
                    source_close_comparisons=int((z.stock_close - z.om_stock_close).notna().sum().sum()),
                    source_close_matched=int(complete.sum().sum()),
                    **close_counts,
                )
            )
    out = pd.DataFrame(cases)
    if not only_ready:
        assert len(snapshots) == 25 and len(out) == 50
        out.to_csv(HERE / "us_tail_fee_source_2019_coverage.csv", index=False)
        pd.DataFrame(snapshots).to_csv(HERE / "us_tail_fee_source_2019_snapshots.csv", index=False)
    return out, pd.DataFrame(snapshots)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--progress", action="store_true", help="Print signed snapshots without writing final tables"
    )
    args = parser.parse_args()
    frame, snaps = audit(only_ready=args.progress)
    if len(frame):
        print(frame.groupby(["names", "strict_status", "supplemental_status"]).size().to_string(), flush=True)
    print("signed", len(snaps), "of", len(starts(YEAR)), flush=True)
