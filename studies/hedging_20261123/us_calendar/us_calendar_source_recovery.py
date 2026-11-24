"""Certify 2025 crossed closing stock quotes and retain the original fixed books and clock."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from provider_audit import OUT
from split_policy import HERE
from us_band import decide
from us_bands.us_band_close_2021 import repair_quotes
from us_fixed_book import endpoint_valuations
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import load, sized
from us_option_pilot import source_connection
from us_tail_fee import StockExecutionMarket

PRIVATE = OUT / "us_calendar_source_recovery"
DATES = {
    "2025-02-18": [100],
    "2025-03-04": [100],
    "2025-03-18": [100],
    "2025-05-29": [50, 100],
    "2025-06-27": [50, 100],
}


def source_book(start, n):
    if n not in DATES.get(start, []):
        raise ValueError("Not in the preregistered closing-quote supplement")
    root = CACHE / "2025" / start
    checked = json.loads((root / "preclose_checked.json").read_text())
    snap = json.loads((root / "preclose.json").read_text())
    assert (
        checked["source_sha256"]
        == snap["sha256"]
        == sha256((root / "preclose.csv").read_bytes()).hexdigest()
    )
    assert checked["validated_rows"] == snap["rows"]
    z, b = load(start, n, "preclose")
    assert (
        z.market_status == "stock_quote_activity"
        and z.preclose_ready
        and z.etf_preclose_ready
    )
    np.testing.assert_allclose(z.stock_close, z.om_stock_close, atol=0.01000001, rtol=0)
    _, lots, status = next(x for x in sized(z, b) if x[0] == "oi_10pct")
    assert (
        status == "formed"
        and (lots >= 1).all()
        and (lots <= np.floor(b.prior_oi.to_numpy() * 0.1)).all()
    )
    clocks = pd.read_csv(root / "preclose.csv").set_index(["date", "permno"])
    original = z.signal_preclose.copy()
    proofs = repair_quotes(z, b, root=PRIVATE / "close")
    assert len(proofs) == 1
    rows = []
    for p in proofs:
        day = pd.Timestamp(p["date"])
        assert z.regular_session.loc[day]
        name = z.tickers[z.tickers.eq(p["ticker"])].index.item()
        q = clocks.loc[(day.date().isoformat(), name)]
        assert pd.notna(q.mid) == pd.notna(z.stock_preclose_mid.at[day, name])
        rows.append(
            {k: v for k, v in p.items() if k not in ("bid", "ask", "permno")}
            | dict(
                cutoff_valid=bool(pd.notna(q.mid)),
                cutoff_mapping=bool(q.verified_map),
                cutoff_age_sec=q.age_sec,
                cutoff_prior_greek_update=bool(z.preclose_used.at[day, name]),
            )
        )
    pd.testing.assert_frame_equal(z.signal_preclose, original)
    good = all(r["use"] != "unresolved" for r in rows)
    z.block_unknown_capacity = True
    meta = dict(
        start=start,
        names=n,
        terminal=z.dates[-1].date().isoformat(),
        status="complete" if good else "unresolved",
        original_status=z.market_status,
        opening_contracts=int(lots.sum()),
        source_sha256=snap["sha256"],
    )
    return z if good else None, lots, meta, rows


def obtain(start):
    with source_connection():
        for n in DATES[start]:
            _, _, meta, checks = source_book(start, n)
            print(
                meta["start"],
                n,
                meta["status"],
                [(r["ticker"], r["use"], r["cutoff_valid"]) for r in checks],
                flush=True,
            )


class CutoffMarket(StockExecutionMarket):
    def context(self, k, clock):
        spot, target, limit, half, live = super().context(k, clock)
        if live:
            limit = limit.copy()
            limit[: self.n] = np.where(
                np.isfinite(self.preclose[k, : self.n]), limit[: self.n], 0
            )
        return spot, target, limit, half, live


def accounts(z, lots, *, cutoff_gate=False):
    m = (CutoffMarket if cutoff_gate else StockExecutionMarket)(z, lots)
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets={"daily": 0, "band02": 0},
        session_rules={"band02": partial(decide, width=0.02)},
    )
    w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
    shift = endpoint_valuations(m, w).query("convention=='both_ask'").common_shift_bp
    assert shift.nunique() == 1
    w["both_ask_shift_bp"] = shift.iloc[0]
    assert not w.etf_tickets.any()
    np.testing.assert_allclose(
        w.net_gain_bp, w.gross_holding_gain_bp + w.cost_saved_bp, atol=5e-8
    )
    by = {(k, method): q for k, method, q in trace}
    return w, j, by, m


def all_books():
    coverage, receipts, windows = [], [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=RuntimeError("signed offline source required"),
    ):
        for start, ns in DATES.items():
            for n in ns:
                z, lots, meta, checks = source_book(start, n)
                coverage.append(meta)
                receipts.extend(checks)
                if z is None:
                    continue
                for scenario in (
                    ["original_decision", "no_send_missing_cutoff"]
                    if start in list(DATES)[:2]
                    else ["original_decision"]
                ):
                    gate = scenario == "no_send_missing_cutoff"
                    w, j, by, m = accounts(z, lots, cutoff_gate=gate)
                    check = checks[0]
                    day = z.dates.get_loc(check["date"])
                    idx = z.names.index(
                        z.tickers[z.tickers.eq(check["ticker"])].index.item()
                    )
                    for s in w.itertuples():
                        held = np.floor(100 * lots * m.signals["prior"][0] + 0.5)
                        missed = unfiltered = 0
                        for k in range(1, 11):
                            info = StockExecutionMarket.context(m, k, "preclose")
                            _, target, limit, _, live = info
                            signal = m.signals["preclose" if live else "prior"][k]
                            unmasked = np.clip(target - held, -limit[:n], limit[:n])
                            if s.method == "band02" and k < 10:
                                hit = (signal > held / (100 * lots) + 0.02) | (
                                    signal < held / (100 * lots) - 0.02
                                )
                                unmasked = np.where(hit, unmasked, 0.0)
                            drops = (
                                ~np.isfinite(m.preclose[k, :n])
                                if live
                                else np.zeros(n, bool)
                            )
                            missed += int(drops.sum())
                            unfiltered += int(np.count_nonzero(unmasked[drops]))
                            requested = (
                                np.where(drops, 0, unmasked) if gate else unmasked
                            )
                            np.testing.assert_array_equal(
                                requested, by[k, s.method][:n]
                            )
                            held += requested * m.tradeable[k, :n]
                        row = {
                            key: getattr(s, key)
                            for key in (
                                "method",
                                "nominal_usd",
                                "daily_pnl_bp",
                                "alt_pnl_bp",
                                "net_gain_bp",
                                "cost_saved_bp",
                                "gross_holding_gain_bp",
                                "both_ask_shift_bp",
                                "tickets",
                                "rejected",
                                "equity_spread_bp",
                                "slippage_bp",
                                "impact_bp",
                                "funding_bp",
                                "commission_bp",
                                "end_remaining_shares",
                            )
                        }
                        row.update(
                            scenario=scenario,
                            requested_impacted=int(by[day, s.method][idx]),
                            impacted_fill=int(
                                by[day, s.method][idx] * m.tradeable[day, idx]
                            ),
                            missing_cutoff_cells=missed,
                            actionable_missing_on_own_path=unfiltered,
                        )
                        windows.append(meta | row)
    for tag, rows in [
        ("coverage", coverage),
        ("close_checks", receipts),
        ("windows", windows),
    ]:
        pd.DataFrame(rows).to_csv(
            HERE / f"us_calendar_source_{tag}.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("task", choices=[*DATES, "replay"])
    task = ap.parse_args().task
    all_books() if task == "replay" else obtain(task)
