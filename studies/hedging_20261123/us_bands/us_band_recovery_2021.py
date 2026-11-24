"""Revalue the same listed contracts after independently verified close/contract corrections."""

from functools import partial

import numpy as np
import pandas as pd

from delta_bands import DATA
from split_policy import HERE
from us_band import WIDTHS, decide
from us_bands.us_band_close_2021 import repair_quotes
from us_bands.us_band_qualification import verify_marks
from us_bands.us_guard_study import risks
from us_portfolios.us_industry_impact import price_orders
from us_joint_hedge import BP, Market
from us_joint_run import replay
from us_market_data.us_long_validation import load, sized

PREFIX = "us_band_recovery_2021_"
METHODS = ("daily", "alternate", *WIDTHS)
SCOPES = ("original", "close_repaired", "verified")


def sample(frame, scope):
    if scope == "original":
        return frame[frame.source_stage.eq("original")]
    if scope == "close_repaired":
        return frame[frame.source_stage.isin(["original", "close"])]
    if scope == "verified":
        return frame
    raise ValueError(scope)


def run():
    coverage = pd.read_csv(HERE / "us_long_2021_preclose_coverage.csv")
    published = pd.read_csv(DATA / "us_band_2021_windows.csv.gz").query(
        "method in @METHODS"
    )
    key = ["start", "names", "method"]
    published = published.set_index(key).sort_index()
    windows, impacts, quotes, cases = [], [], [], []
    for row in coverage.itertuples():
        z, b = load(row.start, row.names, "preclose")
        flags = set(z.market_status.split("|")) - {"complete"}
        case = dict(
            start=row.start,
            names=row.names,
            original_status=row.status,
            terminal=row.terminal,
        )
        assert (
            z.preclose_ready and z.etf_preclose_ready and z.market_status == row.status
        )
        np.testing.assert_allclose(
            z.stock_close, z.om_stock_close, atol=0.01000001, rtol=0
        )
        source = "original"
        if any("quote_activity" in s for s in flags):
            proofs = repair_quotes(z, b)
            if not proofs or any(p["use"] == "unresolved" for p in proofs):
                cases.append(
                    case
                    | dict(source_stage="unresolved", reason="unverified_equity_quote")
                )
                continue
            flags -= {"stock_quote_activity", "etf_quote_activity"}
            source = "close"
        if flags:
            assert flags <= {"stock_factor_change", "contract_or_row"}
            from us_bands.us_band_contract_2021 import repair_contract

            z = repair_contract(z, b)
            if z.contract_recovery != "verified_standard_adjustment":
                cases.append(
                    case
                    | dict(source_stage="unresolved", reason="contract_or_cash_terms")
                )
                continue
            source = "contract"
        cases.append(case | dict(source_stage=source, reason="verified"))
        amounts = next(v for name, v, _ in sized(z, b) if name == "oi_10pct")
        z.block_unknown_capacity = not z.history_complete
        m = Market(z, amounts, existing_mark=True)
        w, journal, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=not m.has_history,
            method_budgets=dict.fromkeys(METHODS, 0),
            session_rules={
                name: partial(decide, width=width) for name, width in WIDTHS.items()
            },
        )
        w = w.merge(risks(m, journal, trace), on="method", validate="one_to_one")
        meta = dict(
            year=2021,
            start=row.start,
            names=row.names,
            size_rule="oi_10pct",
            adv_band="high",
            cap_band="large",
        )
        details = dict(
            **meta,
            terminal=row.terminal,
            source_stage=source,
            fallback=not m.has_history,
        )
        w = w.assign(**details)
        assert w.etf_tickets.eq(0).all()
        if source == "original":
            a = w.set_index(key).sort_index()
            cols = [
                "alt_pnl_bp",
                "daily_pnl_bp",
                "net_gain_bp",
                "cost_saved_bp",
                "daily_tickets",
                "tickets",
                "market_up_iv_up",
            ]
            np.testing.assert_allclose(
                a[cols], published.loc[a.index, cols], rtol=0, atol=2e-8
            )
        orders = {(k, method): q for k, method, q in trace}
        impacts.append(price_orders(m, z, w, orders).assign(**details))
        windows.append(w)
        ids = z.optionid.reindex(z.names).to_numpy()
        half = (
            50
            * m.contracts[-1]
            * (m.option_ask[-1] - m.option_bid[-1])
            * BP
            / m.net_notional
        )
        assert len(set(ids)) == row.names and np.isfinite(half).all() and min(half) >= 0
        quotes.append((meta, row.terminal, pd.Series(half, index=ids)))
    all_windows = pd.concat(windows, ignore_index=True)
    cov = pd.DataFrame(cases)
    assert len(cov) == 50 and not cov.duplicated(["start", "names"]).any()
    assert len(sample(all_windows, "original")) == len(published)
    assert (
        not all_windows.duplicated(key).any()
        and len(all_windows) == len(METHODS) * cov.reason.eq("verified").sum()
    )
    for tag, frame in (
        ("windows", all_windows),
        ("impact", pd.concat(impacts, ignore_index=True)),
    ):
        frame.to_csv(
            DATA / f"{PREFIX}{tag}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    cov.to_csv(DATA / f"{PREFIX}coverage.csv", index=False)
    mark_rows = []
    for scope in SCOPES:
        included = sample(cov[cov.reason.eq("verified")], scope)
        valid = set(zip(included.start, included.names))
        subset = [
            entry for entry in quotes if (entry[0]["start"], entry[0]["names"]) in valid
        ]
        mark_rows.append(verify_marks(subset).assign(scope=scope))
    # GE1 retains a 100-dollar quoted-premium multiplier. Its unknown stock
    # cash-in-lieu does not obscure the common terminal bid/ask interval.
    missing = cov[cov.source_stage.eq("unresolved")]
    assert list(zip(missing.start, missing.names)) == [("2021-07-26", 100)]
    ge, listing = load("2021-07-26", 100, "preclose")
    amounts = next(v for name, v, _ in sized(ge, listing) if name == "oi_10pct")
    notional = 100 * (amounts @ ge.stock_mid.iloc[0])
    half = (
        50 * amounts * (ge.option_ask.iloc[-1] - ge.option_bid.iloc[-1]) * BP / notional
    )
    meta = dict(
        year=2021,
        start=ge.start,
        names=100,
        size_rule="oi_10pct",
        adv_band="high",
        cap_band="large",
    )
    entry = (
        meta,
        str(ge.dates[-1].date()),
        pd.Series(half.to_numpy(), index=ge.optionid.to_numpy()),
    )
    mark_rows.append(verify_marks([*quotes, entry]).assign(scope="all_scheduled"))
    pd.concat(mark_rows, ignore_index=True).to_csv(
        DATA / f"{PREFIX}quotes.csv", index=False
    )
    print(cov.groupby(["names", "source_stage"]).size().to_string())


if __name__ == "__main__":
    run()
