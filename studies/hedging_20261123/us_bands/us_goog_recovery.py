"""Identify paired P&L and bound absolute tail loss when both books retain the same unpaid claim."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_band import decide
from us_bands.us_band_confirm import METHODS, YEARS
from us_joint_run import Account, replay
from us_tail_fee import TicketMarket

COORDINATES = ("original_stock", "occ_basket", "occ_chain")


def score():
    from us_bands.us_complex_delivery_source import load_goog

    rows = []
    for coordinate in COORDINATES:
        with patch(
            "us_option_pilot.connect",
            side_effect=AssertionError("use audited local contracts"),
        ):
            z, lots, r = load_goog(coordinate)
        assert not r["other_issue_counts"] and r["option_mark_ok"].all()
        j = r["column"]
        z.block_unknown_capacity = True
        m = TicketMarket(z, lots)
        assert m.dates[-1] < r["pay"] and not any(
            i == j for i, _, _ in m.events.get(r["ex"], [])
        )
        w, _, orders = replay(
            m,
            "preclose",
            debug=True,
            fallback=True,
            method_budgets=dict.fromkeys(METHODS, 0),
            session_rules={"band02": partial(decide, width=0.02)},
        )
        for name in METHODS:
            held = Account(m).held[j]
            for k, key, q in orders:
                if key != name:
                    continue
                if m.dates[k] == r["ex"]:
                    assert held == 157
                held += q[j] * m.tradeable[k, j]
        alt = w.set_index("method").loc["band02"]
        rows.append(
            dict(
                coordinate=coordinate,
                signal=r["start"],
                year=2015,
                nominal_usd=m.net_notional,
                common_equivalent_shares=float(r["common_stock_cil_share_equivalent"]),
                common_terminal_value_usd=np.nan,
                daily_loss_ex_claim_bp=-alt.daily_pnl_bp,
                alt_loss_ex_claim_bp=-alt.alt_pnl_bp,
                net_gain_bp=alt.net_gain_bp,
                cost_saved_bp=alt.cost_saved_bp,
                holding_gain_bp=alt.gross_holding_gain_bp,
                daily_fills=alt.daily_tickets,
                alt_fills=alt.tickets,
                source_sha256=r["source_sha256"],
            )
        )
    pd.DataFrame(rows).to_csv(
        DATA / "us_goog_recovery_window.csv", index=False, float_format="%.14g"
    )


def sharp(other, zero):
    """Return extreme ES and ES differences across all common nonnegative claim values in bp."""
    breaks = np.maximum(0, zero[:, None] - other).ravel()
    levels = np.unique(np.r_[0, breaks, max(breaks) + 1])

    def scores(v):
        both = top_mean(np.column_stack((other, zero - v)))
        return np.r_[both, both[1] - both[0]]

    values = np.array([scores(x) for x in levels])
    midpoints = np.diff(levels) / 2 + levels[:-1]
    np.testing.assert_allclose(
        [scores(x) for x in midpoints],
        (values[1:] + values[:-1]) / 2,
        atol=1e-9,
        rtol=0,
    )
    np.testing.assert_allclose(
        scores(levels[-1] * 2 + 1), values[-1], atol=1e-9, rtol=0
    )
    return values.min(axis=0), values.max(axis=0)


def summarize():
    cal = pd.concat(
        [pd.read_csv(DATA / f"us_band_confirm_{y}_coverage.csv") for y in YEARS]
    ).rename(columns={"start": "signal"})
    fixed = (
        pd.concat(
            [pd.read_csv(DATA / f"us_band_confirm_{y}_windows.csv") for y in YEARS]
        )
        .query("method=='band02'")
        .rename(columns={"start": "signal"})
    )
    fixed = fixed.assign(
        daily_loss_bp=-fixed.daily_pnl_bp,
        alt_loss_bp=-fixed.alt_pnl_bp,
        holding_gain_bp=fixed.gross_holding_gain_bp,
    )
    cols = [
        "signal",
        "year",
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "holding_gain_bp",
        "cost_saved_bp",
    ]
    kmr = pd.read_csv(DATA / "us_kmr_recovery_window.csv").query(
        "convention=='economic_delta' and haircut==0"
    )
    fixed = pd.concat([fixed[cols], kmr[cols]], ignore_index=True)
    new = pd.read_csv(DATA / "us_goog_recovery_window.csv")
    results, bounds = [], []
    assert (
        len(fixed) == 70
        and fixed.signal.is_unique
        and new.common_terminal_value_usd.isna().all()
    )
    for row in new.itertuples():
        other = fixed[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T
        zero = np.array([row.daily_loss_ex_claim_bp, row.alt_loss_ex_claim_bp])
        lo, hi = sharp(other, zero)
        # A low sentinel is a rank marker for the benchmark alone. The new net gain is identified.
        sentinel = other.min() - abs(other.min()) - 1.0
        extra = dict(
            signal=row.signal,
            year=row.year,
            daily_loss_bp=sentinel,
            alt_loss_bp=zero[1],
            net_gain_bp=row.net_gain_bp,
            cost_saved_bp=row.cost_saved_bp,
            holding_gain_bp=row.holding_gain_bp,
        )
        w = pd.concat([fixed, pd.DataFrame([extra])], ignore_index=True).assign(
            names=50, method="band02"
        )
        assert w.signal.is_unique and len(w) == 71
        for block in (3, 6):
            guaranteed = 0
            for y, c in cal[cal.year.ne(row.year)].groupby("year"):
                actual = c.sort_values("signal").signal.isin(fixed.signal).to_numpy(int)
                size = len(actual)

                def fewest(length):
                    return min(
                        sum(actual[(i + j) % size] for j in range(length))
                        for i in range(size)
                    )

                guaranteed += size // block * fewest(block) + fewest(size % block)
            assert guaranteed >= 0.05 * len(cal)
            result = simultaneous(
                w,
                cal,
                block,
                group_columns=["names", "method"],
                require_joint_coverage=True,
                strata_column="year",
            )
            np.testing.assert_allclose(result.es_change_bp, hi[1] - lo[0], atol=1e-8)
            bounds.append(
                result.rename(
                    columns={"es_change_bp": "conservative_risk_bound_bp"}
                ).assign(
                    coordinate=row.coordinate,
                    guaranteed_valued_other_year_windows=guaranteed,
                )
            )
        results.append(
            dict(
                coordinate=row.coordinate,
                windows=len(w),
                mean_net_bp=w.net_gain_bp.mean(),
                mean_saved_bp=w.cost_saved_bp.mean(),
                mean_holding_bp=w.holding_gain_bp.mean(),
                daily_es_lower=lo[0],
                daily_es_upper=hi[0],
                alt_es_lower=lo[1],
                alt_es_upper=hi[1],
                es_change_lower=lo[2],
                es_change_upper=hi[2],
                conservative_risk_bound_bp=hi[1] - lo[0],
            )
        )
    for tag, frame in (
        ("summary", pd.DataFrame(results)),
        ("bounds", pd.concat(bounds)),
    ):
        frame.to_csv(
            DATA / f"us_goog_recovery_{tag}.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=["score", "summary"])
    if p.parse_args().action == "score":
        score()
    else:
        summarize()
