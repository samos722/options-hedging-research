"""Offline identity of the three pre-existing reference accounts; publish only verification."""

import numpy as np
import pandas as pd
from delta_bands import DATA
from us_portfolios.us_persistent_source_2017 import stream
from us_portfolios.us_persistent_etf import book as existing
from us_portfolios.us_fund_tail_study import book as gated

FIELDS = (
    "nominal_usd",
    "alt_pnl_bp",
    "net_gain_bp",
    "gross_holding_gain_bp",
    "cost_saved_bp",
    "commission_bp",
    "equity_spread_bp",
    "slippage_bp",
    "impact_bp",
    "funding_bp",
    "option_spread_bp",
    "both_ask_shift_bp",
)
COUNTS = ("tickets", "rejected", "etf_tickets", "etf_days", "end_remaining_shares")


def check():
    results = []
    for start, n, z, qty, meta in stream(supplemental=True):
        assert meta["status"] == "complete"
        old = existing(z, qty, stock_rules={"band02": 0.02}).set_index("method")
        new, _ = gated(z, qty)
        new = new.set_index("method").loc[old.index]
        assert set(old.index) == {"daily", "band02", "band02_spy"}
        np.testing.assert_array_equal(new[list(COUNTS)], old[list(COUNTS)])
        diff = abs(new[list(FIELDS)] - old[list(FIELDS)])
        assert diff.notna().all().all()
        np.testing.assert_allclose(diff, 0.0, rtol=0.0, atol=1e-8)
        results.append(
            dict(
                start=start,
                names=n,
                compared_accounts=len(old),
                account_fields=len(FIELDS),
                count_fields=len(COUNTS),
                max_absolute_numeric_difference=diff.to_numpy().max(),
                exact_count_fields=True,
            )
        )
    pd.DataFrame(results).to_csv(
        DATA / "us_persistent_source_2017_controls.csv", index=False
    )
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    check()
