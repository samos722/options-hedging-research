"""Verify the user-book CLI against the registered replay and independently reconstructed cash."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from us_fixed_book import export, read_bundle, reset_market, simulate
from us_fixed_book_checks import historical, independent, write_example


def custom(root):
    book = root / "custom"
    write_example(book)
    cfg = json.loads((book / "book.json").read_text())
    cfg.update(
        max_adv_fraction=0.00015, impact_coefficient=0.42, joint_es_allowance_bp=3
    )
    (book / "book.json").write_text(json.dumps(cfg))
    m, z, _, config, _ = read_bundle(book)
    r = reset_market(m, z, config)
    assert r.eta == 0.42 and r.opening == m.opening and r.max_adv_fraction == 0.00015
    sc = r.scenario(1, r.context(1, "preclose"))
    np.testing.assert_array_equal(
        sc.recourse.limit, np.floor(0.00015 * r.adv[0] / sc.p2)
    )
    result, meta = simulate(book, reset_depths=True)
    independent(book, result)
    assert meta["booked_cash_rows"] == meta["dated_cash_rows"] == 1
    assert result["summary"].set_index("method").at["reset_custom", "allowance_bp"] == 3
    assert result["orders"].impact_usd.sum() > 0
    assert (
        result["orders"].requested_shares.abs() <= result["orders"].capacity_shares
    ).all()
    net = export(book, root / "out", reset_depths=True)
    np.testing.assert_allclose(net.net_gain_bp, result["summary"].net_gain_bp)
    print(
        "Verified custom opening shares, cash, known dividends, fees, debt, two-session capacity and complete order export."
    )


def licensed(root):
    from delta_bands import DATA
    from us_reset_data import panels, distribution_source, schedule

    items = list(panels("2021"))
    by_issuer = distribution_source("2021", items)
    reported = pd.read_csv(DATA / "us_reset_2021_windows.csv.gz")
    for start, n in (("2021-01-04", 100), ("2021-03-17", 50)):
        book = root / (start + str(n))
        historical(book, start, n)
        _, z, _ = next(
            item
            for item in items
            if str(item[0]["start"]) == start and item[0]["names"] == n
        )
        sched, _, _ = schedule(z, by_issuer)
        pnlids = [*z.names, *z.funds]
        lookup = {
            (
                str(pnlids[i]),
                str(ex.date()),
                str(due.date()),
                round(rate, 7),
            ): ann.date()
            for ex, rows in sched.items()
            for ann, i, due, rate in rows
        }
        cash = pd.read_csv(book / "dividends.csv", dtype={"asset": str})
        cash["declared_date"] = [
            lookup.get((r.asset, r.ex_date, r.pay_date, round(r.amount, 7)))
            for r in cash.itertuples()
        ]
        cash.to_csv(book / "dividends.csv", index=False)
        tables, _ = simulate(book, reset_depths=True)
        independent(book, tables)
        base = (
            reported.query("start==@start and names==@n")
            .set_index("method")
            .sort_index()
        )
        got = tables["summary"].set_index("method").sort_index()
        assert got.index.equals(base.index)
        for col in (
            "daily_pnl_bp",
            "alt_pnl_bp",
            "cost_saved_bp",
            "impact_bp",
            "funding_bp",
            "tickets",
            "rejected",
            "etf_tickets",
        ):
            np.testing.assert_allclose(got[col], base[col], rtol=0, atol=5e-8)
        print("Reconciled nine registered integer strategies", start, n)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        custom(Path(tmp))
        if "--licensed" in sys.argv:
            licensed(Path(tmp))
