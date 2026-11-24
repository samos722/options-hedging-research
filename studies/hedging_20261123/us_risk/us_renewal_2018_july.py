"""Replay only the preregistered July 2018 FIZZ no-order and 90-second branches."""

from copy import copy
from unittest.mock import patch

import numpy as np
import pandas as pd
from delta_bands import DATA
from us_market_data.us_preclose import build_signals
from us_joint_run import replay
from us_risk.us_renewal import book
from us_tail_fee import StockExecutionMarket
from us_risk.us_renewal_2018_source import file_receipts, source_book
from us_risk.us_renewal_2018_july_source import START, DATE, NAME, verified_quote
from us_risk.us_renewal_2018_score import crosscheck

METHODS = ("daily", "band02", "renew_four")
COST = [
    "commission_bp",
    "equity_spread_bp",
    "impact_bp",
    "slippage_bp",
    "funding_bp",
    "option_spread_bp",
]


class NoFIZZOrder(StockExecutionMarket):
    def context(self, k, clock):
        spot, target, limit, half, live = super().context(k, clock)
        if self.dates[k] == pd.Timestamp(DATE):
            assert live
            limit = limit.copy()
            limit[self.assets.index(NAME)] = 0
        return spot, target, limit, half, live


def relaxed(z, mid):
    z90 = copy(z)
    z90.stock_preclose_mid = z.stock_preclose_mid.copy()
    z90.stock_preclose_mid.at[DATE, NAME] = mid
    _, z90.signal_preclose, z90.preclose_used, _ = build_signals(
        z.delta,
        z.gamma,
        z.stock_close,
        z90.stock_preclose_mid,
        z90.stock_preclose_mid.notna(),
    )
    z90.signal_preclose.iloc[0] = z.delta.iloc[0]
    changed = z90.preclose_used.ne(z.preclose_used)
    assert changed.to_numpy().sum() == 1 and changed.at[DATE, NAME]
    assert z90.signal_preclose.mask(changed).equals(z.signal_preclose.mask(changed))
    prior = z.dates[z.dates.get_loc(DATE) - 1]
    expected = np.clip(
        z.delta.at[prior, NAME]
        + z.gamma.at[prior, NAME] * (mid - z.stock_close.at[prior, NAME]),
        0,
        1,
    )
    assert (
        z90.signal_preclose.at[DATE, NAME] == expected
        and z90.preclose_used.at[DATE, NAME]
    )
    return z90


def run_variant(z, qty, variant):
    n = len(qty)
    market = NoFIZZOrder if variant == "no_order" else StockExecutionMarket
    journal = []
    tape = {}

    def capture(*args, **kwargs):
        w, j, tr = replay(*args, **kwargs)
        journal.append(j)
        tape.update({(k, m): order for k, m, order in tr})
        return w, j, tr

    with patch("us_risk.us_renewal.StockExecutionMarket", market), patch(
        "us_risk.us_renewal.replay", side_effect=capture
    ):
        w, f = book(z, qty, study_controls=False)
    assert len(journal) == 1 and len(tape) == 30 and sorted(w.method) == sorted(METHODS)
    # Independently rebuild centered integer orders and median widths from dated source panels.
    # In the skip branch the unobserved spot generates NaN capacity -> zero, excluding
    # the name from the median. The check does not use the engine's missing-spot fallback.
    tr = [(k, m, v) for (k, m), v in tape.items()]
    checks = crosscheck(z, qty, w, f, tr)
    q = 100 * np.asarray(qty)
    j = journal[0].copy()
    i = list(z.names).index(NAME)
    j["fizz_order"] = 0
    j["fizz_prior_shares"] = 0
    j["fizz_post_shares"] = 0
    assert (
        not w.rejected.any()
        and not w.etf_tickets.any()
        and not w.end_remaining_shares.any()
    )
    for m in METHODS:
        held = int(np.floor(q[i] * z.delta.iloc[0, i] + 0.5))
        for k in range(1, 11):
            order = tape[k, m]
            assert np.all(order == order.astype(int))
            amt = int(order[i])
            row = j.method.eq(m) & j.k.eq(k)
            assert row.sum() == 1 and j.loc[
                row, "stock_tickets"
            ].item() == np.count_nonzero(order[:n])
            j.loc[row, ["fizz_order", "fizz_prior_shares", "fizz_post_shares"]] = [
                amt,
                held,
                held + amt,
            ]
            held += amt
        np.testing.assert_allclose(
            j.loc[j.method.eq(m) & j.k.eq(10), "wealth_bp"].item(),
            w.loc[w.method.eq(m), "alt_pnl_bp"].item(),
            atol=1e-8,
        )
    w["total_cost_bp"] = w[COST].sum(axis=1)
    ref = w[w.method.eq("band02")].iloc[0]
    w["net_vs_band02_bp"] = w.alt_pnl_bp - ref.alt_pnl_bp
    w["cost_saved_vs_band02_bp"] = ref.total_cost_bp - w.total_cost_bp
    w["holding_vs_band02_bp"] = w.gross_holding_gain_bp - ref.gross_holding_gain_bp
    np.testing.assert_allclose(
        w.net_vs_band02_bp,
        w.cost_saved_vs_band02_bp + w.holding_vs_band02_bp,
        atol=5e-8,
    )
    return w, f, checks, j, tape


def run():
    coverage = pd.read_csv(DATA / "us_renewal_2018_coverage.csv").query("start==@START")
    source_hash = file_receipts(START)
    assert len(coverage) == 2 and coverage.bundle_sha256.eq(source_hash).all()
    assert coverage.status.eq("missing_verified_1545").all()
    mid, receipt = verified_quote()
    windows = []
    checks = []
    journals = []
    diffs = []
    widths = []
    for n in (50, 100):
        z, b, qty, info = source_book(START, n)
        assert (
            info["status"] == "missing_verified_1545"
            and info["stock_quotes"] + 1 == n * 10
        )
        assert z.stock_preclose_mid.iloc[1:].isna().sum().sum() == 1 and np.isnan(
            z.stock_preclose_mid.at[DATE, NAME]
        )
        assert (
            z.regular_session.all() and z.etf_preclose_mid.iloc[1:].notna().all().all()
        )
        gap_k = z.dates.get_loc(DATE)
        i = list(z.names).index(NAME)
        variants = {}
        for label, data in (("no_order", z), ("last_90s", relaxed(z, mid))):
            w, f, c, j, t = run_variant(data, qty, label)
            variants[label] = (w.set_index("method"), j.set_index(["k", "method"]), t)
            meta = dict(variant=label, names=n, start=START, terminal=info["terminal"])
            windows.append(w.assign(**meta))
            checks.append(c.assign(**meta))
            journals.append(j.assign(**meta))
            widths.append(f.assign(**meta))
        w0, j0, t0 = variants["no_order"]
        w1, j1, t1 = variants["last_90s"]
        # The shared actual exposure through the preceding day and both books' terminal
        # holdings are prerequisites for attributing the changes to this one quote.
        before = j0.index.get_level_values("k") < gap_k
        pd.testing.assert_frame_equal(j0[before], j1[before])
        for m in METHODS:
            assert all(np.array_equal(t0[k, m], t1[k, m]) for k in range(1, gap_k))
            assert (
                t0[gap_k, m][i] == 0
                and j1.at[(gap_k, m), "fizz_prior_shares"]
                == j0.at[(gap_k, m), "fizz_prior_shares"]
            )
            np.testing.assert_array_equal(
                sum(t0[k, m] for k in range(1, 11)), sum(t1[k, m] for k in range(1, 11))
            )
            other = np.arange(n) != i
            elsewhere = int(
                np.count_nonzero(t1[gap_k, m][:n][other] - t0[gap_k, m][:n][other])
            )
            if m != "renew_four":
                assert elsewhere == 0
            net = w1.at[m, "alt_pnl_bp"] - w0.at[m, "alt_pnl_bp"]
            cost = w1.at[m, "total_cost_bp"] - w0.at[m, "total_cost_bp"]
            diffs.append(
                dict(
                    names=n,
                    method=m,
                    prior_fizz_shares=j0.at[(gap_k, m), "fizz_prior_shares"],
                    fizz_90s_order_shares=int(t1[gap_k, m][i]),
                    other_names_order_changed_on_july20=elsewhere,
                    july20_wealth_90s_minus_skip_bp=j1.at[(gap_k, m), "wealth_bp"]
                    - j0.at[(gap_k, m), "wealth_bp"],
                    ten_day_wealth_90s_minus_skip_bp=net,
                    ten_day_cost_90s_minus_skip_bp=cost,
                    ten_day_holding_90s_minus_skip_bp=net + cost,
                    funding_90s_minus_skip_bp=w1.at[m, "funding_bp"]
                    - w0.at[m, "funding_bp"],
                    tickets_90s_minus_skip=int(
                        w1.at[m, "tickets"] - w0.at[m, "tickets"]
                    ),
                )
            )
    data = dict(
        source=pd.DataFrame([receipt | dict(primary_bundle_sha256=source_hash)]),
        windows=pd.concat(windows),
        widths=pd.concat(widths),
        checks=pd.concat(checks),
        daily=pd.concat(journals),
        comparison=pd.DataFrame(diffs),
    )
    for label, frame in data.items():
        frame.to_csv(
            DATA / f"us_renewal_2018_july_{label}.csv",
            index=False,
            float_format="%.13g",
        )
    print(data["comparison"].to_string(index=False))
    print(
        data["windows"][
            [
                "names",
                "variant",
                "method",
                "alt_pnl_bp",
                "net_gain_bp",
                "cost_saved_bp",
                "gross_holding_gain_bp",
                "net_vs_band02_bp",
                "tickets",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("replay requires local signed inputs"),
    ):
        run()
