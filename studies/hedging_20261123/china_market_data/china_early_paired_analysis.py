"""Score registered paired support, verify each reconstructed trajectory with the original accounts."""

from itertools import product

import numpy as np
import pandas as pd

from china_market_data.china_early_band import book_inputs, replay
from china_market_data.china_early_clock import STARTS
from china_market_data.china_early_clock_source import load
from china_market_data.china_early_paired_solver import LABELS, solve, instrument
from china_reentry import CAPITAL
from delta_bands import DATA
from size_execution import BP


def original(p, events, fee, prices):
    # On no-quote days, use only the finite close at inception to run the aggregate
    # delta routine. Both stock orders are masked off; this price never enters a fill.
    p.preclose_prices = np.where(np.isfinite(prices), prices / p.raw_prices[0], 1.0)
    p.preclose_tradable = np.isfinite(prices)
    out, _ = replay(p, events, fee)
    return np.array(
        [-out[0]["alt_loss_bp"], -out[1]["alt_loss_bp"], out[1]["net_gain_bp"]]
    )


def check_rounding():
    held = np.arange(20)
    for target, cap, buy, sell in product(
        np.arange(0, 16, 0.25), range(4), (False, True), (False, True)
    ):
        want = target - held
        q = np.sign(want) * np.floor(np.abs(want) + 0.5)
        after = held + np.clip(q, -np.minimum(held, cap * int(sell)), cap * int(buy))
        assert np.max(abs(np.diff(after))) <= 1
        for width in (0, 0.25, 0.5, 1.3, 2.0):
            inside = held[np.abs(held - target) <= width]
            if len(inside):
                gap = abs(after[:, None] - inside)
                assert (
                    gap <= np.maximum(abs(held[:, None] - inside), width + 0.5)
                ).all()
    # Half-lot target straddled by two adjacent stocks, both directions open.
    np.testing.assert_array_equal(held[4:6] + np.sign(4.5 - held[4:6]), [5, 4])


def check_points(p, events, fee, signal, lo, hi, live, previous, observed):
    single, *_ = solve(p, previous, lo, hi, np.ones_like(live), fee)
    ref = observed.loc[(str(p.dates[0].date()), fee)]
    pt = np.array([-ref.daily_loss_bp, -ref.alt_loss_bp, ref.net_gain_bp])
    np.testing.assert_allclose(single, np.repeat(pt, 2), rtol=0, atol=3e-8)
    result = []
    for name, m in [
        ("all_low", lo),
        ("all_high", hi),
        ("all_missing", np.full(lo.shape, np.nan)),
    ]:
        marks = np.where(np.isfinite(signal), signal, m)
        marks[~live] = np.nan
        result.append((name, original(p, events, fee, marks)))
    return pt, result


def check_small(p, events, fee, signal, low, high, live):
    # Two uncertainty days in one of the registered incomplete stocks; the
    # third candidate is no quote. All remaining choices are specified and common.
    j = np.flatnonzero((~np.isfinite(signal[1:]) & live[1:]).any(axis=0))[0]
    marks = np.where(np.isfinite(signal), signal, low)
    marks[~live] = np.nan
    flagged = np.flatnonzero(~np.isfinite(signal[:, j]) & live[:, j])
    days = flagged[flagged > 0][:2]
    menus = [[marks[k, j]] for k in range(1, len(marks))]
    for k in days:
        menus[k - 1] = [low[k, j], high[k, j], np.nan]
    ref = original(p, events, fee, marks)
    fixed = (
        instrument(p, j, [np.array([marks[k, j]]) for k in range(1, len(marks))], fee)[
            0
        ]
        * BP
        / CAPITAL
    )
    ext = instrument(p, j, [np.array(rr) for rr in menus], fee)[0] * BP / CAPITAL
    expect = np.repeat(ref, 2) - fixed + ext
    actual = []
    for x, y in product(menus[days[0] - 1], menus[days[1] - 1]):
        trial = marks.copy()
        trial[days, j] = [x, y]
        actual.append(original(p, events, fee, trial))
    actual = np.array(actual)
    measured = np.column_stack([actual.min(axis=0), actual.max(axis=0)]).ravel()
    np.testing.assert_allclose(expect, measured, rtol=0, atol=3e-8)


def score():
    check_rounding()
    old = pd.read_csv(DATA / "china_early_band_bounds_windows.csv").set_index(
        ["signal", "commission_bp"]
    )
    pts = (
        pd.read_csv(DATA / "china_early_band_previous_close_windows.csv")
        .query("method=='band02'")
        .set_index(["signal", "commission_bp"])
    )
    rows = []
    witnesses = []
    for start in STARTS:
        z = load(start)
        p, prev, ev, _ = book_inputs(start)
        signal, lo, hi = (z[k].to_numpy() for k in ("preclose", "day_low", "day_high"))
        live = ~z["known_halts"].to_numpy()
        unknown = (~np.isfinite(signal[1:]) & live[1:]).any(axis=0)
        for fee in [3, 10]:
            vals, wm, upper, diag = solve(p, signal, lo, hi, live, fee)
            prior = old.loc[(start, fee)]
            assert upper <= prior.max_possible_prefunding_cash_pct + 1e-8 < 0
            oldlimits = np.array(
                [
                    -prior.daily_loss_hi,
                    -prior.daily_loss_lo,
                    -prior.band_loss_hi,
                    -prior.band_loss_lo,
                    prior.net_gain_lo,
                    prior.net_gain_hi,
                ]
            )
            assert (vals[::2] >= oldlimits[::2] - 3e-8).all() and (
                vals[1::2] <= oldlimits[1::2] + 3e-8
            ).all()
            prevvals, wit = check_points(
                p, ev, fee, signal, lo, hi, live, prev.to_numpy(), pts
            )
            check_small(p, ev, fee, signal, lo, hi, live)
            for c, label in enumerate(LABELS):
                on = original(p, ev, fee, wm[:, :, c])
                np.testing.assert_allclose(on[c // 2], vals[c], rtol=0, atol=3e-8)
                wit.append((label, on))
            for label, w in wit:
                assert (w >= vals[::2] - 3e-8).all() and (w <= vals[1::2] + 3e-8).all()
                witnesses.append(
                    dict(
                        signal=start,
                        commission_bp=fee,
                        witness=label,
                        daily_loss=-w[0],
                        band_loss=-w[1],
                        net_gain=w[2],
                    )
                )
            known = np.sum(
                [d["extrema"] for j, d in enumerate(diag) if not unknown[j]], axis=0
            )
            np.testing.assert_allclose(known[::2], known[1::2], rtol=0, atol=3e-8)
            row = dict(
                signal=start,
                commission_bp=fee,
                unknown_names=int(unknown.sum()),
                daily_loss_lo=-vals[1],
                daily_loss_hi=-vals[0],
                band_loss_lo=-vals[3],
                band_loss_hi=-vals[2],
                net_gain_lo=vals[4],
                net_gain_hi=vals[5],
                old_net_gain_lo=prior.net_gain_lo,
                old_net_gain_hi=prior.net_gain_hi,
                absolute_separate_lo=vals[2] - vals[1],
                absolute_separate_hi=vals[3] - vals[0],
                verified_names_net_gain=known[4],
                max_possible_prefunding_cash_pct=upper,
                previous_close_net_gain=prevvals[2],
                peak_paired_states=max(v["max_states"] for v in diag),
                peak_inventory_gap_lots=max(v["max_gap_lots"] for v in diag),
                minimum_half_margin_lots=min(v["min_half_distance"] for v in diag),
                minimum_band_margin_lots=min(v["min_band_distance"] for v in diag),
            )
            row["net_width_reduction"] = 1 - (vals[5] - vals[4]) / (
                prior.net_gain_hi - prior.net_gain_lo
            )
            rows.append(row)
    windows = pd.DataFrame(rows)
    runs = pd.DataFrame(witnesses)
    windows.to_csv(
        DATA / "china_early_paired_windows.csv", index=False, float_format="%.13g"
    )
    runs.to_csv(
        DATA / "china_early_paired_witnesses.csv", index=False, float_format="%.13g"
    )
    return windows, runs


def max_difference(hi_first, lo_second, diff_bounds):
    # Whichever book/date maximizes 'first', all other second-book losses
    # remain at least their marginal lower bounds. The gap bound also holds.
    return max(
        min(diff_bounds[i], hi_first[i] - np.delete(lo_second, i).max())
        for i in range(len(hi_first))
    )


def summary(w, cert):
    old = pd.read_csv(DATA / "china_early_band_bounds_summary.csv").set_index(
        "commission_bp"
    )
    rows = []
    for fee, g in w.groupby("commission_bp"):
        g = g.set_index("signal").loc[list(STARTS)]
        upper = max_difference(
            g.band_loss_hi.to_numpy(),
            g.daily_loss_lo.to_numpy(),
            -g.net_gain_lo.to_numpy(),
        )
        lower = -max_difference(
            g.daily_loss_hi.to_numpy(),
            g.band_loss_lo.to_numpy(),
            g.net_gain_hi.to_numpy(),
        )
        ref = old.loc[fee]
        cand = [cert.query("commission_bp==@fee and signal==@s").copy() for s in STARTS]
        reached = []
        for triple in product(*(v.itertuples(index=False) for v in cand)):
            gap = max(r.band_loss for r in triple) - max(r.daily_loss for r in triple)
            reached.append((gap, "|".join(r.witness for r in triple)))
        (real_lo, s_lo), (real_hi, s_hi) = min(reached), max(reached)
        assert ref.es_change_lo - 3e-8 <= lower <= real_lo + 3e-8
        assert real_hi - 3e-8 <= upper <= ref.es_change_hi + 3e-8
        new_width = g.net_gain_hi.mean() - g.net_gain_lo.mean()
        rows.append(
            dict(
                commission_bp=fee,
                books=len(g),
                decisions=1500,
                uncertain_decisions=120,
                net_gain_lo=g.net_gain_lo.mean(),
                net_gain_hi=g.net_gain_hi.mean(),
                old_net_gain_lo=ref.net_gain_lo,
                old_net_gain_hi=ref.net_gain_hi,
                net_width_reduction=1 - new_width / (ref.net_gain_hi - ref.net_gain_lo),
                daily_es_lo=g.daily_loss_lo.max(),
                daily_es_hi=g.daily_loss_hi.max(),
                band_es_lo=g.band_loss_lo.max(),
                band_es_hi=g.band_loss_hi.max(),
                es_change_lo=lower,
                es_change_hi=upper,
                old_es_change_lo=ref.es_change_lo,
                old_es_change_hi=ref.es_change_hi,
                es_width_reduction=1
                - (upper - lower) / (ref.es_change_hi - ref.es_change_lo),
                reached_es_lo=real_lo,
                reached_es_hi=real_hi,
                es_low_witness=s_lo,
                es_high_witness=s_hi,
                sharp_es_lo=abs(real_lo - lower) < 3e-8,
                sharp_es_hi=abs(real_hi - upper) < 3e-8,
            )
        )
    r = pd.DataFrame(rows)
    return r


if __name__ == "__main__":
    w, x = score()
    r = summary(w, x)
    print(
        w[
            [
                "signal",
                "commission_bp",
                "net_gain_lo",
                "net_gain_hi",
                "verified_names_net_gain",
            ]
        ].to_string(index=False)
    )
    print(
        r[
            [
                "commission_bp",
                "net_gain_lo",
                "net_gain_hi",
                "es_change_lo",
                "es_change_hi",
                "reached_es_lo",
                "reached_es_hi",
            ]
        ].to_string(index=False)
    )
