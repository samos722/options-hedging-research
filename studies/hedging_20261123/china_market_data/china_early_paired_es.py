"""Support-function outer bounds and feasible joint clocks for a change in the worst seller window."""

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from china_market_data.china_early_band import book_inputs
from china_market_data.china_early_clock import STARTS
from china_market_data.china_early_clock_source import load
from china_market_data.china_early_paired_analysis import original, summary as marginal_summary
from china_market_data.china_early_paired_solver import instrument, support
from china_reentry import CAPITAL
from delta_bands import DATA
from size_execution import BP


def nearby_paths(p, j, menus, fee, seeds, first, second):
    """Find feasible ES witnesses by changing one shared date in an optimum price history."""
    from scipy.special import ndtr
    from china_band import outside
    from china_market_data.china_early_band_bounds import cash_after_fill
    from size_execution import call_price

    marks = []
    for _, base in seeds.values():
        for k, choices in enumerate(menus):
            block = np.tile(base, (len(choices), 1))
            block[:, k] = choices
            marks.append(block)
    paths = np.unique(np.nan_to_num(np.concatenate(marks), nan=-1.0), axis=0)
    T = len(menus)
    n = len(p.members)
    ini = p.raw_prices[0, j]
    unit = 100 * ini / CAPITAL
    stdev = p.sigma[j]
    h0 = int(np.floor(ndtr(0.5 * stdev * np.sqrt(p.expiry_days)) / (n * unit) + 0.5))
    held = np.full((len(paths), 2), h0, np.int32)
    cash = np.full(
        held.shape,
        CAPITAL / n * call_price(1.0, stdev, p.expiry_days, 1.0) - 100 * ini * h0,
    )
    for k in range(1, T + 1):
        available = paths[:, k - 1] > 0
        spot = np.where(available, paths[:, k - 1] / ini, 1.0)
        cap = np.where(available, 0.01 * p.adv[k - 1, j] / (CAPITAL * spot), 0.0)[
            :, None
        ]
        vol = stdev * np.sqrt(p.expiry_days - k + 30 / 240)
        target = ndtr(np.log(spot) / vol + 0.5 * vol)[:, None] / n
        want = target - held * unit
        if k < T:
            want[:, 1] *= outside(target[:, 0], held[:, 1] * unit, 1 / n, 0.02)
        want[np.abs(want) < 1e-14] = 0.0
        clipped = np.clip(want, -cap, cap)
        limit = np.floor(cap / unit)
        orders = np.clip(
            np.sign(clipped) * np.floor(abs(clipped) / unit + 0.5),
            -np.minimum(held, limit),
            limit,
        ).astype(np.int32)
        if not p.buy[k, j]:
            orders = np.minimum(orders, 0)
        if not p.sell[k, j]:
            orders = np.maximum(orders, 0)
        cash *= 1 + 0.03 * p.calendar_days[k - 1] / 365
        cash += 100 * held * p.cash_dividends[k, j] * ini
        cash += cash_after_fill(
            orders, p.raw_prices[k, j], p.adv[k - 1, j], stdev, fee / 10000
        )
        held += orders
    wealth = (
        cash
        + held * 100 * p.raw_prices[-1, j]
        - CAPITAL / n * call_price(p.prices[-1, j], stdev, p.expiry_days - T, 1.0)
    )
    loss = -wealth * BP / CAPITAL
    u = loss[:, first] - loss[:, second]
    v = loss[:, first]
    order = np.lexsort((-v, -u))
    keep = v[order] > np.r_[-np.inf, np.maximum.accumulate(v[order][:-1])]
    ids = order[keep]
    path = paths[ids].copy()
    path[path < 0] = np.nan
    return [(loss[h], r) for h, r in zip(ids, path)]


def one_window(start, fee, reverse, floor_other, incumbent):
    z = load(start)
    p, _, events, _ = book_inputs(start)
    signal = z["preclose"].to_numpy()
    lo = z["day_low"].to_numpy()
    hi = z["day_high"].to_numpy()
    live = ~z["known_halts"].to_numpy()
    menus = [
        [
            support(signal[k, j], lo[k, j], hi[k, j], live[k, j])
            for k in range(1, len(signal))
        ]
        for j in range(len(p.members))
    ]
    assets = [j for j, m in enumerate(menus) if any(len(s) > 1 for s in m)]
    first, second = (0, 1) if reverse else (1, 0)
    observed = np.zeros(2)
    for j in range(len(p.members)):
        if j not in assets:
            v = instrument(p, j, menus[j], fee)[0]
            observed -= v[[0, 2]] * BP / CAPITAL
    options = {j: {} for j in assets}

    def probe(lam):
        weights = (-1.0, lam) if reverse else (lam, -1.0)
        pnl = observed.copy()
        linear = -observed @ np.array(weights)
        for j in assets:
            v, path, _, _ = instrument(p, j, menus[j], fee, weights)
            chosen = path[:, 5]
            key = tuple(np.nan_to_num(chosen, nan=-1))
            if key not in options[j]:
                pts = instrument(p, j, [np.array([t]) for t in chosen], fee)[0]
                options[j][key] = (-pts[[0, 2]] * BP / CAPITAL, chosen.copy())
            pnl += options[j][key][0]
            linear += v[5] * BP / CAPITAL
        np.testing.assert_allclose(
            linear, pnl[first] - lam * pnl[second], atol=3e-8, rtol=0
        )
        return linear - (1 - lam) * floor_other, floor_other - pnl[second]

    left, right = 0.0, 1.0
    v0, s0 = probe(left)
    v1, s1 = probe(right)
    best = min(v0, v1)
    iterations = 2
    if best > incumbent + 1e-8 and s0 < 0 < s1:
        for _ in range(22):
            mid = (left + right) / 2
            bound, grad = probe(mid)
            best = min(best, bound)
            iterations += 1
            if grad < 0:
                left = mid
            else:
                right = mid
    # Feasible (inner) decision only. Pick one already certified entire history per asset;
    # the LP upper certificate above is independent of this mixed-integer search.
    labels = []
    paths = []
    loss = []
    for idx, j in enumerate(assets):
        for vals, marks in nearby_paths(p, j, menus[j], fee, options[j], first, second):
            labels.append(idx)
            paths.append(marks)
            loss.append(vals)
    labels = np.array(labels)
    loss = np.array(loss)
    count = len(loss)
    lhs = np.zeros((len(assets) + 2, count + 1))
    for j in range(len(assets)):
        lhs[j, :-1] = labels == j
    lhs[-2, :-1] = -(loss[:, first] - loss[:, second])
    lhs[-2, -1] = 1
    lhs[-1, :-1] = -loss[:, first]
    lhs[-1, -1] = 1
    lower = np.r_[np.ones(len(assets)), -np.inf, -np.inf]
    upper = np.r_[
        np.ones(len(assets)),
        observed[first] - observed[second],
        observed[first] - floor_other,
    ]
    optim = milp(
        c=np.r_[np.zeros(count), -1],
        integrality=np.r_[np.ones(count), 0],
        bounds=Bounds(np.r_[np.zeros(count), -np.inf], np.r_[np.ones(count), np.inf]),
        constraints=LinearConstraint(lhs, lower, upper),
        options=dict(mip_rel_gap=1e-10),
    )
    assert optim.success
    chosen = np.where(optim.x[:-1] > 0.5)[0]
    assert len(chosen) == len(assets) and np.array_equal(
        labels[chosen], np.arange(len(assets))
    )
    marks = np.where(live, signal, np.nan)
    for i in chosen:
        marks[1:, assets[labels[i]]] = paths[i]
    raw = -original(p, events, fee, marks)[:2]
    np.testing.assert_allclose(
        raw, observed + loss[chosen].sum(axis=0), rtol=0, atol=3e-8
    )
    attained = min(raw[first] - raw[second], raw[first] - floor_other)
    assert attained <= best + 3e-8 and abs(attained - optim.x[-1]) < 3e-8
    return dict(
        signal=start,
        commission_bp=fee,
        largest_loss="daily" if reverse else "band",
        others_min_max_loss=floor_other,
        outer=best,
        feasible=attained,
        daily_loss_witness=raw[0],
        band_loss_witness=raw[1],
        support_evaluations=iterations,
        candidate_stock_histories=count,
    )


def main():
    w = pd.read_csv(DATA / "china_early_paired_windows.csv").set_index(
        ["commission_bp", "signal"]
    )
    certified = pd.read_csv(DATA / "china_early_paired_witnesses.csv")
    a = marginal_summary(w.reset_index(), certified).set_index("commission_bp")
    rows = []
    summary = []
    for fee in a.index:
        g = w.loc[fee].loc[list(STARTS)]
        bounds = {}
        for reverse in (True, False):
            first, second = ("daily", "band") if reverse else ("band", "daily")
            ref = -a.at[fee, "reached_es_lo"] if reverse else a.at[fee, "reached_es_hi"]
            cases = []
            for start in STARTS:
                floor = g.loc[g.index != start, f"{second}_loss_lo"].max()
                joint = (
                    g.at[start, "net_gain_hi"]
                    if reverse
                    else -g.at[start, "net_gain_lo"]
                )
                basic = min(g.at[start, f"{first}_loss_hi"] - floor, joint)
                if basic <= ref + 3e-8:
                    r = dict(
                        signal=start,
                        commission_bp=fee,
                        largest_loss=first,
                        others_min_max_loss=floor,
                        outer=basic,
                        feasible=np.nan,
                        support_evaluations=0,
                        candidate_stock_histories=0,
                    )
                else:
                    r = one_window(start, fee, reverse, floor, ref)
                    assert r["outer"] <= basic + 3e-8
                    other = certified[
                        (certified.commission_bp == fee)
                        & certified.signal.ne(start)
                        & certified.witness.eq(second + "_max")
                    ]
                    assert len(other) == len(STARTS) - 1
                    np.testing.assert_allclose(
                        other[second + "_loss"].max(), floor, atol=3e-8, rtol=0
                    )
                    cohort = max(
                        r[first + "_loss_witness"], other[first + "_loss"].max()
                    ) - max(r[second + "_loss_witness"], floor)
                    assert cohort >= r["feasible"] - 3e-8
                    r["cohort_es_witness"] = cohort
                rows.append(r)
                cases.append(r)
            # The other windows use each original issuer's complete witness for min
            # second-policy loss. Their first-policy loss can only raise that maximum.
            best = max(k["outer"] for k in cases)
            feasible = max(
                [ref]
                + [k["cohort_es_witness"] for k in cases if np.isfinite(k["feasible"])]
            )
            assert feasible <= best + 3e-8
            bounds[first] = (best, feasible)
        (up, upw), (ln, lnw) = bounds["band"], bounds["daily"]
        old = a.loc[fee]
        summary.append(
            dict(
                commission_bp=fee,
                es_change_lo=-ln,
                es_change_hi=up,
                feasible_es_lo=-lnw,
                feasible_es_hi=upw,
                low_precision_bp=ln - lnw,
                high_precision_bp=up - upw,
                es_reduction=1
                - (ln + up) / (old.old_es_change_hi - old.old_es_change_lo),
            )
        )
    f = pd.DataFrame(rows)
    f.to_csv(
        DATA / "china_early_paired_es_by_date.csv", index=False, float_format="%.13g"
    )
    s = pd.DataFrame(summary)
    joint = a.reset_index().rename(
        columns={
            k: "initial_" + k
            for k in [
                "es_change_lo",
                "es_change_hi",
                "es_width_reduction",
                "reached_es_lo",
                "reached_es_hi",
                "es_low_witness",
                "es_high_witness",
                "sharp_es_lo",
                "sharp_es_hi",
            ]
        }
    )
    joint = joint.merge(s, on="commission_bp", validate="one_to_one")
    joint.to_csv(
        DATA / "china_early_paired_summary.csv", index=False, float_format="%.13g"
    )
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
