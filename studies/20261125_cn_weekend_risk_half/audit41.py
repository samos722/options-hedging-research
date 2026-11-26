"""Independent replay: price each contemplated order over 60 return scenarios directly."""

import argparse
import time

import numpy as np
import pandas as pd
from run41 import (
    GROUPS,
    HERE,
    MONTHS,
    OUT,
    RULES,
    N,
    cash_parts,
    daily_path,
    load,
    overnight_prices,
    phases,
    place,
    prepare,
    tape,
)
from threadpoolctl import threadpool_limits


def edge(h, goal, units, band):
    target = np.clip(h, goal - band, goal + band)
    diff = target - h
    lots = np.floor(abs(diff) * units / 100 + 0.5)
    lots = np.where(diff < 0, -np.minimum(lots, np.floor(h * units / 100 + 1e-9)), lots)
    return 100 * lots / units


def reference(
    z, ids, phase, period, action, gap, daily, overlay=None, *,
    weekend_action="W", weekend_cap=None, weekend_counts=None
):
    h = np.zeros(len(ids))
    last_quote = np.zeros(len(ids))
    last_goal = np.zeros(len(ids))
    opened = np.zeros(len(ids), bool)
    retry = opened.copy()
    tick = np.full(len(ids), -1)
    prev = np.full(len(ids), np.nan)
    prevheld = h.copy()
    cost = impact = finance = stock = 0.0
    week = []
    peak = early = total = blocked = 0
    max_orders = len(ids) // 2 if weekend_cap is None else weekend_cap
    for t, date in enumerate(z.p.dates[z.ii]):
        price = z.close[ids, t]
        mid = z.mid[ids, t]
        goal = z.delta[ids, t].copy()
        width = z.width[ids, t]
        units = z.units[ids, t]
        alive = np.isfinite(price) & (t <= z.last[ids])
        tick += alive
        final = alive & (t >= z.fix[ids])
        signal = alive & (np.isfinite(goal) | final)
        goal[final] = 0.0
        available = np.isfinite(mid) & np.isfinite(goal)
        last_quote[available] = mid[available]
        last_goal[available] = goal[available]
        last_goal[final] = 0.0
        # Price cash using the previous known close and its actual fully filled inventory.
        subsequent = alive & np.isfinite(prev)
        stock += (prevheld[subsequent] * (price[subsequent] - prev[subsequent])).sum()
        finance += (prevheld[subsequent] * prev[subsequent] * 0.02 / 252).sum()
        turn = signal & opened & ~final & (((tick + phase) % period == 0) | retry)
        initial = signal & ~opened & ~final

        regular = edge(
            h, goal, units, 0.0 if action == "D" else (0.05 if action == "F" else width)
        )
        q = np.where(
            final,
            -h,
            np.where(initial, edge(h, goal, units, 0.0), np.where(turn, regular, 0.0)),
        )
        is_week = z.p.week[z.ii[t]] and t < z.dt - z.start
        selected = []
        if is_week and weekend_action is not None and max_orders > 0:
            end = z.p.ret_dates.get_loc(date)
            hist = z.p.ret[end - 60 : end, z.valid[ids]].T
            hist = hist - hist.mean(axis=1, keepdims=True)
            paths = ((h + q - last_goal) * last_quote) @ hist
            band = 0.0 if weekend_action == "D" else 0.05 if weekend_action == "F" else width
            probe = np.where(signal & opened & ~turn & ~final, edge(h, goal, units, band), 0.0)
            scenario_change = (probe * last_quote)[:, None] * hist
            count = 0
            while count < max_orders:
                eligible = np.flatnonzero(probe != 0)
                if not len(eligible):
                    break
                step = scenario_change[eligible]
                # Calculate differences of squares before summing, including exactly flat scenarios.
                reduction = -np.einsum("ij,ij->i", step, 2 * paths + step)
                best = np.argmax(reduction)
                if reduction[best] <= 0:
                    break
                win = eligible[best]
                if weekend_counts is not None:
                    selected.append(win)
                q[win] = probe[win]
                paths = paths + step[best]
                probe[win] = 0.0
                count += 1
            peak = max(peak, count)
            early += count < max_orders
            total += 1
        if overlay is not None and t < z.dt - z.start:
            q = overlay.adjust(h, q, goal, mid, units, signal & ~final)
        limits = z.p.limit[z.ii[t], z.valid[ids]]
        reject = q * limits > 0.0
        blocked += np.count_nonzero(reject)
        retry[signal] = (turn & reject)[signal]
        q[reject] = 0.0
        trade = q != 0.0
        if is_week and weekend_counts is not None:
            weekend_counts[0] += len(selected)
            weekend_counts[1] += sum(bool(trade[i]) for i in selected)
            weekend_counts[2] += bool(max_orders and len(selected) == max_orders)
        val = abs(q[trade]) * price[trade]
        part = np.sqrt(val * N / z.adv[ids[trade], t] + 1e-10)
        cost += (val * np.where(q[trade] > 0, 0.0002, 0.0007)).sum()
        impact += (
            val
            * 0.2
            * z.sd[ids[trade], t]
            * part
            * np.minimum(1.0, part / np.sqrt(0.001))
        ).sum()
        h += q
        if overlay is not None and t < z.dt - z.start:
            overlay.measure(h, goal, mid, signal & ~final)
        opened |= trade
        prev[alive], prevheld[alive] = price[alive], h[alive]
        if is_week:
            move = gap[z.ii[t], z.valid[ids]] / z.strike[ids, 0]
            week.append(np.sum((h - daily[ids, t]) * move) * 10000 / len(ids))
    assert np.max(abs(h)) < 1e-9
    cash = cash_parts(np.array([cost, impact, finance, stock]), z.option[ids].sum())
    return cash, np.array(week), peak, early, total, blocked


def daily_error(z, parts):
    with np.load(place("20261124_cn_963_intraday/paths_final", z.m)) as hist:
        orig = hist["cash"][:, hist["names"].tolist().index("daily")]
        np.testing.assert_array_equal(hist["valid"], z.valid)
        cash = cash_parts(parts, z.option)
        err = max(
            abs(cash[:, 0] - orig[:, 0]).max(),
            abs(cash[:, 1:3].sum(axis=1) - orig[:, 1]).max(),
        )
        assert err < 0.002
        return err


def all_contracts():
    panel = load()
    rows = []
    for m in MONTHS:
        z = prepare(panel, m)
        _, parts = daily_path(tape(z))
        rows.append(
            {
                "month": m,
                "contracts": len(z.valid),
                "max_error_cny": daily_error(z, parts),
            }
        )
    pd.DataFrame(rows).to_csv(
        HERE / "daily_validation.csv", index=False, lineterminator="\n"
    )
    print("Daily paths matched", sum(r["contracts"] for r in rows), "stock contracts")


def audit(months, wait):
    panel = load()
    gap = overnight_prices(panel)
    rows = []
    for m in months:
        path = OUT / f"{m}.npz"
        while wait and not path.exists():
            time.sleep(12)
        z = prepare(panel, m)
        daily, parts = daily_path(tape(z))
        derror = daily_error(z, parts)
        with np.load(path) as ledger:
            for j, g in enumerate(GROUPS):
                b = (j * 39 + m) % 500
                ids = z.books[g][b]
                schedule = phases(z, ids[None])[0]
                # Different actual book orders and periods in each cohort, both arms for every pair.
                base = 2 * ((j + months.index(m) * 3) % 12)
                for r in (base, base + 1):
                    label = RULES[r]
                    p = int(label[:-2])
                    values, we, peak, early, total, blocked = reference(
                        z, ids, schedule[r // 6, r % 2], p, label[-2], gap, daily
                    )
                    cash_err = abs(values - ledger[g][b, r]).max()
                    observed = ledger[g + "_week"][b, r]
                    np.testing.assert_array_equal(
                        np.isfinite(we), np.isfinite(observed)
                    )
                    week_err = np.nanmax(abs(we - observed))
                    assert cash_err < 0.002 and week_err < 0.001, (
                        m,
                        g,
                        b,
                        label,
                        cash_err,
                        week_err,
                    )
                    rows.append(
                        {
                            "month": m,
                            "group": g,
                            "book_zero_based": b,
                            "rule": label,
                            "parts_error_cny": cash_err,
                            "weekend_error_bp": week_err,
                            "stock_daily_error_cny": derror,
                            "max_extra_orders": peak,
                            "stops_below_cap": early,
                            "weekends": total,
                            "blocked_orders": blocked,
                        }
                    )
        print("independent audit", m, len(rows), "verified", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "validation.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--all-contracts", action="store_true")
    ap.add_argument("months", type=int, nargs="*")
    args = ap.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        if args.all_contracts:
            all_contracts()
        else:
            audit(args.months or [201301, 201506, 202001, 202511], args.wait)
