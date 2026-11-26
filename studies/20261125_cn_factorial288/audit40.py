"""Independent chronological book replay, including prior-close attribution and trade traces."""

import argparse

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

from run40 import CELLS, GROUPS, HERE, N, OUT, board, charge, lists, load, prepare
from run40 import cash_parts, gpu_setup, overlay, place, tape


@njit(cache=True)
def replay(
    ids,
    beta,
    selected,
    spec,
    close,
    mid,
    delta,
    width,
    shares,
    sd,
    adv,
    limit,
    fix,
    last,
    option,
    phase,
    weekday,
    weekend,
    detailed,
):
    period, stagger, method, week, wednesday, risk = spec
    n = len(ids)
    held = np.zeros(n)
    prev = np.full(n, -1)
    count = np.full(n, -1)
    started = np.zeros(n, np.bool_)
    retry = np.zeros(n, np.bool_)
    signal = np.zeros(n, np.bool_)
    due = np.zeros(n, np.bool_)
    goal = np.zeros(n)
    dest = np.zeros(n)
    gap = np.zeros(n)
    # option/linear/impact/financing/stock price
    parts = np.zeros((n, 5))
    trace = np.zeros((n, close.shape[1], 7 if detailed == 2 else 3)) if detailed else np.zeros((0, 0, 0))
    for t in range(close.shape[1]):
        net = positive = negative = 0.0
        for j, i in enumerate(ids):
            signal[j] = False
            px = close[i, t]
            if t > last[i] or not np.isfinite(px):
                continue
            if prev[j] >= 0:
                before = close[i, prev[j]]
                parts[j, 3] += held[j] * before * 0.02 / 252.0
                parts[j, 4] += held[j] * (px - before)
            prev[j] = t
            count[j] += 1
            if detailed:
                trace[j, t, 0] = held[j]
            final = t >= fix[i]
            if not final and not np.isfinite(delta[i, t]):
                continue
            signal[j] = True
            target = 0.0 if final else delta[i, t]
            goal[j] = target
            due[j] = (
                started[j]
                and not final
                and ((count[j] + (phase[i] if stagger else 0)) % period == 0 or retry[j])
            )
            dest[j] = held[j]
            if final or not started[j]:
                dest[j] = target
            elif due[j] or (wednesday and weekday[t] == 2 and selected[j]):
                if method == 0:
                    dest[j] = target
                else:
                    band = 0.05 if method == 1 else width[i, t]
                    if held[j] < target - band:
                        dest[j] = target - band
                    elif held[j] > target + band:
                        dest[j] = target + band
            elif week and weekend[t]:
                band = width[i, t]
                dest[j] = min(max(held[j], target - band), target + band)
            if risk:
                gap[j] = (target - dest[j]) * mid[i, t] * beta[j] if target != dest[j] else 0.0
                net += gap[j]
                positive += max(0.0, gap[j])
                negative -= min(0.0, gap[j])
            if detailed == 2:
                reason = 0
                if final or not started[j]:
                    reason = 5 if final else 6
                elif due[j]:
                    reason = 2 if retry[j] else 1
                elif wednesday and weekday[t] == 2 and selected[j]:
                    reason = 3
                elif week and weekend[t]:
                    reason = 4
                trace[j, t, 3] = reason
                trace[j, t, 4] = dest[j]
        trigger = risk and abs(net) > 0.015 * n
        if trigger:
            frac = min(1.0, (abs(net) - 0.0075 * n) / (positive if net > 0.0 else negative))
        for j, i in enumerate(ids):
            if not signal[j]:
                continue
            if trigger and gap[j] * net > 0.0:
                dest[j] += frac * (goal[j] - dest[j])
            final = t >= fix[i]
            order = board(dest[j] - held[j], held[j], final, shares[i, t])
            blocked = (order > 0 and limit[i, t] > 0) or (order < 0 and limit[i, t] < 0)
            retry[j] = due[j] and blocked
            if not blocked and order != 0.0:
                px = close[i, t]
                cost = abs(order) * px * (0.0002 if order > 0 else 0.0007)
                parts[j, 1] += cost
                parts[j, 2] += charge(order, px, sd[i, t], adv[i, t]) - cost
                held[j] += order
                started[j] = True
            if detailed:
                trace[j, t, 0] = held[j]
                trace[j, t, 1] = 0.0 if blocked else order
                trace[j, t, 2] = goal[j]
            if detailed == 2:
                trace[j, t, 5] = dest[j] - trace[j, t, 4]
                trace[j, t, 6] = order if blocked else 0.0
    for j, i in enumerate(ids):
        parts[j, 0] = (
            option[i] + parts[j, 4] - parts[j, 3] - parts[j, 2] - parts[j, 1]
            if abs(held[j]) < 1e-9
            else np.nan
        )
    return parts * N, trace


def inputs(z):
    return (
        z.close,
        z.mid,
        z.delta,
        z.width,
        z.units,
        z.sd,
        z.adv,
        z.tape("limit"),
        z.fix,
        z.last,
        z.option,
        z.phase,
        z.p.dates[z.ii].dayofweek.to_numpy(dtype=np.int64),
        z.p.week[z.ii],
    )


@njit(cache=True, parallel=True)
def test_set(ids, beta, masks, all_specs, market):
    result = np.empty((len(all_specs), 5))
    for r in prange(len(all_specs)):
        spec = all_specs[r]
        parts, _ = replay(ids, beta, (masks & (1 << spec[4])) != 0, spec, *market, False)
        result[r] = parts.sum(axis=0)
    return result


def validate(months):
    panel = load()
    cp, kernels = gpu_setup()
    all_specs = np.asarray([*CELLS, (1, 0, 0, 0, 0, 0)])
    errors = []
    for m in months:
        z = prepare(panel, m)
        market = inputs(z)
        # Disable the regular clock to recover the original weekend + daily net
        # beta rule exactly. Check its original corrected book ledgers separately.
        data = tape(z)
        data[:, :, -1] = data[:, :, -1].astype(int) & 31
        gpu = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        with (
            np.load(OUT / f"{m}.npz") as cache,
            np.load(place("20261124_cn_963_intraday/risk", m)) as reference,
        ):
            column = reference["names"].tolist().index("net_edge")
            for gi, g in enumerate(GROUPS):
                masks, beta = lists(z, g)
                ids = z.books[g]
                risk = overlay(cp, kernels, gpu, ids, masks, beta, reference_only=True)
                actual = cash_parts(risk, z.option[ids].sum(axis=1, keepdims=True))[:, 0, :]
                baseline = reference[g][:, column, :]
                ref_error = max(
                    np.max(np.abs(actual[:, 0] - baseline[:, 0])),
                    np.max(np.abs(actual[:, 1:3].sum(axis=1) - baseline[:, 1])),
                    np.max(np.abs(actual[:, 1] - baseline[:, 2])),
                )
                assert ref_error < 0.002, (m, g, ref_error)
                book = (m + 67 * gi) % 500
                observed = test_set(z.books[g][book], beta[book], masks[book], all_specs, market)
                errors.append(
                    dict(
                        month=m,
                        group=g,
                        book=book + 1,
                        reference_books=len(ids),
                        reference_r20440_max_cny=ref_error,
                        max_component_error_cny=np.abs(cache[g][book] - observed).max(),
                    )
                )
    evidence = pd.DataFrame(errors)
    assert evidence.max_component_error_cny.max() < 0.002, evidence.nlargest(3, "max_component_error_cny")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("months", nargs="+", type=int)
    args = parser.parse_args()
    set_num_threads(6)
    with threadpool_limits(1, user_api="blas"):
        result = validate(args.months)
        result.to_csv(HERE / "validation.csv", index=False, lineterminator="\n")
        print(result.groupby("month").max_component_error_cny.max())
