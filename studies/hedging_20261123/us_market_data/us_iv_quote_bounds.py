"""Coherent option mark changes for the same series and date across fixed books."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from portfolio_methods.common_mark_bounds import upper
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.structural_tail_attribution import weights
from us_market_data.us_iv_proxy_source import YEARS, read_private

TOL = 3e-8


def structure(frame, ends):
    days = sorted(frame.start.unique())
    day_id = {s: i for i, s in enumerate(days)}
    by_contract = {}
    mids = {}
    for r in frame.itertuples():
        for label in (1,) if ends == "terminal" else (0, 1):
            date = r.terminal if label else r.start
            key = (date, r.optionid)
            price = (r.bid1, r.ask1) if label else (r.bid0, r.ask0)
            if key in mids:
                np.testing.assert_allclose(mids[key], price, atol=1e-12, rtol=0)
            mids[key] = price
            count = r.count1 if label else r.count0
            half = (price[1] - price[0]) / 2
            assert half >= 0
            if half:
                obs = by_contract.setdefault(key, {})
                assert day_id[r.start] not in obs
                obs[day_id[r.start]] = (
                    (1 if label else -1) * 1e6 * count * half / r.nominal
                )
    exclusive = np.zeros(len(days))
    shared = []
    uniform = np.zeros(len(days))
    quote_map = {}
    for key, v in by_contract.items():
        for i, amount in v.items():
            uniform[i] += amount
        if len(v) == 1:
            ((i, amount),) = v.items()
            exclusive[i] += abs(amount)
            quote_map[key] = (i, np.sign(amount))
        else:
            assert len(v) == 2 and np.prod(list(v.values())) < 0
            col = np.zeros(len(days))
            for i, amount in v.items():
                col[i] = amount
            quote_map[key] = (len(days) + len(shared), 1)
            shared.append(col)
    H = np.column_stack([np.diag(exclusive), *shared])
    assert np.all(np.abs(uniform) <= np.abs(H).sum(axis=1) + TOL)
    return days, H, uniform, len(shared), quote_map


def quote_replay(frame, ends, quote_map, q, bound=1.0):
    px = {}
    effect = {}
    for r in frame.itertuples():
        shift = 0.0
        for label in (1,) if ends == "terminal" else (0, 1):
            key = (r.terminal if label else r.start, r.optionid)
            bid, ask, count = (
                (r.bid1, r.ask1, r.count1) if label else (r.bid0, r.ask0, r.count0)
            )
            mid = (bid + ask) / 2
            alpha = 0.0
            if key in quote_map:
                col, sgn = quote_map[key]
                alpha = q[col] * sgn
            price = mid + (ask - bid) * alpha / 2
            assert abs(alpha) <= bound + TOL and bid - TOL <= price <= ask + TOL
            if key in px:
                np.testing.assert_allclose(price, px[key], atol=1e-12, rtol=0)
            px[key] = price
            shift += (1 if label else -1) * count * 100 * (price - mid)
        effect[r.start] = effect.get(r.start, 0.0) + shift * 10000 / r.nominal
    return pd.Series(effect).sort_index().to_numpy()


def delta(b, a, u):
    x = top_mean(np.array([b + u, a + u]))
    return x[1] - x[0]


def uniform_extrema(b, a, d):
    i, j = np.triu_indices(len(d), 1)
    moving = d[i] != d[j]
    i, j = i[moving], j[moving]
    crossings = np.concatenate([(loss[j] - loss[i]) / (d[i] - d[j]) for loss in (b, a)])
    q = np.unique(np.r_[-1.0, 0.0, 1.0, crossings[np.abs(crossings) < 1]])
    diff = top_mean(a + q[:, None] * d) - top_mean(b + q[:, None] * d)
    return dict(
        bid_bp=delta(b, a, -d),
        mid_bp=delta(b, a, np.zeros_like(d)),
        ask_bp=delta(b, a, d),
        uniform_min_bp=diff.min(),
        uniform_max_bp=diff.max(),
        uniform_min_q=q[diff.argmin()],
        uniform_max_q=q[diff.argmax()],
    )


def fixed_tail(b, a, H, r, v):
    n, p = H.shape
    constraints = sparse.hstack((H, -np.ones((n, 1)), -sparse.eye(n)), format="csr")
    c = np.r_[-v @ H, 1, np.full(n, 1 / (n * 0.05))]
    solution = linprog(
        c,
        A_ub=constraints,
        b_ub=-b,
        bounds=[(-r, r)] * p + [(None, None)] + [(0, None)] * n,
        method="highs",
    )
    if not solution.success:
        raise ValueError(solution.message)
    q = solution.x[:p]
    u = H @ q
    best = delta(b, a, u)
    assert np.abs(q).max() <= r + TOL and best >= v @ a - solution.fun - TOL
    return best, q


def extremum(b, a, H, r):
    width = np.abs(H).sum(axis=1) * r
    outer, ideal = upper(b, a, -width, width)
    candidate, q = fixed_tail(b, a, H, r, weights(a + ideal))
    assert candidate <= outer + TOL
    if outer - candidate > TOL:
        # The unconstrained witness can load a different book into the tail at the LP optimum.
        _, q2 = fixed_tail(b, a, H, r, weights(a + H @ q))
        value = delta(b, a, H @ q2)
        if value > candidate:
            candidate, q = value, q2
    return outer, candidate, q


def solve():
    frame = pd.concat([read_private(y) for y in YEARS])
    rows = []
    witnesses = []
    uniform = []
    conventions = []
    for period, part in (("pooled", frame), ("holdout", frame[frame.start >= "2014"])):
        for ends in ("terminal", "both"):
            days, H, d, shared, mapping = structure(part, ends)
            g = part.drop_duplicates("start").set_index("start").loc[days]
            b, a = g.base_loss.to_numpy(), g.alt_loss.to_numpy()
            point = delta(b, a, np.zeros(len(b)))
            base = dict(
                period=period,
                ends=ends,
                books=len(days),
                shared_contract_dates=shared,
                distinct_priced_cells=len(mapping),
                mid_es_change_bp=point,
                mean_net_gain_bp=g.gain.mean(),
            )
            uniform.append(base | uniform_extrema(b, a, d))
            if period == "pooled":
                choices = (
                    (("mid", 0), ("terminal_bid", -1), ("terminal_ask", 1))
                    if ends == "terminal"
                    else (("both_bid", -1), ("both_ask", 1))
                )
                for method, position in choices:
                    for date, base_loss, alt_loss, shift in zip(
                        days, b, a, position * d
                    ):
                        conventions.append(
                            dict(
                                signal=date,
                                method=method,
                                common_shift_bp=shift,
                                daily_loss_bp=base_loss + shift,
                                alt_loss_bp=alt_loss + shift,
                                net_gain_bp=base_loss - alt_loss,
                            )
                        )
            high, whi, hi = extremum(b, a, H, 1)
            neglo, wneglo, lo = extremum(a, b, H, 1)
            assert -neglo <= -wneglo + TOL and whi <= high + TOL
            lower, above = 0.0, 1.0
            if whi > 1e-9 and point < 0:
                for _ in range(9):
                    r = (lower + above) / 2
                    outer, inner, _ = extremum(b, a, H, r)
                    if outer <= 1e-9:
                        lower = r
                    elif inner > 1e-9:
                        above = r
                    else:
                        break
            elif high <= 1e-9:
                lower, above = 1.0, np.nan
            else:
                above = np.nan
            rows.append(
                base
                | dict(
                    min_outer_bp=-neglo,
                    min_feasible_bp=-wneglo,
                    max_feasible_bp=whi,
                    max_outer_bp=high,
                    no_positive_up_to=lower,
                    positive_at=above,
                    interval_width=above - lower,
                )
            )
            for sign, q, expected in (("minimum", lo, -wneglo), ("maximum", hi, whi)):
                u = H @ q
                np.testing.assert_allclose(
                    quote_replay(part, ends, mapping, q), u, atol=TOL, rtol=0
                )
                np.testing.assert_allclose(delta(b, a, u), expected, atol=TOL, rtol=0)
                # Each compressed exclusive scalar maps to a feasible common coefficient,
                # with the sign of that contract's one nonzero window loading.
                for day, orig, band, shift in zip(days, b, a, u):
                    witnesses.append(
                        dict(
                            period=period,
                            ends=ends,
                            side=sign,
                            start=day,
                            old_daily_bp=orig,
                            old_band_bp=band,
                            common_shift_bp=shift,
                        )
                    )
    for tag, records in (
        ("summary", rows),
        ("witnesses", witnesses),
        ("uniform", uniform),
    ):
        pd.DataFrame(records).to_csv(
            DATA / f"us_iv_quote_{tag}.csv", index=False, float_format="%.13g"
        )
    pd.DataFrame(conventions).to_csv(
        DATA / "us_iv_quote_conventions.csv", index=False, float_format="%.13g"
    )
    convention_bounds()
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    print(
        pd.DataFrame(uniform)[
            [
                "period",
                "ends",
                "bid_bp",
                "mid_bp",
                "ask_bp",
                "uniform_min_bp",
                "uniform_max_bp",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


def convention_bounds():
    from style_calendar_bounds import simultaneous
    from us_market_data.us_earlier_source import REGISTRY

    schedules = pd.DataFrame(
        [dict(signal=s, year=y) for y, starts in REGISTRY.items() for s in starts]
    )
    conv = pd.read_csv(DATA / "us_iv_quote_conventions.csv")
    out = pd.concat(
        [
            simultaneous(
                conv,
                schedules,
                block,
                ["method"],
                require_joint_coverage=True,
                strata_column="year",
            )
            for block in (3, 6)
        ]
    )
    out.to_csv(
        DATA / "us_iv_quote_convention_bounds.csv", index=False, float_format="%.13g"
    )
    print(
        out[["method", "block", "net_joint_lo", "es_joint_hi", "joint_pass"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    solve()
