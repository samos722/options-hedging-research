"""Attribute published winners' paired mean gains, using executed shares before each return."""

import numpy as np
import pandas as pd
from engine import calendar_inputs, fee, weekday_target
from numba import njit
from replay_books import (
    CACHE,
    GROUPS,
    HERE,
    MONTHS,
    NOTIONAL,
    RULESET,
    market_inputs,
    memberships,
    prepare_2025,
)

# These are the distinct execution methods of the ten published winners.
METHODS = ("daily", "ww300", "policy_switch", "policy_band", "gamma_band")
COLUMNS = (
    "stock",
    "financing_saved",
    "trading_saved",
    "reversal_5",
    "continuation_5",
    "unclassified_5",
    "more_stock",
    "less_stock",
)


@njit(cache=True)
def flows(spot, sd, adv, limit, weekly, delta, width, gamma, fix, day, easing):
    out = np.zeros((len(spot), len(METHODS), len(COLUMNS)))
    for i in range(len(spot)):
        shares = np.zeros(len(METHODS))
        opened = np.zeros(len(METHODS), np.bool_)
        for t in range(1, spot.shape[1]):
            if day[i, t] < 0:
                break
            previous, price = spot[i, t - 1], spot[i, t]
            move = price - previous
            recent = previous - spot[i, t - 6] if t >= 6 else 0.0
            fund = 0.02 / 252 * previous
            base_shares = shares[0]
            base_fee = 0.0
            expiry = t >= fix[i]
            for j in range(len(METHODS)):
                q = shares[j]
                target = 0.0 if expiry else delta[i, t - 1]
                dest = target
                if opened[j] and not expiry and j != 0:
                    easing_window = easing[day[i, t] - 1]
                    if (
                        j == 1
                        or (j in (2, 3) and easing_window)
                        or (j == 4 and gamma[i, t - 1])
                    ):
                        dest = weekday_target(q, target, width[i, t - 1], weekly[i, t])
                    elif j == 2:
                        dest = (
                            q + 0.5 * (target - q)
                            if abs(target - q) <= 0.02
                            else target
                        )
                    else:
                        dest = target if weekly[i, t] and abs(target - q) > 0.05 else q
                order = dest - q
                charge = 0.0
                if order != 0 and order * limit[i, t] <= 0:
                    charge = fee(order, price, sd[i, t], adv[i, t])
                    shares[j] = dest
                    opened[j] = True
                if j == 0:
                    base_fee = charge
                holding = q - base_shares
                mark = holding * move
                out[i, j, 0] += mark
                out[i, j, 1] -= holding * fund
                out[i, j, 2] += base_fee - charge
                if move * recent < 0:
                    out[i, j, 3] += mark
                elif move * recent > 0:
                    out[i, j, 4] += mark
                else:
                    out[i, j, 5] += mark
                out[i, j, 6 if holding > 0 else 7] += mark
            if expiry and np.all(shares == 0.0):
                break
    return out * NOTIONAL


def month_rows(z, month, market, winners):
    groups = {g: ids for g, ids in memberships(z, month) if g in GROUPS}
    unique = np.unique(np.concatenate([ids.ravel() for ids in groups.values()]))
    sub = {k: z[k][unique] for k in ("S", "sd", "adv", "mk", "lim", "dm")}
    args = calendar_inputs(sub, market)[4]
    spot, sd, adv, limit, weekly, delta, width, gamma, fix, _, day = args
    parts = flows(
        spot,
        sd,
        adv,
        limit,
        weekly,
        delta,
        width,
        gamma,
        fix,
        day,
        market.easing.to_numpy(),
    )
    rows = []
    with np.load(CACHE / f"{month}.npz") as ledger:
        for g in GROUPS:
            ids = groups[g]
            rule = winners.loc[g, "rule"]
            a = parts[np.searchsorted(unique, ids), METHODS.index(rule)].sum(axis=1)
            book = ledger[g]
            j = RULESET.index(rule)
            net = book[:, j, 0] - book[:, 0, 0]
            saved = book[:, 0, 1] - book[:, j, 1]
            np.testing.assert_allclose(a[:, :3].sum(axis=1), net, rtol=0, atol=0.001)
            np.testing.assert_allclose(a[:, 2], saved, rtol=0, atol=0.001)
            np.testing.assert_allclose(
                a[:, 3:6].sum(axis=1), a[:, 0], rtol=0, atol=0.001
            )
            np.testing.assert_allclose(
                a[:, 6:].sum(axis=1), a[:, 0], rtol=0, atol=0.001
            )
            rows.append(
                dict(
                    group=g,
                    rule=rule,
                    names=ids.shape[1],
                    month=month,
                    gain=net.mean(),
                    **dict(zip(COLUMNS, a.mean(axis=0), strict=True)),
                )
            )
    return rows


def main():
    winners = pd.read_csv(HERE / "decision_table.csv").set_index("group")
    market = market_inputs()
    rows = []
    for path in sorted(MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-", ""))
        if 201301 <= m <= 202412:
            with np.load(path) as z:
                rows.extend(month_rows(dict(z), m, market, winners))
    for m, z in prepare_2025(market, GROUPS):
        rows.extend(month_rows(z, m, market, winners))
        if m == 202511:
            break
    monthly = pd.DataFrame(rows)
    assert monthly.groupby("group").size().eq(155).all() and len(monthly) == 155 * 10
    monthly["year"] = monthly.month // 100
    keys = ["group", "rule", "names"]
    columns = ["gain", *COLUMNS]
    # Every monthly cohort has exactly 500 books. Issuance year 2025 has 11 cohorts.
    annual = monthly.groupby(keys + ["year"], sort=False)[columns].mean().reset_index()
    full = (
        monthly.groupby(keys, sort=False)[columns]
        .mean()
        .reset_index()
        .assign(year="all")
    )
    checks = full.set_index("group").loc[winners.index]
    np.testing.assert_allclose(checks.gain, winners.gain_cny, atol=0.001, rtol=0)
    np.testing.assert_allclose(
        checks.trading_saved, winners.saved_cny, atol=0.001, rtol=0
    )
    output = pd.concat([full, annual], ignore_index=True)
    output = output[keys + ["year"] + columns].rename(
        columns={c: c + "_cny" for c in columns}
    )
    output.to_csv(
        HERE / "gain_attribution.csv",
        index=False,
        float_format="%.6f",
        lineterminator="\n",
    )
    print("Matched 775,000 paired books. Contributions in yuan per book.")


if __name__ == "__main__":
    main()
