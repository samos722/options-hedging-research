"""Independent cash-account replay plus checks of all published appendix values."""

import numpy as np
import pandas as pd
from engine import book_beta, calendar_inputs
from replay_books import (
    CACHE,
    GROUPS,
    HERE,
    MONTHS,
    NEW,
    NOTIONAL,
    RULESET,
    market_inputs,
    memberships,
    prepare_2025,
)


def charges(order, price, sd, adv):
    size = np.abs(order) * price
    root = np.sqrt(size * NOTIONAL / adv + 1e-10)
    return size * (
        np.where(order > 0, 0.0002, 0.0007)
        + 0.2 * sd * root * np.minimum(1, root / np.sqrt(0.001))
    )


def cash_replay(f, week, due, beta, industry, option, rule):
    n = len(beta)
    q = np.zeros(n)
    opened = np.zeros(n, bool)
    closed = np.zeros(n, bool)
    cash, costs, mark_change, peak, trades, stress = 0.0, 0.0, 0.0, 0.0, 0, False
    for d in range(1, len(week)):
        (
            prev_delta,
            width,
            prior,
            vol,
            adv,
            price,
            current_vol,
            current_adv,
            limit,
            observed,
            mark,
        ) = f[d].T
        expiry = d >= due
        target = np.zeros(n) if expiry else prev_delta
        dest = np.clip(q, target - width, target + width) if week[d] else q.copy()
        if rule == "drawdown_ww" and stress:
            dest = target.copy()
        dest[~opened] = target[~opened]
        if expiry:
            dest[:] = 0.0
        elif rule != "drawdown_ww":
            residual = (target - dest) * prior * beta
            buckets = industry if rule == "sector_edge" else np.zeros(n, int)
            for h in np.unique(buckets):
                group = buckets == h
                # Match the roster-order addition used for a marginal last fill.
                exposure = np.cumsum(residual[group])[-1]
                if abs(exposure) <= 0.015 * group.sum():
                    continue
                aligned = np.flatnonzero(group & (residual * exposure > 0))
                budget = abs(exposure) - 0.0075 * group.sum()
                gap = target[aligned] - dest[aligned]
                if rule == "liquid_edge":
                    unit = charges(
                        gap, prior[aligned], vol[aligned], adv[aligned]
                    ) / abs(residual[aligned])
                    for j in aligned[np.argsort(unit, kind="stable")]:
                        if budget <= 0:
                            break
                        fraction = min(1, budget / abs(residual[j]))
                        dest[j] += fraction * (target[j] - dest[j])
                        budget -= fraction * abs(residual[j])
                else:
                    dest[aligned] += (
                        min(1, budget / np.cumsum(abs(residual[aligned]))[-1])
                        * gap
                    )
        order = dest - q
        fill = (observed != 0) & (~closed) & ((order * limit) <= 0)
        order = np.where(fill, order, 0.0)
        fees = charges(order, price, current_vol, current_adv).sum()
        cash -= (order * price).sum() + fees + 0.02 / 252 * (q * prior * observed).sum()
        q[fill] = dest[fill]
        costs += fees
        mark_change += mark.sum()
        equity = cash + q @ price - mark_change
        peak = max(peak, equity)
        if (peak - equity) / n > 0.02:
            stress = True
        elif (peak - equity) / n < 0.01:
            stress = False
        traded = order != 0
        trades += traded.sum()
        opened |= traded
        if expiry:
            closed |= (observed != 0) & (q == 0)
        if closed.all():
            return np.array(
                [(cash + option.sum()) * NOTIONAL, costs * NOTIONAL, trades]
            )
    raise ValueError("unsettled reference book")


def check_month(m, z, market):
    rosters = dict(memberships(z, m))
    all_ids = np.unique(np.concatenate([rosters[g].ravel() for g in GROUPS]))
    quotes = {key: z[key][all_ids] for key in ("dm", "S", "sd", "adv", "lim", "mk")}
    market_data, week, due, options, *_ = calendar_inputs(quotes, market)
    with np.load(CACHE / f"{m}.npz") as results:
        for g in ("r50", "div", "ind_mat", "lowvol"):
            b = (m * 17) % 500
            ids = rosters[g][b]
            loc = np.searchsorted(all_ids, rosters[g])
            data = market_data[:, loc[b]]
            option = options[loc[b]]
            beta = book_beta(z["history"][all_ids], loc)[b]
            sector = z["industry"][ids]
            for j, rule in enumerate(NEW):
                check = cash_replay(data, week, due, beta, sector, option, rule)
                actual = results[g][b, -len(NEW) + j]
                np.testing.assert_allclose(check[:2], actual[:2], rtol=0, atol=0.002)
                np.testing.assert_equal(check[2], actual[2], err_msg=f"{m} {g} {rule}")


def check_scores():
    annual = pd.read_csv(HERE / "annual.csv")
    decisions = pd.read_csv(HERE / "decision_table.csv")
    assert len(annual) == 10 * 25 * 13 and len(decisions) == 10
    prior = HERE.parent / "20261123_cn_lowvol_rotation"
    old = pd.concat(
        [
            pd.read_csv(prior / f, dtype={"period": str})
            for f in ("development.csv", "later.csv", "interim2025.csv")
        ]
    )
    old = old[old.period.str.fullmatch(r"[0-9]{4}|2025_settled")].copy()
    old["year"] = old.period.str[:4].astype(int)
    joined = old.merge(
        annual[annual.group == "lowvol"],
        on=["year", "rule"],
        suffixes=("_previous", ""),
        validate="one_to_one",
    )
    assert len(joined) == 130
    np.testing.assert_allclose(
        joined.tail_cny_previous, joined.tail_cny, atol=0.002, rtol=0
    )
    np.testing.assert_allclose(
        joined.fees_saved_bp, joined.saved_cny / 30000, atol=1e-6, rtol=0
    )
    for g in GROUPS:
        ranked = pd.read_csv(HERE / "ranking.csv").query("group==@g")
        decision = decisions.query("group==@g").iloc[0]
        passed = ranked[ranked.passed == 13]
        if len(passed):
            assert passed.iloc[passed.gain_cny.argmax()].rule == decision.rule
        else:
            assert decision.rule == "daily"
        for year, a in annual[annual.group == g].groupby("year"):
            assert a.books.eq(5500 if year == 2025 else 6000).all()
            assert a.tail_books.eq(275 if year == 2025 else 300).all()
            np.testing.assert_allclose(a.gain_cny, a.saved_cny + a.other_cny, atol=1e-6)
            np.testing.assert_allclose(
                a.tail_gain_cny,
                a.tail_same_books_saved_cny + a.tail_cost_mix_cny + a.tail_other_cny,
                atol=1e-6,
            )
    for y in (2017, 2025):
        chosen = [RULESET.index(r) for r in decisions.rule]
        cash = [[] for _ in GROUPS]
        for m in range(1, 12 if y == 2025 else 13):
            with np.load(CACHE / f"{y * 100 + m}.npz") as f:
                for j, g in enumerate(GROUPS):
                    cash[j].append(f[g][:, [0, chosen[j]], :2])
        for j, g in enumerate(GROUPS):
            a = np.concatenate(cash[j])
            k = len(a) // 20
            bottom = [a[a[:, r, 0].argsort(kind="stable")[:k], r] for r in (0, 1)]
            record = annual[
                (annual.group == g)
                & (annual.rule == RULESET[chosen[j]])
                & (annual.year == y)
            ].iloc[0]
            np.testing.assert_allclose(
                bottom[1][:, 0].mean(), record.tail_cny, atol=1e-5, rtol=0
            )
            np.testing.assert_allclose(
                bottom[0][:, 1].mean() - bottom[1][:, 1].mean(),
                record.tail_saved_cny,
                atol=1e-5,
                rtol=0,
            )


if __name__ == "__main__":
    market = market_inputs()
    for m in (201506, 202003):
        with np.load(MONTHS / f"{m // 100}-{m % 100:02}.npz") as z:
            check_month(m, dict(z), market)
    for m, z in prepare_2025(market, GROUPS):
        if m == 202511:
            check_month(m, z, market)
            break
    check_scores()
    print(
        "Verified 48 independent policy/book cash replays, all ten winners and annual cost identities."
    )
