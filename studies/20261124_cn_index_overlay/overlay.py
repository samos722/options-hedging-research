"""Slow stock hedging plus a daily index position sized to the book's beta-weighted share gap.

Stock rules, samples, shuffles and book draws are those of the frequency-frontier study, so the
no-overlay controls must reproduce its ledgers. Book-level results go to the ignored outputs folder.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261124_cn_frequency_frontier"))
import frontier as base  # noqa: E402
from dynamic import lot_order, linear_fee
from frontier import DAILY, EVERY, BAND, WEEKEND, SHUFFLES, calendar_inputs, fee, market_inputs, reorder  # noqa: E402
from simulator import contract_terms  # noqa: E402

CACHE = ROOT / "outputs" / HERE.name
STOCK = ["daily", "every5", "every10", "week05", "band01"]
KIND = np.array([DAILY, EVERY, EVERY, WEEKEND, BAND])
PARAM = np.array([0.0, 5.0, 10.0, 0.05, 0.01])
SLOW = ["every5", "every10", "week05"]            # the stock rules that receive an overlay
OVERLAYS = ["ew_long_short", "csi500_long_short", "csi500_long_only"]
SAMPLES = ("roster", "outside", "y2025")
SIZES = {"r50": 50, "r100": 100}
BOOKS = 500


@njit(cache=True, parallel=True)
def positions(spot, sd, adv, limit, weekly, delta, fix, option, day, kinds, params, phase, units=None):
    """Holdings after each quote's trade, plus net P&L, cost and fills, per contract and stock rule."""
    n, width = spot.shape
    held = np.zeros((len(kinds), n, width))
    out = np.zeros((n, len(kinds), 3 if units is None else 4))
    for i in prange(n):
        for r in range(len(kinds)):
            linear = 0.0
            kind, p = kinds[r], params[r]
            q, pnl, cost, count, pending = 0.0, option[i], 0.0, 0, False
            for t in range(1, width):
                if day[i, t] < 0:
                    break
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                gap = target - q
                dest, due = target, False
                if count > 0 and not expiry:
                    if kind == EVERY:
                        due = (t + phase[i]) % int(p) == 0 or pending
                        dest = target if due else q
                    elif kind == BAND:
                        dest = target if abs(gap) > p else q
                    elif kind == WEEKEND:
                        dest = target if weekly[i, t] and abs(gap) > p else q
                order = dest - q
                if units is not None:
                    order = lot_order(order,q,expiry,units[i,t-1],units[i,t])
                    dest = q + order
                blocked = (limit[i,t] > 0 and order > 0) or (limit[i,t] < 0 and order < 0)
                if blocked:
                    dest, order = q, 0.0
                pending = due and blocked
                if order != 0.0:
                    c = fee(order, price, sd[i, t], adv[i, t])
                    pnl -= c
                    cost += c
                    if units is not None:
                        linear += linear_fee(order,price)
                    count += 1
                q = dest
                held[r, i, t] = q
                if expiry and q == 0.0:
                    break
            if units is not None:
                out[i,r,3] = linear
            out[i, r, 0], out[i, r, 1], out[i, r, 2] = pnl, cost, count
    return held, out


@njit(cache=True)
def by_market_day(held, spot, day, first, n_days):
    """Share gap of each slow rule against daily, valued at the previous quote, carried across non-quote days.

    Also returns the equal-weight return of the cohort on each market day.
    """
    rules, n, width = held.shape
    gap = np.zeros((rules - 1, n, n_days))
    total, count = np.zeros(n_days), np.zeros(n_days)
    for i in range(n):
        for t in range(1, width):
            if day[i, t] < 0:
                break
            d = day[i, t] - first
            total[d] += spot[i, t] / spot[i, t - 1] - 1.0
            count[d] += 1.0
            last = day[i, t + 1] - first if t + 1 < width and day[i, t + 1] >= 0 else d + 1
            for r in range(1, rules):
                value = (held[0, i, t] - held[r, i, t]) * spot[i, t - 1]
                if value != 0.0:
                    for e in range(d, min(last, n_days)):
                        gap[r - 1, i, e] = value
    return gap, np.where(count > 0, total / np.maximum(count, 1.0), 0.0)


@njit(cache=True, parallel=True)
def book_mean(values, ids):
    """Average the rows of `values` (contracts x days) over each book's members."""
    out = np.zeros((len(ids), values.shape[1]))
    for b in prange(len(ids)):
        for j in ids[b]:
            out[b] += values[j]
        out[b] /= ids.shape[1]
    return out


def index_returns(market):
    """CSI 500 close-to-close returns on the market calendar; CSI 300 fills the few sessions after the file ends."""
    def closes(name):
        return pd.read_csv(ROOT / f"data/prices/{name}.csv", parse_dates=["date"]).set_index("date").close

    main = closes("sh000905")
    spare = closes("sh000300")
    extra = json.loads((ROOT / "outputs/20261123_cn_lowvol_rotation/csi300_november.json").read_text(encoding="utf-8"))
    late = pd.Series({pd.Timestamp(row[0]): float(row[2]) for row in extra["data"]["sh000300"]["day"]}).sort_index()
    spare = pd.concat([spare, late[late.index > spare.index[-1]]])
    r_main = main.pct_change().reindex(market.index)
    r_spare = spare.pct_change().reindex(market.index)
    filled = r_main.where(r_main.notna(), r_spare)
    assert filled.iloc[1:].notna().all()
    return filled.fillna(0.0).to_numpy(), int(r_main.iloc[1:].isna().sum())


def betas(history, factor):
    """Slope of each name's pre-issuance daily returns on the factor, clipped; names without history get one."""
    f = factor - factor.mean()
    slope = history @ f / max(float(f @ f), 1e-15)
    return np.where(np.abs(history).sum(axis=1) > 0, np.clip(slope, 0.25, 2.0), 1.0)


def overlay(target, r, long_only):
    """P&L (after financing of longs) and turnover of the index position, per book."""
    e = np.maximum(target, 0.0) if long_only else target
    pnl = (e[:, :-1] * r[None, 1:]).sum(axis=1) - 0.02 / 252 * np.maximum(e[:, :-1], 0.0).sum(axis=1)
    drift = np.concatenate([np.zeros((len(e), 1)), e[:, :-1] * (1.0 + r[None, 1:])], axis=1)
    return pnl, np.abs(e - drift).sum(axis=1)


def cohort(z, month, market, sample, r_index):
    keep = ("S", "sd", "adv", "mk", "lim", "dm")
    n = len(z["S"])
    phase = np.random.default_rng([9100, month]).integers(0, 420, size=n)
    with np.load(base.CACHE / f"{sample}_{month}.npz") as saved:
        reference = saved["real"], saved["shuffled"]
    sessions = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    start = np.searchsorted(sessions, z["dm"][0, 0])
    window = r_index[start - 60 : start]
    beta_index = betas(z["history"], window)
    beta_ew = betas(z["history"], z["history"].mean(axis=0))
    real = calendar_inputs({k: z[k] for k in keep}, market)[4]
    first = int(real[10][0, 0])
    span = int(np.bincount(real[10][np.arange(n), real[8]] - first).argmax())  # the anniversary session
    results = {}
    for path in ["real", *range(SHUFFLES)]:
        spot, sd, adv, limit, weekly, delta, _w, _g, fix, option, day = real
        factor = r_index[first : day.max() + 1].copy()
        if path != "real":
            key = np.random.default_rng([9200, month, path]).random(len(market))
            spot = reorder(spot, day, fix, key)
            delta, _width, again, payoff = contract_terms(z["dm"], spot, sd, "anniversary")
            np.testing.assert_array_equal(again, fix)
            np.testing.assert_allclose(payoff, option, rtol=0, atol=1e-9)
            limit = np.zeros_like(limit)
            order = np.argsort(key[first + 1 : first + span + 1])
            before = np.prod(1 + factor[1 : span + 1])
            factor[1 : span + 1] = factor[1 : span + 1][order]
            assert abs(np.prod(1 + factor[1 : span + 1]) / before - 1) < 1e-9
        held, out = positions(spot, sd, adv, limit, weekly, delta, fix, option, day, KIND, PARAM, phase)
        target = reference[0] if path == "real" else reference[1][path]
        columns = [base.RULES.index(rule) for rule in STOCK]
        mask = np.ones(n, bool)
        if len(target) != n:  # contracts the frontier study dropped as unsettled
            mask[:] = False
            j = 0
            for i in range(n):
                if j < len(target) and abs(out[i, 0, 0] - target[j, 0, 0]) < 1e-12:
                    mask[i] = True
                    j += 1
            assert j == len(target)
        np.testing.assert_allclose(out[mask], target[:, columns], rtol=0, atol=1e-9)
        gap, ew = by_market_day(held, spot, day, first, len(factor))
        gap = gap[:, mask]
        books = {}
        for j, (group, names) in enumerate(SIZES.items()):
            rng = np.random.default_rng([9300, month, j, SAMPLES.index(sample)])
            ids = np.argsort(rng.random((BOOKS, int(mask.sum()))), axis=1)[:, :names]
            stock = book_mean(np.ascontiguousarray(out[mask].reshape(int(mask.sum()), -1)), ids)
            extra = np.zeros((BOOKS, len(SLOW), len(OVERLAYS), 2))
            for r in range(len(SLOW)):
                by_ew = book_mean(np.ascontiguousarray(beta_ew[mask, None] * gap[r]), ids)
                by_index = book_mean(np.ascontiguousarray(beta_index[mask, None] * gap[r]), ids)
                for o, (exposure, series, long_only) in enumerate((
                    (by_ew, ew, False), (by_index, factor, False), (by_index, factor, True))):
                    extra[:, r, o, 0], extra[:, r, o, 1] = overlay(exposure, series, long_only)
            books[group] = (stock.reshape(BOOKS, len(STOCK), 3), extra)
        results[path] = books
    return results


def cohorts(market):
    """Yield (sample, month, inputs) for the three samples, with the pre-issuance return history attached."""
    keys = ("S", "sd", "adv", "mk", "lim", "dm", "history")
    for path in sorted(base.MONTHS.glob("*.npz")):
        with np.load(path, allow_pickle=True) as source:
            z = dict(source)
        live = z["dm"][:, 0] == z["first_session"]
        yield "roster", int(path.stem.replace("-", "")), {k: z[k][live] for k in keys}
    for month, z in base.prepare_2025(market, base.GROUPS):
        live = z["dm"][:, 0] == z["first_session"]
        yield "y2025", month, {k: z[k][live] for k in keys}
        if month == 202511:
            break
    universe = base.universe
    panel = universe.load_panel()
    code = panel.stkcd.to_numpy()
    edges = np.concatenate([[0], np.flatnonzero(code[1:] != code[:-1]) + 1, [len(panel)]])
    bounds = {code[lo]: (lo, hi) for lo, hi in zip(edges[:-1], edges[1:])}
    sessions = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    returns = universe.calendar_returns(panel, sessions[(sessions >= panel.day.min()) & (sessions <= panel.day.max())])
    for month in universe.MAIN:
        z, *_ = universe.month_inputs(panel, bounds, returns, market, month)
        outside = ~z["in_roster"]
        yield "outside", month, {k: z[k][outside] for k in keys}


def main():
    market = market_inputs()
    r_index, substituted = index_returns(market)
    print("sessions using CSI 300 in place of CSI 500:", substituted, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for sample, month, z in cohorts(market):
        target = CACHE / f"{sample}_{month}.npz"
        if target.exists():
            continue
        results = cohort(z, month, market, sample, r_index)
        payload = {}
        for path, books in results.items():
            for group, (stock, extra) in books.items():
                payload[f"{path}_{group}_stock"] = stock
                payload[f"{path}_{group}_overlay"] = extra
        np.savez_compressed(target, **payload)
        print(sample, month, flush=True)


if __name__ == "__main__":
    main()
