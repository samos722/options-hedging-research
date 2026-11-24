"""Replicate the original low-volatility books and test preregistered trading rules."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261123_cn_portfolio_recommendations"))
from evaluate import BOOKS, memberships
from inputs import MONTHS, P3, date_table
from simulator import NOTIONAL, contract_terms

RULES = (
    "daily",
    "band02",
    "ww300",
    "narrow005",
    "narrow01",
    "asymmetric",
    "ww_daily",
    "wings",
    "partial",
    "confirm",
    "elapsed",
)
BOOK_BP = NOTIONAL * 100 / 10000


def rolled_delta(dm, spot, sd):
    """Today's remaining term with the previous observed close and volatility."""
    offset, days, anniv = date_table(dm)
    tau = (
        anniv[dm[:, 0] - offset, None] - days[np.maximum(dm[:, 1:] - offset, 0)]
    ) / 365
    active = (tau > 0) & (dm[:, 1:] > 0)
    tau = np.where(active, tau, 1.0)
    price = np.where(active, spot[:, :-1], 1.0)
    vol = np.where(active, sd[:, :-1] * math.sqrt(252), 1.0)
    scale = np.maximum(vol * np.sqrt(tau), 1e-14)
    d1 = (np.log(price) + (0.02 + 0.5 * vol**2) * tau) / scale
    answer = np.zeros_like(spot)
    answer[:, 1:] = np.where(active, ndtr(d1), 0)
    return answer


@njit(cache=True)
def next_holding(rule, q, target, width, weekly, prev_gap, rolled):
    gap = target - q
    if rule == 0:
        return target
    if rule == 1:
        return target if abs(gap) > 0.02 else q
    if rule == 2 or rule == 6:
        if rule == 6 or weekly:
            return min(max(q, target - width), target + width)
        return q
    if rule == 3 or rule == 4:
        return target if abs(gap) > (0.005 if rule == 3 else 0.01) else q
    if rule == 5:
        return target if gap > 0.005 or gap < -0.01 else q
    if rule == 7:
        return target if 0.1 <= target <= 0.9 or abs(gap) > 0.01 else q
    if rule == 8:
        return q + 0.5 * gap if abs(gap) <= 0.02 else target
    if rule == 9:
        return target if gap * prev_gap > 0 or abs(gap) > 0.02 else q
    return rolled  # elapsed


@njit(cache=True)
def ledgers(spot, sd, adv, limit, weekly, dm, delta, width, fix, option, rolled, rules):
    # Fields are net cash, execution fees and impact, fills, final cash date.
    out = np.zeros((len(spot), len(rules), 4))
    for i in range(len(spot)):
        life = np.sum(dm[i] > 0)
        for j, rule in enumerate(rules):
            q, pnl, fees, count = 0.0, option[i], 0.0, 0
            prev_gap, opened = 0.0, False
            for t in range(1, life):
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                new = target
                if opened and not expiry:
                    new = next_holding(
                        rule,
                        q,
                        target,
                        width[i, t - 1],
                        weekly[i, t],
                        prev_gap,
                        rolled[i, t],
                    )
                prev_gap = target - q
                order = new - q
                if (limit[i, t] > 0 and order > 0) or (limit[i, t] < 0 and order < 0):
                    new, order = q, 0.0
                if order:
                    size = abs(order) * price
                    root = math.sqrt(size * NOTIONAL / adv[i, t] + 1e-10)
                    cost = size * (
                        (0.0002 if order > 0 else 0.0007)
                        + 0.2 * sd[i, t] * root * min(1.0, root / math.sqrt(0.001))
                    )
                    pnl -= cost
                    fees += cost
                    count += 1
                    opened = True
                q = new
                if expiry and q == 0:
                    out[i, j, 3] = dm[i, t]
                    break
            out[i, j, 0] = pnl * NOTIONAL
            out[i, j, 1] = fees * NOTIONAL
            out[i, j, 2] = count
    return out


def score_month(z, month, rules, replay):
    ids = next(ids for name, ids in memberships(z, month) if name == "lowvol")
    if ids.shape != (500, 100) or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError(f"Invalid book roster {month}")
    unique, loc = np.unique(ids, return_inverse=True)
    loc = loc.reshape(ids.shape)
    spot, sd, adv = (z[k][unique].astype(float) for k in ("S", "sd", "adv"))
    dm = z["dm"][unique]
    delta, width, fix, option = contract_terms(dm, spot, sd, "anniversary")
    out = ledgers(
        spot,
        sd,
        adv,
        z["lim"][unique],
        z["mk"][unique],
        dm,
        delta,
        width,
        fix,
        option,
        rolled_delta(dm, spot, sd),
        np.asarray(rules),
    )
    if not np.isfinite(out).all() or (out[:, :, 3] == 0).any():
        raise ValueError(f"Nonfinite or unsettled contract in {month}")
    book = out[loc, :, :3].sum(axis=1)
    if replay:
        with np.load(BOOKS / f"{month // 100}-{month % 100:02d}.npz") as src:
            base = src["lowvol"][0, 1, [0, 1, 3], :, :].transpose(1, 0, 2)
        np.testing.assert_allclose(book[:, :3, 0], base[:, :, 0], atol=0.001, rtol=0)
        np.testing.assert_array_equal(book[:, :3, 2], base[:, :, 1])
        np.testing.assert_array_equal(out[loc, :3, 3].max(axis=1), base[:, :, 2])
    return book


def annual(year, months, rules):
    if len(months) != 12:
        raise ValueError(f"Incomplete issuance year {year}")
    net, cost, fills = np.moveaxis(np.concatenate(months), -1, 0)
    if net.shape != (6000, len(rules)):
        raise ValueError(f"Missing books {year}")
    records = []
    for fraction in (1.0, 0.5):
        pnl = net + (1 - fraction) * cost
        tail = np.partition(pnl, 299, axis=0)[:300].mean(axis=0)
        np.testing.assert_allclose(
            tail, np.sort(pnl, axis=0)[:300].mean(axis=0), rtol=0, atol=1e-6
        )
        for j, rule in enumerate(rules):
            records.append(
                dict(
                    year=year,
                    rule=RULES[rule],
                    cost_fraction=fraction,
                    books=6000,
                    tail_books=300,
                    daily_tail_cny=tail[0],
                    tail_cny=tail[j],
                    tail_gain_bp=(tail[j] - tail[0]) / BOOK_BP,
                    mean_gain_bp=(pnl[:, j] - pnl[:, 0]).mean() / BOOK_BP,
                    fees_saved_bp=fraction * (cost[:, 0] - cost[:, j]).mean() / BOOK_BP,
                    fills_per_name=fills[:, j].mean() / 100,
                )
            )
    return records


def write(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.9f")


def fit():
    records = []
    rules = list(range(len(RULES)))
    for year in range(2013, 2025):
        books = []
        for m in range(1, 13):
            with np.load(MONTHS / f"{year}-{m:02d}.npz") as z:
                books.append(score_month(z, year * 100 + m, rules, True))
        records.extend(annual(year, books, rules))
        print(f"Verified all three control books through {year}", flush=True)
    frame = pd.DataFrame(records)
    write(frame, "annual.csv")
    main = frame[frame.cost_fraction == 1]
    summary = main.groupby("rule", sort=False).agg(
        pass_years=("tail_gain_bp", lambda x: (x > 0).sum()),
        worst_tail_bp=("tail_gain_bp", "min"),
        mean_gain_bp=("mean_gain_bp", "mean"),
        fees_saved_bp=("fees_saved_bp", "mean"),
        fills_per_name=("fills_per_name", "mean"),
    )
    summary["worst_year"] = (
        main.loc[main.groupby("rule").tail_gain_bp.idxmin()].set_index("rule").year
    )
    write(summary.reset_index(), "summary.csv")
    new = summary.loc[list(RULES[3:])]
    eligible = new[new.pass_years == 12].sort_values(
        ["mean_gain_bp", "fills_per_name"], ascending=[False, True]
    )
    nearest = new.sort_values(
        ["pass_years", "worst_tail_bp", "mean_gain_bp"], ascending=False
    )
    recommended = eligible.index[0] if len(eligible) else "daily"
    chosen = recommended if len(eligible) else nearest.index[0]
    decision = dict(
        recommended=recommended, eligible=list(eligible.index), holdout_candidate=chosen
    )
    (HERE / "selection.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(decision)


def holdout():
    chosen = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))[
        "holdout_candidate"
    ]
    rules = [0, RULES.index(chosen)]
    meta = pd.read_csv(P3 / "dl9_callH12_real_meta.csv", dtype=str)
    industry = (
        pd.read_csv(
            P3 / "final_book314/feats_late.csv", dtype=str, usecols=["code", "ind"]
        )
        .drop_duplicates("code")
        .set_index("code")
        .ind
    )
    fields = ("S", "sd", "adv", "lim", "mk")
    folder = P3 / "final_pre313"
    with np.load(folder / "arr_h12.npz", allow_pickle=True) as z:
        np.testing.assert_array_equal(meta.window, z["window"].astype(str))
        paths = {k: z[k] for k in fields}
    with np.load(folder / "cal_h12.npz") as z:
        dates, cal, rc, cidx, first = (
            z[k] for k in ("dm", "cal", "Rc", "cidx", "first")
        )
    np.testing.assert_array_equal(meta.code, np.unique(meta.code)[cidx])
    books = []
    for m in range(1, 13):
        label, month = f"2012-{m:02d}", 201200 + m
        rows = np.flatnonzero(meta.window == label)
        codes = meta.code.iloc[rows]
        if codes.duplicated().any() or not codes.isin(industry.index).all():
            raise ValueError(f"Invalid source names {label}")
        start = np.searchsorted(cal, month * 100 + 1)
        if start < 60:
            raise ValueError(f"Incomplete ranking history {label}")
        idx = cidx[rows]
        hist = rc[idx, start - 60 : start].astype(float)
        hist -= hist.mean(axis=1, keepdims=True)
        hist[start - first[idx] < 20] = 0.0
        chunk = {k: paths[k][rows] for k in fields}
        chunk.update(
            dm=dates[rows],
            history=hist,
            first_session=cal[start],
            industry=industry.loc[codes].to_numpy(),
        )
        books.append(score_month(chunk, month, rules, False))
    frame = pd.DataFrame(annual(2012, books, rules))
    write(frame, "holdout2012.csv")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "holdout"))
    args = parser.parse_args()
    fit() if args.stage == "fit" else holdout()
