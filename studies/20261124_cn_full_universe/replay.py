"""Replay the unchanged annual hedging rules on every surviving Shenzhen A-share, month by month.

Inputs come from the local CSMAR daily panel. Per-contract ledgers stay in the ignored outputs folder.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261123_cn_book_risk"))
from replay_books import MONTHS, fixed_band, market_inputs, periodic  # noqa: E402
from dynamic import separate  # noqa: E402
from engine import calendar_inputs  # noqa: E402
from simulator import NOTIONAL  # noqa: E402

SOURCE = ROOT / "outputs/data_validation_20261123/china_historical_universe"
CACHE = ROOT / "outputs" / HERE.name
WEIGHTS = {20: 0.15, 60: 0.25, 120: 0.30, 250: 0.30}
RULES = ["daily", "band02", "week05", "ww300", "five", "seven", "partial", "policy_switch", "policy_band", "gamma_band"]
SLOT = {"daily": 0, "ww300": 1, "partial": 2, "policy_switch": 10, "week05": 17, "policy_band": 19, "gamma_band": 20}
MAIN = [100 * y + m for y in range(2019, 2025) for m in range(1, 13)]
EXTRA = [201400 + m for m in range(7, 13)] + [201800 + m for m in range(2, 13)]
WIDTH = 260


def load_panel():
    """One row per stock and traded day, with backward-looking volatility, turnover and limit flags."""
    path = CACHE / "panel.parquet"
    if path.exists():
        return pd.read_parquet(path)
    columns = ["stkcd", "trddt", "dnshrtrd", "dnvaltrd", "adjprcwd", "clsprc", "limitdown", "limitup"]
    frames = [pd.read_csv(p, usecols=columns, dtype={"stkcd": str}) for p in sorted(SOURCE.glob("shenzhen_a_*.csv"))]
    q = pd.concat(frames, ignore_index=True)
    q = q[(q.dnshrtrd > 0) & q.adjprcwd.notna()].copy()  # one 2025 code change has no adjusted price
    q["day"] = q.trddt.str.replace("-", "").astype(np.int32)
    q["era"] = (q.day >= 20170101).astype(np.int8)  # 2016 is absent; never roll across the gap
    q = q.sort_values(["stkcd", "day"], kind="stable").reset_index(drop=True)
    assert not q.duplicated(["stkcd", "day"]).any() and (q.adjprcwd > 0).all()
    key = [q.stkcd, q.era]
    log_return = np.log(q.adjprcwd).groupby(key).diff()
    q["sd"] = sum(
        w * log_return.groupby(key).rolling(k).std().reset_index(level=[0, 1], drop=True).sort_index()
        for k, w in WEIGHTS.items()
    )
    mean20 = q.dnvaltrd.groupby(key).rolling(20, min_periods=5).mean().reset_index(level=[0, 1], drop=True).sort_index()
    q["adv"] = mean20.groupby(key).shift(1).clip(lower=1e6)
    q["lim"] = np.where(q.clsprc == q.limitup, 1, np.where(q.clsprc == q.limitdown, -1, 0)).astype(np.int8)
    q["band"] = (q.limitup / q.limitdown).astype(np.float32)
    q["prior_quotes"] = q.groupby(key).cumcount().astype(np.int32)
    keep = q[["stkcd", "day", "era", "adjprcwd", "sd", "adv", "lim", "band", "prior_quotes"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    keep.to_parquet(path, index=False)
    return keep


def calendar_returns(panel, sessions):
    """Daily returns on the market calendar; a suspended or unlisted day returns zero."""
    wide = panel.pivot(index="day", columns="stkcd", values="adjprcwd").reindex(sessions)
    change = wide.ffill().pct_change(fill_method=None)
    change[wide.isna()] = 0.0
    return change.fillna(0.0)


def month_inputs(panel, bounds, returns, market, month):
    sessions = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    d0 = sessions[np.searchsorted(sessions, month * 100 + 1)]
    assert d0 // 100 == month
    anniversary = int((pd.Timestamp(str(d0)) + pd.DateOffset(years=1)).strftime("%Y%m%d"))
    weeks = set(market.groupby(market.index.to_period("W-SUN")).tail(1).index.strftime("%Y%m%d").astype(int))
    with np.load(MONTHS / f"{month // 100}-{month % 100:02d}.npz", allow_pickle=True) as old:
        roster = set(old["code"][old["dm"][:, 0] == old["first_session"]].astype(str))
    day, price, sd, adv, lim = (panel[c].to_numpy() for c in ("day", "adjprcwd", "sd", "adv", "lim"))
    era, band, prior = (panel[c].to_numpy() for c in ("era", "band", "prior_quotes"))
    rows, dropped = [], dict(no_history=0, special_treatment=0, not_surviving=0, unsettled=0)
    for code, (lo, hi) in bounds.items():
        i = lo + np.searchsorted(day[lo:hi], d0)
        if i >= hi or day[i] != d0:
            continue
        if prior[i] < 251 or not np.isfinite(sd[i]) or not np.isfinite(adv[i]):
            dropped["no_history"] += 1
        elif not band[i] > 1.12:
            dropped["special_treatment"] += 1
        elif day[hi - 1] < 20251201:
            dropped["not_surviving"] += 1
        else:
            same_era = lo + np.searchsorted(era[lo:hi], era[i], side="right")  # stop at the 2016 gap
            j = min(same_era, i + WIDTH)
            if day[j - 1] < anniversary:
                dropped["unsettled"] += 1
            else:
                rows.append((code, i, j))
    n = len(rows)
    z = dict(
        S=np.zeros((n, WIDTH)), sd=np.zeros((n, WIDTH), np.float32), adv=np.zeros((n, WIDTH), np.float32),
        lim=np.zeros((n, WIDTH), np.float32), dm=np.zeros((n, WIDTH), np.int32),
    )
    for r, (_code, i, j) in enumerate(rows):
        z["S"][r, : j - i] = price[i:j] / price[i]
        z["sd"][r, : j - i], z["adv"][r, : j - i], z["lim"][r, : j - i], z["dm"][r, : j - i] = sd[i:j], adv[i:j], lim[i:j], day[i:j]
    assert np.isfinite(z["sd"]).all() and np.isfinite(z["adv"]).all()
    z["mk"] = np.isin(z["dm"], list(weeks))
    z["code"] = np.array([c for c, _, _ in rows])
    z["in_roster"] = np.array([c in roster for c in z["code"]])
    before = np.searchsorted(sessions, d0)
    history = returns.loc[sessions[before - 60 : before], z["code"]].to_numpy().T
    z["history"] = history - history.mean(axis=1, keepdims=True)
    return z, d0, dropped, len(roster)


def replay(z, market, month):
    _data, _week, _due, option, args, *_ = calendar_inputs(z, market)
    spot, sd, adv, lim, wk, delta, _width, _gamma, fix, _option, day = args
    single = separate(*args, market.stress.to_numpy(), market.easing.to_numpy(), True)
    slots = periodic(spot, sd, adv, lim, wk, delta, fix, option, day)
    band = fixed_band(spot, sd, adv, lim, delta, fix, option, day)
    # A position blocked at the limit past the last available quote cannot be closed inside the panel.
    settled = (single[:, :, 3] > 0).all(axis=1) & (slots[:, :, 3] > 0).all(axis=1)
    n = len(spot)
    phase5 = np.random.default_rng([9000, 5, month]).integers(5, size=n)
    phase7 = 5 + np.random.default_rng([9000, 7, month]).integers(7, size=n)
    out = np.empty((n, len(RULES), 2))
    for r, rule in enumerate(RULES):
        if rule in SLOT:
            out[:, r] = single[:, SLOT[rule], :2]
        elif rule == "band02":
            out[:, r] = band[:, :2]
        else:
            out[:, r] = slots[np.arange(n), phase5 if rule == "five" else phase7, :2]
    assert np.isfinite(out).all() and (out[:, :, 1] >= 0).all()
    return out, settled


def compare_with_archive(z, month):
    """Same contracts, two data sources: how far apart are the model inputs?"""
    with np.load(MONTHS / f"{month // 100}-{month % 100:02d}.npz", allow_pickle=True) as old:
        position = {c: i for i, c in enumerate(old["code"].astype(str))}
        pairs = [(r, position[c]) for r, c in enumerate(z["code"]) if c in position]
        new, arc = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        same = (z["dm"][new, :200] == old["dm"][arc, :200]).all(axis=1)
        new, arc = new[same], arc[same]
        return dict(
            month=month,
            roster_contracts=len(pairs),
            same_quote_dates=int(same.sum()),
            price_path_median_gap=float(np.median(np.abs(z["S"][new, :200] / old["S"][arc, :200] - 1).max(axis=1))),
            price_path_p95_gap=float(np.quantile(np.abs(z["S"][new, :200] / old["S"][arc, :200] - 1).max(axis=1), 0.95)),
            sd_median_gap=float(np.median(np.abs(z["sd"][new, :200] - old["sd"][arc, :200]).max(axis=1))),
            adv_median_gap=float(np.median(np.abs(z["adv"][new, :200] / old["adv"][arc, :200] - 1).max(axis=1))),
            limit_flag_agreement=float((z["lim"][new, :200] == old["lim"][arc, :200]).mean()),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*", help="issuance months as YYYYMM")
    months = parser.parse_args().only or MAIN + EXTRA
    market = market_inputs()
    panel = load_panel()
    starts = np.flatnonzero(panel.stkcd.to_numpy()[1:] != panel.stkcd.to_numpy()[:-1]) + 1
    edges = np.concatenate([[0], starts, [len(panel)]])
    bounds = {panel.stkcd.iat[lo]: (lo, hi) for lo, hi in zip(edges[:-1], edges[1:])}
    sessions = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    returns = calendar_returns(panel, sessions[(sessions >= panel.day.min()) & (sessions <= panel.day.max())])
    coverage, checks = [], []
    for month in months:
        z, d0, dropped, roster = month_inputs(panel, bounds, returns, market, month)
        ledger, ok = replay(z, market, month)
        dropped["blocked_at_expiry"] = int((~ok).sum())
        np.savez_compressed(
            CACHE / f"{month}.npz", code=z["code"][ok], in_roster=z["in_roster"][ok], ledger=ledger[ok],
            adv0=z["adv"][ok, 0], vol60=z["history"][ok].std(axis=1), limit_days=(z["lim"][ok] != 0).sum(axis=1),
        )
        coverage.append(dict(month=month, first_session=d0, contracts=int(ok.sum()), in_roster=int(z["in_roster"][ok].sum()),
                             archived_roster=roster, **dropped))
        checks.append(compare_with_archive(z, month))
        print("Settled", month, int(ok.sum()), "blocked", int((~ok).sum()), flush=True)
    if not parser.parse_args().only:
        pd.DataFrame(coverage).to_csv(HERE / "coverage.csv", index=False, lineterminator="\n")
        pd.DataFrame(checks).to_csv(HERE / "input_comparison.csv", index=False, lineterminator="\n", float_format="%.6g")


if __name__ == "__main__":
    assert NOTIONAL == 3_000_000
    main()
