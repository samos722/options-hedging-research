"""Rebuild the frozen May 2015 issuance batch and audit historical hedge ledgers.

Run from any directory with Python 3, NumPy, pandas and SciPy. No historical
engine imports. Main accounting uses the archive's direction-of-limit flags;
the raw-close reconstruction is an independent diagnostic.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P3 = ROOT / "outputs/stocks/grid711/p3"
MONTH = "2015-05"
DAYS = 260
TERM = 252
RATE = 0.02
WEIGHTS = {20: 0.15, 60: 0.25, 120: 0.30, 250: 0.30}


def read_quote(folder, code, cols):
    f = ROOT / folder / f"{code}.csv"
    if not f.exists():
        return None
    with f.open("rb") as stream:
        if not stream.readline(80).startswith(b"date,"):
            return None
    return pd.read_csv(f, usecols=["date", *cols], parse_dates=["date"]).set_index("date").sort_index()


def quote(code, raw=False):
    cols = ["close"] if raw else ["close", "amount"]
    kind = "stocks_raw" if raw else "stocks"
    ext = read_quote(f"data_ext/{kind}", code, cols)
    if ext is not None:
        return ext, "combined"
    early = read_quote("data/pre289/" + ("raw" if raw else "hfq"), code, cols)
    late = read_quote(f"data/{kind}", code, cols)
    assert early is not None, code
    if late is None:
        assert raw, code
        return early, "early_only"
    pieces = [early.loc[early.index < "2016-01-04"], late.loc["2016-01-04":]]
    # IPOs after the splice can have an empty early slice; omit it explicitly
    # so pandas dtype inference does not depend on deprecated empty-concat rules.
    nonempty = [piece for piece in pieces if len(piece)]
    return (pd.concat(nonempty) if nonempty else late.iloc[:0]), "spliced"


def date_int(index):
    return index.year.to_numpy() * 10_000 + index.month.to_numpy() * 100 + index.day.to_numpy()


def reconstruct(code, st):
    table, adjusted_source = quote(code)
    raw, raw_source = quote(code, raw=True)
    start = table.index.searchsorted(pd.Timestamp(MONTH + "-01"))
    assert table.index[start].strftime("%Y-%m") == MONTH and table.index.is_unique
    dates = table.index[start:start + DAYS]
    assert len(dates) == DAYS, code
    close = table.close
    r = np.log(close).diff()
    std = pd.DataFrame({n: r.rolling(n).std() for n in WEIGHTS})
    weights = pd.Series(WEIGHTS)
    sd = ((std * weights).sum(axis=1) / (std.notna() * weights).sum(axis=1)).loc[dates].to_numpy()
    adv = table.amount.rolling(20, min_periods=5).mean().shift(1).loc[dates].clip(lower=1e6).to_numpy()
    spot = (close.loc[dates] / close.loc[dates[0]]).to_numpy()
    age = np.arange(TERM)
    tau = (TERM - age) / TERM
    sigma = sd[:TERM] * np.sqrt(TERM)
    std_to_term = sigma * np.sqrt(tau)
    d1 = (np.log(spot[:TERM]) + (RATE + 0.5 * sigma**2) * tau) / std_to_term
    delta = np.zeros(DAYS)
    delta[:TERM] = ndtr(d1)
    mark = np.full(DAYS, max(spot[TERM] - 1, 0.0), dtype=float)
    mark[:TERM] = spot[:TERM] * delta[:TERM] - np.exp(-RATE * tau) * ndtr(d1 - std_to_term)
    option_flow = -np.diff(mark, prepend=mark[0])

    # Historical raw files contain traded closes but do not supply an official
    # reference price for every ex-date. Isolate dates with consistent raw and
    # adjusted gross returns as a second, narrower comparison.
    raw_c = raw.close
    prev = raw_c.shift().reindex(dates).to_numpy()
    cur = raw_c.reindex(dates).to_numpy()
    valid = np.isfinite(prev) & np.isfinite(cur)
    plain = valid & (np.abs(cur / prev - (close / close.shift()).loc[dates].to_numpy()) <= 0.0005)
    pct = np.full(DAYS, 0.10)
    for period in st.itertuples():
        pct[(dates >= period.start) & (dates <= period.end)] = 0.05
    prev_cents = np.rint(prev * 100)
    cents = np.rint(cur * 100)
    def flags(reference):
        up = np.floor(reference * (1 + pct) + 0.5 + 1e-8)
        down = np.floor(reference * (1 - pct) + 0.5 + 1e-8)
        return np.where(cents == up, 1, np.where(cents == down, -1, 0))
    flag = flags(prev_cents)
    prior_adj = close.shift().loc[dates].to_numpy()
    current_adj = close.loc[dates].to_numpy()
    implied = np.floor(100 * cur * prior_adj / current_adj + 0.5)
    implied_flag = flags(implied)
    # Look for a change in the adjustment multiplier. Overlapping factor
    # intervals can arise from adjusted closes rounded to one cent.
    changed = (((current_adj - 0.005) / cur > (prior_adj + 0.005) / prev + 1e-10)
               | ((current_adj + 0.005) / cur < (prior_adj - 0.005) / prev - 1e-10))
    reconstructed_flag = np.where(changed, implied_flag, flag)
    path = dict(S=spot, delta=delta, sd=sd, adv=adv, opt=option_flow)
    # The historical numeric archive stored quote/target inputs in binary32.
    path = {k: v.astype(np.float32).astype(np.float64) for k, v in path.items()}
    return dict(**path, dm=date_int(dates), raw_flag=flag, implied_flag=implied_flag, reconstructed_flag=reconstructed_flag,
                raw_valid=valid, ordinary=plain), (adjusted_source, raw_source)


def ledger(a, limit, rule, phase=0):
    spot, delta, sd, adv, week = [a[k] for k in ["S", "delta", "sd", "adv", "mk"]]
    n, days = spot.shape
    holding = np.zeros(n)
    pending = np.zeros(n, bool)
    out = {k: np.zeros((n, days)) for k in ["held", "gross", "fee", "impact", "net", "trade"]}
    for t in range(days):
        tgt = delta[:, t]
        due = ((t + phase) % 5 == 0) | pending
        weekly = week[:, t] & (np.abs(tgt - holding) > 0.05)
        scheduled = (rule == "daily") | weekly | ((rule == "periodic") & due)
        want = np.where(scheduled | (t == 0) | (t >= TERM), tgt, holding)
        blocked = ((limit[:, t] > 0) & (want > holding)) | ((limit[:, t] < 0) & (want < holding))
        new = np.where(blocked, holding, want)
        trade = new - holding
        if t > 0:
            pending = due & (new != tgt)
            out["gross"][:, t] = holding * (spot[:, t] - spot[:, t-1] - RATE / TERM * spot[:, t-1])
        size = abs(trade) * spot[:, t]
        participation = size * 3e6 / adv[:, t]
        root = np.sqrt(participation + 1e-10)
        out["impact"][:, t] = size * 0.2 * sd[:, t] * root * np.minimum(1, root / np.sqrt(0.001))
        out["fee"][:, t] = size * np.where(trade > 0, 0.0002, 0.0007)
        out["net"][:, t] = out["gross"][:, t] - out["impact"][:, t] - out["fee"][:, t]
        out["held"][:, t] = new
        out["trade"][:, t] = trade
        holding = new
    return out


def run():
    meta = pd.read_csv(P3 / "dl9_callH1315_real_meta.csv", dtype={"code": str})
    batch = meta.loc[meta.window.eq(MONTH)]
    idx = batch.index
    cal = pd.read_csv(ROOT / "data/prices/sh000300.csv", usecols=["date"], parse_dates=["date"]).date.sort_values()
    week_ends = date_int(pd.DatetimeIndex(cal.groupby(cal.dt.to_period("W-SUN")).max()))
    exchange = date_int(pd.DatetimeIndex(cal))
    st = pd.read_csv(ROOT / "outputs/stocks/grid711/extra/st_periods.csv", dtype={"code": str}, parse_dates=["start", "end"])
    st["end"] = st.end.fillna(pd.Timestamp.max.normalize())
    records, sources = zip(*(reconstruct(c, st.loc[st.code.eq(c)]) for c in batch.code))
    a = {k: np.stack([r[k] for r in records]) for k in records[0]}
    dm = a["dm"]
    assert (np.isin(dm, exchange)).all()
    a["mk"] = np.isin(dm, week_ends)
    a["drop"] = ((dm >= 20150615) & (dm <= 20150930)) | ((dm >= 20160104) & (dm <= 20160107))
    with np.load(P3 / "final_book292/arr_h1315.npz") as z:
        orig = {k: z[k][idx] for k in ["S", "delta", "sd", "adv", "mk", "drop", "roll", "lim", "mask", "p0", "c0"]}
    with np.load(P3 / "dl9_callH1315_real.npz") as z:
        orig["opt"] = z["opt"][idx]
    old_dates = np.load(P3 / "final_pre289/dm.npy", mmap_mode="r")[idx]
    metrics = []
    def metric(label, value, unit):
        metrics.append((label, value, unit))
    def maxerr(label, left, right, unit):
        metric(label, np.max(np.abs(left - right)), unit)
    metric("contracts", len(batch), "contracts")
    metric("observations", dm.size, "contract_dates")
    source_counts = pd.DataFrame(sources, columns=["adjusted", "raw"])
    for kind in source_counts:
        for stage, count in source_counts[kind].value_counts().items():
            metric(f"{kind}_{stage}", count, "contracts")
    for k, units in dict(S="normalized_spot", sd="daily_vol", adv="yuan", delta="shares", opt="bp").items():
        factor = 1e4 if k == "opt" else 1
        maxerr(f"{k}_max_abs_error", a[k] * factor, orig[k].astype(np.float64) * factor, units)
    maxerr("adv_relative_error", a["adv"] / orig["adv"], 1, "fraction")
    for k in ["mk", "drop"]:
        metric(k + "_mismatches", (a[k] != orig[k]).sum(), "contract_dates")
    metric("date_mismatches", (dm != old_dates).sum(), "contract_dates")
    metric("mask_mismatches", (orig["mask"] != 1).sum(), "contract_dates")
    roll = (np.arange(DAYS) == 0) | (np.arange(DAYS) >= TERM)
    metric("roll_mismatches", (orig["roll"] != roll).sum(), "contract_dates")
    for label, valid in [("raw", a["raw_valid"]), ("ordinary", a["ordinary"])]:
        metric(label + "_valid_dates", valid.sum(), "contract_dates")
        metric(label + "_limit_mismatches", ((a["raw_flag"] != orig["lim"]) & valid).sum(), "contract_dates")
        metric(label + "_implied_limit_mismatches", ((a["implied_flag"] != orig["lim"]) & valid).sum(), "contract_dates")
        metric(label + "_reconstructed_limit_mismatches", ((a["reconstructed_flag"] != orig["lim"]) & valid).sum(), "contract_dates")
        metric(label + "_archived_limits", ((orig["lim"] != 0) & valid).sum(), "contract_dates")
    gaps = np.diff(np.searchsorted(exchange, dm), axis=1) - 1
    metric("contracts_with_quote_gaps", (gaps.max(1) > 0).sum(), "contracts")
    metric("longest_gap", gaps.max(), "market_sessions_without_quote")
    blocked = orig["lim"][:, 0] > 0
    metric("blocked_initial_buy", blocked.sum(), "contracts")
    metric("raw_confirmed_blocked_initial_buy", (blocked & a["raw_valid"][:, 0] & (a["raw_flag"][:, 0] == 1)).sum(), "contracts")
    metric("implied_confirmed_blocked_initial_buy", (blocked & a["raw_valid"][:, 0] & (a["implied_flag"][:, 0] == 1)).sum(), "contracts")
    daily = ledger(a, orig["lim"], "daily")
    complete = a["raw_valid"].all(axis=1)
    metric("complete_raw_paths", complete.sum(), "contracts")
    raw_daily = ledger(a, a["reconstructed_flag"], "daily")
    raw_gap = (raw_daily["net"] - daily["net"])[complete].sum(1) * 1e4
    metric("raw_inferred_daily_net_changed", (np.abs(raw_gap) > 1e-8).sum(), "complete_contracts")
    metric("raw_inferred_daily_net_max_abs_change", np.abs(raw_gap).max(), "bp_per_complete_contract")
    confirmed = complete & (a["reconstructed_flag"] == orig["lim"]).all(axis=1)
    metric("raw_flags_match_entire_path", confirmed.sum(), "contracts")
    maxerr("raw_matched_net_short_call_error", (a["opt"] + raw_daily["net"])[confirmed].sum(1) * 1e4,
           orig["p0"][confirmed] * 1e4, "bp_per_contract")
    diff_rows, diff_cols = np.where(a["raw_valid"] & (a["reconstructed_flag"] != orig["lim"]))
    differences = pd.DataFrame({
        "code": batch.code.to_numpy()[diff_rows], "date": dm[diff_rows, diff_cols],
        "previous_close_flag": a["raw_flag"][diff_rows, diff_cols],
        "reconstructed_flag": a["reconstructed_flag"][diff_rows, diff_cols],
        "archived_flag": orig["lim"][diff_rows, diff_cols],
        "net_change_over_contract_bp": np.where(
            complete, (raw_daily["net"] - daily["net"]).sum(1) * 1e4, np.nan)[diff_rows],
    })
    differences.to_csv(HERE / "replay_limit_exceptions.csv", index=False)
    band = ledger(a, orig["lim"], "weekly")
    costs = (daily["fee"] + daily["impact"]).sum(axis=1)
    maxerr("daily_cost_error", costs * 1e4, orig["c0"] * 1e4, "bp_per_contract")
    maxerr("daily_net_short_call_error", (a["opt"] + daily["net"]).sum(1) * 1e4, orig["p0"] * 1e4, "bp_per_contract")
    for name in ["fee", "impact"]:
        metric("mean_daily_" + name, daily[name].sum(1).mean() * 1e4, "bp_per_contract")
    band_diff = (band["net"] - daily["net"]) * 1e4
    with np.load(P3 / "final_pre289/runs_h1315.npz") as z:
        label = "只在最后交易日检查的 0.05 带"
        maxerr("weekly_paired_day_error", band_diff, z["dd|" + label][idx], "bp_per_contract_date")
        maxerr("weekly_paired_life_error", band_diff.sum(1), z["d|" + label][idx], "bp_per_contract")
        maxerr("weekly_cost_error", (band["fee"] + band["impact"]).sum(1) * 1e4, z["c|" + label][idx] * 1e4, "bp_per_contract")
        maxerr("weekly_trade_count_error", (band["trade"] != 0).sum(1), z["ntr|" + label][idx], "trades")
    phases = [ledger(a, orig["lim"], "periodic", phase=i) for i in range(5)]
    v = np.stack([(p["net"] - daily["net"]).sum(1) * 1e4 for p in phases])
    vx = np.stack([((p["net"] - daily["net"]) * ~a["drop"]).sum(1) * 1e4 for p in phases])
    tr = np.stack([np.maximum((p["trade"] != 0).sum(1) - 1, 0) * TERM / DAYS for p in phases])
    tr0 = np.maximum((daily["trade"] != 0).sum(1) - 1, 0) * TERM / DAYS
    rng = np.random.default_rng(2364)
    for j, window in enumerate(sorted(meta.window.unique())):
        ranks = rng.random((500, (meta.window == window).sum()))
        if window == MONTH:
            order = np.argsort(ranks, axis=1)
            break
    for size in [50, 100]:
        full = order[:, :size]
        names = full[:200]
        phase = np.random.default_rng([9000, 5, j]).integers(0, 5, full.shape)[:200]
        with np.load(P3 / f"final_book328/h1315_{size}_N5_H0.05_k0.npz") as z:
            assert z["wins"][j] == MONTH
            for k, x in [("V", v), ("Vx", vx), ("Tr", tr)]:
                maxerr(f"random{size}_periodic_{k}_error", x[phase, names].mean(1), z[k][j], "trades_per_year" if k == "Tr" else "bp_per_contract")
        with np.load(P3 / f"final_book308/book_h1315_{size}.npz") as z:
            assert z["wins"][j] == MONTH
            for k, x in [("C0", costs * 1e4), ("Tr", tr0)]:
                maxerr(f"random{size}_daily_{k}_error", x[full].mean(1), z[k + "|每日对冲"][j], "trades_per_year" if k == "Tr" else "bp_per_contract")
    rows = pd.DataFrame(metrics, columns=["metric", "value", "unit"])
    rows.to_csv(HERE / "replay_summary.csv", index=False)
    print(rows.to_string(index=False))
    indexed = rows.set_index("metric").value
    assert np.isfinite(indexed).all()
    assert len(idx) == 556 and np.array_equal(dm, old_dates)
    for k in ["S", "delta", "sd", "adv", "mk", "drop"]:
        assert np.array_equal(a[k], orig[k]), k
    # Historical reports use 0.05 bp as the reproduction tolerance.
    for label in ["opt_max_abs_error", "daily_cost_error", "daily_net_short_call_error",
                  "weekly_paired_day_error", "weekly_paired_life_error", "weekly_cost_error",
                  "weekly_trade_count_error"]:
        assert indexed[label] <= 0.05, (label, indexed[label])
    assert (indexed[indexed.index.str.startswith("random")] <= 0.05).all()

    # Daily examples keep each initial halt plus the longest dated quote gaps.
    samples = []
    for i, code in enumerate(batch.code):
        if blocked[i]:
            first = np.flatnonzero(daily["trade"][i] != 0)
            t = first[0] if len(first) else DAYS - 1
            samples.append((code, "blocked_open", dm[i, 0], dm[i, t], t, a["delta"][i, 0], daily["held"][i, 0], daily["held"][i, t], a["raw_flag"][i, 0]))
        if gaps[i].max() >= 100:
            t = gaps[i].argmax()
            samples.append((code, "gap", dm[i, t], dm[i, t+1], gaps[i, t], a["delta"][i, t], daily["held"][i, t], daily["held"][i, t+1], np.nan))
    pd.DataFrame(samples, columns=["code", "case", "from_date", "to_date", "wait_stock_bars_or_missing_market_sessions",
                                   "target_start", "held_start", "held_after", "raw_start_flag"]).to_csv(HERE / "replay_examples.csv", index=False)


if __name__ == "__main__":
    run()
