"""Turn the traced holdings into the four registered diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / HERE.name
LAGS = range(1, 6)


def save(frame, name, index=False):
    frame.to_csv(HERE / name, index=index, lineterminator="\n", float_format="%.4f")


def calendar_months(by_day):
    """Per live contract, in bp of one contract's notional, by calendar month."""
    month = by_day.index.to_period("M")
    g = by_day.groupby(month)
    live = g.live.mean()
    out = pd.DataFrame(dict(
        sessions=g.size(), live_contracts=live.round(0),
        holding_bp=g.holding.sum() / live * 10000, financing_bp=g.financing.sum() / live * 10000,
        saved_bp=g.saved.sum() / live * 10000,
    ))
    out["net_bp"] = out.holding_bp + out.financing_bp + out.saved_bp
    out.index = out.index.astype(str)
    return out.rename_axis("calendar_month")


def daily_dependence(quotes):
    """Per market day: sums of r_t * r_{t-k} over stocks, skipping any pair that touches a limit close."""
    q = quotes.sort_values(["code", "day"], kind="stable")
    r, lim, code = q.r.to_numpy(float), q.lim.to_numpy(bool), q.code.to_numpy()
    frame = pd.DataFrame(dict(day=q.day.to_numpy(), square=np.where(lim, 0.0, r * r), at_limit=lim, quotes=1))
    for k in LAGS:
        product = np.zeros(len(r))
        ok = (code[k:] == code[:-k]) & ~lim[k:] & ~lim[:-k]
        product[k:] = np.where(ok, r[k:] * r[:-k], 0.0)
        frame[f"lag{k}"] = product
    daily = frame.groupby("day").sum()
    daily.index = pd.to_datetime(daily.index.astype(str))
    return daily


def by_year(daily):
    g = daily.groupby(daily.index.year).sum()
    out = pd.DataFrame({f"lag{k}": g[f"lag{k}"] / g.square for k in LAGS})
    out["lags_1_to_5"] = out.sum(axis=1)
    out["limit_close_share"] = g.at_limit / g.quotes
    out["daily_volatility"] = np.sqrt(g.square / (g.quotes - g.at_limit))
    return out.rename_axis("calendar_year")


def efficiency(contracts):
    c = contracts.copy()
    c["gain_bp"] = c.holding_bp + c.financing_bp + c.saved_bp
    c["efficiency"] = c.log_return.abs() / c.absolute_path
    c["year"] = c.month // 100
    reference = c[c.year.between(2019, 2024)]
    edges = reference.efficiency.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    c["bucket"] = np.searchsorted(edges, c.efficiency) + 1
    c["period"] = np.where(c.year == 2025, "2025", np.where(c.year.between(2019, 2024), "2019-24", "2013-18"))
    table = c.groupby(["period", "bucket"]).agg(
        contracts=("gain_bp", "size"), efficiency=("efficiency", "mean"), log_return=("log_return", "mean"),
        gain_bp=("gain_bp", "mean"), holding_bp=("holding_bp", "mean"), saved_bp=("saved_bp", "mean"),
        daily_cost_bp=("daily_cost_bp", "mean"),
    ).reset_index()
    table["share"] = table.contracts / table.groupby("period").contracts.transform("sum")
    cohorts = c.groupby("month").agg(
        contracts=("gain_bp", "size"), gain_bp=("gain_bp", "mean"), holding_bp=("holding_bp", "mean"),
        saved_bp=("saved_bp", "mean"), efficiency=("efficiency", "mean"), log_return=("log_return", "mean"),
        up_share=("log_return", lambda x: (x > 0).mean()),
    ).reset_index()
    return table, cohorts, edges


def index_close():
    quotes = pd.read_csv(ROOT / "data/prices/sh000300.csv", parse_dates=["date"]).set_index("date").close
    path = ROOT / "outputs/20261123_cn_lowvol_rotation/csi300_november.json"
    new = json.loads(path.read_text(encoding="utf-8"))["data"]["sh000300"]["day"]
    ext = pd.Series({pd.Timestamp(row[0]): float(row[2]) for row in new}).sort_index()
    return pd.concat([quotes, ext[ext.index > quotes.index[-1]]])


def signals(daily, months):
    """Signals known at the previous month end against the next calendar month's holding difference."""
    dependence = sum(daily[f"lag{k}"] for k in LAGS).rolling(60).sum() / daily.square.rolling(60).sum()
    limit_share = daily.at_limit.rolling(20).sum() / daily.quotes.rolling(20).sum()
    index = index_close().reindex(daily.index).ffill()
    trend = index / index.shift(60) - 1
    table = pd.DataFrame(dict(reversal_60d=dependence, index_return_60d=trend, limit_share_20d=limit_share))
    month_end = table.groupby(table.index.to_period("M")).tail(1)
    month_end.index = (month_end.index.to_period("M") + 1).astype(str)  # known before this month starts
    joined = months[["holding_bp", "net_bp"]].join(month_end, how="inner").dropna()
    joined["abs_index_return_60d"] = joined.index_return_60d.abs()
    train = joined[joined.index <= "2024-12"]
    rows = []
    for name in ("reversal_60d", "index_return_60d", "abs_index_return_60d", "limit_share_20d"):
        edges = train[name].quantile([1 / 3, 2 / 3]).to_numpy()
        joined[name + "_tercile"] = np.searchsorted(edges, joined[name]) + 1
        fitted = joined[joined.index <= "2024-12"]
        later = joined[joined.index >= "2025-01"]
        rows.append(dict(
            signal=name, rank_correlation_2013_24=fitted[name].corr(fitted.holding_bp, method="spearman"),
            **{f"holding_bp_tercile{t}_2013_24": fitted.holding_bp[fitted[name + "_tercile"] == t].mean() for t in (1, 2, 3)},
            rank_correlation_2025_26=later[name].corr(later.holding_bp, method="spearman"),
            **{f"months_tercile{t}_2025_26": int((later[name + "_tercile"] == t).sum()) for t in (1, 2, 3)},
        ))
    return pd.DataFrame(rows), joined


def main():
    by_day = pd.read_parquet(CACHE / "by_day.parquet")
    contracts = pd.read_parquet(CACHE / "contracts.parquet")
    quotes = pd.read_parquet(CACHE / "quotes.parquet")
    months = calendar_months(by_day)
    save(months, "calendar_months.csv", index=True)
    daily = daily_dependence(quotes)
    years = by_year(daily)
    save(years, "dependence_by_year.csv", index=True)
    table, cohorts, edges = efficiency(contracts)
    save(table, "efficiency_buckets.csv")
    save(cohorts, "issuance_months.csv")
    summary, joined = signals(daily, months)
    save(summary, "signals.csv")
    save(joined, "signal_months.csv", index=True)
    pd.set_option("display.width", 230, "display.max_rows", 200, "display.max_columns", 30)
    months["year"] = months.index.str[:4]
    print(months.groupby("year")[["holding_bp", "saved_bp", "net_bp"]].sum().round(1).T.to_string())
    print(months[months.index >= "2024-07"].round(1).to_string())
    print(years.round(4).to_string())
    print("efficiency quintile edges (2019-24):", edges.round(3))
    print(table[table.period != "2013-18"].round(3).to_string(index=False))
    print(cohorts[cohorts.month >= 202407].round(2).to_string(index=False))
    print(summary.round(3).T.to_string())
    print(joined[joined.index >= "2025-01"].round(3).to_string())


if __name__ == "__main__":
    main()
