# Checks of the 963-stock price panel against TuShare daily bars and the WRDS CSMAR daily table.

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs/20261124_cn_963_intraday"
pd.set_option("display.width", 250)


def rounded(x):
    return np.floor(x * 100 + 0.50000001) / 100


def main():
    d = pd.read_parquet(ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet")
    d = d[d.close_qfq.notna()].copy()
    out = []

    def note(check, value, detail=""):
        out.append(dict(check=check, value=value, detail=detail))
        print(f"{check}: {value} {detail}", flush=True)

    note("stock-days with a close", len(d))
    note("duplicate stock-days", int(d.duplicated(["code", "date"]).sum()))
    note("non-positive prices", int(((d.close_raw <= 0) | (d.price_1430_raw <= 0) | (d.qfq_multiplier <= 0)).sum()))
    gap = (d.close_qfq / (d.close_raw * d.qfq_multiplier) - 1).abs()
    note("close_qfq differs from raw x multiplier by more than 1e-9", int((gap > 1e-9).sum()))
    gap = (d.price_1430_qfq / (d.price_1430_raw * d.qfq_multiplier) - 1).abs()
    note("1430_qfq differs from raw x multiplier by more than 1e-9", int((gap > 1e-9).sum()))
    note("stock-days with a close but no 14:30 price", int(d.price_1430_qfq.isna().sum()))

    # TuShare daily bars
    t = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("daily_20*.parquet"))], ignore_index=True)
    t["date"] = pd.to_datetime(t.trade_date.astype(str))
    t["code"] = t.ts_code.str[:6]
    t = t[t.date >= "2013-01-04"]
    m = d.merge(t[["code", "date", "high", "low", "close", "pre_close", "amount"]], on=["code", "date"], how="outer", indicator=True)
    note("in panel, absent from TuShare daily", int((m._merge == "left_only").sum()),
         str(m[m._merge == "left_only"].date.dt.strftime("%Y-%m-%d").value_counts().head(4).to_dict()))
    note("in TuShare daily, absent from panel", int((m._merge == "right_only").sum()),
         str(m[m._merge == "right_only"].groupby("code").size().sort_values(ascending=False).head(5).to_dict()))
    b = m[m._merge == "both"]
    note("close differs from TuShare close by more than 0.005 yuan", int(((b.close_raw - b.close).abs() > 0.005).sum()))
    has = b.price_1430_raw.notna()
    outside = has & ((b.price_1430_raw > b.high + 0.005) | (b.price_1430_raw < b.low - 0.005))
    note("14:30 price outside the low-high range of the day", int(outside.sum()), f"of {int(has.sum())}")
    late = np.log(b.close_raw / b.price_1430_raw)[has]
    note("last half hour log return: sd, 0.1% and 99.9% quantiles", f"{late.std():.4f} {late.quantile(0.001):.4f} {late.quantile(0.999):.4f}")
    note("last half hour moves above 10%", int((late.abs() > 0.10).sum()))
    move = b.close_raw / b.pre_close - 1
    growth = b.code.str.startswith("30") & (b.date >= "2020-08-24")
    over = move.abs() > np.where(growth, 0.2, 0.1) + 0.002
    note("close-to-preclose moves beyond the board limit", int(over.sum()), "new listings and resumptions have no limit")

    # CSMAR daily table from WRDS: an independent vendor
    files = sorted((ROOT / "outputs/data_validation_20261123/china_historical_universe").glob("shenzhen_a_*.csv"))
    c = pd.concat([pd.read_csv(p, dtype={"stkcd": str}) for p in files], ignore_index=True)
    c["date"] = pd.to_datetime(c.trddt)
    c["code"] = c.stkcd.replace({"300114": "302132"})
    c = c[c.code.isin(set(d.code))].drop_duplicates(["code", "date"])
    x = d.merge(c, on=["code", "date"], how="inner").sort_values(["code", "date"]).reset_index(drop=True)
    note("stock-days matched to CSMAR", len(x), f"{x.date.min().date()} to {x.date.max().date()}")
    note("close differs from CSMAR close by more than 0.005 yuan", int(((x.close_raw - x.clsprc).abs() > 0.005).sum()))
    inside = d.merge(c[["code", "date"]], on=["code", "date"], how="left", indicator=True)
    span = inside[(inside.date >= x.date.min()) & (inside.date <= x.date.max()) & (inside.date.dt.year != 2016)]
    lost = span[span._merge == "left_only"]
    note("panel stock-days in the CSMAR span with no CSMAR row", len(lost), str(lost.date.dt.year.value_counts().sort_index().to_dict()))
    # total returns: forward-adjusted close versus CSMAR return with reinvested cash dividend
    prev = x.groupby("code").date.shift()
    r = x.close_qfq / x.groupby("code").close_qfq.shift() - 1
    ok = r.notna() & x.dretwd.notna() & ((x.date - prev).dt.days <= 12)
    diff = (r - x.dretwd)[ok]
    note("daily total return minus CSMAR dretwd: stock-days compared", int(ok.sum()))
    note("  absolute difference above 0.1%", int((diff.abs() > 0.001).sum()))
    note("  absolute difference above 1%", int((diff.abs() > 0.01).sum()))
    worst = x.loc[diff.abs().sort_values(ascending=False).index[:10], ["code", "date", "close_raw", "clsprc", "dretwd"]].assign(mine=r, diff=diff)
    print(worst.round(5).to_string(index=False))
    worst.to_csv(HERE / "data_return_gaps.csv", index=False, float_format="%.6f")
    # limits: CSMAR boundaries versus the board-rule inference used where CSMAR is missing
    p = np.load(CACHE / "panel.npz", allow_pickle=True)
    dates, codes = pd.DatetimeIndex(p["dates"]), list(p["codes"])
    x = x.merge(t[["code", "date", "pre_close", "amount"]], on=["code", "date"], how="left")
    st = pd.DataFrame(p["limit"], index=dates, columns=codes).stack().rename("flag").reset_index()
    st.columns = ["date", "code", "flag"]
    x = x.merge(st, on=["code", "date"], how="left")
    vendor = np.where(x.close_raw >= x.limitup - 1e-5, 1, np.where(x.close_raw <= x.limitdown + 1e-5, -1, 0))
    valid = ((x.limitup > 0) & (x.limitdown > 0)).to_numpy()
    note("panel limit flag differs from CSMAR boundary where CSMAR has one", int((x.flag.to_numpy()[valid] != vendor[valid]).sum()), f"of {int(valid.sum())}")
    growth = (x.code.str.startswith("30") & (x.date >= "2020-08-24")).to_numpy()
    band = np.where(growth, 0.2, 0.1)
    guess = np.where(x.close_raw >= rounded(x.pre_close * (1 + band)) - 1e-5, 1, np.where(x.close_raw <= rounded(x.pre_close * (1 - band)) + 1e-5, -1, 0))
    miss = valid & (guess != vendor)
    note("limit inferred from previous close and board band, ignoring ST status, differs from CSMAR", int(miss.sum()),
         f"CSMAR limit closes {int((vendor[valid] != 0).sum())}")
    note("share of matched stock-days closing at a limit (CSMAR)", f"{(vendor[valid] != 0).mean():.4%}")
    ratio = (x.amount * 1000 / x.dnvaltrd).replace([np.inf, -np.inf], np.nan).dropna()
    note("TuShare amount / CSMAR value traded: share within 0.5%", f"{((ratio - 1).abs() < 0.005).mean():.4%}", f"n={len(ratio)}")
    # volatility timing: rebuild from in-sample closes only
    close = pd.DataFrame(p["close"], index=dates, columns=codes)
    sd = pd.DataFrame(p["sd"], index=dates, columns=codes)
    worst, n = 0.0, 0
    for code in codes[::8]:
        px = close[code].dropna()
        if len(px) < 400:
            continue
        rr = np.log(px).diff()
        mixed = sum(w * rr.rolling(k).std() for k, w in ((20, 0.15), (60, 0.25), (120, 0.30), (250, 0.30)))
        mine = mixed.reindex(dates).ffill().shift().iloc[300 + dates.get_loc(px.index[0]):]
        gap = (mine - sd[code].reindex(mine.index)).abs().dropna()
        worst = max(worst, gap.max())
        n += len(gap)
    note("volatility rebuilt from closes strictly before each day: largest difference", f"{worst:.2e}", f"{n} stock-days, every 8th stock")
    table = d.pivot(index="date", columns="code", values="close_qfq").reindex(index=dates, columns=codes).to_numpy()
    note("panel close differs from the price table", int((~np.isclose(close.to_numpy(), table, equal_nan=True)).sum()))
    pd.DataFrame(out).to_csv(HERE / "data_checks.csv", index=False)


if __name__ == "__main__":
    main()
