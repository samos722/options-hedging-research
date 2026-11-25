# Rebuild the panel with exchange-reference priority for adjustment steps. Nothing is typed in by hand.

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "outputs/20261124_cn_963_intraday"
NEW = ROOT / "outputs" / HERE.name / "20261124_cn_963_intraday"
TOL = 0.002
# The delivered table was corrected in place on 2026-11-25 (fix_raw25.py); the vendor version is kept under this name.
PRICES = ROOT / "data/cn_963_1430_close/prices_963_qfq.before_20261125_fix.parquet"


def steps():
    d = pd.read_parquet(PRICES if PRICES.exists() else PRICES.with_name("prices_963_qfq.parquet"),
                        columns=["code", "name", "date", "close_raw", "qfq_multiplier"]).dropna().sort_values(["code", "date"])
    t = pd.concat([pd.read_parquet(p) for p in sorted(OLD.glob("daily_20*.parquet"))], ignore_index=True)
    t["date"] = pd.to_datetime(t.trade_date.astype(str))
    t["code"] = t.ts_code.str[:6]
    d = d.merge(t[["code", "date", "pre_close"]], on=["code", "date"], how="left")
    g = d.groupby("code")
    d["vendor"] = d.qfq_multiplier / g.qfq_multiplier.shift()
    d["exchange"] = g.close_raw.shift() / d.pre_close
    d["replace"] = d.exchange.notna() & d.vendor.notna() & ((d.vendor / d.exchange - 1).abs() > TOL)
    d["ratio"] = np.where(d["replace"], d.exchange, d.vendor)
    return d


def rescale(v):
    """New multiplier divided by the vendor multiplier on each quoted day of one stock (v indexed by date)."""
    mult = np.empty(len(v))
    mult[-1] = v.qfq_multiplier.iloc[-1]
    ratio = v.ratio.to_numpy()
    for k in range(len(v) - 1, 0, -1):
        mult[k - 1] = mult[k] / ratio[k]
    return pd.Series(mult, index=v.index) / v.qfq_multiplier


def main():
    d = steps()
    changed = d[d["replace"]]
    changed[["code", "name", "date", "close_raw", "pre_close", "vendor", "exchange"]].to_csv(HERE / "replaced_steps.csv", index=False, float_format="%.6f")
    print("stock-days tested:", int(d.exchange.notna().sum()), "| steps replaced:", len(changed), "| stocks:", sorted(changed.code.unique()))
    with np.load(OLD / "panel.npz") as f:
        p = {k: f[k] for k in f.files}
    dates, codes = pd.DatetimeIndex(p["dates"]), list(p["codes"])
    ret_dates = pd.DatetimeIndex(p["ret_dates"])
    new = {k: v.copy() for k, v in p.items()}
    for code, v in d[d.code.isin(changed.code.unique())].groupby("code"):
        j = codes.index(code)
        v = v.set_index("date")
        scale = rescale(v).reindex(dates).ffill().bfill().to_numpy()
        first = v.index[v["replace"]][0]
        assert v.index.get_loc(first) >= 300, "not enough history inside the panel to rebuild the volatility"
        for name in ("close", "mid", "factor"):
            new[name][:, j] = p[name][:, j] * scale
        px = pd.Series(new["close"][:, j], index=dates).dropna()
        rr = np.log(px).diff()
        mixed = sum(w * rr.rolling(k).std() for k, w in ((20, 0.15), (60, 0.25), (120, 0.30), (250, 0.30)))
        sd = mixed.reindex(dates).ffill().shift().to_numpy()
        before = (dates < first) & (np.arange(len(dates)) > dates.get_loc(px.index[300]))
        assert np.allclose(sd[before], p["sd"][before, j], rtol=0, atol=1e-12, equal_nan=True)
        late = dates >= first
        new["sd"][late, j] = sd[late]
        filled = pd.Series(new["close"][:, j], index=dates).ffill()
        r = filled.pct_change(fill_method=None).fillna(0).reindex(ret_dates)
        inside = ret_dates > dates[0]
        early = inside & (ret_dates < first)
        assert np.allclose(r.to_numpy()[early], p["ret"][early, j], rtol=0, atol=1e-12)
        rows = ret_dates >= first
        new["ret"][rows, j] = r.to_numpy()[rows]
        other = np.ones(len(codes), bool)
        other[j] = False
    touched = [codes.index(c) for c in changed.code.unique()]
    keep = np.setdiff1d(np.arange(len(codes)), touched)
    for name in ("close", "mid", "raw", "factor", "sd", "adv", "limit", "ret"):
        assert np.array_equal(new[name][:, keep], p[name][:, keep], equal_nan=name != "limit"), name
    for name in ("raw", "adv", "limit", "dates", "ret_dates", "easing", "stress", "industry", "codes"):
        assert np.array_equal(new[name], p[name], equal_nan=new[name].dtype.kind == "f"), name
    NEW.mkdir(parents=True, exist_ok=True)
    np.savez(NEW / "panel.npz", **new)
    # the rebuilt factor must pass the same test, and match CSMAR for the touched stocks
    report = dict(tested=int(d.exchange.notna().sum()), replaced=len(changed), stocks=sorted(changed.code.unique()))
    files = sorted((ROOT / "outputs/data_validation_20261123/china_historical_universe").glob("shenzhen_a_*.csv"))
    c = pd.concat([pd.read_csv(f, dtype={"stkcd": str}, usecols=["stkcd", "trddt", "dretwd"]) for f in files], ignore_index=True)
    c["date"] = pd.to_datetime(c.trddt)
    for j in touched:
        fac = pd.Series(new["factor"][:, j], index=dates).dropna()
        v = d[d.code == codes[j]].set_index("date")
        left = ((fac / fac.shift()) / v.exchange.reindex(fac.index) - 1).abs()
        report[f"{codes[j]}_steps_off_reference"] = int((left > TOL).sum())
        mine = pd.Series(new["close"][:, j], index=dates).dropna().pct_change()
        theirs = c[c.stkcd == codes[j]].set_index("date").dretwd
        both = pd.concat([mine, theirs], axis=1, keys=["mine", "csmar"]).dropna()
        both = both[both.index.to_series().diff().dt.days.fillna(1) <= 12]
        report[f"{codes[j]}_cumulative_vs_csmar"] = float(np.prod(1 + both.mine) / np.prod(1 + both.csmar) - 1)
        report[f"{codes[j]}_industry"] = str(p["industry"][j])
        report[f"{codes[j]}_days_changed"] = {k: int((~np.isclose(new[k][:, j], p[k][:, j], rtol=1e-12, atol=0, equal_nan=True)).sum()) for k in ("close", "mid", "factor", "sd")}
    report["old_sha256"] = hashlib.sha256((OLD / "panel.npz").read_bytes()).hexdigest()
    report["new_sha256"] = hashlib.sha256((NEW / "panel.npz").read_bytes()).hexdigest()
    (HERE / "panel_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
