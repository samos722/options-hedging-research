# Compare three adjustment sources day by day: TuShare factor (panel), Sina cumulative factor, exchange reference price.
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
ROOT = Path(__file__).resolve().parents[2]
ACT = ROOT / "outputs/20261124_cn_1430_data/actions"
d = pd.read_parquet(ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet", columns=["code", "name", "date", "close_raw", "qfq_multiplier"]).dropna().sort_values(["code", "date"])
t = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "outputs/20261124_cn_963_intraday").glob("daily_20*.parquet"))], ignore_index=True)
t["date"] = pd.to_datetime(t.trade_date.astype(str)); t["code"] = t.ts_code.str[:6]
d = d.merge(t[["code", "date", "pre_close"]], on=["code", "date"], how="left")
parts, missing = [], []
for code, v in d.groupby("code"):
    f = ACT / f"{code}.parquet"
    if not f.exists():
        missing.append(code); continue
    a = pd.read_parquet(f)
    a["d"] = pd.to_datetime(a.d); a["f"] = a.f.astype(float)
    a = a.dropna().sort_values("d")
    idx = np.searchsorted(a.d.to_numpy(), v.date.to_numpy(), side="right") - 1
    parts.append(pd.Series(np.where(idx >= 0, a.f.to_numpy()[np.maximum(idx, 0)], np.nan), index=v.index))
d["sina"] = pd.concat(parts).reindex(d.index)
print("stocks", d.code.nunique(), "| without a cached Sina factor file:", len(missing), missing[:8])
g = d.groupby("code")
d["prev_raw"] = g.close_raw.shift()
d["tushare_step"] = d.qfq_multiplier / g.qfq_multiplier.shift() - 1
d["sina_step"] = d.sina / g.sina.shift() - 1
d["exchange_step"] = d.prev_raw / d.pre_close - 1
x = d.dropna(subset=["prev_raw", "sina_step", "exchange_step"])
print("stock-days with all three sources:", len(x), x.date.min().date(), "to", x.date.max().date())
tol = 0.002
ts = (x.tushare_step - x.exchange_step).abs() > tol
ss = (x.sina_step - x.exchange_step).abs() > tol
tt = (x.tushare_step - x.sina_step).abs() > tol
print("TuShare vs exchange reference, differences above 0.2%:", int(ts.sum()), "| Sina vs exchange:", int(ss.sum()), "| TuShare vs Sina:", int(tt.sum()))
cols = ["code", "name", "date", "prev_raw", "pre_close", "exchange_step", "tushare_step", "sina_step"]
x[ts | ss | tt][cols].to_csv(Path(__file__).with_name("data_factor_sources.csv"), index=False, float_format="%.5f")
rel = lambda u, v: ((1 + u) / (1 + v) - 1).abs() > tol
print("relative to the size of the adjustment: TuShare vs exchange", int(rel(x.tushare_step, x.exchange_step).sum()), "| Sina vs exchange", int(rel(x.sina_step, x.exchange_step).sum()))
print("Sina vs exchange by stock (top):", x[rel(x.sina_step, x.exchange_step)].code.nunique(), "stocks; events Sina lacks entirely:", int((rel(x.sina_step, x.exchange_step) & (x.sina_step.abs() < 1e-6)).sum()))
tot = x.groupby("code").apply(lambda v: np.prod(1 + v.tushare_step) / np.prod(1 + v.sina_step) - 1)
print("cumulative TuShare/Sina factor ratio over the common span: within 0.1%:", int((tot.abs() < 0.001).sum()), "| beyond 0.5%:", int((tot.abs() > 0.005).sum()), tot[tot.abs() > 0.005].round(4).to_dict())
