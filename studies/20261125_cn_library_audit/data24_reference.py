from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
d = pd.read_parquet("data/cn_963_1430_close/prices_963_qfq.parquet", columns=["code", "name", "date", "close_raw", "qfq_multiplier"]).dropna().sort_values(["code", "date"])
t = pd.concat([pd.read_parquet(p) for p in sorted(Path("outputs/20261124_cn_963_intraday").glob("daily_20*.parquet"))], ignore_index=True)
t["date"] = pd.to_datetime(t.trade_date.astype(str)); t["code"] = t.ts_code.str[:6]
g = d.groupby("code")
d["prev_raw"] = g.close_raw.shift(); d["step"] = d.qfq_multiplier / g.qfq_multiplier.shift() - 1
x = d.merge(t[["code", "date", "pre_close"]], on=["code", "date"]).dropna(subset=["prev_raw"])
x["exch"] = x.prev_raw / x.pre_close - 1          # adjustment implied by the exchange reference price
x["gap"] = (1 + x.step) / (1 + x.exch) - 1
has_step, has_exch = x.step.abs() > 1e-4, x.exch.abs() > 1e-4
print("stock-days:", len(x), "| factor steps >0.01%:", int(has_step.sum()), "| exchange reference differs from previous close:", int(has_exch.sum()))
print("factor step without a reference-price change:", int((has_step & ~has_exch).sum()), "| reference-price change without a factor step:", int((~has_step & has_exch).sum()),
      "| both but differing by >0.2%:", int((has_step & has_exch & (x.gap.abs() > 0.002)).sum()))
cols = ["code", "name", "date", "prev_raw", "pre_close", "close_raw", "exch", "step", "gap"]
bad = x[(has_step | has_exch) & (x.gap.abs() > 0.002)]
print(bad.reindex(bad.gap.abs().sort_values(ascending=False).index)[cols].head(25).round(4).to_string(index=False))
print("stocks involved:", bad.code.nunique(), bad.code.value_counts().head(6).to_dict())
for c, dt in (("002219", "2022-06-23"), ("002326", "2019-09-30"), ("002607", "2013-06-19")):
    print(x[(x.code == c) & (x.date == dt)][cols].round(4).to_string(index=False, header=False))
