from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
ROOT = Path(".")
d = pd.read_parquet(ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet", columns=["code", "name", "date", "close_raw", "close_qfq", "qfq_multiplier", "factor_source"])
d = d[d.close_qfq.notna()].sort_values(["code", "date"])
g = d.groupby("code")
d["step"] = d.qfq_multiplier / g.qfq_multiplier.shift() - 1
d["raw_ret"] = d.close_raw / g.close_raw.shift() - 1
steps = d[d.step.abs() > 1e-9]
print("factor steps:", len(steps), "| negative:", int((steps.step < -1e-9).sum()), "| stocks with a negative step:", steps[steps.step < 0].code.nunique())
neg = steps[steps.step < -1e-9]
print("negative steps by size: <0.1%:", int((neg.step > -0.001).sum()), "0.1-1%:", int(((neg.step <= -0.001) & (neg.step > -0.01)).sum()), ">1%:", int((neg.step <= -0.01).sum()))
print(neg[neg.step <= -0.001][["code", "name", "date", "raw_ret", "step", "factor_source"]].round(5).to_string(index=False))
print("factor sources:", d.factor_source.value_counts().to_dict())
last = d[d.date >= "2026-11-20"]
print("steps on 2026-11-23/24:", last[(last.step.abs() > 1e-9) & (last.date > "2026-11-20")][["code", "name", "date", "raw_ret", "step", "factor_source"]].round(5).to_string(index=False))
print("largest positive steps:"); print(steps.sort_values("step", ascending=False).head(6)[["code", "name", "date", "raw_ret", "step"]].round(4).to_string(index=False))
x = d[d.code == "000998"].set_index("date")
for a, b in (("2018-08-20", "2018-08-30"), ("2019-12-30", "2020-01-06"), ("2021-01-04", "2021-01-11"), ("2023-05-29", "2023-06-05")):
    print(x.loc[a:b, ["close_raw", "qfq_multiplier", "step"]].round(6).T.to_string())
