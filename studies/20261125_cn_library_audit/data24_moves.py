from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
ROOT = Path(".")
CACHE = ROOT / "outputs/20261124_cn_963_intraday"
d = pd.read_parquet(ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet")
allrows = d.copy()
d = d[d.close_qfq.notna()].copy()
files = sorted((ROOT / "outputs/data_validation_20261123/china_historical_universe").glob("shenzhen_a_*.csv"))
c = pd.concat([pd.read_csv(p, dtype={"stkcd": str}) for p in files], ignore_index=True)
c["date"] = pd.to_datetime(c.trddt); c["code"] = c.stkcd.replace({"300114": "302132"})
c = c[c.code.isin(set(d.code))].drop_duplicates(["code", "date"])
m = c.merge(d[["code", "date", "close_raw"]], on=["code", "date"], how="left", indicator=True)
extra = m[m._merge == "left_only"]
print("CSMAR rows for roster stocks with no panel close:", len(extra), "of", len(c))
print(" by filling flag:", extra.filling.value_counts().to_dict(), "| zero volume:", int((extra.dnshrtrd == 0).sum()), "| positive volume:", int((extra.dnshrtrd > 0).sum()))
pos = extra[extra.dnshrtrd > 0]
print(pos.groupby("code").size().sort_values(ascending=False).head(10).to_dict())
print(pos.sort_values("date").head(12)[["code", "date", "clsprc", "dnshrtrd", "dretwd", "filling"]].to_string(index=False))
st = allrows.merge(pos[["code", "date"]], on=["code", "date"])
print("status of those days in the price table:", st.session_status.value_counts().to_dict())
# late moves
t = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("daily_20*.parquet"))], ignore_index=True)
t["date"] = pd.to_datetime(t.trade_date.astype(str)); t["code"] = t.ts_code.str[:6]
b = d.merge(t[["code", "date", "high", "low", "pre_close"]], on=["code", "date"])
late = np.log(b.close_raw / b.price_1430_raw)
big = b[late.abs() > 0.10].assign(late=late)
growth = big.code.str.startswith("30") & (big.date >= "2020-08-24")
print("late moves >10%:", len(big), "on the 20% board:", int(growth.sum()), "others:", int((~growth).sum()))
print(big[~growth].assign(day=lambda v: v.close_raw / v.pre_close - 1)[["code", "date", "price_1430_raw", "close_raw", "low", "high", "pre_close", "day", "mid_source", "price_kind"]].head(12).round(3).to_string(index=False))
move = b.close_raw / b.pre_close - 1
g = b.code.str.startswith("30") & (b.date >= "2020-08-24")
over = b[move.abs() > np.where(g, 0.2, 0.1) + 0.002].assign(move=move)
first = d.groupby("code").date.min()
over["days_listed"] = (over.date - over.code.map(first)).dt.days
prevq = d.sort_values(["code", "date"]).groupby("code").date.shift()
over = over.merge(d.assign(prev=prevq)[["code", "date", "prev"]], on=["code", "date"])
over["gap"] = (over.date - over.prev).dt.days
print("beyond-limit closes:", len(over), "| first quoted day:", int(over.prev.isna().sum()), "| within 5 sessions of listing(<=10d):", int(((over.days_listed <= 10) & over.prev.notna()).sum()),
      "| after a suspension >10d:", int((over.gap > 10).sum()))
rest = over[(over.days_listed > 10) & ~(over.gap > 10)]
print("unexplained by listing or resumption:", len(rest)); print(rest.sort_values("move")[["code", "date", "pre_close", "close_raw", "move", "gap", "days_listed"]].head(15).round(3).to_string(index=False))
print(rest.date.dt.year.value_counts().sort_index().to_dict())
