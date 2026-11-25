import numpy as np, pandas as pd
pd.set_option("display.width", 250)
for code, idx in (("159915", "sz399006"), ("510300", "sh000300")):
    e = pd.read_parquet(f"data/cn_etf_1430_close/{code}.parquet").sort_index()
    e = e[e.index >= "2013-01-04"]
    print(code, "rows", len(e), e.index[0].date(), e.index[-1].date(), "| duplicate dates", int(e.index.duplicated().sum()), "| sources", e.source.value_counts().to_dict())
    print("  no close:", int(e.raw.isna().sum()), "| no 14:30:", int(e.mid.isna().sum()), "| zero volume:", int((e.volume <= 0).sum()))
    has = e.mid.notna() & e.low.notna()
    print("  14:30 outside low-high:", int((has & ((e.mid > e.high + 0.0005) | (e.mid < e.low - 0.0005))).sum()), "| close outside low-high:", int(((e.raw > e.high + 0.0005) | (e.raw < e.low - 0.0005)).sum()), "of", int(has.sum()))
    rr, ra = e.raw.pct_change(), e.adjusted.pct_change()
    ev = (rr - ra).abs() > 1e-4
    print("  days where adjusted and raw returns differ:", int(ev.sum()), "| split != 1:", int((e.split != 1).sum()), "| largest raw daily move:", round(rr.abs().max(), 4))
    print(e[ev][["raw", "adjusted", "split"]].assign(raw_ret=rr, adj_ret=ra).round(4).head(8).to_string())
    q = pd.read_csv(f"data/prices/{idx}.csv")
    dc = [c for c in q.columns if "date" in c.lower() or c == "日期"][0]; cc = [c for c in q.columns if c.lower() in ("close", "收盘")][0]
    q[dc] = pd.to_datetime(q[dc]); ir = q.set_index(dc)[cc].sort_index().pct_change()
    j = pd.concat([ra.rename("etf"), ir.rename("index")], axis=1).dropna()
    diff = j.etf - j["index"]
    print("  vs index", idx, ": days", len(j), "to", j.index[-1].date(), "| corr", round(j.corr().iloc[0, 1], 5), "| sd of daily difference", round(diff.std(), 5), "| days above 1%:", int((diff.abs() > 0.01).sum()), "| annual drift", round(diff.mean() * 244, 4))
    print(j[diff.abs() > 0.01].assign(diff=diff).round(4).head(10).to_string())
    print(e.tail(4)[["raw", "low", "high", "mid", "sina_1430", "sina_close", "source"]].to_string())
