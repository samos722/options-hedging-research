# 第 273 步补充：批与批之间（批平均）"大盘那块"和"个股那块"的相关；同一批之内各合约的相关（随机 50、每 10 天 / 每 15 天 / 最后交易日 0.05 带）
import numpy as np, pandas as pd
from src import final_etf236 as X
from src.final_design272 import OUT as O272, _picks
rows = []
for part in X.PARTS:
    meta, _, _, _ = X.load(part)
    z = np.load(O272 / f"contract_{part}.npz")
    P, wins = _picks(part, meta)
    for lab in ("N10|H∞", "N15|H∞", "N∞|H0.05", "N15|H0.1"):
        K = z[f"d|{lab}"].shape[1]
        mk = z[f"mkt_wk|{lab}"] + z[f"mkt_mid|{lab}"]; idv = z[f"idio_wk|{lab}"] + z[f"idio_mid|{lab}"]; d = z[f"d|{lab}"]
        for des in ("随机 50", "6 类各 10", "只有电子信息 50", "只有其他 50"):
            r = np.random.default_rng(9000)
            Mb, Ib, Db, Mw, Iw = [], [], [], [], []
            cw = []
            for wv, pl in P[des]:
                ph = r.integers(0, K, size=pl.shape)
                m_, i_, d_ = mk[pl, ph].mean(1), idv[pl, ph].mean(1), d[pl, ph].mean(1)
                Mb.append(m_.mean()); Ib.append(i_.mean()); Db.append(d_.mean())
                cw.append(np.corrcoef(m_, i_)[0, 1])
            Mb, Ib, Db = map(np.array, (Mb, Ib, Db))
            rows.append(dict(part=part, rule=lab, design=des, corr_between=np.corrcoef(Mb, Ib)[0, 1], corr_within=np.nanmean(cw),
                             sd_b_mkt=Mb.std(), sd_b_idio=Ib.std(), sd_b_d=Db.std(), sd_b_d_if_mkt_hedged=(Db - Mb).std()))
G = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(G.round(2).to_string(index=False))
