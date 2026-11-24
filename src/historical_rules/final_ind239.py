# -*- coding: utf-8 -*-
"""第 239 步（研究日志"第 239 步登记"）：只有一个行业 50 只的账，用行业 ETF（消费 159928、信息技术 159939）对冲行业那部分；对照不用 ETF、宽基 510500。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_ind239 run   → p3/final_ind239/curve.csv
"""
import numpy as np
import pandas as pd

from . import config as C
from . import final_etf236 as X
from . import final_group228 as G8
from .p3 import OUTD

OUT = OUTD / "final_ind239"
BOOKS = {"消费": "159928", "电子信息": "159939"}
RULES = ("每 5 天", "每 10 天", "每 20 天", "每 30 天")
HS = (0.02, 0.05, 0.10)
DRAWS = 500
NB = 50


def _etf(code):
    d = pd.read_csv(C.DATA_DIR / "etf_daily" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    px = d.close_qfq
    r = px.pct_change()
    return dict(px=px, r=r, adv=d.amount.rolling(20, min_periods=5).mean().shift(1), sd=r.rolling(60, min_periods=20).std().shift(1))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in X.PARTS:
        meta, R, base, dates = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        codes = meta.code.astype(str).values
        ind = X._feat(part).reindex(G8._key(meta).values)["行业 6 类"].values
        rng = np.random.default_rng({"h1617": 2391, "early": 2392, "late": 2393}[part])
        picks = {g: {} for g in BOOKS}
        for wv in wins:
            ii = np.where(w == wv)[0]
            for g in BOOKS:
                loc = np.where(ind[ii] == g)[0]
                picks[g][wv] = loc[np.argsort(rng.random((DRAWS, len(loc))), axis=1)[:, :NB]]
        for g, icode in BOOKS.items():
            for ecode in (None, "510500", icode):
                if ecode is not None:
                    ef = _etf(ecode)
                    cal = ef["px"].index[ef["px"].notna()]
                    cal_int = cal.strftime("%Y%m%d").astype(int).values
                    beta = np.nan_to_num(X._beta_mat(codes, dates, ef["px"]), nan=1.0)
                    r_all = ef["r"].reindex(cal).fillna(0.0).values
                    adv_all = ef["adv"].reindex(cal).bfill().values
                    sd_all = ef["sd"].reindex(cal).bfill().values
                for h in RULES:
                    d, x = R[h]["d"], R[h]["x"]
                    V = {k: [] for k in ["无"] + ["每天"] + [f"带 {H:g}" for H in HS]}
                    for wv in wins:
                        ii = np.where(w == wv)[0]
                        pl = picks[g][wv]
                        dd = d[ii][pl].mean(1)
                        if ecode is None:
                            V["无"].append(dd)
                            continue
                        dw = dates[ii]
                        kk = np.searchsorted(cal_int, dw.clip(min=0))
                        lo = int(kk[dw > 0].min())
                        hi = min(int(kk[dw > 0].max()) + 2, len(cal_int))
                        Eb = np.zeros((len(ii), hi - lo))
                        ex = beta[ii] * x[ii]
                        for j in np.unique(pl):                                         # 只填会被抽到的合约
                            ok = np.where(dw[j] > 0)[0]
                            if not len(ok):
                                continue
                            kj = kk[j, ok] - lo
                            seg = np.diff(np.append(kj, kj[-1] + 1))
                            Eb[j, kj[0]:kj[-1] + 1] = np.repeat(ex[j, ok], seg)[: hi - lo - kj[0]]
                        o, _ = X._overlay(Eb, pl, r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi])
                        V["每天"].append(dd + o)
                        res = X._overlay_band(Eb, pl, r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi], Hs=HS)
                        for H, (ob, _) in res.items():
                            V[f"带 {H:g}"].append(dd + ob)
                    for k, v in V.items():
                        if not v:
                            continue
                        A = np.concatenate(v)
                        rows.append(dict(part=part, book=g, etf=ecode or "无", leg=k, rule=h, mean=float(A.mean()), q05=float(np.quantile(A, 0.05)),
                                         p_even=float((A >= 0).mean())))
                print(part, g, ecode, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "curve.csv", index=False, encoding="utf-8-sig")
    G = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    for g in BOOKS:
        t = G[(G.book == g)].assign(v=lambda z: z["mean"].round(0).astype(int).astype(str) + " / " + z.q05.round(0).astype(int).astype(str))
        print(g); print(t.pivot_table(index=["rule", "etf", "leg"], columns="part", values="v", aggfunc="first").to_string())


def decomp():
    """第 239b 步：(1) 单一行业整批（该行业全部合约）每天的敞口盈亏 E_t = Σ x_i,t · r_i,t+1 跟 ETF 腿（不算成本）H_t = −Σ β_i x_i,t · r_ETF,t+1 的日相关、R²；
    (2) 50 只的单一行业账，ETF 腿每天调、不算任何成本（手续费、冲击、资金 / 融券都是 0）的平均、q05，拆开成本。"""
    from . import final_intraday178 as E
    rows, crow = [], []
    for part in X.PARTS:
        meta, R, base, dates = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        codes = meta.code.astype(str).values
        ind = X._feat(part).reindex(G8._key(meta).values)["行业 6 类"].values
        S = np.concatenate([E.load("call", nm, part)["B"]["S"].double().numpy()[np.load(X.OUT / f"pos_{part}_{nm}.npz")["keep"]] for nm in E.SETS["call"][part]])
        M = dates > 0
        rs = np.zeros_like(S)
        rs[:, :-1] = np.where(M[:, 1:], S[:, 1:] / S[:, :-1] - 1, 0.0)
        rng = np.random.default_rng({"h1617": 2391, "early": 2392, "late": 2393}[part])
        picks = {g: {} for g in BOOKS}
        for wv in wins:
            ii = np.where(w == wv)[0]
            for g in BOOKS:
                loc = np.where(ind[ii] == g)[0]
                picks[g][wv] = loc[np.argsort(rng.random((DRAWS, len(loc))), axis=1)[:, :NB]]          # 同 run() 的账
        for g, icode in BOOKS.items():
            for ecode in ("510500", icode):
                ef = _etf(ecode)
                cal = ef["px"].index[ef["px"].notna()]
                cal_int = cal.strftime("%Y%m%d").astype(int).values
                beta = np.nan_to_num(X._beta_mat(codes, dates, ef["px"]), nan=1.0)
                r_all = ef["r"].reindex(cal).fillna(0.0).values
                zeros = np.zeros(len(cal))
                for h in ("每 10 天", "每 20 天"):
                    d, x = R[h]["d"], R[h]["x"]
                    V, cs = [], []
                    for wv in wins:
                        ii = np.where(w == wv)[0]
                        dw = dates[ii]
                        kk = np.searchsorted(cal_int, dw.clip(min=0))
                        lo = int(kk[dw > 0].min())
                        hi = min(int(kk[dw > 0].max()) + 2, len(cal_int))
                        Eb = np.zeros((len(ii), hi - lo))
                        Ex = np.zeros(hi - lo)
                        Hx = np.zeros(hi - lo)
                        ex = beta[ii] * x[ii]
                        mem = np.where(ind[ii] == g)[0]
                        for j in range(len(ii)):
                            ok = np.where(dw[j] > 0)[0]
                            if not len(ok):
                                continue
                            kj = kk[j, ok] - lo
                            seg = np.diff(np.append(kj, kj[-1] + 1))
                            Eb[j, kj[0]:kj[-1] + 1] = np.repeat(ex[j, ok], seg)[: hi - lo - kj[0]]
                            if j in set(mem):
                                np.add.at(Ex, kj, x[ii[j], ok] * rs[ii[j], ok])
                                nxt = kj + lo + 1
                                good = nxt < len(cal_int)
                                np.add.at(Hx, kj[good], -ex[j, ok[good]] * r_all[nxt[good]])
                        c = np.corrcoef(Ex, Hx)[0, 1] if Ex.std() > 0 and Hx.std() > 0 else np.nan
                        cs.append(c)
                        pl = picks[g][wv]
                        dd = d[ii][pl].mean(1)
                        o = X._overlay_v(Eb, pl, r_all[lo:hi], zeros[lo:hi], np.full(hi - lo, 1e18), sell_fee=0.0, fin_on=False, buy_fee=0.0)   # 不算任何成本：日波动设 0 → 冲击 0，买卖手续费 0，不算资金 / 融券
                        V.append(dd + o)
                    A = np.concatenate(V)
                    rows.append(dict(part=part, book=g, etf=ecode, rule=h, mean_nocost=float(A.mean()), q05_nocost=float(np.quantile(A, 0.05))))
                    crow.append(dict(part=part, book=g, etf=ecode, rule=h, corr_median=float(np.nanmedian(cs)), r2_median=float(np.nanmedian(np.array(cs) ** 2)), corr_p10=float(np.nanpercentile(cs, 10)), corr_p90=float(np.nanpercentile(cs, 90))))
                print(part, g, ecode, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "nocost.csv", index=False, encoding="utf-8-sig")
    Cc = pd.DataFrame(crow)
    Cc.to_csv(OUT / "corr.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    D["v"] = D.mean_nocost.round(0).astype(int).astype(str) + " / " + D.q05_nocost.round(0).astype(int).astype(str)
    print(D.pivot_table(index=["book", "rule", "etf"], columns="part", values="v", aggfunc="first").to_string())
    print(Cc.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    {"run": run, "decomp": decomp}[sys.argv[1]]()
