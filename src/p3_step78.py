"""第 78 步：波动率的期限结构（1、2、3、6、9、12 个月各拟合一条，再按总方差插值；见 docs/第三阶段_研究日志.md）。

历史：期限 k 的 vol = 过去 k 个交易日的实现波动。
预测（HAR）：log(未来 k 天实现波动) = a_k + b1·log RV21 + b2·log RV63 + b3·log RV252，711 只 2016–2020 合在一起估。
对冲目标 = BS 表 delta（σ = 剩余期限对应的 vol）；合约、票息、逐日估值不变。规则、样本、汇总同第 74 步。

python -m src.p3_step78 fit
python -m src.p3_step78 run [进程数]
python -m src.p3_step78 sum
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .p3 import OUTD
from . import grid711 as G
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step64 as S64
from . import p3_step74 as S74
from . import report_snowball as RS
from .p3_timing import transform

K = np.array([21, 42, 63, 126, 189, 252])
BS, TH, TF = S74.BS, "历史期限结构", "预测期限结构"
TARGETS = [BS, TH, TF]
_FIT = None


def _rets(close):
    r = np.log(close).diff()
    gap = pd.Series(close.index, index=close.index).diff().dt.days
    return r.where((np.abs(np.expm1(r)) <= 0.205) & (gap <= 10))


def _past(r, k):
    return r.rolling(k, min_periods=int(0.8 * k)).std() * np.sqrt(C.DAYS)


def tenor_vols(close, fit=None):
    """每天收盘后：历史期限结构（6 列）、预测期限结构（6 列）。"""
    r = _rets(close)
    hist = pd.DataFrame({k: _past(r, k) for k in K})
    fit = fit or _FIT
    if fit is None:
        return hist, None
    lx = np.log(pd.DataFrame({21: _past(r, 21), 63: _past(r, 63), 252: _past(r, 252)}).clip(lower=0.05))
    pred = pd.DataFrame({k: np.exp(fit[str(k)]["a"] + fit[str(k)]["b"][0] * lx[21] + fit[str(k)]["b"][1] * lx[63] + fit[str(k)]["b"][2] * lx[252]
                                   + 0.5 * fit[str(k)]["s2"]) for k in K})
    return hist, pred


def term_vol(row, tau):
    """一行 6 个期限的 σ → 剩余 τ 天的 σ（按总方差线性插值；τ < 21 用 21 天的）。"""
    s = np.asarray(row, float)
    if not np.all(np.isfinite(s)):
        return np.nan
    if tau <= K[0]:
        return float(s[0])
    w = np.interp(tau, K, s ** 2 * K)
    return float(np.sqrt(w / tau))


def fit():
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    for c in codes:
        close, _ = P._load(c)
        if len(close) < 300:
            continue
        r = _rets(close)
        X = pd.DataFrame({"x21": _past(r, 21), "x63": _past(r, 63), "x252": _past(r, 252), "bl": blended_hv(close)})
        for k in K:
            X[f"f{k}"] = _past(r, k).shift(-k)            # 未来 k 天（t+1 … t+k）的实现波动
            X[f"h{k}"] = _past(r, k)
        X["code"] = c
        rows.append(X)
    d = pd.concat(rows)
    d = d[(d[["x21", "x63", "x252", "bl"]] >= 0.05).all(1)]
    tr = d.loc[(d.index >= "2016-01-01") & (d.index <= "2020-12-31")]
    te = d.loc[d.index >= "2021-01-01"]
    out, rep = {}, []
    for k in K:
        t = tr.dropna(subset=[f"f{k}"])
        t = t[t[f"f{k}"] >= 0.05]
        A = np.column_stack([np.ones(len(t)), np.log(t.x21), np.log(t.x63), np.log(t.x252)])
        y = np.log(t[f"f{k}"].values)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        s2 = float(np.var(y - A @ beta))
        out[str(k)] = dict(a=float(beta[0]), b=[float(b) for b in beta[1:]], s2=s2, n=int(len(t)))
        e = te.dropna(subset=[f"f{k}", f"h{k}"])
        e = e[e[f"f{k}"] >= 0.05]
        ye = np.log(e[f"f{k}"].values)
        pe = beta[0] + beta[1] * np.log(e.x21) + beta[2] * np.log(e.x63) + beta[3] * np.log(e.x252)
        rep.append(dict(k=k, b21=beta[1], b63=beta[2], b252=beta[3], r2_train=1 - s2 / np.var(y), n_test=len(e),
                        mse_har=float(np.mean((ye - pe) ** 2)), mse_hist=float(np.mean((ye - np.log(e[f"h{k}"])) ** 2)),
                        mse_blend=float(np.mean((ye - np.log(e.bl)) ** 2))))
    json.dump(out, open(OUTD / "step78_har.json", "w"), indent=1)
    R = pd.DataFrame(rep)
    R.to_csv(OUTD / "step78_forecast.csv", index=False)
    pd.set_option("display.width", 200)
    print("各期限的回归系数和 2021 以后样本外的预测误差（log 实现波动的均方误差；越小越好）")
    print(R.round(4).to_string(index=False))


def _init():
    global _FIT
    S55._init()
    _FIT = json.load(open(OUTD / "step78_har.json"))


def targets(p, e, hist, pred, tab):
    q = p.q_target.values
    out = {TH: q.copy(), TF: q.copy()}
    x, d, ki, vol, cp, s0 = (p[c].values for c in ("x", "d", "ki", "vol", "coupon", "s0"))
    H, F = hist.reindex(p.index).values, pred.reindex(p.index).values
    for t in range(min(e, len(p))):
        tau = int(C.SB_T * C.DAYS) - int(d[t])
        tag = "post" if ki[t] else "pre"
        for name, M in ((TH, H), (TF, F)):
            s = term_vol(M[t], tau)
            if not np.isfinite(s):
                s = vol[t]
            dl = tab.lookup(f"{tag}_delta", s, int(d[t]), x[t], cp[t])
            out[name][t] = float(np.clip(dl, -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
    return out


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RS._features(code, close, amount), code, close, amount, "none")
    tab = P._G["tables"]["snowball"]
    hist, pred = tenor_vols(close)
    if kind == "新样本":
        sets = [("其余月份", S60.issue_dates(close, vol, rr)), ("2016–2017", S64._issue(close, vol, rr, 22))]
        jobs = [(kd, mth, t0) for kd, ds in sets for mth, t0 in ds.items()]
        scen = S74.SCEN[:1]
    else:
        jobs = []
        for w, widx in _windows(close, sample, kind).items():
            widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
            if widx is not None:
                jobs.append((kind, w, widx[0]))
        scen = S74.SCEN
    rows = []
    for kd, w, t0 in jobs:
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        q_tab = p.q_target.values.copy()
        tg = {BS: q_tab}
        tg.update(targets(p, e, hist, pred, tab))
        S = p.S.values
        own = float(np.log(S[min(e, len(S) - 1)] / S[0]))
        for sc, lam, prm in scen:
            for tname in TARGETS:
                for hname, rule, prep in S74.HEDGERS:
                    if prm is not None:
                        C.IMPACT.update(prm)
                    p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                    if prep is not None:
                        prep(p, Fe)
                    p["q_target"] = tg[tname]
                    b = run_rule(p, rule, lam)
                    C.IMPACT.update(C.IMPACT_CAL)
                    rows.append(S55._row("snowball", sample, kd, code, w, sc, f"{tname} | {hname}", b.pnl.values, b, S,
                                         RS._fees_daily(b.q.values, S).sum(), e=e, end=end, life=int(e), target=tname, hedger=hname, own=own,
                                         q_mean=float(np.mean(tg[tname][:max(e, 1)] - q_tab[:max(e, 1)]) * 100)))
        p["q_target"] = q_tab
    return rows


def run(procs=10):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()] + [(c, "711", "新样本") for c in main]
    rows = []
    with Pool(procs, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 200 == 0:
                print("job", i, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step78_contracts.parquet")
    print("contracts", len(d))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else:
        S74.summ("step78")
