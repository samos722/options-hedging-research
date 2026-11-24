# -*- coding: utf-8 -*-
"""第 235 步：分批对冲（研究日志"第 235 步登记"）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_split235 meta    # (a) 母单口径 → meta.csv
    同上 stage   # (b) 分批建仓 / 平仓 → stage.csv
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_group228 as G8
from . import final_intraday178 as E
from .final_net234 import _dates, cost_of
from .p3 import OUTD

OUT = OUTD / "final_split235"
RULES = {"每日 delta｜收盘": ("daily", {}, False), "LMKW η1000｜盘中": ("lmkw", dict(eta=1000.0), True), "LMKW η300｜盘中": ("lmkw", dict(eta=300.0), True),
         "LMKW η100｜盘中": ("lmkw", dict(eta=100.0), True), "WW γ1000｜盘中": ("ww", dict(ww_gamma=1000.0), True)}


def _sets():
    F = pd.read_csv(G8.OUT / "features.csv", dtype={"code": str, "window": str, "sample": str}).set_index("key")
    for name in E.SETS["call"]["late"]:
        D = E.load("call", name, "late")
        meta = D["meta"]
        keep = ((meta["sample"].astype(str) == "711") & (meta.window.astype(str) != "last1y")).values
        yield name, D, keep, F.reindex(G8._key(meta).values)


def _stockday(rows):
    """rows：每份合约每天的买入、卖出金额 + 日波动、日成交额 + 股票、交易日序号。同一只股票同一天、同方向合一笔，返回冲击（占名义本金）之和。"""
    g = rows.groupby(["code", "didx"]).agg(b=("b", "sum"), s=("s", "sum"), sd=("sd", "first"), adv=("adv", "first"))
    _, ib = cost_of(g.b.values, g.sd.values, g.adv.values, np.ones(len(g), bool))
    _, is_ = cost_of(g.s.values, g.sd.values, g.adv.values, np.zeros(len(g), bool))
    return float((ib + is_).sum())


def _rows(D, o, keep, f, get):
    B = D["B"]
    S, sd, adv, m = (B[k].double().numpy() for k in ("S", "sd", "adv", "mask"))
    tr = o["tr"].double().numpy()
    b = o["tib"].double().numpy() + np.clip(tr, 0, None) * S
    s = o["tis"].double().numpy() + np.clip(-tr, 0, None) * S
    meta = D["meta"]
    out = []
    for i in np.where(keep)[0]:
        dts = get(str(meta.code.iloc[i]))
        p0 = int(np.searchsorted(dts, int(f.issue.iloc[i])))
        tt = np.where((m[i] > 0) | (b[i] != 0) | (s[i] != 0))[0]
        tt = tt[p0 + tt < len(dts)]
        out.append(pd.DataFrame(dict(code=str(meta.code.iloc[i]), didx=p0 + tt, b=b[i, tt], s=s[i, tt], sd=sd[i, tt], adv=adv[i, tt])))
    return pd.concat(out, ignore_index=True), b, s, sd, adv, m


def meta():
    OUT.mkdir(parents=True, exist_ok=True)
    get = _dates()
    res = []
    for rule, (kind, prm, intra) in RULES.items():
        tot = dict(n=0, eng_fee=0.0, eng_imp=0.0, meta_imp=0.0, p=0.0)
        rows_all = []
        for name, D, keep, f in _sets():
            with torch.no_grad():
                o = E.pnl(D, kind, dict(prm), intra=intra, ret_trades=True)
            rows, b, s, sd, adv, m = _rows(D, o, keep, f, get)
            rows_all.append(rows)
            _, ib = cost_of(b, sd, adv, np.ones(b.shape, bool))
            _, is_ = cost_of(s, sd, adv, np.zeros(s.shape, bool))
            k = keep
            tot["n"] += int(k.sum())
            tot["eng_fee"] += float(o["c_fee"].double().numpy()[k].sum())
            tot["eng_imp"] += float(o["c_imp"].double().numpy()[k].sum())
            tot["meta_imp"] += float(((ib + is_) * (m > 0)).sum(1)[k].sum())
            tot["p"] += float(o["p"].double().numpy()[k].sum())
            print(rule, name, flush=True)
        desk_imp = _stockday(pd.concat(rows_all, ignore_index=True))
        n = tot["n"]
        res.append(dict(rule=rule, n=n, fee=tot["eng_fee"] / n * 1e4, imp_engine=tot["eng_imp"] / n * 1e4, imp_meta=tot["meta_imp"] / n * 1e4,
                        imp_desk=desk_imp / n * 1e4, pnl_engine=tot["p"] / n * 1e4))
    R = pd.DataFrame(res)
    base = R.set_index("rule").loc["每日 delta｜收盘"]
    for lv in ("engine", "meta", "desk"):
        R[f"cost_{lv}"] = R.fee + R[f"imp_{lv}"]
    R["d_engine"] = R.pnl_engine - base.pnl_engine                                  # 相对每日对冲的平均多赚（引擎口径）
    for lv in ("meta", "desk"):                                                     # 换成母单 / 柜台口径：平均多赚 = 引擎口径 − 自己多出来的冲击 + 每日对冲多出来的冲击
        R[f"d_{lv}"] = R.d_engine - (R[f"imp_{lv}"] - R.imp_engine) + (base[f"imp_{lv}"] - base.imp_engine)
    R.to_csv(OUT / "meta.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))


def _ramp(B, K):
    """目标持仓 = δ × 系数：起息后前 K 天匀速建到 δ，到期前最后 K 天匀速平到 0（到期那天引擎按 roll 调到 0）。"""
    d = B["delta"].clone()
    m, roll = B["mask"].numpy() > 0, B["roll"].numpy() > 0
    N, T = d.shape
    fac = np.ones((N, T))
    t = np.arange(T)
    for i in range(N):
        rr = np.where(roll[i] & (t > 0))[0]
        te = rr[0] if len(rr) else int(m[i].sum())
        fac[i, :K] = np.minimum(1.0, (t[:K] + 1) / K)
        w = (t > te - K) & (t < te)
        fac[i, w] = np.minimum(fac[i, w], (te - t[w]) / K)
    return d * torch.from_numpy(fac).float()


def _expired(B):
    """数据里有到期日（第 0 天以后有 roll）的合约；_ramp 对没到期的会把数据最后几天当成到期前平仓。"""
    roll = B["roll"].numpy() > 0
    return roll[:, 1:].any(1)


def stage():
    from .final_sample231 import pred_p
    OUT.mkdir(parents=True, exist_ok=True)
    get = _dates()
    rows = []
    base_p, base_c, D_all = {}, {}, []
    out = {}
    for K in (1, 2, 3, 5):
        P, Cn, Rw, W = [], [], [], []
        for name, D, keep, f in _sets():
            keep = keep & _expired(D["B"])                                        # 按核对改：数据里还没到期的合约（1,437 份）没有"到期前 K 天"，去掉
            D2 = dict(D)
            D2["B"] = dict(D["B"])
            if K > 1:
                D2["B"]["delta"] = _ramp(D["B"], K)
            with torch.no_grad():
                o = E.pnl(D2, "daily", {}, intra=False, ret_trades=True)
            r, b, s, sd, adv, m = _rows(D2, o, keep, f, get)
            Rw.append(r)
            P.append(o["p"].double().numpy()[keep] * 1e4)
            Cn.append(o["c"].double().numpy()[keep] * 1e4)
            W.append(D["meta"].window.astype(str).values[keep])
        rr = pd.concat(Rw, ignore_index=True)
        g = rr.assign(x=rr.b - rr.s).groupby(["code", "didx"]).agg(x=("x", "sum"), sd=("sd", "first"), adv=("adv", "first"))
        fn, in_ = cost_of(g.x.abs().values, g.sd.values, g.adv.values, g.x.values > 0)
        out[K] = dict(p=np.concatenate(P), c=np.concatenate(Cn), w=np.concatenate(W), desk_net=float((fn + in_).sum()) / len(np.concatenate(P)) * 1e4)
        print("K", K, flush=True)
    b0 = out[1]
    for K in (1, 2, 3, 5):
        d = out[K]["p"] - b0["p"]
        dc = out[K]["c"] - b0["c"]
        w = b0["w"]
        wins = sorted(set(w))
        mu = np.array([d[w == x].mean() for x in wins])[:, None]
        sd = np.array([d[w == x].std(ddof=1) for x in wins])[:, None]
        Nm = np.array([(w == x).sum() for x in wins])
        rows.append(dict(K=K, d_mean=float(d.mean()), d_sd=float(d.std()), cost_saved_engine=float(-dc.mean()), desk_net_cost=out[K]["desk_net"],
                         desk_saved=float(b0["desk_net"] - out[K]["desk_net"]), delta_pnl_change=float(d.mean() + dc.mean()),
                         p_even_50=float(pred_p(mu, sd, Nm, 50)[0]) if K > 1 else 1.0, p_even_100=float(pred_p(mu, sd, Nm, 100)[0]) if K > 1 else 1.0,
                         month_share_pos=float((mu[:, 0] >= 0).mean()) if K > 1 else 1.0))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "stage.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    {"meta": meta, "stage": stage}[sys.argv[1]]()
