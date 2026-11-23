"""第 47 步：把宏观 / 行业 / 新闻特征放进 deep hedging（2026-11-03，事先定，见 docs/第三阶段_研究日志.md）。

结构、目标、两折、种子都同第 39b 步（call 不交易带）和第 41b 步（雪球拆单比例），只加特征（src/p3_mi.py）：
  47c_a / 47s_a：+ 宏观市场 M；_b：+ 行业 I；_c：+ 新闻 N；_d：+ M + I + N。

python -m src.p3_dl5 build        # → p3/dl5_extra_call.npz、dl5_extra_sb.npz（与 dl2 / dl4 的合约一一对齐）
python -m src.p3_dl5 train [变体 …]
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import stock_pipeline as P
from .call_compare import _windows
from .clv_holdout import holdout_codes
from .data import blended_hv
from . import p3
from . import p3_dl2 as DL
from . import p3_dl3 as D3
from . import p3_dl4 as D4
from . import p3_mi as MI

CALL_BASE, SB_BASE = D3.VARIANTS["39b"][0], D4.VARIANTS["41b"][0]
GROUPS = {"a": MI.M, "b": MI.I, "c": MI.N, "d": MI.M + MI.I + MI.N}
VARIANTS = {f"47c_{k}": ("call", CALL_BASE, g) for k, g in GROUPS.items()}
VARIANTS.update({f"47s_{k}": ("sb", SB_BASE, g) for k, g in GROUPS.items()})
DISCRETE = set(DL.DISCRETE) | set(D4.DISCRETE) | set(MI.DISCRETE)
JD = p3.OUTD / "dl5_jobs"
SRC = {"call": ("dl2_data.npz", "dl2_meta.csv", "dl5_extra_call.npz", DL.FEATS), "sb": ("dl4_data.npz", "dl4_meta.csv", "dl5_extra_sb.npz", D4.FEATS)}


# ── 新特征的数组（与 p3_dl2._contracts / p3_dl4._contracts 同样的窗口取法） ──
def _extra(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = p3.base_features(code, close, amount)
    F.update(D4.features(code, close, amount, F))
    x = MI.stock_feats(code, close, F)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if w in ("2016", "2017") and sample == "711" and kind == "1 月起息":
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        out.append(((sample, kind, code, w), x.reindex(widx).values.astype(np.float32), (close.loc[widx] / close.loc[widx].iloc[0]).values))
    return out


def build():
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + [(c, "另外249", "1 月起息") for c in holdout_codes()]
    with Pool(12, initializer=p3._initw) as pool:
        recs = {k: (x, s) for rr in pool.imap_unordered(_extra, jobs, chunksize=4) for k, x, s in rr}
    for st, (dfile, mfile, efile, _) in SRC.items():
        meta = pd.read_csv(p3.OUTD / mfile, dtype={"code": str, "window": str})
        D = np.load(p3.OUTD / dfile)
        S, mask = D["S"], D["mask"]
        E = np.zeros((len(meta), DL.TMAX, len(MI.EXTRA)), np.float32)
        bad = 0
        for i, r in enumerate(meta.itertuples(index=False)):
            x, s = recs[(r.sample, r.kind, r.code, r.window)]
            T = min(len(x), DL.TMAX)
            E[i, :T] = x[:T]
            m = mask[i] > 0
            if m.sum() != T or np.abs(S[i, :T] - s[:T]).max() > 1e-4:
                bad += 1
        np.savez_compressed(p3.OUTD / efile, E=E)
        print(st, E.shape, "对不齐的合约", bad)


# ── 训练 ──
_D = {}


def _data(st):
    if st not in _D:
        dfile, mfile, efile, feats = SRC[st]
        _D[st] = (dict(np.load(p3.OUTD / dfile)), np.load(p3.OUTD / efile)["E"], pd.read_csv(p3.OUTD / mfile, dtype={"code": str, "window": str}), feats)
    return _D[st]


def _sel(D, E, idx, bi, ei):
    return np.concatenate([D["X"][idx][..., bi], E[idx][..., ei]], -1)


def _tensors(tt, st, D, idx, X):
    keys = ("S", "delta", "opt", "sd", "adv", "lim", "dir", "mask") if st == "call" else D4.KEYS
    B = {k: tt.tensor(D[k][idx]) for k in keys}
    pad = B["mask"] == 0
    B["S"] = tt.where(pad, tt.ones_like(B["S"]), B["S"])
    B["adv"] = tt.clamp(B["adv"], min=1e6)
    if st == "sb":
        B["a6"] = tt.clamp(B["a6"], 0.05, 0.999)
    B["X"] = tt.tensor(X)
    return B


def _train_one(job):
    variant, fold, seed = job
    import torch as tt
    tt.set_num_threads(2)
    st, base, ext = VARIANTS[variant]
    D, E, meta, feats = _data(st)
    bi, ei = [feats.index(f) for f in base], [MI.EXTRA.index(f) for f in ext]
    names = base + ext
    tr_w, va_w = DL.FOLDS[fold]
    j = (meta["sample"] == "711") & (meta.kind == "1 月起息")
    tr, va = (j & meta.window.isin(tr_w)).values, (j & meta.window.isin(va_w)).values
    Xtr, Xva = _sel(D, E, tr, bi, ei), _sel(D, E, va, bi, ei)
    m = D["mask"][tr] > 0
    mu, sdv = Xtr[m].mean(0), Xtr[m].std(0) + 1e-6
    for k, f in enumerate(names):
        if f in DISCRETE:
            mu[k], sdv[k] = 0.0, 1.0
    Btr, Bva = _tensors(tt, st, D, tr, (Xtr - mu) / sdv), _tensors(tt, st, D, va, (Xva - mu) / sdv)
    sim = (lambda B, h: DL.sim(tt, B, tt.zeros_like(B["S"]), *h)) if st == "call" else (lambda B, h: D4.sim(tt, B, h))
    base_h = (lambda B: (None, None)) if st == "call" else (lambda B: B["a6"])
    base_m = {}
    with tt.no_grad():
        for nm, B in (("train", Btr), ("val", Bva)):
            p0 = sim(B, base_h(B))
            base_m[nm] = (float(D3.loss_err(tt, p0, B["mask"])), float(DL.loss_fn(tt, p0)[2]))
    tt.manual_seed(seed)
    net = tt.nn.Sequential(tt.nn.Linear(len(names), 32), tt.nn.SiLU(), tt.nn.Linear(32, 32), tt.nn.SiLU(), tt.nn.Linear(32, 2 if st == "call" else 1))
    tt.nn.init.zeros_(net[-1].weight)
    tt.nn.init.zeros_(net[-1].bias)
    opt = tt.optim.Adam(net.parameters(), lr=D3.LR, weight_decay=1e-4)

    def head(B):
        o = net(B["X"])
        if st == "call":
            w = lambda k: 1e-3 / B["S"] * tt.exp(tt.clamp(o[..., k], -D3.A_MAX, D3.A_MAX))
            return (w(0), w(1))
        return tt.sigmoid(tt.logit(B["a6"]) + tt.clamp(o[..., 0], -D4.O_MAX, D4.O_MAX))

    def loss(B, nm):
        pnl = sim(B, head(B))
        _, mean, cv = DL.loss_fn(tt, pnl)
        e = D3.loss_err(tt, pnl, B["mask"])
        e0, c0 = base_m[nm]
        return -mean + D3.PEN * tt.relu(e - e0) + D3.PEN * tt.relu(c0 - cv), float(mean), float(cv), float(e)

    logs = []
    with tt.no_grad():
        for nm, B in (("train", Btr), ("val", Bva)):
            l0, m0, c0, e0 = loss(B, nm)
            logs.append(dict(variant=variant, fold=fold, seed=seed, epoch=0, split=nm, loss=float(l0), mean=m0, cvar5=c0, err=e0))
    best, state = np.inf, [w.detach().clone() for w in net.parameters()]
    for ep in range(1, D3.EPOCHS + 1):
        opt.zero_grad()
        l, mtr, ctr, etr = loss(Btr, "train")
        l.backward()
        opt.step()
        if ep % 10 == 0:
            with tt.no_grad():
                lv, mv, cv, ev = loss(Bva, "val")
            logs.append(dict(variant=variant, fold=fold, seed=seed, epoch=ep, split="train", loss=float(l), mean=mtr, cvar5=ctr, err=etr))
            logs.append(dict(variant=variant, fold=fold, seed=seed, epoch=ep, split="val", loss=float(lv), mean=mv, cvar5=cv, err=ev))
            if float(lv) < best:
                best, state = float(lv), [w.detach().clone() for w in net.parameters()]
    W = {f"{fold}_s{seed}_w{i}": w.numpy() for i, w in enumerate(state)}
    W[f"{fold}_mu"], W[f"{fold}_sd"] = mu, sdv
    print(variant, fold, seed, "best val", round(best, 2), "epoch0 val", round(logs[1]["loss"], 2), flush=True)
    return W, logs


def _train_save(job):
    W, lg = _train_one(job)
    f = JD / f"{job[0]}_{job[1]}_s{job[2]}"
    pd.DataFrame(lg).to_csv(f.with_suffix(".csv"), index=False)
    np.savez(f.with_suffix(".npz"), **W)
    return job


def train(variants=None):
    variants = variants or list(VARIANTS)
    jobs = [(v, f, s) for v in variants for f in DL.FOLDS for s in DL.SEEDS]
    jobs.sort(key=lambda j: -len(DL.FOLDS[j[1]][0]))
    JD.mkdir(exist_ok=True)
    jf = lambda j: JD / f"{j[0]}_{j[1]}_s{j[2]}"
    todo = [j for j in jobs if not jf(j).with_suffix(".npz").exists()]
    print(len(jobs), "个任务，已完成", len(jobs) - len(todo), flush=True)
    with Pool(7) as pool:
        for j in pool.imap_unordered(_train_save, todo):
            print("done", j, flush=True)
    for v in variants:
        st, base, ext = VARIANTS[v]
        feats = SRC[st][3]
        W = {"bi": np.array([feats.index(f) for f in base]), "ei": np.array([MI.EXTRA.index(f) for f in ext])}
        logs = []
        for j in [j for j in jobs if j[0] == v]:
            W.update(dict(np.load(jf(j).with_suffix(".npz"))))
            logs.append(pd.read_csv(jf(j).with_suffix(".csv")))
        np.savez(p3.OUTD / f"dl5_{v}.npz", **W)
        pd.concat(logs).to_csv(p3.OUTD / f"dl5_log_{v}.csv", index=False, encoding="utf-8-sig")


# ── 推断（numpy，3 个种子平均） ──
def _outs(Xb, Xe, fold, W):
    Z = (np.concatenate([Xb[:, W["bi"]], Xe[:, W["ei"]]], 1) - W[f"{fold}_mu"]) / W[f"{fold}_sd"]
    outs = []
    for s in DL.SEEDS:
        w = [W[f"{fold}_s{s}_w{i}"] for i in range(6)]
        h = Z @ w[0].T + w[1]
        h = h / (1 + np.exp(-h))
        h = h @ w[2].T + w[3]
        h = h / (1 + np.exp(-h))
        outs.append(h @ w[4].T + w[5])
    return outs


def band_np(Xb, Xe, S, fold, W):
    outs = _outs(Xb, Xe, fold, W)
    w = lambda k: np.mean([1e-3 / S * np.exp(np.clip(o[:, k], -D3.A_MAX, D3.A_MAX)) for o in outs], 0)
    return w(0), w(1)


def rate_np(Xb, Xe, a6, fold, W):
    a6 = np.clip(a6, 0.05, 0.999)
    lg = np.log(a6 / (1 - a6))
    return np.mean([1 / (1 + np.exp(-(lg + np.clip(o[:, 0], -D4.O_MAX, D4.O_MAX)))) for o in _outs(Xb, Xe, fold, W)], 0)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "train":
        train(sys.argv[2:] or None)
