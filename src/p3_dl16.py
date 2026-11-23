"""第 120 步：按文献的做法重做雪球的深度对冲（见 docs/第三阶段_研究日志.md）。

- 模拟器：每份合约单独模拟，局部波动、风险中性（Buehler 等 2022：去掉漂移），σ_loc 来自 2016–2020 历史曲面（第 79 步），
  v0 = 起息日加权历史波动；日期、成交额、涨跌幅限制用真实的。票息、估值、delta 都按局部波动表（vol = v0）。
- 网络（目标都是 CVaR5，Buehler 等 2019）：
  FB  半循环前馈：q = 目标 + 30% / S · tanh(网络(期权状态, 昨天的缺口))
  LB  同上，LSTM（Zhang & Huang 2021）
  NTB 不交易带（Imaki 等 2021）：带宽 = 10% · softplus(网络(期权状态)) / S，q = 把昨天的持仓夹进 [目标 − 下带, 目标 + 上带]
- 基准：每日局部波动 delta、48c。

python -m src.p3_dl16 grid
python -m src.p3_dl16 build
python -m src.p3_dl16 train
python -m src.p3_dl16 eval
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import p3_dl4 as D4
from . import p3_dl9 as D9
from . import p3_dl10 as D10
from . import p3_lv as L
from . import p3_sim as SIM
from . import report_snowball as RS
from . import stock_pipeline as P
from .call_compare import _windows
from .clv_holdout import holdout_codes
from .data import blended_hv
from .p3 import OUTD
from .p3_step55 import TEST

JD = OUTD / "dl16_jobs"
GRID = OUTD / "dl16_lvgrid.npz"
XG = np.linspace(0.30, 3.0, 541)
NDAY = 261
DT = D9.DT
TRAIN_SEEDS, VAL_SEED, TEST_SEED = (0, 1, 2), 3, 4
TRAIN_JAN = [str(y) for y in range(2016, 2021)]
TRAIN_JUL = [f"{y}-07" for y in range(2016, 2021)]
K_ND, CAP48, BAND0 = D9.K_ND, D9.CAP48, 0.10
NETS = ("FB", "LB", "NTB")
SEEDS = (0, 1)
STEPS, BATCH, EVAL_EVERY, PATIENCE, LR, THREADS, WORKERS = 1500, 1024, 10, 400, 2e-3, 2, 6
_G = {}


# ─────────────────────────── 局部波动网格 ───────────────────────────
def _grid_one(v):
    lv, _ = L.local_vol(v)
    out = np.zeros((NDAY, len(XG)), np.float32)
    for d in range(NDAY):
        out[d] = lv(XG, d / C.DAYS)
    return v, out


def grid(procs=12):
    vols = np.array(C.VOL_GRID)
    with Pool(procs) as pool:
        res = dict(pool.map(_grid_one, list(vols)))
    sig = np.stack([res[v] for v in vols])
    np.savez_compressed(GRID, vols=vols, xs=XG, sig=sig)
    j = int(np.argmin(np.abs(vols - 0.4)))
    print("vol 40%：σ_loc（第 0 / 126 / 250 天，x = 0.75 / 1.0 / 1.3）",
          [[round(float(np.interp(x, XG, sig[j, d])), 3) for x in (0.75, 1.0, 1.3)] for d in (0, 126, 250)], flush=True)


def _sig_at(v0):
    g = _G["g"]
    vols = g["vols"]
    v = float(np.clip(v0, vols[0], vols[-1]))
    j = int(np.clip(np.searchsorted(vols, v) - 1, 0, len(vols) - 2))
    w = (v - vols[j]) / (vols[j + 1] - vols[j])
    return (1 - w) * g["sig"][j] + w * g["sig"][j + 1]


def simulate(close, code, t0, v0, seed, salt):
    """从 t0 起一条风险中性的局部波动路径（x = S/S0），收益截在当天的涨跌幅以内。"""
    i0 = close.index.get_loc(t0)
    idx = close.index[i0: i0 + 1 + RS.EXT]
    n = len(idx)
    sg_tab = _sig_at(v0)
    rng = np.random.default_rng(int(code) * 1000 + seed * 97 + salt)
    z = rng.standard_normal(n)
    pct = SIM.limit_pct(code, idx)
    x = np.ones(n)
    lim = np.zeros(n, int)
    for t in range(1, n):
        d = min(t - 1, NDAY - 1)
        s = float(np.interp(x[t - 1], XG, sg_tab[d]))
        r = np.expm1((C.R - C.Q - 0.5 * s * s) * DT + s * np.sqrt(DT) * z[t])
        r = float(np.clip(r, -pct[t], pct[t]))
        lim[t] = 1 if r >= pct[t] - 1e-12 else (-1 if r <= -pct[t] + 1e-12 else 0)
        x[t] = x[t - 1] * (1 + r)
    return pd.Series(float(close.iloc[i0]) * x, index=idx), pd.Series(lim, index=idx)


def _init_build():
    L.initw_lv()
    _G["g"] = dict(np.load(GRID))


def _one(args):
    code, sample, kind, wins, seeds = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    adv = amount.rolling(20, min_periods=5).mean().shift(1)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if w not in wins:
            continue
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is None:
            continue
        t0 = widx[0]
        v0 = float(vol.loc[t0])
        salt = sum(ord(ch) for ch in w)
        for s in seeds:
            cl, lim = simulate(close, code, t0, v0, s, salt)
            sg = np.sign(np.log(cl).diff().fillna(0.0))
            F = {"adv": adv.reindex(cl.index), "fz": pd.Series(np.where(lim.values != 0, sg.values, 0.0), index=cl.index),
                 "dir_snowball": pd.Series(0.0, index=cl.index)}
            p, Fe, e, end = RS._contract_path(cl, pd.Series(v0, index=cl.index), F, t0)
            out.append(D9._rec(p, Fe, lim, False, dict(sample=sample, kind=kind, code=code, window=w, seed=s, market="LVsim", end=end)))
    return out


def build(procs=13):
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    hold = holdout_codes()
    sets = {
        "train": [(c, "711", "1 月起息", TRAIN_JAN, TRAIN_SEEDS) for c in main] + [(c, "711", "7 月起息", TRAIN_JUL, TRAIN_SEEDS) for c in main],
        "val": [(c, "711", "1 月起息", TRAIN_JAN, (VAL_SEED,)) for c in main] + [(c, "711", "7 月起息", TRAIN_JUL, (VAL_SEED,)) for c in main],
        "test": [(c, "711", "1 月起息", TEST[("711", "1 月起息")], (TEST_SEED,)) for c in main] +
                [(c, "711", "7 月起息", TEST[("711", "7 月起息")], (TEST_SEED,)) for c in main] +
                [(c, "另外249", "1 月起息", TEST[("另外249", "1 月起息")], (TEST_SEED,)) for c in hold],
    }
    with Pool(procs, initializer=_init_build) as pool:
        for name, jobs in sets.items():
            t0 = time.time()
            D9._save([r for rr in pool.imap_unordered(_one, jobs, chunksize=4) for r in rr], f"sb_LVsim_{name}")
            print("  ", name, round(time.time() - t0), "秒", flush=True)


# ─────────────────────────── 网络与可微模拟器 ───────────────────────────
def _nets(tt, kind, seed):
    tt.manual_seed(seed)
    nf = len(D9.OPT_IDX)
    if kind == "LB":
        cell = tt.nn.LSTMCell(nf + 2, 32)
        head = tt.nn.Linear(32, 1)
        tt.nn.init.zeros_(head.weight)
        tt.nn.init.zeros_(head.bias)
        return tt.nn.ModuleDict({"cell": cell, "head": head})
    out = 2 if kind == "NTB" else 1
    nin = nf if kind == "NTB" else nf + 1
    net = tt.nn.Sequential(tt.nn.Linear(nin, 64), tt.nn.SiLU(), tt.nn.Linear(64, 64), tt.nn.SiLU(), tt.nn.Linear(64, out))
    tt.nn.init.zeros_(net[-1].weight)
    tt.nn.init.zeros_(net[-1].bias)
    return net


def sim(tt, B, kind, net=None, ret_q=False):
    """kind：daily / 48c / FB / LB / NTB。规则同 p3_dl9.sim（48c = 带 + γ6、上限 10%、涨跌停推迟；起息 / 结束调到目标；涨停买不进、跌停卖不出；|q| ≤ 2 倍 cap）。"""
    S, d, lim, sd, adv, m = B["S"], B["delta"], B["lim"], B["sd"], B["adv"], B["mask"]
    fz, roll = B["fz"], B["roll"]
    N, T = S.shape
    Y, qs, NOT = C.IMPACT_CAL["eta"], C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"]
    X = B["X"][..., D9.OPT_IDX]
    Z = B["X"][..., D9.Z_IDX:D9.Z_IDX + 1]
    q_prev = tt.zeros(N)
    h = c_ = None
    if kind == "LB":
        h, c_ = tt.zeros(N, 32), tt.zeros(N, 32)
    pnl, cst, qq = [], [], []
    for t in range(T):
        tgt = d[:, t]
        if t == 0:
            q = tgt
        else:
            gap = q_prev - tgt
            if kind == "48c":
                cap = CAP48 / S[:, t]
                edge = tt.minimum(tt.maximum(q_prev, tgt - B["hb"][:, t]), tgt + B["hs"][:, t])
                q = q_prev + B["a6"][:, t] * (edge - q_prev)
                q = tt.where(fz[:, t] * gap > 0, q_prev, q)
                q = tt.minimum(tt.maximum(q, tgt - cap), tgt + cap)
            elif kind in ("FB", "LB"):
                k = K_ND / S[:, t]
                g = gap * S[:, t] / K_ND
                if kind == "FB":
                    o = net(tt.cat([X[:, t], g[:, None]], 1))[:, 0]
                else:
                    h, c_ = net["cell"](tt.cat([X[:, t], Z[:, t], g[:, None]], 1), (h, c_))
                    o = net["head"](h)[:, 0]
                q = tgt + k * tt.tanh(o)
            elif kind == "NTB":
                o = net(X[:, t])
                b = BAND0 * tt.nn.functional.softplus(o) / S[:, t:t + 1]
                q = tt.minimum(tt.maximum(q_prev, tgt - b[:, 0]), tgt + b[:, 1])
            else:
                q = tgt
            q = tt.where(roll[:, t] > 0, tgt, q)
        q = tt.clamp(q, -C.DELTA_CAP, C.DELTA_CAP)
        q = tt.where(lim[:, t] > 0, tt.minimum(q, q_prev), q)
        q = tt.where(lim[:, t] < 0, tt.maximum(q, q_prev), q)
        q = tt.where(m[:, t] > 0, q, q_prev)
        tr = q - q_prev
        notl = tr.abs() * S[:, t]
        phi = notl * NOT / adv[:, t]
        imp = Y * sd[:, t] * tt.sqrt(phi + 1e-10) * tt.clamp(tt.sqrt((phi + 1e-10) / qs), max=1.0)
        fee = tt.where(tr > 0, tt.full_like(tr, C.FEE_BUY), tt.full_like(tr, C.FEE_SELL))
        hedge = q_prev * (S[:, t] - S[:, t - 1]) - C.R * DT * q_prev * S[:, t - 1] if t > 0 else tt.zeros(N)
        cc = (fee + imp) * notl * m[:, t]
        pnl.append((B["opt"][:, t] + hedge) * m[:, t] - cc)
        cst.append(cc)
        if ret_q:
            qq.append((q - tgt) * S[:, t] * m[:, t])
        q_prev = q
    out = (tt.stack(pnl, 1), tt.stack(cst, 1))
    return out + (tt.stack(qq, 1),) if ret_q else out


def _per(tt, pnl, cst, m):
    n = m.sum(1)
    mu = pnl.sum(1) / n
    err = tt.sqrt((((pnl - mu[:, None]) * m) ** 2).sum(1) / (n - 1) * n + 1e-12) * 1e4
    return pnl.sum(1) * 1e4, cst.sum(1) * 1e4, err


def _cv(tt, x):
    return tt.topk(x, max(1, int(round(0.05 * len(x)))), largest=False).values.mean()


def _train_one(job):
    """job = 'FB:s0'。目标：最小化 −CVaR5（期末对冲后总损益，bp）。"""
    import torch as tt
    tt.set_num_threads(THREADS)
    kind, sd_ = job.split(":")
    seed = int(sd_[1:])
    Dtr, mtr = D9._load("sb_LVsim_train")
    Dva, mva = D9._load("sb_LVsim_val")
    tr, va = np.arange(len(mtr)), np.arange(len(mva))
    mu, sd = D9._norm(Dtr, tr)
    Btr, Bva = D9._tensors(tt, Dtr, tr, mu, sd), D9._tensors(tt, Dva, va, mu, sd)
    D9._D.clear()
    net = _nets(tt, kind, seed)
    opt = tt.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    def loss(B):
        pnl, cst = sim(tt, B, kind, net)
        P_, Cc, E = _per(tt, pnl, cst, B["mask"])
        cv = _cv(tt, P_)
        return -cv, float(P_.mean()), float(cv), float(Cc.mean()), float(E.mean())

    with tt.no_grad():
        ref = {r: _per(tt, *sim(tt, Bva, r), Bva["mask"]) for r in ("daily", "48c")}
        base = {r: (float(v[0].mean()), float(_cv(tt, v[0])), float(v[1].mean())) for r, v in ref.items()}
        lv, mv, cv, cc, ev = loss(Bva)
    best, state, best_ep = float(lv), [w.detach().clone() for w in net.parameters()], 0
    logs = [dict(job=job, step=0, split="val", loss=float(lv), mean=mv, cvar5=cv, cost=cc, err=ev)]
    t0 = time.time()
    ntr = len(tr)
    for ep in range(1, STEPS + 1):
        bi = rng.choice(ntr, min(BATCH, ntr), replace=False)
        Bb = {k: v[bi] for k, v in Btr.items()}
        opt.zero_grad()
        l, *_ = loss(Bb)
        l.backward()
        tt.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if ep % EVAL_EVERY == 0:
            with tt.no_grad():
                lv, mv, cv, cc, ev = loss(Bva)
            logs.append(dict(job=job, step=ep, split="val", loss=float(lv), mean=mv, cvar5=cv, cost=cc, err=ev))
            if float(lv) < best:
                best, state, best_ep = float(lv), [w.detach().clone() for w in net.parameters()], ep
            if ep - best_ep >= PATIENCE:
                break
    W = {f"w{i}": w.numpy() for i, w in enumerate(state)}
    W.update(best_ep=np.array(best_ep), mu=mu, sd=sd)
    print(job, "停在", ep, "最好", best_ep, "val CVaR5 %.1f（每日 %.1f、48c %.1f）" % (-best, base["daily"][1], base["48c"][1]),
          "%.0f 分钟" % ((time.time() - t0) / 60), flush=True)
    return W, logs


def _fname(job):
    return JD / job.replace(":", "_")


def _train_save(job):
    JD.mkdir(exist_ok=True)
    f = _fname(job)
    if (f.parent / (f.name + ".npz")).exists():
        return job
    W, lg = _train_one(job)
    pd.DataFrame(lg).to_csv(f.parent / (f.name + ".csv"), index=False)
    np.savez(f.parent / (f.name + ".npz"), **W)
    return job


def train():
    jobs = [f"{k}:s{s}" for k in NETS for s in SEEDS]
    with Pool(min(WORKERS, len(jobs))) as pool:
        for j in pool.imap_unordered(_train_save, jobs):
            print("done", j, flush=True)


# ─────────────────────────── 检验 ───────────────────────────
def _load_net(tt, job):
    f = _fname(job)
    W = dict(np.load(f.parent / (f.name + ".npz")))
    net = _nets(tt, job.split(":")[0], 0)
    with tt.no_grad():
        for i, w in enumerate(net.parameters()):
            w.copy_(tt.tensor(W[f"w{i}"]))
    return net, W["mu"], W["sd"]


def _rows(tt, name, chunk=3000):
    D, meta = D9._load(name)
    nets = {(k, s): _load_net(tt, f"{k}:s{s}") for k in NETS for s in SEEDS}
    runs = [("每日局部波动 delta", "daily", None), ("48c", "48c", None)] + [(k, k, key) for key in nets for k in (key[0],)]
    rows = []
    for lo in range(0, len(meta), chunk):
        ii = np.arange(lo, min(len(meta), lo + chunk))
        mm = meta.iloc[ii].reset_index(drop=True)
        cache = {}
        with tt.no_grad():
            for rname, kind, key in runs:
                if key is None:
                    mu = np.zeros(len(D4.FEATS), np.float32)
                    sdv = np.ones(len(D4.FEATS), np.float32)
                    net = None
                    tag = "raw"
                else:
                    net, mu, sdv = nets[key]
                    tag = "norm"
                if tag not in cache:
                    cache[tag] = D9._tensors(tt, D, ii, mu, sdv)
                B = cache[tag]
                pnl, cst, gq = sim(tt, B, kind, net, ret_q=True)
                P_, Cc, E = _per(tt, pnl, cst, B["mask"])
                hold = (gq.sum(1) / B["mask"].sum(1)) * 100
                rows.append(mm.assign(rule=rname, seed_net=-1 if key is None else key[1], pnl=P_.numpy(), cost=Cc.numpy(), err=E.numpy(), hold=hold.numpy()))
    return pd.concat(rows, ignore_index=True)


def summarize(d, own):
    import statsmodels.api as sm
    x = d.merge(own, on=["code", "window"], how="left") if own is not None else d.assign(own=np.nan)
    out = []
    for (smp, knd), g in x.groupby(["sample", "kind"]):
        base = {r: g[g.rule == r].set_index(["code", "window"]) for r in ("每日局部波动 delta", "48c")}
        for rule, h in g.groupby("rule"):
            per = []
            for s, hh in h.groupby("seed_net"):
                rec = dict(cost=hh.cost.mean(), err=hh.err.mean(), mean=hh.pnl.mean(), cvar5=D9._cvar(hh.pnl), hold=hh.hold.mean())
                hz = hh.dropna(subset=["own"])
                if len(hz) > 50:
                    r = sm.OLS(hz.pnl.astype(float), sm.add_constant(hz.own.astype(float))).fit(cov_type="cluster", cov_kwds={"groups": hz.window.factorize()[0]})
                    rec["slope"] = r.params.iloc[1]
                hi = hh.set_index(["code", "window"])
                for nm, b in base.items():
                    tag = "daily" if nm.startswith("每日") else "48c"
                    rec[f"d_mean_{tag}"] = (hi.pnl - b.pnl.reindex(hi.index)).mean()
                    rec[f"d_cvar_{tag}"] = rec["cvar5"] - D9._cvar(b.pnl)
                    rec[f"d_cost_{tag}"] = rec["cost"] - b.cost.mean()
                per.append(rec)
            p = pd.DataFrame(per).mean()
            out.append(dict(sample=smp, kind=knd, rule=rule, n=int(len(h) / max(1, h.seed_net.nunique())), **p.to_dict()))
    return pd.DataFrame(out)


def eval_():
    import torch as tt
    tt.set_num_threads(12)
    allS = []
    for name in ("sb_LVsim_test", "sb_lvreal_real", "sb_lvreal_fresh", "sb_lvreal_h1617"):
        d = _rows(tt, name)
        d.to_parquet(OUTD / f"step120_{name}_contracts.parquet")
        own = D10._own_ret(name) if "real" in name else None
        S = summarize(d, own)
        S["set"] = name
        allS.append(S)
        D9._D.clear()
        print("done", name, flush=True)
    S = pd.concat(allS, ignore_index=True)
    S.to_csv(OUTD / "step120_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["set", "sample", "kind", "rule", "n", "mean", "cvar5", "err", "cost", "hold", "slope", "d_cvar_daily", "d_cvar_48c", "d_mean_48c", "d_cost_48c"]
    print(S[[c for c in cols if c in S.columns]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"grid": grid, "build": build, "train": train, "eval": eval_}[sys.argv[1]]()
