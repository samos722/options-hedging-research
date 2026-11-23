"""第 122 步：把 Imaki 等 2021 的官方代码（pfnet-research/NoTransactionBandNetwork，main.ipynb + utils.py）原封不动用到雪球上。

照搬：MultiLayerPerceptron（4 层 × 32）、clamp、entropic_loss（λ = 1）、to_premium，网络结构、Adam 默认学习率、几何布朗运动。
必须改的（见 docs/第三阶段_研究日志.md 第 122 步）：收益 = 雪球；delta = BS 雪球 delta（我们的定价表）；252 天、dt = 1/252、漂移 r；
手续费买万 2 / 卖万 7；σ ~ U(0.2, 0.8)；每轮 1 万条路径；变体：输入加"是否已敲入"。

python -m src.p3_step122 train KIND KI EPOCHS SEED [A]   # KIND = ntb / ffn；KI = 0 / 1；A = 风险厌恶系数（默认 1）
python -m src.p3_step122 eval      # 第 122 步（a = 1）
python -m src.p3_step122 eval123   # 第 123 步（a ≠ 1，加第 122 步 ki0 的 a = 1 网络）

第 123 步：a ≠ 1 时损失换成 pfhedge v0.23.0 的 EntropicLoss(a) = E[exp(−a·损益)]（a = 1 就是官方 entropic_loss），
输出放 step123/，文件名带 _a{a}。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
from torch.optim import Adam

from . import config as C
from .pricing import SnowballTable
from .p3 import OUTD

NTB_DIR = Path(__file__).resolve().parents[1] / "external" / "NoTransactionBandNetwork"
sys.path.insert(0, str(NTB_DIR))
from utils import MultiLayerPerceptron, clamp, entropic_loss, to_premium   # noqa: E402  官方代码

# 第 126 步：S122_MODEL=lv 时换成局部波动（模拟路径用第 120 步的 σ_loc 网格，delta / 票息用局部波动雪球表，真实路径用 sb_lvreal_*）
MODEL = os.environ.get("S122_MODEL", "bs")
# 第 135 步加：S122_CAP=1 时网络的持仓也按 2 倍 cap 截断（|q| ≤ C.DELTA_CAP，跟 p3_dl9.sim 的所有对冲者一样）。默认 0 = 第 122–133 步原样（前馈不截断）。
CAP_NET = os.environ.get("S122_CAP", "0") == "1"
OUT = OUTD / ("step122" if MODEL == "bs" else "step126")
OUT123 = OUTD / ("step123" if MODEL == "bs" else "step126")
BASE = "每日 BS 雪球 delta" if MODEL == "bs" else "每日局部波动雪球 delta"
REAL_SETS = ("sb_real_real", "sb_real_fresh", "sb_real_h1617") if MODEL == "bs" else ("sb_lvreal_real", "sb_lvreal_fresh", "sb_lvreal_h1617")
NDAY = int(C.SB_T * C.DAYS)
DT = 1.0 / C.DAYS
KO_DAYS = set(range(21, NDAY + 1, 21))
XU = np.round(np.arange(0.10, 3.0 + 1e-9, 0.0025), 6)
N_PATHS = 10000
SIG_LO, SIG_HI = 0.2, 0.8
_T = {}
PATHS = {}   # eval_real 留下每条路径的结果：{数据集: (res, meta)}，第 125 步用
BOOK = {}    # 第 128 步：每批（sample, kind, window）等权的逐日损益，{数据集: (批的表, 每批份数, 每批每天还在的份数, {对冲者: 批 × 天})}


# ─────────────────────────── BS 雪球 delta（定价表 → 均匀 x 网格，torch 查表） ───────────────────────────
def _table():
    if "D" in _T:
        return _T
    if MODEL == "bs":
        tab = SnowballTable()
    else:
        from .p3_lv import LVTable
        tab = LVTable()
        g = np.load(OUTD / "dl16_lvgrid.npz")
        assert np.allclose(g["vols"], tab.t0.vols) and np.allclose(np.diff(g["xs"]), 0.005)
        _T["SIG"] = torch.tensor(g["sig"], dtype=torch.float32)
        _T["XG0"] = float(g["xs"][0])
    vols = np.asarray(tab.t0.vols, float)
    xs = np.asarray(tab.t0.xs, float)

    def regrid(a):
        out = np.zeros((a.shape[0], a.shape[1], len(XU)), np.float32)
        for j in range(a.shape[0]):
            for d in range(a.shape[1]):
                out[j, d] = np.interp(XU, xs, a[j, d])
        return torch.tensor(out)

    _T["D"] = {(tag, c): regrid(np.asarray(t.data[f"{tag}_delta"], float)) for tag in ("pre", "post") for c, t in ((0, tab.t0), (1, tab.t1))}
    _T["vols"] = vols
    j1 = int(np.argmin(np.abs(xs - 1.0)))
    a = np.asarray(tab.t0.data["pre_value"], float)[:, 0, j1]
    b = np.asarray(tab.t1.data["pre_value"], float)[:, 0, j1]
    _T["fair"] = lambda s: np.interp(s, vols, -a / (b - a) * tab.c_ref)
    _T["c_ref"] = tab.c_ref
    return _T


def _vol_idx(sig):
    vols = _T["vols"]
    v = np.clip(sig, vols[0], vols[-1])
    j = np.clip(np.searchsorted(vols, v) - 1, 0, len(vols) - 2)
    w = (v - vols[j]) / (vols[j + 1] - vols[j])
    return torch.tensor(j, dtype=torch.long), torch.tensor(w, dtype=torch.float32)


def snowball_delta(j, w, t, x, ki, c):
    """持有人的 BS 雪球 delta（= 卖方的对冲持仓），j / w：vol 插值；t：天（0 … 251）；x：S/S0；ki：是否已敲入；c：票息。"""
    D = _T["D"]
    t = int(min(t, NDAY - 1))
    u = ((x - XU[0]) / 0.0025).clamp(0, len(XU) - 1)
    i = u.floor().long().clamp(0, len(XU) - 2)
    f = (u - i).clamp(0, 1)
    out = {}
    for key, arr in D.items():
        a0 = arr[j, t, i] * (1 - f) + arr[j, t, i + 1] * f
        a1 = arr[j + 1, t, i] * (1 - f) + arr[j + 1, t, i + 1] * f
        out[key] = a0 * (1 - w) + a1 * w
    cr = c / _T["c_ref"]
    pre = out[("pre", 0)] + cr * (out[("pre", 1)] - out[("pre", 0)])
    post = out[("post", 0)] + cr * (out[("post", 1)] - out[("post", 0)])
    return torch.where(ki, post, pre).clamp(-C.DELTA_CAP, C.DELTA_CAP)


def sig_loc(j, w, t, x):
    """局部波动 σ_loc（第 120 步的网格：vol × 261 天 × x ∈ [0.30, 3.0] 步长 0.005），vol、x 线性插值。"""
    S = _T["SIG"]
    t = int(min(t, S.shape[1] - 1))
    u = ((x - _T["XG0"]) / 0.005).clamp(0, S.shape[2] - 1)
    i = u.floor().long().clamp(0, S.shape[2] - 2)
    f = (u - i).clamp(0, 1)
    a0 = S[j, t, i] * (1 - f) + S[j, t, i + 1] * f
    a1 = S[j + 1, t, i] * (1 - f) + S[j + 1, t, i + 1] * f
    return a0 * (1 - w) + a1 * w


def _paths(sig, j, w, z):
    """x = S/S0 的路径：bs = 几何布朗运动（第 122 步）；lv = 局部波动（风险中性，漂移 r，不加涨跌幅限制，同第 122 步）。"""
    n = len(sig)
    if MODEL == "bs":
        logx = torch.cat([torch.zeros(n, 1), torch.cumsum((C.R - 0.5 * sig[:, None] ** 2) * DT + sig[:, None] * np.sqrt(DT) * z, 1)], 1)
        return torch.exp(logx)
    x = torch.ones(n)
    out = [x]
    for t in range(z.shape[1]):
        s = sig_loc(j, w, t, x)
        x = x * torch.exp((C.R - 0.5 * s * s) * DT + s * np.sqrt(DT) * z[:, t])
        out.append(x)
    return torch.stack(out, 1)


# ─────────────────────────── 官方网络（照 main.ipynb；delta 从外面传进来） ───────────────────────────
class NoTransactionBandNet(torch.nn.Module):
    def __init__(self, in_features=3):
        super().__init__()
        self.mlp = MultiLayerPerceptron(in_features, 2)

    def forward(self, x, prev, no_cost_delta):
        band_width = self.mlp(x)
        lower = no_cost_delta - fn.leaky_relu(band_width[:, 0])
        upper = no_cost_delta + fn.leaky_relu(band_width[:, 1])
        return clamp(prev, lower, upper)


class FeedForwardNet(torch.nn.Module):
    def __init__(self, in_features=3):
        super().__init__()
        self.mlp = MultiLayerPerceptron(in_features + 1, 1)

    def forward(self, x, prev, no_cost_delta):
        x = torch.cat((x, prev.reshape(-1, 1)), 1)
        x = self.mlp(x).reshape(-1)
        x = torch.tanh(x)
        return no_cost_delta + x


def _fee(dq, s):
    return (C.FEE_BUY * fn.relu(dq) + C.FEE_SELL * fn.relu(-dq)) * s


# ─────────────────────────── 模拟（几何布朗运动）上的损益 ───────────────────────────
def compute_profit_and_loss(model, n_paths=N_PATHS, use_ki=False, gen=None, ret_parts=False):
    """卖方损益 = Σ q·(ΔS − r·S·dt) − 手续费 − e^{−r·t_结束}·雪球收益；model = None 时是每日 BS 雪球 delta。"""
    _table()
    sig = SIG_LO + (SIG_HI - SIG_LO) * torch.rand(n_paths, generator=gen)
    j, w = _vol_idx(sig.numpy())
    c = torch.tensor(_T["fair"](sig.numpy()), dtype=torch.float32)
    z = torch.randn(n_paths, NDAY, generator=gen)
    X = _paths(sig, j, w, z)
    ki = torch.zeros(n_paths, dtype=torch.bool)
    alive = torch.ones(n_paths, dtype=torch.bool)
    hedge = torch.zeros(n_paths)
    pnl = torch.zeros(n_paths)
    cost = torch.zeros(n_paths)
    qs = torch.zeros(n_paths)
    ds = torch.zeros(n_paths)
    for t in range(NDAY):
        x = X[:, t]
        ki = ki | (x <= C.SB_KI)
        feats = [x.log()[:, None], torch.full((n_paths, 1), (NDAY - t) / NDAY), sig[:, None]]
        if use_ki:
            feats.append(ki.float()[:, None])
        inp = torch.cat(feats, 1)
        dl = snowball_delta(j, w, t, x, ki, c)
        prev = hedge
        new = dl if model is None else model(inp, prev, dl)
        if CAP_NET and model is not None:
            new = new.clamp(-C.DELTA_CAP, C.DELTA_CAP)
        new = torch.where(alive, new, torch.zeros_like(new))
        if ret_parts == 2:
            qs = qs + new
            ds = ds + torch.where(alive, dl, torch.zeros_like(dl))
        cc = _fee(new - prev, x)
        pnl = pnl - cc
        cost = cost + cc
        hedge = new
        x1 = X[:, t + 1]
        pnl = pnl + hedge * (x1 - x) - C.R * DT * hedge * x
        d = t + 1
        ki = ki | (x1 <= C.SB_KI)
        ko = alive & (x1 >= C.SB_KO) if d in KO_DAYS else torch.zeros_like(alive)
        end = ko | (alive & torch.tensor(d == NDAY))
        pay = torch.where(ko, c * d / NDAY, torch.where(~ki, c * C.SB_T, -fn.relu(C.SB_STRIKE - x1)))
        pnl = pnl - torch.where(end, pay * np.exp(-C.R * d * DT), torch.zeros_like(pay))
        cl = torch.where(end, _fee(-hedge, x1), torch.zeros_like(hedge))
        pnl = pnl - cl
        cost = cost + cl
        hedge = torch.where(end, torch.zeros_like(hedge), hedge)
        alive = alive & ~end
    if ret_parts == 2:
        return pnl, cost, qs, ds
    return (pnl, cost) if ret_parts else pnl


def _loss(pnl, a=1.0):
    """a = 1：官方 entropic_loss；其他 a：pfhedge EntropicLoss(a) = E[exp(−a·损益)]。"""
    return entropic_loss(pnl) if a == 1 else (-a * pnl).exp().mean()


def _prem(P, a=1.0):
    """pfhedge EntropicRiskMeasure(a) 的现金等价取负号 = (1/a)·log E[exp(−a·损益)]（float64）。"""
    z = -a * np.asarray(P, np.float64)
    m = z.max()
    return float((m + np.log(np.exp(z - m).mean())) / a)


def fit(model, use_ki, n_epochs, seed, ckpt=None, a=1.0):
    """照 main.ipynb 的 fit：每轮新抽 N_PATHS 条路径，最小化 entropic_loss（第 123 步：EntropicLoss(a)）。"""
    optim = Adam(model.parameters())
    gen = torch.Generator().manual_seed(seed)
    hist = []
    t0 = time.time()
    for ep in range(1, n_epochs + 1):
        optim.zero_grad()
        pnl = compute_profit_and_loss(model, use_ki=use_ki, gen=gen)
        loss = _loss(pnl, a)
        loss.backward()
        optim.step()
        hist.append(loss.item())
        if ckpt and ep in ckpt:
            torch.save(model.state_dict(), ckpt[ep])
        if ep % 50 == 0:
            print(f"第 {ep} 轮 loss {np.mean(hist[-50:]):.6f} {time.time() - t0:.0f}s", flush=True)
    return hist


def train(kind, use_ki, n_epochs, seed, a=1.0):
    torch.set_num_threads(2)
    out = OUT if a == 1 else OUT123
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42 + seed)
    nin = 4 if use_ki else 3
    model = NoTransactionBandNet(nin) if kind == "ntb" else FeedForwardNet(nin)
    tag = f"{kind}_ki{int(use_ki)}_s{seed}" + ("" if a == 1 else f"_a{a:g}")
    ckpt = {200: out / f"{tag}_e200.pt", n_epochs: out / f"{tag}_e{n_epochs}.pt"}
    hist = fit(model, use_ki, n_epochs, seed=1000 + seed, ckpt=ckpt, a=a)
    json.dump(hist, open(out / f"{tag}_hist.json", "w"))


# ─────────────────────────── 检验 ───────────────────────────
def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


def _models(d=OUT, pattern="*_e*.pt", tag_a=False):
    """返回 {名字: (网络, 是否用"已敲入", a)}。"""
    out = {}
    for f in sorted(d.glob(pattern)):
        parts = f.stem.split("_")
        kind, kis = parts[0], parts[1]
        a = float(parts[3][1:]) if len(parts) == 5 else 1.0
        nin = 4 if kis == "ki1" else 3
        m = NoTransactionBandNet(nin) if kind == "ntb" else FeedForwardNet(nin)
        m.load_state_dict(torch.load(f))
        m.eval()
        out[f.stem if (len(parts) == 5 or not tag_a) else "_".join(parts[:3] + ["a1", parts[3]])] = (m, kis == "ki1", a)
    return out


def eval_sim(models, n=100000, chunk=10000):
    gen = torch.Generator().manual_seed(777)
    rows = []
    with torch.no_grad():
        for name, (m, uk, a) in [(BASE, (None, False, 1.0))] + list(models.items()):
            gen.manual_seed(777)
            P, Cc, QS, DS = [], [], 0.0, 0.0
            for _ in range(n // chunk):
                p, c, q_, d_ = compute_profit_and_loss(m, n_paths=chunk, use_ki=uk, gen=gen, ret_parts=2)
                P.append(p.numpy())
                Cc.append(c.numpy())
                QS += float(q_.sum())
                DS += float(d_.sum())
            P, Cc = np.concatenate(P), np.concatenate(Cc)
            prem = float(-to_premium(torch.tensor(P)).item())
            rows.append(dict(set="模拟", rule=name, a=a, premium_bp=prem * 1e4, premium_own_a=_prem(P, a) * 1e4, mean=P.mean() * 1e4, cvar5=_cvar(P) * 1e4,
                             cost=Cc.mean() * 1e4, sd=P.std() * 1e4,
                             hold_vs_delta=QS / DS - 1))
    return rows


def eval_real(models):
    """第 72 步的 BS 真实路径数据（p3_dl9 格式）；只算手续费、不加涨跌停限制、不加冲击。"""
    from . import p3_dl9 as D9
    from . import p3_dl4 as D4
    from . import p3_dl10 as D10
    import statsmodels.api as sm
    fi = {f: D4.FEATS.index(f) for f in ("ln_x", "age", "ki", "vol")}
    rows = []
    for name in REAL_SETS:
        D, meta = D9._load(name)
        own = D10._own_ret(name)
        S = torch.tensor(D["S"])
        m_ = torch.tensor(D["mask"])
        S = torch.where(m_ > 0, S, torch.ones_like(S))
        dl = torch.tensor(D["delta"])
        opt = torch.tensor(D["opt"])
        roll = torch.tensor(D["roll"])
        Xr = torch.tensor(D["X"])
        N, T = S.shape
        hedgers = [(BASE, None, False)] + [(k, v[0], v[1]) for k, v in models.items()]
        res = {}
        gid = torch.tensor(meta.groupby(["sample", "kind", "window"], sort=True).ngroup().values, dtype=torch.long)
        G = int(gid.max()) + 1
        book = {}
        with torch.no_grad():
            for hname, mdl, uk in hedgers:
                q_prev = torch.zeros(N)
                pnl = torch.zeros(N)
                cst = torch.zeros(N)
                qs = torch.zeros(N)
                ds = torch.zeros(N)
                bk = torch.zeros(G, T, dtype=torch.float64)
                for t in range(T):
                    tgt = dl[:, t]
                    if t == 0 or mdl is None:
                        q = tgt
                    else:
                        feats = [Xr[:, t, fi["ln_x"]][:, None], (1 - Xr[:, t, fi["age"]])[:, None], Xr[:, t, fi["vol"]][:, None]]
                        if uk:
                            feats.append(Xr[:, t, fi["ki"]][:, None])
                        q = mdl(torch.cat(feats, 1), q_prev, tgt)
                        if CAP_NET:
                            q = q.clamp(-C.DELTA_CAP, C.DELTA_CAP)
                    q = torch.where(roll[:, t] > 0, tgt, q)
                    q = torch.where(m_[:, t] > 0, q, q_prev)
                    c = _fee(q - q_prev, S[:, t]) * m_[:, t]
                    hed = q_prev * (S[:, t] - S[:, t - 1]) - C.R * DT * q_prev * S[:, t - 1] if t > 0 else torch.zeros(N)
                    pnl = pnl + (opt[:, t] + hed) * m_[:, t] - c   # 跟第 122–127 步逐字一样（保持浮点结果不变）
                    day = (opt[:, t] + hed) * m_[:, t] - c
                    bk[:, t].index_add_(0, gid, day.double())
                    cst = cst + c
                    qs = qs + q * m_[:, t]
                    ds = ds + tgt * m_[:, t]
                    q_prev = q
                res[hname] = (pnl.numpy() * 1e4, cst.numpy() * 1e4, qs.numpy(), ds.numpy())
                book[hname] = bk.numpy() * 1e4
        # 48c（只算手续费、不加涨跌停）：用 p3_dl9.sim，冲击系数设为 0、涨跌停清零
        B = D9._tensors(torch, D, np.arange(N), np.zeros(len(D4.FEATS), np.float32), np.ones(len(D4.FEATS), np.float32))
        B["lim"] = torch.zeros_like(B["lim"])
        eta0 = C.IMPACT_CAL["eta"]
        C.IMPACT_CAL["eta"] = 0.0
        with torch.no_grad():
            p48, c48 = D9.sim(torch, B, "48c")
            pd_, cd_ = D9.sim(torch, B, "daily")
        C.IMPACT_CAL["eta"] = eta0
        res["48c（只算手续费）"] = (p48.sum(1).numpy() * 1e4, c48.sum(1).numpy() * 1e4, None, None)
        book["48c（只算手续费）"] = torch.zeros(G, T, dtype=torch.float64).index_add_(0, gid, p48.double()).numpy() * 1e4
        book["_daily_dl9"] = torch.zeros(G, T, dtype=torch.float64).index_add_(0, gid, pd_.double()).numpy() * 1e4
        keys = meta.groupby(["sample", "kind", "window"], sort=True).size().reset_index(name="n")
        alive = torch.zeros(G, T, dtype=torch.float64).index_add_(0, gid, m_.double()).numpy()
        BOOK[name] = (keys, keys.n.values, alive, book)
        chk = float(np.abs(pd_.sum(1).numpy() * 1e4 - res[BASE][0]).max())
        print(name, "对照：p3_dl9.sim 的每日对冲 vs 这里的每日对冲，最大差 %.4f bp" % chk, flush=True)
        base = res[BASE][0]
        mm = meta.assign(own=meta.merge(own, on=["code", "window"], how="left").own.values)
        for hname, (P, Cc, QS, DS) in res.items():
            for (smp, knd), idx in mm.groupby(["sample", "kind"]).groups.items():
                idx = np.asarray(list(idx))
                g = mm.loc[idx]
                ok = g.own.notna().values
                r = sm.OLS(P[idx][ok], sm.add_constant(g.own.values[ok])).fit()
                bw = pd_batch(P[idx] - base[idx], g.window.values)
                sdw = pd_batch_sd(P[idx], g.window.values) < pd_batch_sd(base[idx], g.window.values)
                rows.append(dict(set=name, sample=smp, kind=knd, rule=hname, n=len(idx), mean=P[idx].mean(), cvar5=_cvar(P[idx]), cost=Cc[idx].mean(),
                                 sd=P[idx].std(), slope=float(r.params[1]), d_mean_daily=(P[idx] - base[idx]).mean(), d_cvar_daily=_cvar(P[idx]) - _cvar(base[idx]),
                                 better_batches=f"{int((bw > 0).sum())}/{len(bw)}", sd_lower_batches=f"{int(sdw.sum())}/{len(sdw)}",
                                 hold_vs_delta=(QS[idx].sum() / DS[idx].sum() - 1) if QS is not None else np.nan))
        PATHS[name] = (res, mm)
        D9._D.clear()
    return rows


def pd_batch(x, w):
    import pandas as pd
    return pd.Series(x).groupby(w).mean().values


def pd_batch_sd(x, w):
    import pandas as pd
    return pd.Series(x).groupby(w).std(ddof=0).values


def evaluate(step=122):
    import pandas as pd
    if step == 126:
        models, out = _models(OUT, tag_a=True), OUT
    elif step == 122:
        models, out = _models(), OUT
    else:
        models = {**_models(OUT, "*_ki0_*_e*.pt", tag_a=True), **_models(OUT123)}
        models = {k: models[k] for k in sorted(models)}
        out = OUT123
    rows = eval_sim(models) + eval_real(models)
    T = pd.DataFrame(rows)
    T.to_csv(out / f"step{step}_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(sys.argv[2], bool(int(sys.argv[3])), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]) if len(sys.argv) > 6 else 1.0)
    elif cmd == "eval123":
        evaluate(123)
    elif cmd == "eval126":
        assert MODEL == "lv"
        evaluate(126)
    else:
        evaluate()
