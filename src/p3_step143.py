"""第 143 步：在"从真实行情学出来的生成器"上做 deep hedging，先去掉漂移。

生成器：Buehler、Horvath、Lyons、Perez Arribas、Wood 2020（arXiv 2006.14498）的条件变分自编码器，
官方代码（公开副本 github.com/Yuchao-Dong/market_simulator 的 src/cvae.py、src/market_generator.py，TensorFlow 1）按同样的结构用 PyTorch 重写；
用收益版（sig_order = 0），每段 = 连续 20 个交易日的对数收益，条件 = 同一只股票的上一段，711 只放在一起训练。
必须改的地方见 docs/第三阶段_研究日志.md 第 143 步。

python -m src.p3_step143 fitgen A|B        # 拟合生成器（折 A：2016–2020；折 B：2019–2023）
python -m src.p3_step143 checkgen A|B      # 生成器检查（事先定的门槛）
python -m src.p3_step143 build A|B         # 生成 6 个种子的合成历史，用现有管线（p3_dl9._one）建训练合约 → dl9_sb_G{A,B}_train
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import grid711 as G
from . import stock_pipeline as P
from .p3 import OUTD
from .p3_sim import limit_pct

OUT = OUTD / "step143"
FOLDS = {"A": ("2016-01-01", "2020-12-31"), "B": ("2019-01-01", "2023-12-31")}
BLOCK = 20                                   # 论文第 3.1 节第 1 步：等长的 20 天
N_LATENT, N_HIDDEN, ALPHA, LR, N_EPOCHS = 8, 50, 0.003, 0.005, 10000   # 官方 MarketGenerator / CVAE 的设定
FR = (0.00001, 0.99999)                      # 官方 MinMaxScaler(feature_range)


def codes():
    return pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()


# ─────────────────────────── 官方 CVAE（cvae.py）的 PyTorch 版：结构、损失、优化器、初始化都照原样 ───────────────────────────
def lrelu(x, alpha=0.3):
    return torch.maximum(x, x * alpha)


class CVAE(torch.nn.Module):
    def __init__(self, input_dim, dim_cond, n_latent=N_LATENT, n_hidden=N_HIDDEN):
        super().__init__()
        self.n_latent = n_latent
        self.e1 = torch.nn.Linear(input_dim + dim_cond, n_hidden)
        self.e_mn = torch.nn.Linear(n_hidden, n_latent)
        self.e_sd = torch.nn.Linear(n_hidden, n_latent)
        self.d1 = torch.nn.Linear(n_latent + dim_cond, n_hidden)
        self.d2 = torch.nn.Linear(n_hidden, input_dim)
        for m in self.modules():                         # tf.layers.dense 的默认初始化：glorot_uniform、偏置 0
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def encoder(self, x, cond):
        h = lrelu(self.e1(torch.cat([x, cond], 1)))
        mn, sd = lrelu(self.e_mn(h)), lrelu(self.e_sd(h))
        z = mn + torch.randn_like(mn) * torch.exp(sd / 2.0)
        return z, mn, sd

    def decoder(self, z, cond):
        h = lrelu(self.d1(torch.cat([z, cond], 1)))
        return torch.sigmoid(self.d2(h))

    def loss(self, x, cond, alpha=ALPHA):
        z, mn, sd = self.encoder(x, cond)
        dec = self.decoder(z, cond)
        decoded = ((dec - x) ** 2).sum(1)
        latent = -0.5 * (1.0 + sd - mn ** 2 - torch.exp(sd)).sum(1)
        return ((1 - alpha) * decoded + alpha * latent).mean()

    @torch.no_grad()
    def generate(self, cond, gen=None):
        z = torch.randn(cond.shape[0], self.n_latent, generator=gen)
        return self.decoder(z, cond)


class Scaler:
    """sklearn MinMaxScaler(feature_range = FR) 按列（每个位置一列）。"""
    def fit(self, X):
        self.lo, self.hi = X.min(0), X.max(0)
        return self

    def transform(self, X):
        return FR[0] + (X - self.lo) / (self.hi - self.lo) * (FR[1] - FR[0])

    def inverse(self, Y):
        return self.lo + (Y - FR[0]) / (FR[1] - FR[0]) * (self.hi - self.lo)


# ─────────────────────────── 数据：每只股票拟合期内连续 20 天一段 ───────────────────────────
def blocks(fold):
    lo, hi = FOLDS[fold]
    out = []
    for code in codes():
        close, _ = P._load(code)
        r = np.log(close).diff().dropna()
        r = r[(r.index >= lo) & (r.index <= hi)].values
        n = len(r) // BLOCK
        if n >= 2:
            out.append(r[: n * BLOCK].reshape(n, BLOCK))
    return out


def fitgen(fold, seed=0):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    B = blocks(fold)
    allb = np.concatenate(B)
    sc = Scaler().fit(allb)                     # 官方：scaler 拟合全部段，logsigs = 第 2 段起，conditions = 前一段
    X = np.concatenate([sc.transform(b[1:]) for b in B]).astype(np.float32)
    Cd = np.concatenate([sc.transform(b[:-1]) for b in B]).astype(np.float32)
    print(f"折 {fold}：{len(B)} 只股票，{len(allb)} 段，{len(X)} 对；日收益范围 {allb.min():.3f} 至 {allb.max():.3f}", flush=True)
    X, Cd = torch.tensor(X), torch.tensor(Cd)
    m = CVAE(BLOCK, BLOCK)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    t0, hist = time.time(), []
    for ep in range(N_EPOCHS):                  # 官方：每一轮用全部样本
        opt.zero_grad()
        lo_ = m.loss(X, Cd)
        lo_.backward()
        opt.step()
        hist.append(lo_.item())
        if ep % 1000 == 0:
            print(f"第 {ep} 轮 loss {lo_.item():.5f} {time.time() - t0:.0f}s", flush=True)
    torch.save(m.state_dict(), OUT / f"cvae_{fold}.pt")
    np.savez(OUT / f"cvae_{fold}_scaler.npz", lo=sc.lo, hi=sc.hi, start=allb[np.random.default_rng(seed).choice(len(allb), 5000)])
    json.dump(hist, open(OUT / f"cvae_{fold}_hist.json", "w"))


def load_gen(fold):
    m = CVAE(BLOCK, BLOCK)
    m.load_state_dict(torch.load(OUT / f"cvae_{fold}.pt"))
    m.eval()
    z = np.load(OUT / f"cvae_{fold}_scaler.npz")
    sc = Scaler()
    sc.lo, sc.hi = z["lo"], z["hi"]
    return m, sc, z["start"]


def synth_all(fold, code_list, seed):
    """每只股票按自己的真实日期生成一整段合成历史：返回 {code: (合成收盘价, 涨跌停 ±1/0)}。
    第一段的条件从拟合期的真实段里随机抽，之后每段以上一段为条件（论文第 3.2.4 节 (c)）；
    每段先截在当天的涨跌幅限制内，截断后的收益作为下一段的条件。"""
    m, sc, start = load_gen(fold)
    rng = np.random.default_rng(1000 * seed + {"A": 1, "B": 2}[fold])
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    data = {}
    for code in code_list:
        close, _ = P._load(code)
        data[code] = (close.index, float(close.iloc[0]), limit_pct(code, close.index))
    n_max = max(len(v[0]) for v in data.values())
    nb = (n_max + BLOCK - 1) // BLOCK
    K = len(code_list)
    cond = torch.tensor(sc.transform(start[rng.choice(len(start), K)]), dtype=torch.float32)
    R = np.zeros((K, nb * BLOCK))
    pct = np.full((K, nb * BLOCK), 0.10)
    for k, code in enumerate(code_list):
        idx, _, p = data[code]
        pct[k, 1: len(idx)] = p[1:]
    for b in range(nb):
        y = m.generate(cond, gen).numpy()
        r = sc.inverse(y)                                   # 对数收益
        s = slice(b * BLOCK, (b + 1) * BLOCK)
        rs = np.clip(np.expm1(r), -pct[:, s], pct[:, s])    # 简单收益截在当天限制以内
        R[:, s] = rs
        cond = torch.tensor(sc.transform(np.log1p(rs)), dtype=torch.float32).clamp(0, 1)
    out = {}
    for k, code in enumerate(code_list):
        idx, c0, p = data[code]
        rs = R[k, : len(idx)].copy()
        rs[0] = 0.0                                          # 第一天是起点
        lim = np.where(rs >= p - 1e-12, 1, np.where(rs <= -p + 1e-12, -1, 0))
        lim[0] = 0
        out[code] = (pd.Series(c0 * np.cumprod(1 + rs), index=idx), pd.Series(lim, index=idx))
    return out


# ─────────────────────────── 生成器检查（事先定的门槛） ───────────────────────────
def _stats(R, L):
    """R：{code: 对数收益数组}；L：{code: 涨跌停数组}。"""
    allr = np.concatenate(list(R.values()))
    z = (allr - allr.mean()) / allr.std()
    acf = {}
    for lag in (1, 5, 20):
        v = []
        for r in R.values():
            a = np.abs(r - r.mean())
            if len(a) > lag + 20:
                v.append(np.corrcoef(a[:-lag], a[lag:])[0, 1])
        acf[lag] = float(np.nanmean(v))
    allL = np.concatenate(list(L.values()))
    vol = np.array([r.std() * np.sqrt(C.DAYS) for r in R.values()])
    return dict(sd_daily=float(allr.std()), skew=float((z ** 3).mean()), kurt=float((z ** 4).mean()),
                share_up=float((allL > 0).mean()), share_dn=float((allL < 0).mean()),
                acf1=acf[1], acf5=acf[5], acf20=acf[20], vol_med=float(np.median(vol)), vol_p10=float(np.quantile(vol, 0.1)),
                vol_p90=float(np.quantile(vol, 0.9)), ann_ret=float(allr.mean() * C.DAYS))


def checkgen(fold):
    lo, hi = FOLDS[fold]
    cl = codes()
    Rr, Lr, Rg, Lg = {}, {}, {}, {}
    syn = synth_all(fold, cl, seed=0)
    first, last = [], []
    for code in cl:
        close, _ = P._load(code)
        r = np.log(close).diff()
        sel = (r.index >= lo) & (r.index <= hi)
        lr = np.asarray(P._limit_dir(code, r.fillna(0.0)))
        Rr[code], Lr[code] = r[sel].dropna().values, lr[sel][r[sel].notna().values]
        g, gl = syn[code]
        rg = np.log(g).diff()
        Rg[code], Lg[code] = rg[sel].dropna().values, gl.values[sel][rg[sel].notna().values]
        full = rg.dropna().values
        if len(full) >= 3 * C.DAYS:
            first.append(full[: C.DAYS].std())
            last.append(full[-C.DAYS:].std())
    real, syn_s = _stats(Rr, Lr), _stats(Rg, Lg)
    T = pd.DataFrame([dict(src="真实（拟合期）", **real), dict(src="生成（同样的日期）", **syn_s)])
    drift = float(np.mean(last) / np.mean(first))
    checks = dict(
        sd_ratio=syn_s["sd_daily"] / real["sd_daily"],
        limit_ratio_up=syn_s["share_up"] / max(real["share_up"], 1e-9),
        limit_ratio_dn=syn_s["share_dn"] / max(real["share_dn"], 1e-9),
        acf1_ratio=syn_s["acf1"] / real["acf1"],
        chain_last_over_first=drift)
    passed = dict(sd=abs(checks["sd_ratio"] - 1) <= 0.15,
                  limits=0.5 <= checks["limit_ratio_up"] <= 2 and 0.5 <= checks["limit_ratio_dn"] <= 2,
                  acf1=syn_s["acf1"] > 0 and 0.5 <= checks["acf1_ratio"] <= 2,
                  chain=abs(drift - 1) <= 0.25)
    T.to_csv(OUT / f"checkgen_{fold}.csv", index=False, encoding="utf-8-sig")
    json.dump(dict(checks=checks, passed=passed), open(OUT / f"checkgen_{fold}.json", "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 300)
    print(T.round(4).to_string(index=False))
    print(json.dumps(dict(checks=checks, passed=passed), ensure_ascii=False, indent=1))


# ─────────────────────────── 训练合约：合成历史 → 现有管线（同 p3_dl9 的 M1 / M2 模拟市场） ───────────────────────────
SEEDS = (0, 1, 2, 3, 4, 5)
_SYN = {}


def _syn_file(fold, seed):
    return OUT / f"synth_{fold}_s{seed}.pkl"


def _market_gen(code, market, seed):
    """代替 p3_dl9._market（market = "GA" / "GB"）：返回（合成收盘价、F、涨跌停、vol），F 的做法逐行同 p3_dl9._market 的模拟市场分支。"""
    from .data import blended_hv
    fold = market[1]
    key = (fold, seed)
    if key not in _SYN:
        _SYN.clear()
        _SYN[key] = pd.read_pickle(_syn_file(fold, seed))
    if code not in _SYN[key]:
        return None
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    cl, lim = _SYN[key][code]
    cl = cl.rename(None)
    adv = amount.rolling(20, min_periods=5).mean().shift(1)
    sg = np.sign(np.log(cl).diff().fillna(0.0))
    F = {"adv": adv, "fz": pd.Series(np.where(lim.values != 0, sg.values, 0.0), index=cl.index), "dir_snowball": pd.Series(0.0, index=cl.index)}
    return cl, F, lim, blended_hv(cl)


def _initw():
    from .p3_lv import initw_lv
    from . import p3_dl9 as D9
    initw_lv()
    D9._market = _market_gen


def build(fold):
    from multiprocessing import Pool
    from . import p3_dl9 as D9
    cl = codes()
    for s in SEEDS:
        if not _syn_file(fold, s).exists():
            pd.to_pickle(synth_all(fold, cl, s), _syn_file(fold, s))
            print("合成历史 种子", s, "完成", flush=True)
    jobs = [("sb", c, "711", "1 月起息", f"G{fold}", s, D9.TRAIN_W + D9.VAL_W) for s in SEEDS for c in cl]
    t0 = time.time()
    with Pool(8, initializer=_initw) as pool:
        recs = []
        for i, rr in enumerate(pool.imap(D9._one, jobs, chunksize=4)):
            recs.extend(rr)
            if i % 500 == 0:
                print(i, len(recs), round(time.time() - t0), "秒", flush=True)
    D9._save(recs, f"sb_G{fold}_train")
    print("训练合约", len(recs), round(time.time() - t0), "秒", flush=True)


if __name__ == "__main__":
    cmd, fold = sys.argv[1], sys.argv[2]
    {"fitgen": fitgen, "checkgen": checkgen, "build": build}[cmd](fold)
