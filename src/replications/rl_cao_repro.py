"""M3a：复现 Cao、Chen、Hull、Poulos 2021 的 Exhibit 3、4（研究日志 M3 登记）。

python -m src.rl_cao_repro run      # → outputs/stocks/grid711/final/rl/cao_repro.csv
官方代码 github.com/rotmanfinhub/deep-hedging-research（external/deep-hedging-research，原文件不改）。
环境里没有 TensorFlow 1.13 / Keras 2.3，按官方代码逐层改写：
  - 路径：utils.get_sim_path（np.random.seed(2)、旧随机数生成器、几何布朗运动 μ = 5%、σ = 20%、T = 250、dt = 0.004 × 调仓间隔）；
  - 每期奖励：envs.TradingEnv.step_profit_loss（会计损益，成本 κ·|ΔH|·S_t，期末按 S_T 平仓也收 κ）；
  - 执行网络：ddpg_per._build_actor（BN → 32 ReLU → BN → 64 ReLU → BN → 1 sigmoid × 100），BN 推理模式，Keras 默认 ε = 1e-3；
  - 评价网络：ddpg_per._build_critic（Q_ex、Q_ex2 各一个），用来报它们自己估的 Y(0)；
  - 检验：drl.DRL.test（ε = −1，直接用执行网络的输出），10 万零 1 条路径（ddpg_test.py）。
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import norm

from .p3 import OUTD

EXT = Path(__file__).resolve().parents[2] / "external" / "deep-hedging-research"
OUT = OUTD.parent / "final" / "rl"
KAPPA, K, C_SD = 0.01, 100.0, 1.5
NUM_TEST, SEED_TEST = 100001, 2
# (天数, 调仓间隔) → 官方权重目录（1 个月每 3 天：20 天除不尽 3，官方代码没写用 18 还是 21 天，两种都算，按 delta 对冲那一行跟论文对）；论文 Exhibit 3（1 个月）、4（3 个月）：delta 均值 / 标准差，RL 均值 / 标准差（占期权价格 %），Y(0) 改善 %
SCEN = {(20, 5): "1month_every5day", (18, 3): "1month_every3day", (21, 3): "1month_every3day", (20, 2): "1month_every2day", (20, 1): "1month_daily",
        (60, 5): "3month_every5day", (60, 3): "3month_every3day", (60, 2): "3month_every2day", (60, 1): "3month_daily"}
PAPER = {(20, 5): (69, 50, 60, 54, 1.7), (18, 3): (78, 42, 62, 48, 4.7), (21, 3): (78, 42, 62, 48, 4.7), (20, 2): (88, 39, 73, 41, 8.5), (20, 1): (108, 38, 74, 42, 16.6),
         (60, 5): (55, 31, 44, 38, 0.2), (60, 3): (63, 28, 46, 32, 10.9), (60, 2): (72, 27, 50, 29, 16.6), (60, 1): (91, 29, 53, 28, 29.0)}


def bs_call(iv, T, S, K_, r, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K_) + (r - q + iv * iv / 2) * T) / (iv * np.sqrt(T))
        d2 = d1 - iv * np.sqrt(T)
        return S * np.exp(-q * T) * norm.cdf(d1) - K_ * np.exp(-r * T) * norm.cdf(d2), np.exp(-q * T) * norm.cdf(d1)


def sim(M, freq, seed, num_sim):
    """= utils.get_sim_path + brownian_sim（同样的随机数顺序）。"""
    np.random.seed(seed)
    T, dt, num_period = 250, 0.004 * freq, int(M / freq)
    mu, vol, S0 = 0.05, 0.2, 100.0
    z = np.random.normal(size=(num_sim, num_period + 1))
    a = np.zeros((num_sim, num_period + 1))
    a[:, 0] = S0
    for t in range(num_period):
        a[:, t + 1] = a[:, t] * np.exp((mu - vol ** 2 / 2) * dt + vol * np.sqrt(dt) * z[:, t])
    ttm = np.arange(M, -freq, -freq)
    price, delta = bs_call(vol, ttm / T, a, K, 0.0, 0.0)
    return a, price, delta, ttm


def _layers(f):
    g = h5py.File(f, "r")
    names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["layer_names"]]
    out = []
    for n in names:
        d = g[n][n] if n in g[n] else g[n]
        if "kernel:0" in d:
            out.append(("dense", d["kernel:0"][()], d["bias:0"][()]))
        elif "gamma:0" in d:
            out.append(("bn", d["gamma:0"][()], d["beta:0"][()], d["moving_mean:0"][()], d["moving_variance:0"][()]))
    return out


def mlp(layers, x, out_act):
    """按 Keras 的顺序：BN（推理）、Dense + ReLU；最后一层 Dense 不接 BN。"""
    dense = [l for l in layers if l[0] == "dense"]
    nd = 0
    for l in layers:
        if l[0] == "bn":
            _, g, b, m, v = l
            x = g * (x - m) / np.sqrt(v + 1e-3) + b
        else:
            _, W, bias = l
            x = x @ W + bias
            nd += 1
            x = np.maximum(x, 0) if nd < len(dense) else out_act(x)
    return x


def hedge(a, price, delta, ttm, actor=None):
    """envs.step_profit_loss 逐期加总；actor = None 时是 delta 对冲（action = delta × 100）。返回每条路径的 w_T 和第 0 期的动作。"""
    N, P1 = a.shape
    pos = np.zeros(N)
    w = np.zeros(N)
    a0 = None
    for t in range(P1 - 1):
        act = delta[:, t] * 100 if actor is None else mlp(actor, np.column_stack([a[:, t], pos, np.full(N, ttm[t])]), lambda x: 100 / (1 + np.exp(-x)))[:, 0]
        if t == 0:
            a0 = act.copy()
        r = (a[:, t + 1] - a[:, t]) * act - np.abs(pos - act) * a[:, t] * KAPPA
        if t + 1 == P1 - 1:
            r = r - (np.maximum(a[:, t + 1] - K, 0) - price[:, t]) * 100 - act * a[:, t + 1] * KAPPA
        else:
            r = r - (price[:, t + 1] - price[:, t]) * 100
        w += r
        pos = act
    return w, a0


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for (M, freq), d in SCEN.items():
        a, price, delta, ttm = sim(M, freq, SEED_TEST, NUM_TEST)
        V0 = price[0, 0] * 100
        wd, _ = hedge(a, price, delta, ttm)
        wdir = EXT / "weights" / "bs" / d
        tag = sorted(wdir.glob("ddpg_actor_*.h5"))[0].stem.split("_")[-1]
        actor = _layers(wdir / f"ddpg_actor_{tag}.h5")
        wr, a0 = hedge(a, price, delta, ttm, actor)
        qe, qe2 = _layers(wdir / f"ddpg_critic_Q_ex_{tag}.h5"), _layers(wdir / f"ddpg_critic_Q_ex2_{tag}.h5")
        s0 = np.array([[a[0, 0], 0.0, ttm[0], a0[0]]])
        q1, q2 = mlp(qe, s0, lambda x: x)[0, 0], mlp(qe2, s0, lambda x: x)[0, 0]
        Y = lambda w: -w.mean() + C_SD * w.std()
        pd_, ps_, pr_, prs_, pim = PAPER[(M, freq)]
        rows.append(dict(days=M, every=freq, option_price_x100=V0,
                         delta_mean=-wd.mean() / V0 * 100, delta_sd=wd.std() / V0 * 100, paper_delta_mean=pd_, paper_delta_sd=ps_,
                         rl_mean=-wr.mean() / V0 * 100, rl_sd=wr.std() / V0 * 100, paper_rl_mean=pr_, paper_rl_sd=prs_,
                         improve=(Y(wd) - Y(wr)) / Y(wd) * 100, paper_improve=pim,
                         critic_Y0=-(q1 - C_SD * np.sqrt(max(q2 - q1 * q1, 0))) / V0 * 100, sim_Y0_rl=Y(wr) / V0 * 100, weights_tag=tag))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "cao_repro.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))



# ───────────────────────── M3b：同一个环境里的监督式深度对冲 ─────────────────────────
def _torch_pnl(S, V, D, ttm, net, kind):
    """同 hedge() 的会计损益，用 torch 算、可求梯度。kind = ffn（Imaki 前馈：delta + tanh(MLP)）/ ntb（Imaki 不交易带）；持仓截在 Cao 的动作范围 [0, 100]。
    输入：log(S/K)、剩余期限（年）；前馈另加昨天持仓 / 100（同 Imaki）。"""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "NoTransactionBandNetwork"))
    from utils import clamp
    N, P1 = S.shape
    pos = torch.zeros(N, dtype=S.dtype)
    w = torch.zeros(N, dtype=S.dtype)
    for t in range(P1 - 1):
        f = torch.stack([torch.log(S[:, t] / K), torch.full((N,), float(ttm[t]) / 250, dtype=S.dtype)], 1)
        d = D[:, t]
        if kind == "ffn":
            q = d + torch.tanh(net(torch.cat([f, (pos / 100).reshape(-1, 1)], 1)).reshape(-1))
        else:
            b = net(f)
            q = clamp(pos / 100, d - torch.nn.functional.leaky_relu(b[:, 0]), d + torch.nn.functional.leaky_relu(b[:, 1]))   # Imaki 官方 clamp（下界 ≥ 上界时取中点）；11-08 核对后改，旧结果 cao_dh_oldclamp.csv
        act = q.clamp(0, 1) * 100
        r = (S[:, t + 1] - S[:, t]) * act - (pos - act).abs() * S[:, t] * KAPPA
        if t + 1 == P1 - 1:
            r = r - (torch.clamp(S[:, t + 1] - K, min=0) - V[:, t]) * 100 - act * S[:, t + 1] * KAPPA
        else:
            r = r - (V[:, t + 1] - V[:, t]) * 100
        w = w + r
        pos = act
    return w


def dh(M, freq, kind, seed=0, epochs=1000, batch=10000, num_train=500002):
    """Imaki 官方 MultiLayerPerceptron（4 层 × 32）+ Adam 默认学习率，每轮从训练路径里抽 batch 条，损失 = Cao 的 −均值 + 1.5 × 标准差（按 w_T）。
    训练路径：种子 1（同官方训练 env 的 dg_random_seed）。条数：M3b 第一次用了 TradingEnv 的默认 500002；官方 ddpg_per.py 训练时实际传的是 num_sim = 50002，
    M3b 补充（研究日志）按 50002 重训（run_dh(num_train=50002)），两次都报。验证路径：种子 3，5 万条；
    按第 200 / 500 / 1000 轮的验证损失选；检验路径同 run()（种子 2，100001 条）。"""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "NoTransactionBandNetwork"))
    from utils import MultiLayerPerceptron
    torch.manual_seed(seed)
    tr = [torch.from_numpy(x) for x in sim(M, freq, 1, num_train)[:3]]
    ttm = sim(M, freq, 1, 1)[3]
    va = [torch.from_numpy(x) for x in sim(M, freq, 3, 50000)[:3]]
    te = [torch.from_numpy(x) for x in sim(M, freq, SEED_TEST, NUM_TEST)[:3]]
    net = MultiLayerPerceptron(3 if kind == "ffn" else 2, 1 if kind == "ffn" else 2).double()
    opt = torch.optim.Adam(net.parameters())
    g = torch.Generator().manual_seed(1000 + seed)
    Y = lambda w: -w.mean() + C_SD * w.std(unbiased=False)
    best, best_state, hist = None, None, {}
    for ep in range(1, epochs + 1):
        idx = torch.randint(0, tr[0].shape[0], (batch,), generator=g)
        loss = Y(_torch_pnl(tr[0][idx], tr[1][idx], tr[2][idx], ttm, net, kind))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep in (200, 500, 1000) or ep == epochs:
            with torch.no_grad():
                lv = float(Y(_torch_pnl(*va, ttm, net, kind)))
            hist[ep] = lv
            if best is None or lv < best:
                best, best_state = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        w = _torch_pnl(*te, ttm, net, kind).numpy()
    return w, hist


def run_dh(num_train=500002):
    """M3b：每个场景训前馈、不交易带各一个（种子 0），跟官方强化学习、delta 对冲在同一批检验路径上比。num_train = 50002 时输出 cao_dh_n50002.csv。"""
    import time
    import torch
    torch.set_num_threads(2)
    rep = pd.read_csv(OUT / "cao_repro.csv")
    rows = []
    for (M, freq) in [k for k in SCEN if k != (18, 3)]:
        a, price, delta, ttm = sim(M, freq, SEED_TEST, NUM_TEST)
        V0 = price[0, 0] * 100
        r0 = rep[(rep.days == M) & (rep.every == freq)].iloc[0]
        Yd, Yr = r0.delta_mean + C_SD * r0.delta_sd, r0.rl_mean + C_SD * r0.rl_sd
        for kind in ("ffn", "ntb"):
            t0 = time.time()
            w, hist = dh(M, freq, kind, num_train=num_train)
            m, sd = -w.mean() / V0 * 100, w.std() / V0 * 100
            rows.append(dict(days=M, every=freq, net=kind, mean=m, sd=sd, Y=m + C_SD * sd, Y_delta=Yd, Y_rl=Yr,
                             improve_vs_delta=(Yd - (m + C_SD * sd)) / Yd * 100, improve_rl_vs_delta=(Yd - Yr) / Yd * 100,
                             val_loss=str(hist), sec=time.time() - t0))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / ("cao_dh.csv" if num_train == 500002 else f"cao_dh_n{num_train}.csv"), index=False, encoding="utf-8-sig")
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(R.drop(columns=["val_loss"]).round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "dh": lambda: run_dh(*[int(x) for x in sys.argv[2:]])}[sys.argv[1]]()
