"""第 182 步：照 Buehler、Murray、Pakkanen、Wood 2022 原文重做第 156–158 步的去漂移检查（研究日志"第 182 步登记"）。

跟第 156–158 步只差四处（研究日志 11-12 13:19 的更正）：
  1. 套利策略 a* 训满 2000 轮、用第 2000 轮，不按验证集挑；
  2. 训练 a* 和算 D* 都用边际成本（命题 3.4）：手续费 + 涨跌停不能买卖，冲击在 0 处的边际为 0，不算；
  3. 检查时手续费加倍（第 5.1 节 0.001 → 0.002），另加不乘 D* 的对照 P2、手续费不加倍的 C1；
  4. 只加权一次，不迭代。
其余（数据、Stutzer 权重、网络、熵风险 a = 9.64、每轮 1 万份、Adam 1e-3、种子规则）同 final_dh.train 的第 156 步分支。

S122_MODEL=lv S122_CAP=1 python -m src.final_sa182 verify      # 旧模型 ffn_ent9.64_s0_sa（第 1000 轮、全部成本）复算第 156 步 sa_eval.csv，再查成本开关
S122_MODEL=lv S122_CAP=1 python -m src.final_sa182 train TAG   # TAG = astar / c2 / p2 / c1
S122_MODEL=lv S122_CAP=1 python -m src.final_sa182 dstar       # a* → weights_q.npz（Stutzer × D*）
S122_MODEL=lv S122_CAP=1 python -m src.final_sa182 eval        # 汇总 → summary.csv、ckpt_loss.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from . import final_dh as DH

OUT = DH.OUT / "sa182"
A = 9.64
LOSS = "ent9.64"
EPOCHS = 2000
CK = (200, 500, 1000, 2000)
# 标签：(种子, 训练测度, 手续费乘数)；测度 dr = 第 150 步的 Stutzer 权重（P），q = Stutzer × D*（Q*）
SPEC = {"astar": (0, "dr", 1.0), "c2": (1, "q", 2.0), "p2": (1, "dr", 2.0), "c1": (1, "q", 1.0),
        "c2b": (1, "q1000", 2.0), "c1b": (1, "q1000", 1.0)}          # 补登记（14:13）：a* 第 1000 轮的 D*₁₀₀₀ 下的 C2′、C1′（敏感性）
IMPACT_ETA = float(C.IMPACT_CAL["eta"])


def costs(fee_mult, impact=False):
    """进程内的成本开关。impact = False：边际成本（手续费 × fee_mult + 涨跌停，冲击 0）；True：主口径（第 156 步）。"""
    C.IMPACT_CAL = dict(C.IMPACT_CAL, eta=IMPACT_ETA if impact else 0.0)
    FC.FEE_MULT = float(fee_mult)
    FC.LIMITS = True


def wfile(name):
    return DH.OUT / "weights_dr.npz" if name == "dr" else OUT / f"weights_{name}.npz"     # q = a* 第 2000 轮；q1000 = 第 1000 轮


def load_sets():
    """同 final_dh.train 的第 156 步分支：不带雪球，持仓中心 = 0。"""
    Btr, mtr = FC.load("sb_realdr_train")
    Bva, mva = FC.load("sb_realdr_val")
    for B in (Btr, Bva):
        B["opt"] = torch.zeros_like(B["opt"])
        B["delta"] = torch.zeros_like(B["delta"])
    return Btr, mtr, Bva, mva


def train(tg):
    seed, wname, fm = SPEC[tg]
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    costs(fm)
    Btr, _, Bva, _ = load_sets()
    wz = np.load(wfile(wname))
    W = torch.from_numpy(wz["train"])
    vi = torch.multinomial(torch.from_numpy(wz["val"]), Bva["S"].shape[0], replacement=True, generator=torch.Generator().manual_seed(7))
    Bva = FC.sub(Bva, vi)
    torch.manual_seed(42 + seed)
    model = DH.make("ffn", 5)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1000 + seed)
    hist, vals = [], {}
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        idx = torch.multinomial(W, DH.N_BATCH, replacement=True, generator=gen)
        optim.zero_grad()
        p = FC.pnl(FC.sub(Btr, idx), "net", model, main=True, idle=None)["p"]
        lo = DH.loss_fn(p, LOSS)
        lo.backward()
        optim.step()
        hist.append(float(lo))
        if ep % 10 == 0:
            print(f"{tg} 第 {ep} 轮 loss {np.mean(hist[-10:]):.6f} {time.time() - t0:.0f}s", flush=True)
        if ep in CK:
            with torch.no_grad():
                pv = FC.pnl(Bva, "net", model, main=True, idle=None)["p"]
                vals[ep] = dict(loss=float(DH.loss_fn(pv, LOSS)), mean_bp=float(pv.mean()) * 1e4)
            torch.save(dict(model=model.state_dict(), hist=hist, vals=vals, spec=SPEC[tg]), OUT / f"{tg}_e{ep}.pt")
            print(f"检查点 {tg} 第 {ep} 轮 验证集（只看，不挑）{vals[ep]}", flush=True)
    json.dump(dict(hist=hist, vals=vals, sec=time.time() - t0, spec=SPEC[tg]), open(OUT / f"{tg}_hist.json", "w"))


def load(tg, ep=EPOCHS):
    m = DH.make("ffn", 5)
    m.load_state_dict(torch.load(OUT / f"{tg}_e{ep}.pt")["model"])
    m.eval()
    return m


def stats(name, p, q, mask, w, month, a=A):
    """同 final_dh.sa_eval.stats：加权均值、CE、按合约 t（按有效样本）、按起息月聚类的 t、平均 |持仓|。"""
    p = np.asarray(p, np.float64)
    w = np.ones_like(p) if w is None else np.asarray(w, np.float64)
    w = w / w.sum()
    mu = float((w * p).sum())
    sd = float(np.sqrt((w * (p - mu) ** 2).sum()))
    ess = float(1 / (w ** 2).sum())
    ce = float(-np.log((w * np.exp(-a * p)).sum()) / a)
    g = pd.DataFrame(dict(m=month, wp=w * (p - mu))).groupby("m").wp.sum().values
    se_cl = float(np.sqrt((g ** 2).sum()))
    absq = float((np.abs(q) * mask).sum() / mask.sum()) if q is not None else np.nan
    return dict(set=name, n=len(p), ess=ess, ess_ratio=ess / len(p), mean_bp=mu * 1e4, sd_bp=sd * 1e4, ce_bp=ce * 1e4,
                t_iid=mu / (sd / np.sqrt(ess)), t_month=mu / se_cl if se_cl > 0 else np.nan, mean_abs_pos=absq)


def run(m, B):
    with torch.no_grad():
        o = FC.pnl(B, "net", m, main=True, idle=None, ret_pos=True)
    return o["p"].numpy().astype(np.float64), o["q"].numpy(), o["c"].numpy().astype(np.float64)


def verify():
    """1) 旧模型 + 主口径（全部成本）复算第 156 步 sa_eval.csv 的 4 行；2) 成本开关：冲击关掉后成本变小、持仓不变；手续费 × 2 时成本正好翻倍。"""
    Btr, mtr, Bva, mva = load_sets()
    wz = np.load(DH.OUT / "weights_dr.npz")
    old = DH.load_model("ffn_ent9.64_s0_sa", 1000)
    ref = pd.read_csv(DH.OUT / "sa_eval.csv")
    rows = []
    costs(1.0, impact=True)
    for part, B, meta in (("train", Btr, mtr), ("val", Bva, mva)):
        p, q, c = run(old, B)
        mon = meta.window.astype(str).values
        mk = B["mask"].numpy()
        r1 = stats(part + "（Stutzer 加权）", p, q, mk, wz[part], mon)
        wn = wz[part] * np.exp(-A * p)
        r2 = stats(part + "（Stutzer × D* 加权，应约为 0）", p, q, mk, wn / wn.sum(), mon)
        for r in (r1, r2):
            rr = ref[ref.set == r["set"]].iloc[0]
            d = max(abs(r[k] - rr[k]) for k in ("mean_bp", "ce_bp", "t_iid", "t_month"))
            rows.append(dict(check=f"复算第 156 步：{r['set']}", value=f"均值 {r['mean_bp']:.4f}（存的 {rr.mean_bp:.4f}），最大差 {d:.2e}", ok=d < 1e-3))
        costs(1.0, impact=False)
        p0, q0, c0 = run(old, B)
        costs(2.0, impact=False)
        p2, q2, c2 = run(old, B)
        costs(1.0, impact=True)
        rows.append(dict(check=f"{part}：冲击关掉后持仓不变、成本不增", value=f"持仓最大差 {np.abs(q0 - q).max():.1e}；成本 {c.mean() * 1e4:.2f} → {c0.mean() * 1e4:.2f}bp", ok=bool(np.abs(q0 - q).max() == 0 and (c0 <= c * (1 + 1e-6) + 1e-9).all())))
        rows.append(dict(check=f"{part}：手续费 × 2 时成本翻倍", value=f"最大相对差 {np.abs(c2 - 2 * c0).max() / max(c0.max(), 1e-12):.1e}", ok=bool(np.allclose(c2, 2 * c0, rtol=1e-5, atol=1e-9))))
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "verify.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))
    if not R.ok.all():
        sys.exit("verify 没过")


def full_loss(m, B, w):
    """整个训练集（按权重）上的熵风险 (1/a)·log Σ w·exp(−a·损益)。"""
    p, _, _ = run(m, B)
    w = np.asarray(w, np.float64) / np.sum(w)
    return float(np.log((w * np.exp(-A * p)).sum()) / A)


def dstar(ep=EPOCHS):
    """a*（第 ep 轮；登记的是第 2000 轮，补登记加第 1000 轮）按边际成本的收益 → D* = exp(−a·G*)，新权重 = Stutzer × D*（训练、验证各自归一）。"""
    costs(1.0)
    Btr, _, Bva, _ = load_sets()
    wz = np.load(DH.OUT / "weights_dr.npz")
    m = load("astar", ep)
    out = {}
    for part, B in (("train", Btr), ("val", Bva)):
        p, _, _ = run(m, B)
        wn = wz[part] * np.exp(-A * p)
        out[part] = wn / wn.sum()
        print(part, "有效样本占比", float(1 / (out[part] ** 2).sum() / len(p)), flush=True)
    np.savez(OUT / ("weights_q.npz" if ep == EPOCHS else f"weights_q{ep}.npz"), **out)


def evaluate():
    Btr, mtr, Bva, mva = load_sets()
    wdr = np.load(DH.OUT / "weights_dr.npz")
    wq = np.load(OUT / "weights_q.npz")
    wq1 = np.load(OUT / "weights_q1000.npz") if (OUT / "weights_q1000.npz").exists() else None
    mon = {"train": mtr.window.astype(str).values, "val": mva.window.astype(str).values}
    B = {"train": Btr, "val": Bva}
    rows, ck = [], []
    # a*：各检查点在整个训练集（Stutzer 加权、边际成本）上的损失
    costs(1.0)
    for ep in CK:
        ck.append(dict(tag="astar", epoch=ep, train_loss_full=full_loss(load("astar", ep), Btr, wdr["train"])))
    for tg, (seed, wname, fm) in SPEC.items():
        if not (OUT / f"{tg}_e{EPOCHS}.pt").exists():
            print("没有", tg, "跳过", flush=True)
            continue
        costs(fm)
        m = load(tg)
        for part in ("train", "val"):
            p, q, c = run(m, B[part])
            mk = B[part]["mask"].numpy()
            WM = {"dr": ("P（Stutzer）", wdr), "q": ("Q*（Stutzer × D*）", wq), "q1000": ("Q*₁₀₀₀（Stutzer × D*₁₀₀₀）", wq1)}
            meas = [WM[k] for k in ("dr", "q", "q1000") if WM[k][1] is not None] if tg == "astar" else [WM[wname]]
            meas = [(mn, w[part]) for mn, w in meas]
            for mn, w in meas:
                r = stats(f"{tg}｜{part}｜{mn}", p, q, mk, w, mon[part])
                r.update(tag=tg, part=part, measure=mn, fee_mult=fm, cost_bp=float(np.sum(np.asarray(w) / np.sum(w) * c)) * 1e4)
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    if wq1 is not None:                                                        # 补登记：a* 第 1000 轮在 P、Q*₁₀₀₀ 下（它自己的测度上应约为 0）
        costs(1.0)
        m = load("astar", 1000)
        for part in ("train", "val"):
            p, q, c = run(m, B[part])
            mk = B[part]["mask"].numpy()
            for mn, w in (("P（Stutzer）", wdr[part]), ("Q*₁₀₀₀（Stutzer × D*₁₀₀₀）", wq1[part])):
                r = stats(f"astar_e1000｜{part}｜{mn}", p, q, mk, w, mon[part])
                r.update(tag="astar_e1000", part=part, measure=mn, fee_mult=1.0, cost_bp=float(np.sum(np.asarray(w) / np.sum(w) * c)) * 1e4)
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    S = pd.DataFrame(rows)
    K = pd.DataFrame(ck)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    K.to_csv(OUT / "ckpt_loss.csv", index=False, encoding="utf-8-sig")
    print(K.to_string(index=False))


def desc():
    """描述性（看了结果以后加的，不改判定）：检查策略各检查点的整个训练集损失、最好检查点的样本内统计、手续费 × 2 的网络按 × 1 算。"""
    Btr, mtr, Bva, mva = load_sets()
    mon = mtr.window.astype(str).values
    mk = Btr["mask"].numpy()
    W = {"q": np.load(OUT / "weights_q.npz")["train"], "q1000": np.load(OUT / "weights_q1000.npz")["train"],
         "dr": np.load(DH.OUT / "weights_dr.npz")["train"]}
    ck = []
    for tg in ("c2", "p2", "c1", "c2b", "c1b"):
        seed, wn, fm = SPEC[tg]
        costs(fm)
        for ep in CK:
            ck.append(dict(tag=tg, measure=wn, fee_mult=fm, epoch=ep, train_loss_full=full_loss(load(tg, ep), Btr, W[wn])))
    pd.DataFrame(ck).to_csv(OUT / "ckpt_loss_checks.csv", index=False, encoding="utf-8-sig")
    rows = []
    for tg, ep in (("c2", 500), ("c2", 1000), ("c1", 500), ("c2b", 2000), ("c1b", 1000), ("p2", 2000)):
        seed, wn, fm = SPEC[tg]
        costs(fm)
        p, q, c = run(load(tg, ep), Btr)
        rows.append(stats(f"{tg}_e{ep}|{wn}|fee×{fm}", p, q, mk, W[wn], mon))
    pd.DataFrame(rows).to_csv(OUT / "ckpt_best_desc.csv", index=False, encoding="utf-8-sig")
    rows = []
    for tg, wn in (("c2", "q"), ("c1", "q"), ("c2b", "q1000"), ("c1b", "q1000")):
        costs(1.0)
        p, q, c = run(load(tg), Btr)
        rows.append(stats(f"{tg}@fee×1|{wn}", p, q, mk, W[wn], mon))
    pd.DataFrame(rows).to_csv(OUT / "cross_fee.csv", index=False, encoding="utf-8-sig")
    for f in ("ckpt_loss_checks", "ckpt_best_desc", "cross_fee"):
        print(pd.read_csv(OUT / f"{f}.csv").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify":
        verify()
    elif cmd == "train":
        train(sys.argv[2])
    elif cmd == "dstar":
        dstar(int(sys.argv[2]) if len(sys.argv) > 2 else EPOCHS)
    elif cmd == "eval":
        evaluate()
    elif cmd == "desc":
        desc()
    else:
        raise SystemExit(cmd)
