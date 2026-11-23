"""最终统一评价的核心（docs/最终方案.md 第三节；研究日志第 147 步）：一份合约逐日的对冲损益，网络训练和真实路径评价共用这一个函数。

主口径：手续费买万 2 / 卖万 7 + 冲击（C.IMPACT_CAL：Y = 0.2、q* = 1e-3、交叉式，按当天成交额）+ 收盘涨停买不进、跌停卖不出
       + |持仓| ≤ 2 倍 cap + 最多 7 天不对冲（离上一次成交满 7 天就调到目标，同 backtest 的 max_days、第 73 步）+ 起息 / 结束调到目标。
顺序逐行同 p3_dl9.sim：算 q → 7 天规则 → roll 调到目标 → 2 倍 cap → 涨跌停 → 停牌不动 → 成本。
"""
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import p3_dl4 as D4
from .p3 import OUTD

DT = 1.0 / C.DAYS
LAM_BAR = 0.5 * (C.FEE_BUY + C.FEE_SELL)      # 带宽公式里的买卖平均费率万 4.5（最终方案第九节）
WIDTH_FEE_MULT = 1.0   # 第 220 步：带宽公式（WW、Zakamouline、LMKW）里的费率乘数；默认 1，不改任何已有结果
FEE_MULT = 1.0         # 第 171 步：手续费乘数（只在手续费比较静态的训练 / 评价里改；默认 1，不改任何已有结果）
MAX_IDLE = 7
LIMITS = True          # 第 159 步稳健性：False 时主口径不加"收盘涨停买不进、跌停卖不出"（冲击照旧）
KEYS = ("S", "delta", "opt", "sd", "adv", "lim", "roll", "mask", "hs")
FEAT = ("ln_x", "age", "vol", "ki", "ko_days")  # 网络输入：ln(S/S0)、剩余期限 = 1 − age、vol（第 122–147 步只用这 3 个）；第 149 步起加敲入、离下一个敲出观察日（÷21）


def load(name, idx=None):
    """读 dl9_{name}.npz，只留对冲要用的几列（float32 张量）。F = 网络输入 [ln_x, 1 − age, vol, ki, ko_days]；旧网络（n_feat = 3）只用前 3 列。"""
    with np.load(OUTD / f"dl9_{name}.npz") as z:
        sel = slice(None) if idx is None else idx
        B = {k: torch.from_numpy(np.ascontiguousarray(z[k][sel], dtype=np.float32)) for k in KEYS}
        X = z["X"][sel]
        fi = [D4.FEATS.index(f) for f in FEAT]
        F = np.ascontiguousarray(X[:, :, fi], dtype=np.float32)
    del X
    F[:, :, 1] = 1.0 - F[:, :, 1]
    B["F"] = torch.from_numpy(F)
    B["S"] = torch.where(B["mask"] > 0, B["S"], torch.ones_like(B["S"]))
    B["adv"] = torch.clamp(B["adv"], min=1e6)                     # 同 p3_dl9._tensors
    meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    return B, (meta if idx is None else meta.iloc[idx].reset_index(drop=True))


def sub(B, i):
    return {k: v[i] for k, v in B.items()}


def pnl(B, kind="daily", mdl=None, main=True, idle=MAX_IDLE, ret_daily=False, ww_gamma=1000.0, n=1, h=0.0, ret_pos=False):
    """kind：daily / ww（对称 Whalley–Wilmott 带，平均费率，调到带边）/ net（mdl(F_t, 昨天持仓, delta) → 持仓）；
    第 151b 步的规则族：every（每 n 天调到 delta）/ dtol（|持仓 − delta| > h 调回 delta）/ fband（偏离超过 h 调到带边）/
    atol（股价离上次成交累计变动超过 h 调回 delta）/ zak（Zakamouline 带：中心 = delta + B["zc"]，半宽 B["zh"]，调到带边）；
    第 151c 步：lmkw（Liu–Muhle-Karbe–Weber 带 + 有限速度）/ lmkw_edge（同一个带，调到带边）/ ww_mms（WW 带 + Moreau 等的速度），见 final_lmkw。
    main = False：不算冲击、不加涨跌停限制（只算手续费）；idle = None：不加 7 天规则；ww_gamma：WW 带的风险厌恶 γ（数据里的 hs 按 γ = 1000，半宽 ∝ γ^{−1/3}）。
    返回 dict：p = 每份合约总损益，c = 总成本，dev = 平均超出 delta 的仓位（占名义本金），ntr = 成交天数；
    se / se_x = 每份合约逐日对冲误差（期权损益 + 股票损益 − 融资，不含成本）的平方和（全部存续日 / 去掉 roll > 0 的结束日，第 161 步的 Gain）；
    ret_daily 时加逐日损益 pd；ret_pos 时加逐日持仓 q（第 156 步）。"""
    S, d, lim, sd, adv, m, roll = (B[k] for k in ("S", "delta", "lim", "sd", "adv", "mask", "roll"))
    N, T = S.shape
    Y = C.IMPACT_CAL["eta"] if main else 0.0
    qs, NOT = C.IMPACT_CAL["q_star"], C.IMPACT_CAL["notional"]
    if hasattr(mdl, "reset"):
        mdl.reset(N)
    q_prev = torch.zeros(N)
    last = torch.zeros(N)
    s_last = S[:, 0].clone()
    P, Cc, dev, nd, ntr, se, sx = (torch.zeros(N) for _ in range(7))
    daily, pos = [], []
    for t in range(T):
        tgt = d[:, t].clamp(-C.DELTA_CAP, C.DELTA_CAP)       # 第 164 步核对后加：cap 小于数据建时的 2 倍时目标也截（2 倍及以上时数据已截过，不变）
        if t == 0:
            q = tgt
        else:
            if kind == "ww":
                h = B["hs"][:, t] * (LAM_BAR * WIDTH_FEE_MULT / C.FEE_SELL * 1000.0 / ww_gamma) ** (1.0 / 3.0)     # hs = (3/2·万 7·S·Γ²/γ)^{1/3}，γ = 1000（p3_dl6.halfwidths）
                q = torch.minimum(torch.maximum(q_prev, tgt - h), tgt + h)
            elif kind == "every":
                q = tgt if t % int(n) == 0 else q_prev
            elif kind == "dtol":
                q = torch.where((q_prev - tgt).abs() > h, tgt, q_prev)
            elif kind == "fband":
                q = torch.minimum(torch.maximum(q_prev, tgt - h), tgt + h)
            elif kind == "atol":
                q = torch.where((S[:, t] / s_last - 1).abs() > h, tgt, q_prev)
            elif kind == "zak":
                c0 = (tgt + B["zc"][:, t]).clamp(-C.DELTA_CAP, C.DELTA_CAP)
                q = torch.minimum(torch.maximum(q_prev, c0 - B["zh"][:, t]), c0 + B["zh"][:, t])
            elif kind in ("lmkw", "lmkw_edge", "ww_mms"):                                          # 第 151c 步：B 里要先放 final_lmkw.arrays 算的 lh、lL、lk、lv、lkap、lww
                from . import final_lmkw as LM
                q = LM.step(q_prev, tgt, B, t, mode={"lmkw": "flow", "lmkw_edge": "edge", "ww_mms": "ww_mms"}[kind])
            elif kind == "net":
                nf = getattr(mdl, "n_feat", None)
                q = mdl(B["F"][:, t] if nf is None else B["F"][:, t, :nf], q_prev, tgt).clamp(-C.DELTA_CAP, C.DELTA_CAP)
            else:
                q = tgt
            if idle:
                q = torch.where(t - last >= idle, tgt, q)
            q = torch.where(roll[:, t] > 0, tgt, q)
        q = q.clamp(-C.DELTA_CAP, C.DELTA_CAP)
        if main and LIMITS:
            q = torch.where(lim[:, t] > 0, torch.minimum(q, q_prev), q)
            q = torch.where(lim[:, t] < 0, torch.maximum(q, q_prev), q)
        q = torch.where(m[:, t] > 0, q, q_prev)
        tr = q - q_prev
        did = (tr != 0) & (m[:, t] > 0)
        last = torch.where(did, torch.full_like(last, float(t)), last)
        s_last = torch.where(did, S[:, t], s_last)
        notl = tr.abs() * S[:, t]
        phi = notl * NOT / adv[:, t]
        imp = Y * sd[:, t] * torch.sqrt(phi + 1e-10) * torch.clamp(torch.sqrt((phi + 1e-10) / qs), max=1.0)
        fee = torch.where(tr > 0, torch.full_like(tr, C.FEE_BUY * FEE_MULT), torch.full_like(tr, C.FEE_SELL * FEE_MULT))
        hed = q_prev * (S[:, t] - S[:, t - 1]) - C.R * DT * q_prev * S[:, t - 1] if t > 0 else torch.zeros(N)
        c = (fee + imp) * notl * m[:, t]
        e = (B["opt"][:, t] + hed) * m[:, t]
        g = e - c
        e2 = (e.detach().double() ** 2).float()                 # 第 161 步：只用于报告，不进梯度
        se = se + e2
        sx = sx + e2 * (roll[:, t] <= 0)
        P = P + g
        Cc = Cc + c
        dev = dev + (q - tgt).detach() * S[:, t] * m[:, t]
        nd = nd + m[:, t]
        ntr = ntr + did.float()
        if ret_daily:
            daily.append(g.detach())
        if ret_pos:
            pos.append(q.detach())
        q_prev = q
    out = dict(p=P, c=Cc, dev=dev / nd.clamp(min=1), ntr=ntr, se=se, se_x=sx)
    if ret_daily:
        out["pd"] = torch.stack(daily, 1)
    if ret_pos:
        out["q"] = torch.stack(pos, 1)
    return out


def cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())
