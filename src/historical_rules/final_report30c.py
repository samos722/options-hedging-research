"""卖出 call 每 30 分钟版报告（照 11-05 版式、只跟基准比；同 final_report30 的雪球版）的数据。只读各步存下的逐份损益：
  公式带 = 第 178b 步（pnl_call_late_*）；回归 = 第 180 步；网络 = 第 172 步训练、第 184 步放到每 30 分钟（只在收盘版也在第 184 步的文件里，跟第 172 步逐份一样）。
基准 = 每日 delta｜收盘（BS delta，只在收盘调）。合约 = 第 176 步建了盘中数组的 2021 年以后真实合约（同第 178b、180、184 步）。
    S122_MODEL=lv S122_CAP=1 python -m src.final_report30c main    → p3/final_report30c/
    S122_MODEL=lv S122_CAP=1 python -m src.final_report30c costs
"""
import sys

import numpy as np
import pandas as pd

from . import final_report30 as R
from .p3 import OUTD

OUT = OUTD / "final_report30c"
OUT.mkdir(exist_ok=True)
P8, P0, P4 = OUTD / "final_intraday178b", OUTD / "final_callb180", OUTD / "final_calli184"
SETS = ("call172_real", "call172_fresh")
G4, GC = R.G4, R.GC
BASE = "每日 delta（基准）｜收盘"

M = []
def add(show, cat, fam, ver, src, key):
    M.append(dict(show=show, cat=cat, fam=fam, ver=ver, src=src, key=key))

add("每日 delta（基准）", "基准", "BS delta", "收盘", "178b", "每日 delta｜收盘")
add("每 30 分钟调到 delta", "基准", "BS delta", "每 30 分钟", "178b", "每 30 分钟调到 delta｜盘中")
for r in ["每 2 天｜收盘", "delta 容忍带 H0.02｜收盘", "delta 容忍带 H0.03｜盘中", "固定带宽 H0.01｜收盘", "固定带宽 H0.01｜盘中", "股价容忍带 h0.01｜收盘", "股价容忍带 h0.02｜盘中",
          "WW γ10000｜收盘", "WW γ1000｜收盘", "WW γ1000｜盘中", "Zakamouline γ3000｜收盘", "Zakamouline γ100｜盘中", "LMKW η1000｜收盘", "LMKW η1000｜盘中"]:
    b, v = r.split("｜")
    fam = {"每": "每 N 天", "delta": "delta 容忍带", "固定带宽": "固定带宽", "股价容忍带": "股价容忍带", "WW": "WW 带", "Zakamouline": "Zakamouline 带", "LMKW": "LMKW 带 + 有限速度"}[b.split(" ")[0] if not b.startswith("每") else "每"]
    add(b, "公式带", fam, "收盘" if v == "收盘" else "每 30 分钟", "178b", r)
for g in ("Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma-Vanna", "Hull-White", "Relaxed Hull-White"):
    for suf, ver in (("｜收盘", "收盘"), ("｜每 30 分钟", "每 30 分钟"), (" + WW 带｜收盘", "收盘"), (" + WW 带｜盘中", "每 30 分钟")):
        add(f"{g}{' + WW 带' if 'WW' in suf else ''}", "回归", g, ver, "180", f"B {g}{suf}")
for reg, lab in (("c2", "_c2 常数波动的几何布朗运动（第 172 步）"), ("c6", "_c6 分块重抽样真实行情（第 172 步）")):
    for kind, kl in (("ntb", "不交易带"), ("ffn", "前馈")):
        for s in (0, 1):
            for v, ver in (("收盘", "收盘"), ("盘中", "每 30 分钟")):
                add(f"{kl} {'_' + reg} 种子 {s}", "机器学习", lab, ver, "184", f"{kind}_cao_s{s}_{reg}｜{v}")
MD = pd.DataFrame(M)
MD["mid"] = MD.show + "｜" + MD.ver
assert MD.mid.is_unique
GRID = list(np.load(P8 / "pnl_call_late_call172_real.npz").files)
LAB = {("711", "1 月起息"): "711 1 月起息", ("711", "7 月起息"): "711 7 月起息", ("另外249", "1 月起息"): "另外 249 只 1 月起息"}


def _load_set(name):
    from . import final_nn179 as NN
    from . import final_eval as FE
    B, meta, I = NN.load_real(name)
    grp = np.array([LAB.get((str(s), k), "711 其余月份") for s, k in zip(meta["sample"], meta.kind)])
    src = {"178b": np.load(P8 / f"pnl_call_late_{name}.npz"), "180": np.load(P0 / f"pnl_{name}.npz"), "184": np.load(P4 / f"pnl_{name}.npz")}
    bkey = {"178b": "每日 delta｜收盘", "180": "每日 delta｜收盘", "184": "每日 delta"}
    get = lambda s, k: src[s][k].astype(np.float64) * 1e4
    b = get("178b", "每日 delta｜收盘")
    chk = []
    for s in src:
        d = float(np.abs(get(s, bkey[s]) - b).max())
        chk.append(dict(set=name, source=s, max_diff_bp=d))
        assert d < 1e-3, (name, s, d)
    X = {r.mid: get(r.src, r.key) for r in MD.itertuples()}
    Gd = {k: get("178b", k) for k in GRID}
    roll, S, F = B["roll"].numpy() > 0, B["S"].numpy(), B["F"].numpy()
    T_ = roll.shape[1]
    r1 = roll.copy(); r1[:, 0] = False
    last = (B["mask"].numpy() > 0).sum(1).astype(int) - 1                          # 11-13 改：没了结的合约到最后一个有数据的日子（之后补的 1.0 不算，独立核对查出）
    end = np.where(r1.any(1), r1.argmax(1), last)
    lr = np.diff(np.log(np.maximum(S, 1e-12)), axis=1)
    rv = np.array([lr[i, :max(end[i], 1)].std() * np.sqrt(252) for i in range(len(end))])
    sT = S[np.arange(len(end)), end]
    C = pd.DataFrame(dict(set=name, grp=grp, window=meta.window.astype(str).values, code=meta.code.astype(str).values, end_kind=meta.end.values, end_day=end,
                          sT=sT, sigma0=F[:, 0, 2], rv=rv, own=FE.own_ret(B), ki=False))
    return C, X, Gd, chk


def outcome(c):
    if c.end_kind == "open":
        return "数据结束时还没到期"
    x = c.sT
    return "到期价外（S/S0 ≤ 1）" if x <= 1 else "到期价内 1–1.2" if x <= 1.2 else "到期价内 > 1.2"


OUTC = ["到期价外（S/S0 ≤ 1）", "到期价内 1–1.2", "到期价内 > 1.2", "数据结束时还没到期"]


def main():
    R.MD, R.OUT, R.OUTC = MD, OUT, OUTC                  # 复用雪球版的统计（stats、表的结构）
    Cs, Xs, Gs, chk = [], {}, {}, []
    for n in SETS:
        C, X, Gd, ck = _load_set(n)
        Cs.append(C); chk += ck
        for k, v in X.items():
            Xs.setdefault(k, []).append(v)
        for k, v in Gd.items():
            Gs.setdefault(k, []).append(v)
    C = pd.concat(Cs, ignore_index=True)
    C["outcome"] = C.apply(outcome, axis=1)
    C["batch"] = np.where(C.grp == "711 其余月份", C.window.str[:4], C.window)
    X = {k: np.concatenate(v) for k, v in Xs.items()}
    Gd = {k: np.concatenate(v) for k, v in Gs.items()}
    b = X[BASE]
    own = C.own.values
    C.to_csv(OUT / "contracts.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT / "pnl.npz", **{k: v.astype(np.float32) for k, v in X.items()})
    pd.DataFrame(chk).to_csv(OUT / "check_align.csv", index=False, encoding="utf-8-sig")
    MD.to_csv(OUT / "methods.csv", index=False, encoding="utf-8-sig")
    sel = {g: (C.grp == g).values for g in G4}
    sel[GC] = C.grp.str.startswith("711").values
    rows = []
    for k, x in X.items():
        for g, s in sel.items():
            rows.append(dict(mid=k, group=g, **R.stats(x[s], b[s], own[s])))
    T = pd.DataFrame(rows)
    J = []
    for k in X:
        t = T[(T.mid == k) & T.group.isin(G4)].set_index("group").loc[G4]
        tb = T[(T.mid == BASE) & T.group.isin(G4)].set_index("group").loc[G4]
        J.append(dict(mid=k, crit1=bool((t.d_score > 1e-9).all()), crit2=bool((t.slope.abs() <= tb.slope.abs() + 1e-9).all())))
    T = T.merge(pd.DataFrame(J), on="mid")
    T.to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")
    rows = []
    for k, x in X.items():
        for g in G4:
            for bt in sorted(C[C.grp == g].batch.unique()):
                s = ((C.grp == g) & (C.batch == bt)).values
                st = R.stats(x[s], b[s], own[s])
                rows.append(dict(mid=k, group=g, batch=bt, n=st["n"], d_mean=st["d_mean"], d_score=st["d_score"], d_cvar5=st["d_cvar5"], better=st["better"], base_mean=b[s].mean()))
    pd.DataFrame(rows).to_csv(OUT / "batches.csv", index=False, encoding="utf-8-sig")
    s711 = sel[GC]
    C.loc[s711, "rvq"] = pd.qcut(C.rv[s711] / C.sigma0[s711], 5).astype(str)
    rows = []
    for k, x in X.items():
        for col, cats in (("outcome", OUTC), ("rvq", sorted(C.loc[s711, "rvq"].unique(), key=lambda v: float(v.split(",")[0].strip("(["))))):
            for c in cats:
                s = (s711 & (C[col] == c).values)
                if not s.any():
                    continue
                rows.append(dict(mid=k, by=col, cat=c, n=int(s.sum()), share=s.sum() / s711.sum(), mean=x[s].mean(), base_mean=b[s].mean(), d_mean=(x[s] - b[s]).mean(),
                                 days=float(C.end_day[s].mean()), q5=float(np.mean(np.sort(x[s])[:max(1, int(0.05 * s.sum()))])) if s.sum() >= 20 else np.nan))
    pd.DataFrame(rows).to_csv(OUT / "by_outcome_rv.csv", index=False, encoding="utf-8-sig")
    rows = []
    for src_, D in (("178b", Gd), ("method", X)):
        for k, x in D.items():
            for g, s in sel.items():
                v = x[s]
                rows.append(dict(rule=k, src=src_, group=g, mean=v.mean(), sd=v.std(), score=v.mean() - 1.5 * v.std()))
    pd.DataFrame(rows).to_csv(OUT / "frontier.csv", index=False, encoding="utf-8-sig")
    tb = T[(T.mid == BASE) & (T.group == GC)].iloc[0]
    print("合约", len(C), "；711 合起来基准 均值 / 标准差 / 得分", round(tb["mean"], 2), round(tb.sd, 2), round(tb.score, 2), "；方法", len(X), flush=True)
    print(pd.DataFrame(chk).groupby("source").max_diff_bp.max().to_string())


GKEY = R.GKEY


def costs():
    rd = lambda f: pd.read_csv(f, dtype={"sample": str})
    t8 = rd(P8 / "table_call_late.csv")
    t0 = pd.concat([rd(P0 / f"table_{s}.csv") for s in SETS])
    t0 = t0[t0.variant == "主口径"] if "variant" in t0 else t0
    t4 = rd(P4 / "table.csv")
    T = pd.read_csv(OUT / "scores.csv")
    k4 = {"每日 delta｜收盘": "每日 delta"}
    rows = []
    for r in MD.itertuples():
        for (smp, knd), g in GKEY.items():
            if r.src == "178b":
                x = t8[(t8["sample"] == smp) & (t8.kind == knd) & (t8.rule == r.key)]
            elif r.src == "180":
                x = t0[(t0["sample"] == smp) & (t0.kind == knd) & (t0.rule == r.key)]
            else:
                x = t4[(t4["sample"] == smp) & (t4.kind == knd) & (t4.rule == r.key)]
            fee = imp = cost = td = np.nan
            if len(x):
                x = x.iloc[0]
                cost, td = float(x.cost), float(x.trade_days)
                fee = float(x.get("cost_fee", x.get("fee", np.nan)))
                imp = float(x.get("cost_imp", x.get("imp", np.nan)))
            rows.append(dict(mid=r.mid, group=g, cost=cost, fee=fee, imp=imp, trade_days=td))
    Cc = pd.DataFrame(rows)
    n = T[T.mid == BASE].set_index("group").n
    out = []
    for k, x in Cc.groupby("mid", sort=False):
        x = x.set_index("group")
        g3 = [g for g in G4 if g.startswith("711")]
        w = n.loc[g3].values
        out.append(dict(mid=k, group=GC, **{c: float((x.loc[g3, c].values * w).sum() / w.sum()) if x.loc[g3, c].notna().all() else np.nan for c in ("cost", "fee", "imp", "trade_days")}))
    Cc = pd.concat([Cc, pd.DataFrame(out)], ignore_index=True)
    Cc.to_csv(OUT / "costs.csv", index=False, encoding="utf-8-sig")
    print("没有成本的方法：", sorted(Cc[Cc.cost.isna()].mid.unique()))




# ───────────────────────── 照 11-05 版式要补的数：基准的 greeks 分解、逐份成本、流动性分档、示例合约的持仓 ─────────────────────────
def extra(chunk=6000):
    """基准（每日 delta｜收盘）逐份拆成 gamma / theta（含资金成本）/ vega / 残差 / delta 净额 / 手续费 / 冲击（同 11-05 版第 3、7 页的定义，BS 查值用 pricing.bs_call_greeks）；
    逐份的手续费、冲击、成交天数（基准、WW γ1000 只在收盘 / 每 30 分钟，final_nn179.pnl）；起息前 20 日均成交额。各项加总 = 总损益（逐份核对）。"""
    import torch
    from . import config as C
    from . import final_nn179 as NN
    from .pricing import bs_call_greeks
    torch.set_num_threads(4)
    rows, chk = [], []
    pos_keep = {}
    for name in SETS:
        B, meta, I = NN.load_real(name)
        N = B["S"].shape[0]
        zp = np.load(OUT / "pnl.npz")
        for a in range(0, N, chunk):
            idx = torch.arange(a, min(a + chunk, N))
            Bs = {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == N else v) for k, v in B.items()}
            Is = {k: v[idx] for k, v in I.items()}
            with torch.no_grad():
                ob = NN.pnl(Bs, Is, "daily", None, intra=False, ret_pos=True)
                oa = NN.pnl(Bs, Is, "ww", None)
                oc = NN.pnl(Bs, Is, "ww", None, intra=False)
            S = Bs["S"].numpy().astype(np.float64)
            F = Bs["F"].numpy().astype(np.float64)
            m = Bs["mask"].numpy() > 0
            opt = Bs["opt"].numpy().astype(np.float64)
            roll = Bs["roll"].numpy() > 0
            q = ob["q"].numpy().astype(np.float64)
            n, T_ = S.shape
            r1 = roll.copy(); r1[:, 0] = False
            end = np.where(r1.any(1), r1.argmax(1), T_ - 1)
            tt = np.arange(T_)[None, :]
            alive = tt < end[:, None]                                         # 第 t 天收盘时期权还在（到期那天之前）
            x, tau, vol = S, np.maximum(F[..., 1], 1e-8), F[..., 2]
            V, dl, gm, vg = bs_call_greeks(x, tau, vol)
            tau_n = np.where(tt[:, 1:] >= end[:, None], 1e-8, tau[:, 1:])     # 到期那一步剩余期限 = 0（数据在到期那天起剩余期限重置成 1，不能用）
            Vt = bs_call_greeks(x[:, :-1], tau_n, vol[:, :-1])[0]             # 时间走一天、x 和 vol 不变
            dS = S[:, 1:] - S[:, :-1]
            al = alive[:, :-1]
            mk = m[:, 1:]
            g_ = np.where(al, -0.5 * gm[:, :-1] * dS ** 2, 0.0)
            th = np.where(al, -(Vt - V[:, :-1]), 0.0)
            ve = np.where(al, -vg[:, :-1] * (vol[:, 1:] - vol[:, :-1]), 0.0)
            dop = np.where(al, -dl[:, :-1] * dS, 0.0)
            res = opt[:, 1:] - (dop + g_ + th + ve)
            fin = -C.R * NN.FC.DT * q[:, :-1] * S[:, :-1]
            dnet = q[:, :-1] * dS - np.where(al, dl[:, :-1], 0.0) * dS
            sm = lambda z: (np.where(mk, z, 0.0)).sum(1) * 1e4
            fee, imp = ob["c_fee"].numpy() * 1e4, ob["c_imp"].numpy() * 1e4
            tot = sm(g_) + sm(th) + sm(fin) + sm(ve) + sm(res) + sm(dnet) + opt[:, 0] * 1e4 * m[:, 0] - fee - imp
            p = ob["p"].numpy() * 1e4
            chk.append(float(np.abs(tot - p).max()))
            ref = zp[BASE][a: a + n].astype(np.float64) if name == SETS[0] else None
            rows.append(pd.DataFrame(dict(set=name, i=np.arange(a, a + n), gamma=sm(g_), theta=sm(th) + sm(fin), vega=sm(ve), resid=sm(res) + opt[:, 0] * 1e4 * m[:, 0],
                                          delta_net=sm(dnet), fee=fee, impact=imp, total=p, adv0=Bs["adv"].numpy()[:, 0],
                                          fee_A=oa["c_fee"].numpy() * 1e4, imp_A=oa["c_imp"].numpy() * 1e4, td_A=oa["ntr"].numpy(), p_A=oa["p"].numpy() * 1e4,
                                          fee_B=oc["c_fee"].numpy() * 1e4, imp_B=oc["c_imp"].numpy() * 1e4, td_B=oc["ntr"].numpy(), p_B=oc["p"].numpy() * 1e4, td_base=ob["ntr"].numpy())))
            if name == "call172_real" and a == 0:
                with torch.no_grad():
                    qa = NN.pnl(Bs, Is, "ww", None, ret_pos=True)["q"].numpy()
                    qc = NN.pnl(Bs, Is, "ww", None, intra=False, ret_pos=True)["q"].numpy()
                pos_keep = dict(q_base=q, q_A=qa, q_B=qc, delta=Bs["delta"].numpy(), S=S, hs=Bs["hs"].numpy(), mask=m, lim=Bs["lim"].numpy())
        print(name, "完成", flush=True)
    R_ = pd.concat(rows, ignore_index=True)
    Cc = pd.read_csv(OUT / "contracts.csv")
    assert len(R_) == len(Cc)
    X = np.load(OUT / "pnl.npz")
    for col, key in (("total", BASE), ("p_A", "WW γ1000｜每 30 分钟"), ("p_B", "WW γ1000｜收盘")):
        d = float(np.abs(R_[col].values - X[key].astype(np.float64)).max())
        print(f"自查：{col} vs pnl.npz[{key}] 最大差 {d:.2e}bp", flush=True)
        assert d < 1e-2
    print("自查：各项加总 vs 总损益，逐份最大差", max(chk), flush=True)
    R_.to_csv(OUT / "base_decomp.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT / "example_paths.npz", **{k: np.asarray(v, np.float32) for k, v in pos_keep.items()})




# ───────────────────────── 照 11-05 版（report/build_call_report.py）的表结构出表 → outputs/report_call30/tables/ ─────────────────────────
OUT30 = OUTD.parent.parent.parent / "report_call30"            # outputs/report_call30
A_R, B_R = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
MAIN = "711 1 月起息"
SET_OF = {"711 · 1 月起息": "711 1 月起息", "711 · 7 月起息": "711 7 月起息", "另外249 · 1 月起息": "另外 249 只 1 月起息", "711 · 其余月份": "711 其余月份"}


def tables():
    TAB = OUT30 / "tables"
    TAB.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(OUT / "contracts.csv", dtype={"window": str, "batch": str, "code": str})
    X = np.load(OUT / "pnl.npz")
    D = pd.read_csv(OUT / "base_decomp.csv")
    BT_ = pd.read_csv(OUT / "batches.csv", dtype={"batch": str})
    Cc = pd.read_csv(OUT / "costs.csv")
    M_ = pd.read_csv(OUT / "methods.csv")
    t8 = pd.read_csv(P8 / "table_call_late.csv", dtype={"sample": str})
    t4 = pd.read_csv(P4 / "table.csv", dtype={"sample": str})
    s0 = pd.concat([pd.read_csv(P0 / f"sens_{s}.csv", dtype={"sample": str}) for s in SETS])
    s8 = pd.read_csv(P8 / "sens_call.csv", dtype={"sample": str})
    b = X[BASE].astype(np.float64)
    mainm = (C.grp == MAIN).values
    rv = (C.rv / C.sigma0).values
    hi = mainm & (rv > 1)
    lo = mainm & (rv <= 1)
    GKEY_ = {"711 1 月起息": ("711", "1 月起息"), "711 7 月起息": ("711", "7 月起息"), "另外 249 只 1 月起息": ("另外249", "1 月起息"), "711 其余月份": ("711", "其余月份（2021 起）")}

    def nd_of(r, g=MAIN):
        smp, knd = GKEY_[g]
        if r.src == "178b":
            x = t8[(t8["sample"] == smp) & (t8.kind == knd) & (t8.rule == r.key)]
        elif r.src == "184":
            x = t4[(t4["sample"] == smp) & (t4.kind == knd) & (t4.rule == r.key)]
        else:
            return np.nan                                                    # 回归：存的是持仓 − 回归目标，不是 − BS delta
        return float(x.over_delta_pct.iloc[0]) if len(x) else np.nan

    def cst(mid, col, g=MAIN):
        x = Cc[(Cc.mid == mid) & (Cc.group == g)][col]
        return float(x.iloc[0])

    # 逐年（年度样本 = 711 只 1 月起息的 6 批）
    W = BT_[BT_.group == MAIN].copy()
    W["window"] = W.batch
    W["rule"] = W.mid
    W = W.rename(columns={"d_mean": "gain", "d_cvar5": "dcvar5", "base_mean": "pnl"})
    W[["rule", "window", "gain", "better", "dcvar5", "pnl", "n"]].to_csv(TAB / "windows_主口径.csv", index=False, encoding="utf-8-sig")
    # frontier_主口径：每条规则
    rows = []
    sd_b = b[mainm].std()
    for r in M_.itertuples():
        w = W[W.rule == r.mid]
        x = X[r.mid].astype(np.float64)
        g = w.gain.values
        rows.append(dict(rule=r.mid, family=r.fam, cat=r.cat, gain=g.mean(), lo=g.mean() - 1.96 * g.std(ddof=1) / np.sqrt(len(g)), pos=int((g > 0).sum()), n_win=len(g),
                         worst=g.min(), best=g.max(), dcvar5=w.dcvar5.mean(), dcvar5_min=w.dcvar5.min(), better=w.better.mean(),
                         err=x[mainm].std(), err_rel=x[mainm].std() / sd_b - 1, score_d=(x[mainm].mean() - 1.5 * x[mainm].std()) - (b[mainm].mean() - 1.5 * sd_b),
                         cost=cst(r.mid, "cost"), fee=cst(r.mid, "fee"), impact=cst(r.mid, "imp"), trades=cst(r.mid, "trade_days"), nd=nd_of(r), pnl=x[mainm].mean()))
    FRt = pd.DataFrame(rows)
    FRt.to_csv(TAB / "frontier_主口径.csv", index=False, encoding="utf-8-sig")
    # 近 1 年
    W[W.window == "last1y"][["rule", "window", "gain", "better", "dcvar5", "pnl"]].to_csv(TAB / "last1y_主口径.csv", index=False, encoding="utf-8-sig")
    # 只算手续费（组级，比同口径的每日 delta）：公式带读第 178b 步 sens_call，回归读第 180 步 sens
    rows = []
    for r in M_.itertuples():
        if r.src == "184":
            continue
        S_ = s8 if r.src == "178b" else s0
        for g, (smp, knd) in GKEY_.items():
            a = S_[(S_.variant == "只算手续费") & (S_.rule == r.key) & (S_["sample"] == smp) & (S_.kind == knd)]
            bb = S_[(S_.variant == "只算手续费") & (S_.rule == "每日 delta｜收盘") & (S_["sample"] == smp) & (S_.kind == knd)]
            if len(a) and len(bb):
                rows.append(dict(rule=r.mid, group=g, gain=float(a["mean"].iloc[0] - bb["mean"].iloc[0]),
                                 dcvar5=float(a.cvar5.iloc[0] - bb.cvar5.iloc[0]) if "cvar5" in a else np.nan))
    pd.DataFrame(rows).to_csv(TAB / "frontier_只算手续费.csv", index=False, encoding="utf-8-sig")
    # settings：A、B 在四组 × 两种成本口径
    rows = []
    for setting, g in SET_OF.items():
        w = BT_[BT_.group == g]
        for rr in (A_R, B_R):
            x = w[w.mid == rr]
            rows.append(dict(setting=setting, scenario="主口径", rule=rr, gain=x.d_mean.mean() if g != "711 其余月份" else float((X[rr][(C.grp == g).values] - b[(C.grp == g).values]).mean()),
                             pos=f"{int((x.d_mean > 0).sum())}/{len(x)}", worst=x.d_mean.min(), dcvar5=x.d_cvar5.mean(), cost=cst(rr, "cost", g), trades=cst(rr, "trade_days", g)))
            smp, knd = GKEY_[g]
            key = "WW γ1000｜盘中" if rr == A_R else "WW γ1000｜收盘"
            a = s0[(s0.variant == "只算手续费") & (s0.rule == key) & (s0["sample"] == smp) & (s0.kind == knd)]
            bb = s0[(s0.variant == "只算手续费") & (s0.rule == "每日 delta｜收盘") & (s0["sample"] == smp) & (s0.kind == knd)]
            rows.append(dict(setting=setting, scenario="只算手续费", rule=rr, gain=float(a["mean"].iloc[0] - bb["mean"].iloc[0]), pos="—", worst=np.nan,
                             dcvar5=float(a.cvar5.iloc[0] - bb.cvar5.iloc[0]), cost=float(a.cost.iloc[0]), trades=float(a.trade_days.iloc[0])))
    pd.DataFrame(rows).to_csv(TAB / "settings.csv", index=False, encoding="utf-8-sig")
    # attribution（基准的 greeks 分解）、gain_decomp（A、B 比基准）
    Dm = D[mainm]
    win = C.window.values
    groups = {"全部（2021–近1年）": mainm, "近 1 年": mainm & (win == "last1y"), "RV > 起息日 vol": hi, "RV ≤ 起息日 vol": lo}
    rows, rows2 = [], []
    for gname, s in groups.items():
        x = D[s]
        rows.append(dict(rule="每日对冲", group=gname, n=int(s.sum()), gamma=x.gamma.mean(), theta=x.theta.mean(), vega=x.vega.mean(), resid=x.resid.mean(), delta_net=x.delta_net.mean(),
                         fin=0.0, fee=-x.fee.mean(), impact=-x.impact.mean(), total=x.total.mean()))
        for rr, tag in ((A_R, "A"), (B_R, "B")):
            pa = x[f"p_{tag}"].values
            sav_f = x.fee.mean() - x[f"fee_{tag}"].mean()
            sav_i = x.impact.mean() - x[f"imp_{tag}"].mean()
            tot = (pa - x.total.values).mean()
            rows2.append(dict(rule=rr, group=gname, exposure=tot - sav_f - sav_i, fee_saved=sav_f, impact_saved=sav_i, fin=0.0, total=tot, better=float((pa > x.total.values).mean())))
    pd.DataFrame(rows).to_csv(TAB / "attribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows2).to_csv(TAB / "gain_decomp.csv", index=False, encoding="utf-8-sig")
    # rv 五档
    q = pd.qcut(rv[mainm], 5, labels=False)
    edges = np.quantile(rv[mainm], np.linspace(0, 1, 6))
    rows, rows2 = [], []
    for k in range(5):
        s = np.zeros(len(C), bool)
        s[np.where(mainm)[0][q == k]] = True
        x = D[s]
        rowb = dict(b=k, lo=edges[k], hi=edges[k + 1], n=int(s.sum()), gamma=x.gamma.mean(), theta=x.theta.mean(), vega=x.vega.mean(), resid=x.resid.mean(),
                    delta_net=x.delta_net.mean(), fee=x.fee.mean(), impact=x.impact.mean(), total=x.total.mean())
        rowb["gt"] = rowb["gamma"] + rowb["theta"]; rowb["cost"] = rowb["fee"] + rowb["impact"]
        rows.append(rowb)
        rb = dict(bucket=k, lo=edges[k], hi=edges[k + 1], n=int(s.sum()), daily_pnl=x.total.mean(), gamma=x.gamma.mean(), theta=x.theta.mean())
        for rr, tag in ((A_R, "A"), (B_R, "B")):
            d_ = x[f"p_{tag}"].values - x.total.values
            rb[f"gain_{tag}"] = d_.mean(); rb[f"better_{tag}"] = float((d_ > 0).mean())
            rb[f"cost_{tag}"] = (x[f"fee_{tag}"] + x[f"imp_{tag}"]).mean()
            rb[f"exp_{tag}"] = d_.mean() - ((x.fee + x.impact).mean() - rb[f"cost_{tag}"])
        rows2.append(rb)
    x = D[mainm]
    allrow = dict(b=-1, lo=np.nan, hi=np.nan, n=int(mainm.sum()), gamma=x.gamma.mean(), theta=x.theta.mean(), vega=x.vega.mean(), resid=x.resid.mean(),
                  delta_net=x.delta_net.mean(), fee=x.fee.mean(), impact=x.impact.mean(), total=x.total.mean())
    allrow["gt"] = allrow["gamma"] + allrow["theta"]; allrow["cost"] = allrow["fee"] + allrow["impact"]
    rows.append(allrow)
    pd.DataFrame(rows).to_csv(TAB / "rv_daily_decomp.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows2).to_csv(TAB / "rv_buckets.csv", index=False, encoding="utf-8-sig")
    # rule_attrib：各规则 delta 净额 = 均值 + 成本 − 共同部分（gamma + theta + vega + 残差，基准逐份算的，各规则一样）
    common = (x.gamma + x.theta + x.vega + x.resid).mean()
    bfee, bimp = cst(BASE, "fee"), cst(BASE, "imp")
    rows = []
    for r in M_.itertuples():
        xx = X[r.mid].astype(np.float64)
        mean = xx[mainm].mean()
        fee, imp = cst(r.mid, "fee"), cst(r.mid, "imp")
        dnet = mean + fee + imp - common
        gain = mean - b[mainm].mean()
        rows.append(dict(rule=r.mid, family=r.fam, cat=r.cat, delta_net=dnet, fee=fee, impact=imp, total=mean, exposure=gain - (bfee - fee) - (bimp - imp), fee_saved=bfee - fee,
                         impact_saved=bimp - imp, gain=gain, gain_hi=(xx[hi] - b[hi]).mean(), gain_lo=(xx[lo] - b[lo]).mean(), n_hi=int(hi.sum()), n_lo=int(lo.sum())))
    pd.DataFrame(rows).to_csv(TAB / "rule_attrib.csv", index=False, encoding="utf-8-sig")
    # 流动性：起息前 20 日均成交额五等分
    adv = D.adv0.values
    qa = pd.qcut(adv[mainm], 5, labels=False)
    rows = []
    for k in range(5):
        s = np.zeros(len(C), bool); s[np.where(mainm)[0][qa == k]] = True
        x_ = D[s]
        rows.append(dict(bucket=k, adv_med=float(np.median(adv[s])) / 1e8, n=int(s.sum()), fee_daily=x_.fee.mean(), impact_daily=x_.impact.mean(),
                         gain_A=(x_.p_A - x_.total).mean(), cost_A=(x_.fee_A + x_.imp_A).mean(), gain_B=(x_.p_B - x_.total).mean(), cost_B=(x_.fee_B + x_.imp_B).mean()))
    pd.DataFrame(rows).to_csv(TAB / "liquidity.csv", index=False, encoding="utf-8-sig")
    # 封板（去掉涨跌停）：主口径 − 去掉涨跌停（组级，第 180 步 sens），基准、A、B
    rows = []
    for rr, key in ((BASE, "每日 delta｜收盘"), (A_R, "WW γ1000｜盘中"), (B_R, "WW γ1000｜收盘")):
        a = s0[(s0.variant == "去掉涨跌停") & (s0.rule == key) & (s0["sample"] == "711") & (s0.kind == "1 月起息")]
        rows.append(dict(rule=rr, cost=float(X[rr][mainm].mean() - a["mean"].iloc[0])))
    pd.DataFrame(rows).to_csv(TAB / "limitcost.csv", index=False, encoding="utf-8-sig")
    print("自查：基准分解各项相加 − 合计（全部）", allrow["gamma"] + allrow["theta"] + allrow["vega"] + allrow["resid"] + allrow["delta_net"] - allrow["fee"] - allrow["impact"] - allrow["total"])
    print("自查：A 的 gain_decomp（全部）合计", rows2 and None)
    print("共同部分（gamma + theta + vega + 残差）", round(common, 2), "；主样本合约", int(mainm.sum()))


if __name__ == "__main__":
    {"main": main, "costs": costs, "extra": extra, "tables": tables}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
