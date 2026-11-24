"""「模拟训」call 网络（_c11）在模拟行情里为什么多拿股票：在模拟验证集 call196_sim_val 上量"股价涨的路径是不是亏得多"，再看把带对称化以后标准差变不变。
研究日志"「模拟训」call 网络在模拟行情里为什么多拿股票：在模拟验证集上量一下"（11-18 20:46 登记）；描述，不是新检验。
    S122_MODEL=lv S122_CAP=1 python -m src.final_callnn_why
只 import，不改别的文件；输出 p3/final_callnn_why/。
"""
import numpy as np
import pandas as pd
import torch

from .p3 import OUTD

OUT = OUTD / "final_callnn_why"
OUT.mkdir(exist_ok=True)


class Sym(torch.nn.Module):
    """每个种子的带半宽不变、中点挪回 δ（下沿 > 上沿时半宽取 0），再对 5 个种子的持仓取平均（同 final_eval.Ensemble）。第 175b 步雪球上的做法。"""
    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.n_feat = members[0].n_feat

    def forward(self, x, prev, d):
        outs = []
        for m in self.members:
            lo = m(x, torch.full_like(prev, -10.0), d)
            hi = m(x, torch.full_like(prev, 10.0), d)
            h = torch.clamp((hi - lo) / 2, min=0.0)
            outs.append(torch.minimum(torch.maximum(prev, d - h), d + h))
        return torch.stack(outs).mean(0)


def _end_day(B):
    """合约到期那天的下标（同 final_call172.check：roll 在第 0 天以后第一次为 1 的那天；没有就取最后一个 mask 日）。模拟数据每份都补到 260 天，不能用 mask 天数。"""
    m = B["mask"].numpy() > 0
    r2 = B["roll"].numpy().copy()
    r2[:, 0] = 0
    has_end = r2.max(1) > 0
    return np.where(has_end, r2.argmax(1), m.sum(1).astype(int) - 1), has_end


def _slope(y, x):
    x0 = x - x.mean()
    return float((x0 * (y - y.mean())).sum() / (x0 ** 2).sum())


def main():
    from . import final_callnn196 as N
    from . import final_nn179 as NN
    from .final_eval import Ensemble
    torch.set_num_threads(2)
    B, meta, I = N.load_sim("val", keys=("R", "D", "H", "SP", "L"))        # 加 H（盘中的 WW 半宽），WW 每 30 分钟要用
    m = B["mask"].numpy() > 0
    S = B["S"].numpy().astype(np.float64)
    n, T = S.shape
    last = np.array([np.where(r)[0].max() for r in m])                 # 最后一个 mask 日
    ns = m.sum(1)
    print("合约", n, "；mask 天数 = 最后一个 mask 日 + 1 的占比", float((ns == last + 1).mean()), "；mask 天数分位", np.percentile(ns, [0, 50, 100]), flush=True)
    e, has_end = _end_day(B)                                             # 11-18 改：原来用 mask 天数（模拟数据都补到 260 天，多算了到期后 7 天）
    print("有到期日的合约占比", float(has_end.mean()), "；到期日分位", np.percentile(e, [0, 50, 100]), flush=True)
    R = S[np.arange(n), e] / S[:, 0] - 1
    vol0 = B["F"][:, 0, 2].numpy().astype(np.float64)
    nlim = ((B["lim"].numpy() != 0) & m).sum(1)
    mods = [N.load_model(t) for t in N.members("c11")]
    ens, sym = Ensemble(mods), Sym(mods)
    H = {"每日 delta｜收盘": ("daily", None, dict(intra=False)),
         "WW γ1000｜收盘": ("ww", None, dict(intra=False, ww_gamma=1000.0)),
         "WW γ1000｜每 30 分钟": ("ww", None, dict(ww_gamma=1000.0)),
         "_c11 集成｜收盘": ("net", ens, dict(intra=False)),
         "_c11 集成对称化｜收盘": ("net", sym, dict(intra=False)),
         "_c11 集成｜每 30 分钟": ("net", ens, {}),
         "_c11 集成对称化｜每 30 分钟": ("net", sym, {})}
    rows, P = [], {}
    with torch.no_grad():
        for k, (rule, mdl, kw) in H.items():
            o = NN.pnl_chunks(B, I, rule, mdl, **kw)
            p = o["p"].numpy().astype(np.float64) * 1e4
            cost = (o["c_fee"] + o["c_imp"]).numpy().astype(np.float64) * 1e4
            P[k], P[k + "|cost"] = p, cost
            b = _slope(p, R)
            q5 = pd.qcut(R, 5, labels=False)
            rows.append(dict(rule=k, mean=p.mean(), sd=p.std(), score=p.mean() - 1.5 * p.std(), cost=cost.mean(), dev=float(o["dev"].numpy().mean() * 100),
                             ntr=float(o["ntr"].numpy().mean()), slope=b, x_star_pct=-b / 100, slope_cost=_slope(cost, R), slope_rest=_slope(p + cost, R),
                             x_nolim=-_slope(p[nlim == 0], R[nlim == 0]) / 100, x_lim=-_slope(p[nlim > 0], R[nlim > 0]) / 100,
                             **{f"q{j + 1}": float(p[q5 == j].mean()) for j in range(5)},
                             **{f"x_vol{j + 1}": -_slope(p[v_], R[v_]) / 100 for j, v_ in enumerate([vol0 <= np.quantile(vol0, 1 / 3), (vol0 > np.quantile(vol0, 1 / 3)) & (vol0 <= np.quantile(vol0, 2 / 3)), vol0 > np.quantile(vol0, 2 / 3)])}))
            print(k, {c: round(v, 3) if isinstance(v, float) else v for c, v in rows[-1].items()}, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "why_sim_val.csv", index=False, encoding="utf-8-sig")
    info = dict(n=n, n_nolim=int((nlim == 0).sum()), R_q=[float(x) for x in np.percentile(R, [10, 25, 50, 75, 90])],
                R_quintile_mean=[float(R[pd.qcut(R, 5, labels=False) == j].mean()) for j in range(5)], vol0_terciles=[float(np.quantile(vol0, q)) for q in (1 / 3, 2 / 3)])
    pd.Series(info).to_json(OUT / "why_info.json", force_ascii=False, indent=1)
    np.savez_compressed(OUT / "why_pnl.npz", R=R, nlim=nlim, vol0=vol0, **{k: v.astype(np.float32) for k, v in P.items()})
    print(info)
    print(D.round(3).to_string())


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


def parts():
    """11-18 用户不信"手续费造成多拿 1%"：把每日 δ｜收盘的盈亏拆成 ① 没记的期权费利息（引擎给股票仓位付 r 的资金成本，但收进来的期权费不记利息，
    每天少 r × 前一天的期权价值；docs/带宽与greeks_研究记录.md 10-31 那节）② 手续费 ③ 冲击 ④ 其余，各自对整段涨跌 R 回归。→ why_parts.csv"""
    from . import config as C
    from . import final_callnn196 as N
    from . import final_core as FC
    from . import final_nn179 as NN
    from .pricing import bs_call_greeks
    torch.set_num_threads(2)
    B, meta, I = N.load_sim("val", keys=("R", "D", "H", "SP", "L"))
    m = B["mask"].numpy() > 0
    S = B["S"].numpy().astype(np.float64)
    n, T = S.shape
    e, has_end = _end_day(B)
    R = S[np.arange(n), e] / S[:, 0] - 1
    opt = B["opt"].numpy().astype(np.float64)
    v0 = np.asarray(bs_call_greeks(S[:, 0] / S[:, 0], C.CALL_T, B["F"][:, 0, 2].numpy().astype(np.float64))[0], float)
    V = v0[:, None] - np.cumsum(np.where(np.arange(T)[None, :] >= 1, opt, 0.0), 1)        # opt = −(V_t − V_{t−1})（卖出），所以 V_t = V_{t−1} − opt_t
    live = (np.arange(T)[None, :] >= 1) & (np.arange(T)[None, :] <= e[:, None]) & m          # 第 1 天到到期那天
    mi = (C.R * FC.DT * V[:, :-1] * live[:, 1:]).sum(1) * 1e4                                 # 没记的期权费利息（bp，正数 = 少记的）
    chk = dict(V_end_vs_payoff=float(np.abs(V[np.arange(n), e] - np.maximum(S[np.arange(n), e] / S[:, 0] - C.CALL_K, 0.0)).max()), v0_mean=float(v0.mean()))
    with torch.no_grad():
        o = NN.pnl_chunks(B, I, "daily", None, intra=False)
    p = o["p"].numpy().astype(np.float64) * 1e4
    fee, imp = o["c_fee"].numpy().astype(np.float64) * 1e4, o["c_imp"].numpy().astype(np.float64) * 1e4
    rest = p + fee + imp + mi                                                                 # 记上利息、不算成本以后的盈亏
    rows = []
    for k, y in (("总盈亏", p), ("① 没记的期权费利息（−）", -mi), ("② 手续费（−）", -fee), ("③ 冲击（−）", -imp), ("④ 其余（记上利息、不算成本）", rest)):
        b = _slope(y, R)
        q5 = pd.qcut(R, 5, labels=False)
        rows.append(dict(part=k, mean=y.mean(), slope=b, x_star_pct=-b / 100, **{f"q{j + 1}": float(y[q5 == j].mean()) for j in range(5)}))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "why_parts.csv", index=False, encoding="utf-8-sig")
    print(chk)
    print(D.round(2).to_string(index=False))
    print("各块斜率加起来 vs 总斜率", float(D.slope.iloc[1:].sum()), float(D.slope.iloc[0]))


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "parts":
    parts()


def credit():
    """11-18 用户："你真觉得就是这个利息是导致这个结果的原因吗？"——不重训的反事实：每份合约补上没记的期权费利息（同一份合约所有做法补的一样），
    再比 _c11 原样和对称化（why_pnl.npz 里存的逐份损益）。利息是主因 → 补上以后对称化的标准差不再更大（多拿没用了，甚至多抵）。→ why_credit.csv"""
    from . import config as C
    from . import final_core as FC
    from .pricing import bs_call_greeks
    B, _ = FC.load("call196_sim_val")
    m = B["mask"].numpy() > 0
    S = B["S"].numpy().astype(np.float64)
    n, T = S.shape
    e, _ = _end_day(B)
    R = S[np.arange(n), e] / S[:, 0] - 1
    opt = B["opt"].numpy().astype(np.float64)
    v0 = np.asarray(bs_call_greeks(np.ones(n), C.CALL_T, B["F"][:, 0, 2].numpy().astype(np.float64))[0], float)
    V = v0[:, None] - np.cumsum(np.where(np.arange(T)[None, :] >= 1, opt, 0.0), 1)
    live = (np.arange(T)[None, :] >= 1) & (np.arange(T)[None, :] <= e[:, None]) & m
    mi = (C.R * FC.DT * V[:, :-1] * live[:, 1:]).sum(1) * 1e4
    z = np.load(OUT / "why_pnl.npz")
    assert np.allclose(z["R"], R)                                          # 同一批合约、同一个 R（main 已按到期日改过）
    rows = []
    for k in ("每日 delta｜收盘", "WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "_c11 集成｜收盘", "_c11 集成对称化｜收盘", "_c11 集成｜每 30 分钟", "_c11 集成对称化｜每 30 分钟"):
        for lab, add in (("原口径", 0.0), ("补上利息", mi)):
            p = z[k].astype(np.float64) + add
            b = _slope(p, R)
            rows.append(dict(rule=k, book=lab, mean=p.mean(), sd=p.std(), score=p.mean() - 1.5 * p.std(), slope=b, x_star_pct=-b / 100))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "why_credit.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("补上的利息：平均", round(float(mi.mean()), 2), "bp")
    print(D.round(2).to_string(index=False))
    for f in ("收盘", "每 30 分钟"):
        for lab in ("原口径", "补上利息"):
            a = D[(D.rule == f"_c11 集成｜{f}") & (D.book == lab)].iloc[0]
            s = D[(D.rule == f"_c11 集成对称化｜{f}") & (D.book == lab)].iloc[0]
            print(f, lab, "对称化 − 原样：标准差", round(s.sd - a.sd, 2), "得分", round(s.score - a.score, 2), "均值", round(s["mean"] - a["mean"], 2))


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "credit":
    credit()
