"""第 212 步（诊断，只描述）：一天不调仓能攒出多大的偏离盈亏 A——call 和雪球比，看同一个 bp 的触发线有多"紧"。

A 的记账照 final_intraday178.pnl 的 kind "stop"（第 199 步）：前一天收盘持仓 q = δ_{t−1}，当天开盘 + 7 根 30 分钟线 + 收盘，
每个检查点 A += (q − 上一个检查点的 δ) × (这个检查点的股价 − 上一个检查点的股价)。持仓和 δ 都按引擎 clamp 到 ±DELTA_CAP。

运行：S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_ascale212 run
"""
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import final_intraday178 as E
from . import final_intraday176 as FI
from .final_stop_tab import REP
from .p3 import OUTD

OUT = OUTD / "final_ascale212"
OUT.mkdir(parents=True, exist_ok=True)
CAP = C.DELTA_CAP


def day_A(D):
    """返回逐合约日的 A（占名义本金）、头寸、gamma 量级，和合法的标记。形状 [N, T]。"""
    B, I = D["B"], D["I"]
    S = B["S"].numpy().astype(np.float64)
    d = np.clip(B["delta"].numpy().astype(np.float64), -CAP, CAP)
    m = B["mask"].numpy() > 0
    roll = B["roll"].numpy() > 0
    R = I["R"].numpy().astype(np.float64)
    Dk = np.clip(I["D"].numpy().astype(np.float64), -CAP, CAP)
    have = I["have"].numpy().astype(bool)
    N, T = S.shape
    A = np.zeros((N, T))
    for t in range(1, T):
        q = d[:, t - 1]
        tref, sref = d[:, t - 1].copy(), S[:, t - 1].copy()
        a = np.zeros(N)
        for k in range(FI.NK):
            sk = S[:, t] * R[:, t, k]
            a += (q - tref) * (sk - sref)
            tref, sref = Dk[:, t, k], sk
        a += (q - tref) * (S[:, t] - sref)
        A[:, t] = a
    ok = np.zeros((N, T), bool)
    ok[:, 1:] = m[:, 1:] & m[:, :-1] & have[:, 1:] & ~roll[:, 1:]
    pos = np.abs(d * S)                                                   # 头寸占名义本金
    r = np.zeros((N, T))
    r[:, 1:] = np.log(np.where(ok[:, 1:], S[:, 1:] / S[:, :-1], 1.0))
    dpos = np.zeros((N, T))
    dpos[:, 1:] = np.abs(d[:, 1:] - d[:, :-1]) * S[:, 1:]                 # 要调的股数 × 股价（只算 δ 变的部分，不算股价变带来的头寸变化）
    return A, pos, r, dpos, ok, m


def run():
    rows, chk = [], []
    for prod in ("call", "sb"):
        Cn = pd.read_csv(REP[prod] / "contracts.csv", dtype={"window": str, "batch": str, "code": str})
        As, Ps, Rs, DPs, OKs, Ms = [], [], [], [], [], []
        for name in E.SETS[prod]["late"]:
            D = E.load(prod, name, "late")
            A, pos, r, dpos, ok, m = day_A(D)
            As.append(A); Ps.append(pos); Rs.append(r); DPs.append(dpos); OKs.append(ok); Ms.append(m)
            del D
        T = max(a.shape[1] for a in As)
        pad = lambda L, v: np.concatenate([np.pad(x, ((0, 0), (0, T - x.shape[1])), constant_values=v) for x in L])
        A, pos, r, dpos, ok, m = pad(As, 0.0), pad(Ps, 0.0), pad(Rs, 0.0), pad(DPs, 0.0), pad(OKs, False), pad(Ms, False)
        assert len(A) == len(Cn), (prod, len(A), len(Cn))
        A = A * 1e4                                                       # bp / 份
        chk.append(dict(prod=prod, n=len(A), ok_share=ok.sum() / max((m[:, 1:] & m[:, :-1]).sum(), 1),
                        pos_med=float(np.median(pos[m])), pos_p99=float(np.quantile(pos[m], 0.99)), pos_max=float(pos[m].max())))
        for g in ("711 1 月起息", "711 只三组合起来"):
            sel = (Cn.grp == g).values if g != "711 只三组合起来" else Cn.grp.isin(["711 1 月起息", "711 7 月起息", "711 其余月份"]).values
            o = ok & sel[:, None]
            a = A[o]
            big = (np.abs(r) >= 0.005) & o
            gam = dpos[big] / np.abs(r[big]) * 0.01 * 1e4                 # 股价动 1%，头寸变多少（bp 名义本金）
            row = dict(prod=prod, group=g, n_contract=int(sel.sum()), n_day=int(o.sum()),
                       absA_med=np.median(np.abs(a)), absA_mean=np.abs(a).mean(),
                       absA_p75=np.quantile(np.abs(a), 0.75), absA_p90=np.quantile(np.abs(a), 0.90), absA_p95=np.quantile(np.abs(a), 0.95),
                       pos_med=float(np.median(pos[o])), gamma1pct_med=float(np.median(gam)))
            for X in (2, 5, 10):
                row[f"ge+{X}"] = float((a >= X).mean())
                row[f"le-{X}"] = float((a <= -X).mean())
            row["pos_A_mean"] = float(a[a > 0].mean())
            row["neg_A_mean"] = float(a[a < 0].mean())
            rows.append(row)
    R_ = pd.DataFrame(rows)
    R_.to_csv(OUT / "scale.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chk).to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(chk).round(4).to_string(index=False))
    print(R_.round(3).T.to_string())
    # 第 3 条：已有表里的实际触发频率（每 30 分钟，有盘中成交的天数 ÷ 每日对冲的调仓天数）
    P = OUTD
    tc = pd.read_csv(P / "final_stop199" / "table_call.csv")
    ts = pd.read_csv(P / "final_tpsl206" / "table_sb.csv")
    fr = []
    for g in ("711 1 月起息", "711 只三组合起来"):
        bc = float(tc[(tc.group == g) & (tc.rule == "每日 delta｜收盘")].trade_days.iloc[0])
        bs = float(ts[(ts.group == g) & (ts.rule == "每日 delta｜收盘")].trade_days.iloc[0])
        for L in (2, 5, 10):
            x = tc[(tc.group == g) & (tc.rule == f"止损线 {L}bp｜每 30 分钟")].iloc[0]
            fr.append(dict(prod="call", group=g, rule=f"止损 {L}bp", intra_share=x.intra_days / bc, trade_share=x.trade_days / bc, base_days=bc))
        for U, L in ((2, "不设"), (5, "不设"), (10, "不设"), (2, "2"), (5, "5"), (10, "10")):
            Ls = L if L == "不设" else f"{L}bp"
            x = ts[(ts.group == g) & (ts.rule == f"止盈 {U}bp 止损 {Ls}｜每 30 分钟")].iloc[0]
            fr.append(dict(prod="sb", group=g, rule=f"止盈 {U}bp 止损 {Ls}", intra_share=x.intra_days / bs, trade_share=x.trade_days / bs, base_days=bs))
    F = pd.DataFrame(fr)
    F.to_csv(OUT / "freq.csv", index=False, encoding="utf-8-sig")
    print(F.round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
