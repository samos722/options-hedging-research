"""带教的止损线（第 199、200 步）按两份每 30 分钟主报告结果表的口径算成表里的行（用户 11-17："你就把这个规则放在那表里头，跟其他的那些规则一起对比就行了"）。
规则、早期样本选出的 L 都照第 199、200 步，不重选；另加带教举的 −5%（L = 500bp，累计亏损版）。
第 204 步改登记（11-17 22:45）起：雪球的 L 从第 199 / 200 步的 2～500bp 加第 204 步的 0⁺～1bp 合起来按早期样本得分选（EXT）；call 不变。
重跑这几条规则拿到"持仓 − δ"（第 199、200 步没存），逐份损益跟第 199、200 步存下的比（断言）；
列的算法照 src/final_report30.tables（雪球）/ src/final_report30c.tables（call）：711 只 1 月起息、6 批、比"每日 delta（基准）｜收盘"，判定 1 / 2 照 final_report30.main（四组）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_stop_tab sb
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_stop_tab call
→ outputs/report_stop202/frontier_stop_{prod}.csv（同 frontier_主口径.csv 的列）、stop_pnl_{prod}.npz（逐份损益，键 = 表里的规则名，合约顺序同报告的 pnl.npz）
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import final_intraday178 as E
from . import final_report30 as R
from .p3 import OUTD

assert not E.SPREAD, "要用第 178b 步的口径：S178_SPREAD=0"
OUTR = OUTD.parents[2] / "report_stop202"                                # = outputs/report_stop202（OUTD = outputs/stocks/grid711/p3）
OUTR.mkdir(parents=True, exist_ok=True)
REP = {"sb": OUTD / "final_report30", "call": OUTD / "final_report30c"}
BASE_M = "每日 delta（基准）｜收盘"
MAIN = "711 1 月起息"
VERS = (("收盘", False), ("每 30 分钟", True))
EXT = {"sb": OUTD / "final_stop204"}                                      # 第 204 步改登记（11-17 22:45）：雪球的 L 从扩大的网格（0⁺～500bp）里按早期样本选
L0 = 1e-6                                                                 # "0⁺" = 1e-6bp，同 src/final_stop204.py


def _lab(rule):
    return rule.split("｜")[0].split()[-1][:-2]                           # "止损线 0.1bp｜收盘" → "0.1"；"0⁺"


def _num(lab):
    return L0 if lab == "0⁺" else float(lab)


def chosen(prod):
    """[(表里的规则名, 显示名, 族, 频率, 第几步, 存下的键, kind, prm, intra)]：两步各自早期样本选出的 L（两个频率）+ 累计版的 500bp。
    雪球（EXT）：第 199 / 200 步的 2～500bp 和第 204 步的 0⁺～1bp 合在一起按早期样本得分选；"第几步" = 存着那个 L 的那一步。"""
    out = []
    for step, pat, dd, fam in (("199", "止损线 {L}bp｜{v}", False, "带教的止损线"), ("200", "回撤止损 {L}bp｜{v}", True, "带教的止损线·回撤版")):
        E_ = pd.read_csv(OUTD / f"final_stop{step}" / f"early_{prod}.csv")
        E_["src"] = step
        pre = pat.split(" ")[0] + " "
        if prod in EXT:
            E2 = pd.read_csv(EXT[prod] / f"early_{prod}.csv")
            E2 = E2[E2.rule.str.startswith(pre) & ~E2.rule.isin(E_.rule)].assign(src="204")
            E_ = pd.concat([E_, E2], ignore_index=True)
        E_ = E_[E_.rule.str.startswith(pre)]
        for v, intra in VERS:
            g = E_[E_.version == v]
            if prod in EXT:
                pick = [g.loc[g.score.idxmax()]]
            else:
                pick = [r for _, r in g[g.selected.astype(bool)].iterrows()]
            assert len(pick) == 1, (step, v, len(pick))
            Ls = [(_lab(pick[0].rule), pick[0].src)]
            if step == "199" and Ls[0][0] != "500":
                Ls = Ls + [("500", "199")]
            for lab, src in Ls:
                show = f"{fam} {lab}bp"                                            # 500bp = 带教举的 −5%（方法表里写明）
                out.append((f"{show}｜{v}", show, fam, v, src, pat.format(L=lab, v=v), "stop", dict(L=_num(lab) * 1e-4, dd=dd), intra))
    return out


def run(prod):
    torch.set_num_threads(4)
    H = chosen(prod)
    res = {h[0]: dict(p=[], dev=[], fee=[], imp=[], ntr=[]) for h in H}
    for name in E.SETS[prod]["late"]:
        D = E.load(prod, name, "late")
        with torch.no_grad():
            for mid, show, fam, v, step, key, kind, prm, intra in H:
                o = E.pnl(D, kind, prm, intra=intra)
                for k_, src in (("p", "p"), ("dev", "dev"), ("fee", "c_fee"), ("imp", "c_imp"), ("ntr", "ntr")):
                    res[mid][k_].append(o[src].double().numpy() * (1e4 if k_ in ("p", "fee", "imp") else 1))
                print(prod, name, mid, flush=True)
        del D
    res = {h: {k: np.concatenate(v) for k, v in r.items()} for h, r in res.items()}
    C = pd.read_csv(REP[prod] / "contracts.csv", dtype={"window": str, "batch": str, "code": str})
    X = np.load(REP[prod] / "pnl.npz")
    b = X[BASE_M].astype(np.float64)
    chk = []
    for mid, show, fam, v, step, key, kind, prm, intra in H:
        z = np.load(OUTD / f"final_stop{step}" / f"pnl_{prod}_late.npz")
        assert (z["_grp"].astype(str) == C.grp.astype(str).values).all()
        d0 = float(np.abs(z["每日 delta｜收盘"].astype(np.float64) - b).max())
        d1 = float(np.abs(res[mid]["p"] - z[key].astype(np.float64)).max())
        chk.append(dict(rule=mid, check=f"重跑 vs 第 {step} 步存下的逐份损益（bp）", value=d1))
        chk.append(dict(rule=mid, check="第 199/200 步的每日 delta vs 报告 pnl.npz（bp）", value=d0))
        assert d0 < 0.01 and d1 < 0.01, (mid, d0, d1)
    own = C.own.values
    sel = {g: (C.grp == g).values for g in R.G4}
    mainm = sel[MAIN]
    rows = []
    sd_b = b[mainm].std()
    tb = {g: R.stats(b[s], b[s], own[s]) for g, s in sel.items()}
    for mid, show, fam, v, step, key, kind, prm, intra in H:
        r = res[mid]
        x = r["p"]
        bt = []
        for w in sorted(C[mainm].batch.unique()):
            s = mainm & (C.batch == w).values
            st = R.stats(x[s], b[s], own[s])
            bt.append(dict(window=w, gain=st["d_mean"], dcvar5=st["d_cvar5"], better=st["better"]))
        W = pd.DataFrame(bt)
        g = W.gain.values
        t4 = {gg: R.stats(x[s], b[s], own[s]) for gg, s in sel.items()}
        crit1 = all(t4[gg]["d_score"] > 1e-9 for gg in R.G4)
        crit2 = all(abs(t4[gg]["slope"]) <= abs(tb[gg]["slope"]) + 1e-9 for gg in R.G4)
        fee, imp = r["fee"][mainm].mean(), r["imp"][mainm].mean()
        rows.append(dict(rule=mid, show=show, family=fam, cat="止损线", ver=v, src=step, gain=g.mean(), lo=g.mean() - 1.96 * g.std(ddof=1) / np.sqrt(len(g)),
                         hi=g.mean() + 1.96 * g.std(ddof=1) / np.sqrt(len(g)), pos=int((g > 1e-9).sum()), n_win=len(g), worst=g.min(), best=g.max(),
                         dcvar5=W.dcvar5.mean(), dcvar5_min=W.dcvar5.min(), better=W.better.mean(), err=x[mainm].std(), err_rel=x[mainm].std() / sd_b - 1,
                         score_d=(x[mainm].mean() - 1.5 * x[mainm].std()) - (b[mainm].mean() - 1.5 * sd_b), cost=fee + imp, fee=fee, impact=imp,
                         trades=r["ntr"][mainm].mean(), nd=r["dev"][mainm].mean() * 100, pnl=x[mainm].mean(), crit1=bool(crit1), crit2=bool(crit2),
                         **{f"d_score_{gg}": t4[gg]["d_score"] for gg in R.G4}))
    F = pd.DataFrame(rows)
    # 跟第 199、200 步自己的表对一下（同一组的成本、调仓天数；判定）
    for mid, show, fam, v, step, key, kind, prm, intra in H:
        t = pd.read_csv(OUTD / f"final_stop{step}" / f"table_{prod}.csv")
        t = t[(t.rule == key) & (t.group == MAIN)].iloc[0]
        f = F[F.rule == mid].iloc[0]
        chk.append(dict(rule=mid, check="手续费 / 冲击 / 调仓天数 vs 第 199/200 步的表（差的最大值）",
                        value=max(abs(f.fee - t.fee), abs(f.impact - t.imp), abs(f.trades - t.trade_days))))
        jf = OUTD / f"final_stop{step}" / f"judge_{prod}.csv"
        if not jf.exists():                                               # 第 204 步只描述，没有判定表
            continue
        j = pd.read_csv(jf).set_index("rule")
        if key in j.index:
            chk.append(dict(rule=mid, check="判定 1 / 2 跟第 199/200 步一样（1 = 一样）", value=float(bool(j.loc[key].crit1) == f.crit1 and bool(j.loc[key].crit2) == f.crit2)))
    F.to_csv(OUTR / f"frontier_stop_{prod}.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUTR / f"stop_pnl_{prod}.npz", **{mid: res[mid]["p"].astype(np.float32) for mid in res})
    K = pd.DataFrame(chk)
    K.to_csv(OUTR / f"check_tab_{prod}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(F[["rule", "gain", "pos", "worst", "dcvar5", "err", "fee", "impact", "trades", "nd", "score_d", "crit1", "crit2"]].round(2).to_string(index=False))
    print(K.to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
