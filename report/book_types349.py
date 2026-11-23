# -*- coding: utf-8 -*-
"""第 349 步（描述，研究日志"第 349 步登记"）：各类账的候选规则四段汇总、按第 348 步登记的选法给推荐规则、推荐规则按起息年份拆开、尾部拆解。
只读已有结果：随机 100 / 50 只 = 第 305（G h₀×0.25）/ 308（0.05 带）/ 311 / 317 / 328 步（前 200 本）；分散化、单一行业 = 另一个会话第 320 / 322 步（每月 500 本，错开日子第 0 组）；规模、波动四组 = 第 348 步。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/book_types349.py
输出 outputs/report_etf236/types349_*.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import final_book311 as F311  # noqa: E402
from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = ("h1617", "early", "late", "h1315")
RULES = ("final", "E20", "G025", "band", "N5", "N7")
RNAME = {"final": "最后的规则", "E20": "G h₀×0.5 + 每 20 天 + 末日 0.075", "G025": "单独的 G h₀×0.25", "band": "只在末日查 0.05 带",
         "N5": "每 5 天 + 末日 0.05", "N7": "每 7 天 + 末日 0.05"}
K320 = {"final": "final", "E20": "GE20", "G025": "G0.25", "band": "band"}
DES = {"div": 0, "ind_other": 1, "ind_mat": 2, "ind_elec": 3, "ind_equip": 4, "ind_cons": 5}
TYPES = {"r100": "随机 100 只", "r50": "随机 50 只", "div": "分散化：6 类行业各 10 只", "ind_elec": "单一行业：电子信息 50 只",
         "ind_equip": "单一行业：装备制造 50 只", "ind_mat": "单一行业：材料化工 50 只", "ind_cons": "单一行业：消费 50 只",
         "ind_other": "单一行业：其他 50 只", "small": "小盘 100 只", "large": "大盘 100 只", "lowvol": "低波动 100 只", "highvol": "高波动 100 只"}
SEED_BOOT = 3080


def load(typ, rule, part):
    """返回 (V, Vx, Tr, wins)，V：起息月 × 本；没有就 None。"""
    if typ in ("r100", "r50"):
        nb = 100 if typ == "r100" else 50
        if rule == "final":
            z = np.load(F317.OUT / f"book_{part}_{nb}_b0.npz"); return z["V"], z["Vx"], z["Tr"], [str(x) for x in z["wins"]]
        if rule in ("N5", "N7"):
            z = np.load(OUTD / "final_book328" / f"{part}_{nb}_{rule}_H0.05_k0.npz"); return z["V"], z["Vx"], z["Tr"], [str(x) for x in z["wins"]]
        bk, wins = F311._books(part, nb)
        key = {"E20": "G×0.5 + E20 + 0.075", "G025": "G×0.25（对照）", "band": "最后交易日 0.05 带（对照）"}[rule]
        _, V, Vx, Tr = bk[key]
        return V, Vx, Tr, wins
    if typ in DES:
        di = DES[typ]
        f = OUTD / "final_book322" / f"{part}_{di}_{rule}_H0.05.npz" if rule in ("N5", "N7") else OUTD / "final_book320" / f"{part}_{di}_{K320[rule]}.npz"
        if not f.exists():
            return None
        z = np.load(f); return z["V"], z["Vx"], z["Tr"], [str(x) for x in z["wins"]]
    f = OUTD / "final_book348" / f"book_{part}_{typ}_{rule}.npz"
    if not f.exists():
        return None
    z = np.load(f); return z["V"], z["Vx"], z["Tr"], [str(x) for x in z["wins"]]


def _ok(a, b):
    return (a.mean() >= 0) and (F315._cvar(a) >= -b)


def boot(V, b):
    rb = np.random.default_rng(SEED_BOOT)
    return float(np.mean([_ok(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel(), b) for _ in range(1000)]))


def _other_stable():
    """另一个会话的"稳"（6 组错开日子都过 + 两段按起息月重抽 ≥ 90%）和 6 组里最差的尾部，键 (类型, 规则)。"""
    out = {}
    S = pd.read_csv(OUTD / "final_book324" / "summary324.csv")
    dmap = {"6 类各 10": "div", "只有电子信息 50": "ind_elec", "只有装备制造 50": "ind_equip"}
    rmap = {"每 5 天 + 末日 0.05": "N5", "每 7 天 + 末日 0.05": "N7", "G h₀×0.5 + 每 20 天 + 末日 0.075": "E20", "最后的规则（第 317 步）": "final"}
    for r in S.itertuples():
        if r.design in dmap and r.rule in rmap:
            out[(dmap[r.design], rmap[r.rule])] = dict(stable=bool(r.stable), cvmin_late=r.cvar_min_late, cvxmin_late=r.cvarx_min_late,
                                                         cvmin_h1315=r.cvar_min_h1315, cvxmin_h1315=r.cvarx_min_h1315, src="324",
                                                         boot_late=r.p_batch_late, boot_h1315=r.p_batch_h1315)
    S = pd.read_csv(OUTD / "final_book328" / "summary328.csv")
    for r in S.itertuples():
        out[({100: "r100", 50: "r50"}[r.nb], {"每 5 天 + 末日 0.05": "N5", "每 7 天 + 末日 0.05": "N7"}[r.rule])] = dict(
            stable=bool(r.stable), cvmin_late=r.cvar_min_late, cvxmin_late=r.cvarx_min_late, cvmin_h1315=r.cvar_min_h1315, cvxmin_h1315=r.cvarx_min_h1315, src="328",
            boot_late=r.p_batch_late, boot_h1315=r.p_batch_h1315)
    return out


def table():
    B = F315._budgets()
    cv = F315._cvar
    OS = _other_stable()
    rows = []
    for typ in TYPES:
        for rule in RULES:
            r = dict(type=typ, rule=rule)
            have = 0
            ok = True
            for part in PARTS:
                d = load(typ, rule, part)
                if d is None:
                    continue
                have += 1
                V, Vx, Tr, wins = d
                v, vx = V.ravel(), Vx.ravel()
                r.update({f"{part}_mean": v.mean(), f"{part}_mx": vx.mean(), f"{part}_cv": cv(v), f"{part}_cvx": cv(vx), f"{part}_tr": Tr.mean(),
                          f"{part}_sd": v.std(), f"{part}_nbk": V.shape[1]})
                ok &= _ok(v, B[part]) and (part == "h1617" or _ok(vx, B[part]))
                if part in ("late", "h1315"):
                    r[f"{part}_boot"] = boot(V, B[part])
            if have < 4:
                continue
            r["pass4"] = bool(ok)
            o = OS.get((typ, rule))
            # 另一个会话还判过（N5 / N7 全部、设计账上的 G 规则只判了装备制造）的照它；其余照第 348 步登记
            if o is not None:
                r["stable"] = o["stable"]; r["src"] = o["src"]; r["late_boot"] = o["boot_late"]; r["h1315_boot"] = o["boot_h1315"]
                mins = {p: (min(r[f"{p}_cv"], o[f"cvmin_{p}"]), min(r[f"{p}_cvx"], o[f"cvxmin_{p}"])) for p in ("late", "h1315")}
            elif typ in DES and rule in ("N5", "N7"):
                r["stable"] = False if not ok else None; r["src"] = "322"        # 单一行业其余三类 N5 / N7：第 322 步四段就不过
                mins = {p: (r[f"{p}_cv"], r[f"{p}_cvx"]) for p in ("late", "h1315")}
            else:
                r["stable"] = bool(ok and r["late_boot"] >= 0.9 and r["h1315_boot"] >= 0.9); r["src"] = "349"      # 20:33 补充：两段重抽都要 ≥ 90%
                mins = {p: (r[f"{p}_cv"], r[f"{p}_cvx"]) for p in ("late", "h1315")}
            r["margin20"] = all(min(mins[p]) >= -0.8 * B[p] for p in ("late", "h1315"))
            r["obj"] = r["h1617_mean"] + r["early_mx"]
            r["tr"] = np.mean([r[f"{p}_tr"] for p in PARTS])
            # 离稳过差多少：各项判定里最差的一项（bp，负 = 差）
            gaps = []
            for p in PARTS:
                gaps += [r[f"{p}_mean"], r[f"{p}_cv"] + B[p]]
                if p != "h1617":
                    gaps += [r[f"{p}_mx"], r[f"{p}_cvx"] + B[p]]
            r["worst_gap"] = min(gaps)
            rows.append(r)
    S = pd.DataFrame(rows)
    picks = []
    for typ in TYPES:
        T = S[S.type == typ]
        if not len(T):
            continue
        st = T[T.stable == True]  # noqa: E712
        st2 = st[st.margin20]
        P = st2 if len(st2) else st
        if len(P):
            pk = P.sort_values("obj", ascending=False).rule.iloc[0]
            picks.append(dict(type=typ, pick=pk, with_margin=bool(len(st2)), closest=None))
        else:
            # 照 20:33 登记的字面依次比：四段是不是都过 → 两段重抽较低的那个 → 差得最多的一项（20:33 之后不久曾改成"四段不全过的只比差得最多的一项"，
            # 是看了结果之后改的，独立核对指出跟登记不一致，21:06 改回登记的写法；只影响"其他"那一类列哪条最接近）
            T = T.assign(minboot=T[["late_boot", "h1315_boot"]].min(axis=1))
            cl = T.sort_values(["pass4", "minboot", "worst_gap"], ascending=False).rule.iloc[0]
            picks.append(dict(type=typ, pick="daily", with_margin=False, closest=cl))
    return S, pd.DataFrame(picks), B


def by_year(typ, rule, B):
    rows = []
    for part in PARTS:
        V, Vx, Tr, wins = load(typ, rule, part)
        yr = np.array([F315._year(w) for w in wins])
        for y in np.unique(yr):
            m = yr == y
            v, vx = V[m].ravel(), Vx[m].ravel()
            rows.append(dict(part=part, year=int(y), nbatch=int(m.sum()), mean=v.mean(), cv=F315._cvar(v), mx=vx.mean(), cvx=F315._cvar(vx),
                             below=float((v < -B[part]).mean()), neg=float((v < 0).mean()), tr=Tr[m].mean(), worst_batch=V[m].mean(1).min(), budget=B[part]))
    return pd.DataFrame(rows)


def _wl(w):
    """起息月标签：'2021' = 2021 年 1 月起息，'last1y' = 2025-10-30 起息（config.LAST_1Y）。"""
    return "2025-10-30" if w == "last1y" else (f"{w}-01" if len(w) == 4 else w)


def tail(typ, rule, B):
    rows = []
    for part in PARTS:
        V, Vx, Tr, wins = load(typ, rule, part)
        for key, X in (("含大行情", V), ("去掉大行情", Vx)):
            if part == "h1617" and key == "去掉大行情":
                continue
            nbat, nbk = X.shape
            g = np.repeat(np.arange(nbat), nbk)
            b = X.ravel()
            q = np.quantile(b, 0.05)
            worst = b <= q
            bm = X.mean(1)
            gap = b.mean() - b[worst].mean()
            share = (b.mean() - bm[g[worst]].mean()) / gap
            cnt = np.bincount(g[worst], minlength=nbat)
            top = np.argsort(cnt)[::-1][:3]
            q1 = np.quantile(b, 0.01)
            rows.append(dict(part=part, kind=key, cv=b[worst].mean(), cv1=b[b <= q1].mean(), minbook=b.min(), neg=float((b < 0).mean()), mean=b.mean(), gap=gap, batch_share=share,
                             n_months=int((cnt > 0).sum()), nbat=nbat, top3_share=cnt[top].sum() / cnt.sum(),
                             top3=" / ".join(f"{_wl(wins[i])}（{cnt[i] / cnt.sum():.0%}，批平均 {bm[i]:.0f}）" for i in top),
                             worst_batch=_wl(wins[int(np.argmin(bm))]), worst_batch_mean=bm.min(), neg_batches=float((bm < 0).mean())))
    return pd.DataFrame(rows)


def main():
    S, PK, B = table()
    S.to_csv(OUT / "types349_table.csv", index=False, encoding="utf-8-sig")
    PK.to_csv(OUT / "types349_picks.csv", index=False, encoding="utf-8-sig")
    Y, T = [], []
    for r in PK.itertuples():
        rule = r.pick if r.pick != "daily" else r.closest
        y = by_year(r.type, rule, B); y.insert(0, "rule", rule); y.insert(0, "type", r.type); Y.append(y)
        t = tail(r.type, rule, B); t.insert(0, "rule", rule); t.insert(0, "type", r.type); T.append(t)
    pd.concat(Y).to_csv(OUT / "types349_byyear.csv", index=False, encoding="utf-8-sig")
    pd.concat(T).to_csv(OUT / "types349_tail.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 300)
    cols = ["type", "rule"] + [f"{p}_{k}" for p in PARTS for k in ("mean", "cv", "cvx")] + ["late_boot", "h1315_boot", "tr", "pass4", "stable", "src", "margin20", "obj", "worst_gap"]
    print(S[[c for c in cols if c in S]].round(1).to_string(index=False))
    print(PK.to_string(index=False))




def group_profile():
    """第 349 步补充（描述）：规模、波动四组里合约的行业构成、起息时日波动和成交额的中位数（每段所有起息月的组内合约，不是账）。"""
    import pandas as pd
    from src import final_book299 as B9
    from src import final_book316 as F316
    from src import final_book320 as F320
    from src import final_book348 as F348
    from src import final_etf236 as X
    rows = []
    for part in PARTS:
        A, Z, w, wins, _ = B9._inputs(part)
        if part == "h1315":
            codes = pd.read_csv(F316.F314.OUT / "feats_h1315.csv", dtype={"code": str}).code.values
        else:
            meta = X.load(part)[0]
            assert (A["window"].astype(str) == meta.window.astype(str).values).all()
            codes = meta.code.astype(str).values
        ind = F320._industry_codes(codes)
        for g in F348.GROUPS:
            IDX = F348.books_idx(A, w, wins, g)
            ids = np.unique(np.concatenate([np.unique(v) for v in IDX.values()]))
            r = dict(part=part, group=g, n=len(ids), sd_med=np.median(A["sd"][ids, 0]), adv_med=np.median(A["adv"][ids, 0]))
            for s in ("电子信息", "装备制造", "医药", "材料化工", "消费", "其他"):
                r[s] = float((ind[ids] == s).mean())
            rows.append(r)
        r = dict(part=part, group="all", n=len(ind), sd_med=np.median(A["sd"][:, 0]), adv_med=np.median(A["adv"][:, 0]))
        for s in ("电子信息", "装备制造", "医药", "材料化工", "消费", "其他"):
            r[s] = float((ind == s).mean())
        rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "types349_groups.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    {"main": main, "groups": group_profile}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
