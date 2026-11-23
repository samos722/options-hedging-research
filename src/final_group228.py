"""第 228 步：call 按组找规律（第三次重排的 B，研究日志"第 228 步登记"）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_group228 feat     # 起息时就知道的特征 → features.csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_group228 main     # 选、检验、同号、敏感性 → select / cand / test / sign / sens .csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_group228 placebo  # 随机分组 200 次 → placebo.csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_group228 roll     # 按起息年滚动 → roll.csv
特征都只用起息日以前的数据：行业 6 类（第 8、186 步的归并）、板块、起息前 20 天流通市值和成交额（同第 186 步）、
起息前 60 天的波动率、起息前 250 天的方差比 VR(10)（Lo–MacKinlay 1988）、起息前 250 天收盘涨跌停的天数占比。
"""
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_obj217 as O

OUT = O.OUTD / "final_group228"


def _key(mm):
    return mm["sample"].astype(str) + "|" + mm["kind"].astype(str) + "|" + mm["code"].astype(str) + "|" + mm["window"].astype(str)


def vr(r, q):
    """Lo–MacKinlay 1988 的方差比（重叠的 q 期和，无偏版本）。r = 日对数收益。"""
    r = np.asarray(r, float)
    n = len(r)
    mu = r.mean()
    s1 = ((r - mu) ** 2).sum() / (n - 1)
    cs = np.concatenate([[0.0], np.cumsum(r)])
    rq = cs[q:] - cs[:-q]
    m = q * (n - q + 1) * (1 - q / n)
    sq = ((rq - q * mu) ** 2).sum() / m
    return sq / s1                                                         # σ̂²_c(q) 的分母 m 里已经含 q，是"每期"的方差，不再除 q


def feat(parts=("early", "late"), fname="features.csv"):
    from . import final_callb180 as CB
    from . import final_split186 as S186
    from . import limits as LIM
    from .p3_segments import sector
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    issue = {}
    for n in ("real", "fresh"):
        z, m = CB.load(n)
        issue.update(dict(zip(_key(m), z["date"][:, 0].astype(int))))
    rows = []
    for part in parts:
        if part == "h1617":                                              # 第 229 步：这一段没有 LASSO 带的逐份损益
            O.LASSO = None
        ml = O.load_all(part)[0]
        ml = ml[ml["sample"].astype(str) == "711"].reset_index(drop=True)
        ml["key"] = _key(ml)
        ml["part"] = part
        rows.append(ml[["key", "part", "sample", "kind", "code", "window"]])
    L = pd.concat(rows, ignore_index=True)
    assert L.key.is_unique
    L["issue"] = L.key.map(issue)
    miss = L.issue.isna()
    if miss.any():                                                       # 第 229 步：2016–2017 起息不在第 180 步的 greeks 里；起息日 = 该月第一个交易日（p3_step64._issue）
        assert set(L.part[miss]) == {"h1617"}, set(L.part[miss])
        for code, g in L[miss].groupby("code"):
            dd = pd.to_datetime(pd.read_csv(C.DATA_DIR / "stocks" / f"{code}.csv", usecols=["date"]).date)
            first = pd.Series(dd.dt.strftime("%Y%m%d").astype(int).values, index=dd.dt.strftime("%Y-%m").values)
            first = first[~first.index.duplicated()]
            L.loc[g.index, "issue"] = first.reindex(g.window.astype(str).values).values
    assert L.issue.notna().all()
    L["issue"] = L.issue.astype(int)
    L["month"] = L.issue // 100
    csrc, info = S186._csrc_map()
    L["行业 6 类"] = L.code.map(lambda c: sector(info.industry.get(c, "")))
    L["板块"] = np.where(L.code.str.startswith("30"), "创业板", "主板")
    cols = {k: np.full(len(L), np.nan) for k in ("fcap", "adv20", "vol60", "vr10", "vr5", "lim250")}
    for code, g in L.groupby("code"):
        d = pd.read_csv(C.DATA_DIR / "stocks" / f"{code}.csv")
        dt = pd.to_datetime(d.date).dt.strftime("%Y%m%d").astype(int).values
        v = (d.turnover.values > 0) & (d.amount.values > 0)                     # 换手率单位同第 186 步的判断
        raw = np.where(v, d.amount.values / np.where(v, d.turnover.values, 1.0), np.nan)
        ratio = np.nanmean(raw[v][-20:]) / float(info.float_mktcap.get(code, np.nan))
        div = 1.0 if 0.1 < ratio < 10 else (0.01 if 0.001 < ratio < 0.1 else np.nan)
        cap = raw / div
        amt = d.amount.values.astype(float)
        lr = np.diff(np.log(d.close.values.astype(float)), prepend=np.nan)
        ld = LIM.limit_dir(code)
        lser = None if ld is None else pd.Series(ld.values, index=pd.to_datetime(ld.index).strftime("%Y%m%d").astype(int))
        for i, r in g.iterrows():
            p = int(np.searchsorted(dt, r.issue))
            assert p < len(dt) and dt[p] == r.issue, (code, r.issue)
            lo = max(p - 20, 0)
            c = cap[lo:p]
            if np.isfinite(c).sum() >= 5:
                cols["fcap"][i] = np.nanmean(c)
            if p - lo >= 5:
                cols["adv20"][i] = amt[lo:p].mean()
            x60 = lr[max(p - 59, 1): p + 1]                                     # 起息日收盘及以前 60 个日收益
            x60 = x60[np.isfinite(x60)]
            if len(x60) >= 40:
                cols["vol60"][i] = x60.std(ddof=1) * np.sqrt(C.DAYS)
            x = lr[max(p - 249, 1): p + 1]
            x = x[np.isfinite(x)]
            if len(x) >= 200:
                cols["vr10"][i] = vr(x, 10)
                cols["vr5"][i] = vr(x, 5)
            if lser is not None and p >= 200:
                past = dt[max(p - 250, 0): p]
                cols["lim250"][i] = float((lser.reindex(past).fillna(0).values != 0).mean())
    for k, v_ in cols.items():
        L[k] = v_
    for k, lab in (("fcap", "市值"), ("adv20", "流动性"), ("vol60", "波动率"), ("vr10", "方差比"), ("lim250", "涨跌停天数")):
        ok = L[k].notna()
        L[lab] = ""
        L.loc[ok, lab] = L[ok].groupby("month")[k].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=["低", "中", "高"]).astype(str))
    L.to_csv(OUT / fname, index=False, encoding="utf-8-sig")
    if "late" not in parts:
        print(L.groupby("part")[["fcap", "adv20", "vol60", "vr10", "vr5", "lim250"]].describe().T.round(3).to_string())
        print(L.groupby("part")[["fcap", "vol60", "vr10", "lim250"]].apply(lambda g: g.isna().mean()).round(4).to_string())
        return
    # 自查：2021 年以后跟第 186 步 labels.csv 的行业、板块、市值、成交额一致
    lab186 = pd.read_csv(O.OUTD / "final_split186" / "labels.csv", dtype={"code": str, "window": str, "sample": str})
    lab186["key"] = _key(lab186)
    a = L[L.part == "late"].set_index("key")
    b = lab186.set_index("key").reindex(a.index)
    chk = dict(n=len(a), ind=float((a["行业 6 类"] == b["行业 6 类"]).mean()), board=float((a["板块"] == b["板块"]).mean()),
               issue=float((a.issue == b.issue).mean()), fcap=float(np.nanmax(np.abs(a.fcap / b.fcap - 1))), adv=float(np.nanmax(np.abs(a.adv20 / b.adv20 - 1))))
    print(chk)
    assert chk["ind"] == 1 and chk["board"] == 1 and chk["issue"] == 1 and chk["fcap"] < 1e-9 and chk["adv"] < 1e-9
    print(L.groupby("part")[["fcap", "adv20", "vol60", "vr10", "vr5", "lim250"]].describe().T.round(3).to_string())
    print(L.groupby("part")[["fcap", "vol60", "vr10", "lim250"]].apply(lambda g: g.isna().mean()).round(4).to_string())
    print(f"{time.time() - t0:.0f}s")


# ─────────────────────────── 选、检验 ───────────────────────────
DAILY = "每日对冲"
CAND = ([DAILY] + [f"每 {n} 天（随机相位）｜收盘" for n in O.NS]
        + ["WW γ1000｜收盘", "LMKW η1000｜收盘", "delta 容忍带 H0.075｜收盘", "股价容忍带 h0.02｜收盘", "WW γ1000｜盘中", "LMKW η1000｜盘中"])
DIMS = ["行业 6 类", "板块", "市值", "流动性", "波动率", "方差比", "涨跌停天数"]
N_BOOK, DRAWS, THR = 30, 500, 0.90


def data():
    """两段的 d 矩阵（份 × 候选，bp）、批次（起息月）、起息年、特征；只留 711 只。"""
    from . import final_book227 as B7
    F = pd.read_csv(OUT / "features.csv", dtype={"code": str, "window": str, "sample": str}).set_index("key")
    out = {}
    for part in ("early", "late"):
        meta, d, dv, cost, dev_b = B7.load(part)
        X = np.column_stack([np.zeros(len(meta))] + [d[h] for h in CAND[1:]])
        k = _key(meta)
        f = F.reindex(k.values)
        assert f.part.notna().all() and (f.part == part).all()
        out[part] = dict(X=X, w=meta.window.astype(str).values, year=(f.issue.values // 10000).astype(int), code=meta.code.astype(str).values,
                         F=f.reset_index(drop=True), cost=cost)
    return out


def books(X, w, sel, n, draws, rng):
    """每个起息月里，在 sel 选中的合约中随机抽 n 只（不足 n 只就全取一次），返回 [账数, 候选] 的平均 d。"""
    res = []
    for wv in np.unique(w[sel]):
        ii = np.where(sel & (w == wv))[0]
        if len(ii) <= n:                                                    # 不足 n 只：整批当一本账，重复 draws 次，跟其余批同样的权重
            res.append(np.repeat(X[ii].mean(0, keepdims=True), draws, axis=0))
            continue
        pick = np.argsort(rng.random((draws, len(ii))), axis=1)[:, :n]
        res.append(X[ii][pick].mean(1))
    return np.concatenate(res)


def choose(V, thr=THR):
    """V = [账数, 候选]：打平概率 ≥ thr 的候选里平均多赚最大的；没有就每日对冲（第 0 列）。"""
    pe, mu = (V >= 0).mean(0), V.mean(0)
    ok = np.where(pe[1:] >= thr)[0] + 1
    return int(ok[np.argmax(mu[ok])]) if len(ok) else 0


def select(P, lab, n=N_BOOK, thr=THR, draws=DRAWS, seed=228):
    """每组选一个候选；lab = 每份合约的组名（'' = 不进这一维）。返回 {组: 候选序号}、每组每候选的打平概率和平均。"""
    rng = np.random.default_rng(seed)
    pick, rows = {}, []
    for g in sorted(set(lab) - {""}):
        V = books(P["X"], P["w"], lab == g, n, draws, rng)
        pick[g] = choose(V, thr)
        pe, mu = (V >= 0).mean(0), V.mean(0)
        sel = lab == g
        ex = np.mean([P["X"][sel & (P["w"] == wv)].mean(0) for wv in np.unique(P["w"][sel])], axis=0)    # 精确：各批组内平均的平均
        rows += [dict(group=g, rule=CAND[j], p_even=pe[j], mean=mu[j], mean_exact=ex[j], chosen=j == pick[g]) for j in range(len(CAND))]
    return pick, rows


def comb(P, lab, pick, uni):
    """按组定频率：每份合约用它所在组选出的候选；不在这一维的（''）用全体同一条。"""
    j = np.array([pick.get(g, uni) for g in lab])
    return P["X"][np.arange(len(j)), j]


def evaluate(P, x, n=N_BOOK, draws=DRAWS, seed=2281, sel=None):
    rng = np.random.default_rng(seed)
    sel = np.ones(len(x), bool) if sel is None else sel
    v = books(x[:, None], P["w"], sel, n, draws, rng)[:, 0]
    return dict(p_even=float((v >= 0).mean()), mean=float(v.mean()), q05=float(np.quantile(v, 0.05)), worst=float(v.min()), n_books=len(v))


def labels(P, dim):
    return P["F"][dim].fillna("").astype(str).values


def main():
    D = data()
    E_, L_ = D["early"], D["late"]
    every = np.ones(len(E_["X"]), bool)
    uni, urows = select(E_, np.where(every, "全体", ""))
    uni = uni["全体"]
    print("全体同一条（早期选）：", CAND[uni], flush=True)
    sel_rows, cand_rows, test_rows, sign_rows = [], [], [], []
    for r in urows:
        cand_rows.append(dict(dim="全体", part="early", **r))
    _, ul = select(L_, np.where(np.ones(len(L_["X"]), bool), "全体", ""))
    for r in ul:
        cand_rows.append(dict(dim="全体", part="late", **r))
    base = dict(按组=None, 全体同一条=L_["X"][:, uni], 每日对冲=L_["X"][:, 0])
    for dim in DIMS:
        le, ll = labels(E_, dim), labels(L_, dim)
        pick, rows = select(E_, le)
        for r in rows:
            cand_rows.append(dict(dim=dim, part="early", **r))
        _, rows_l = select(L_, ll)
        for r in rows_l:
            cand_rows.append(dict(dim=dim, part="late", **r))
        for g, j in pick.items():
            sel_rows.append(dict(dim=dim, group=g, chosen=CAND[j], n_early=int((le == g).sum()), n_late=int((ll == g).sum())))
        xc = comb(L_, ll, pick, uni)
        for nm, x in (("按组", xc), ("全体同一条", base["全体同一条"]), ("每日对冲", base["每日对冲"])):
            test_rows.append(dict(dim=dim, scheme=nm, book="全市场抽 30 只", **evaluate(L_, x)))
            for g in pick:                                                  # 组内的账
                test_rows.append(dict(dim=dim, scheme=nm, book=f"组内：{g}", **evaluate(L_, x, sel=ll == g)))
        ce = pd.DataFrame([r for r in rows]).set_index(["group", "rule"])
        cl = pd.DataFrame([r for r in rows_l]).set_index(["group", "rule"])
        me_all = pd.DataFrame(urows).set_index("rule")["mean"]
        ml_all = pd.DataFrame(ul).set_index("rule")["mean"]
        for (g, h) in ce.index:
            a = ce.loc[(g, h), "mean"] - me_all[h]
            b = cl.loc[(g, h), "mean"] - ml_all[h] if (g, h) in cl.index else np.nan
            rk = cl.loc[g].p_even.rank(ascending=False, method="min")[h] if g in cl.index.get_level_values(0) else np.nan
            sign_rows.append(dict(dim=dim, group=g, rule=h, early_minus_all=a, late_minus_all=b, same_sign=bool(np.sign(a) == np.sign(b)) if np.isfinite(b) else np.nan,
                                  chosen=bool(ce.loc[(g, h), "chosen"]), late_rank_p_even=rk))
        print(dim, {g: CAND[j] for g, j in pick.items()}, flush=True)
    for nm, df in (("select", sel_rows), ("cand", cand_rows), ("test", test_rows), ("sign", sign_rows)):
        pd.DataFrame(df).to_csv(OUT / f"{nm}.csv", index=False, encoding="utf-8-sig")
    # 敏感性：n = 50、100；门槛 95%
    sens = []
    for n_, thr_ in ((50, THR), (100, THR), (N_BOOK, 0.95)):
        u_, _ = select(E_, np.where(every, "全体", ""), n=n_, thr=thr_)
        u_ = u_["全体"]
        for dim in DIMS:
            le, ll = labels(E_, dim), labels(L_, dim)
            pick, _ = select(E_, le, n=n_, thr=thr_)
            for nm, x in (("按组", comb(L_, ll, pick, u_)), ("全体同一条", L_["X"][:, u_])):
                sens.append(dict(n=n_, thr=thr_, dim=dim, scheme=nm, uniform=CAND[u_], picks="；".join(f"{g}:{CAND[j]}" for g, j in pick.items()), **evaluate(L_, x, n=n_)))
    pd.DataFrame(sens).to_csv(OUT / "sens.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_colwidth", 60)
    T = pd.DataFrame(test_rows)
    print(T[T.book == "全市场抽 30 只"].round(3).to_string(index=False))
    S = pd.DataFrame(sign_rows)
    print(S.groupby("dim").same_sign.mean().round(3).to_string())


def placebo(reps=200, draws=200, n=N_BOOK, dims=None, tag=""):
    """按股票随机分组（组数同真实分法，每只股票等概率分到各组，组的大小不跟真实分法对齐——跟登记的"同样大小"不同，见第 228 步结果），同样选、同样检验；返回"按组 − 全体同一条"的打平概率差和平均差。"""
    D = data()
    E_, L_ = D["early"], D["late"]
    uni, _ = select(E_, np.full(len(E_["X"]), "全体"), n=n, draws=draws)
    uni = uni["全体"]
    ref = evaluate(L_, L_["X"][:, uni], n=n, draws=draws)
    rng = np.random.default_rng(22800)
    codes = np.unique(np.concatenate([E_["code"], L_["code"]]))
    rows = []
    for dim in (dims or DIMS):
        le, ll = labels(E_, dim), labels(L_, dim)
        pick, _ = select(E_, le, n=n, draws=draws)
        real = evaluate(L_, comb(L_, ll, pick, uni), n=n, draws=draws)
        rows.append(dict(dim=dim, rep=-1, d_p_even=real["p_even"] - ref["p_even"], d_mean=real["mean"] - ref["mean"]))
        K = len(set(le) - {""})
        for rep in range(reps):
            gs = dict(zip(codes, rng.integers(0, K, len(codes)).astype(str)))      # 同一只股票的合约在同一组
            pe = np.array([gs[c] for c in E_["code"]])
            pl = np.array([gs[c] for c in L_["code"]])
            pk, _ = select(E_, pe, n=n, draws=draws, seed=228 + rep)
            r = evaluate(L_, comb(L_, pl, pk, uni), n=n, draws=draws, seed=2281 + rep)
            rows.append(dict(dim=dim, rep=rep, d_p_even=r["p_even"] - ref["p_even"], d_mean=r["mean"] - ref["mean"]))
        R = pd.DataFrame(rows)
        Rd = R[R.dim == dim]
        print(dim, "真实", round(real["p_even"] - ref["p_even"], 4), round(real["mean"] - ref["mean"], 2),
              "随机分组里比它大的比例（打平概率 / 平均）", round(float((Rd[Rd.rep >= 0].d_p_even >= Rd[Rd.rep < 0].d_p_even.iloc[0]).mean()), 3),
              round(float((Rd[Rd.rep >= 0].d_mean >= Rd[Rd.rep < 0].d_mean.iloc[0]).mean()), 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"placebo{tag}.csv", index=False, encoding="utf-8-sig")


def roll():
    """检验年 y：用 y 年以前起息的全部合约（早期 + 2021 年以后 < y）选，在 y 年起息的上检验。"""
    D = data()
    E_, L_ = D["early"], D["late"]
    A = {k: np.concatenate([E_[k], L_[k]]) for k in ("X", "w", "year", "code")}
    A["F"] = pd.concat([E_["F"], L_["F"]], ignore_index=True)
    rows = []
    for y in (2021, 2022, 2023, 2024, 2025):
        tr, te = A["year"] < y, A["year"] == y
        Ptr = dict(X=A["X"][tr], w=A["w"][tr], F=A["F"][tr].reset_index(drop=True))
        Pte = dict(X=A["X"][te], w=A["w"][te], F=A["F"][te].reset_index(drop=True))
        uni, _ = select(Ptr, np.full(int(tr.sum()), "全体"))
        uni = uni["全体"]
        for nm, x in (("全体同一条", Pte["X"][:, uni]), ("每日对冲", Pte["X"][:, 0])):
            rows.append(dict(year=y, dim="—", scheme=nm, chosen=CAND[uni] if nm == "全体同一条" else DAILY, **evaluate(Pte, x)))
        for dim in DIMS:
            pick, _ = select(Ptr, labels(Ptr, dim))
            rows.append(dict(year=y, dim=dim, scheme="按组", chosen="；".join(f"{g}:{CAND[j]}" for g, j in pick.items()),
                             **evaluate(Pte, comb(Pte, labels(Pte, dim), pick, uni))))
        print(y, CAND[uni], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "roll.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.drop(columns="chosen").round(3).to_string(index=False))


def years():
    """看了结果以后加的描述：按起息年，每 10 天、LMKW η1000｜盘中在高档、低档的平均多赚和"高 − 低" → years.csv。"""
    D = data()
    rows = []
    for part in ("early", "late"):
        P = D[part]
        for dim in ("市值", "流动性", "涨跌停天数", "方差比", "波动率"):
            lab = labels(P, dim)
            for h in ("每 10 天（随机相位）｜收盘", "LMKW η1000｜盘中"):
                j = CAND.index(h)
                for y in sorted(set(P["year"])):
                    k = P["year"] == y
                    lo, hi = P["X"][k & (lab == "低"), j].mean(), P["X"][k & (lab == "高"), j].mean()
                    rows.append(dict(dim=dim, rule=h, year=int(y), low=lo, high=hi, high_minus_low=hi - lo,
                                     n_low=int((k & (lab == "低")).sum()), n_high=int((k & (lab == "高")).sum())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "years.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.pivot_table(index=["dim", "rule"], columns="year", values="high_minus_low").round(1).to_string())


def h1617():
    """第 229 步：2016–2017 起息（留出期）上看第 228 步的高低和选出的按组做法 → h1617_groups.csv、h1617_years.csv、h1617_chosen.csv。"""
    from . import final_book227 as B7
    meta, d, dv, cost, dev_b = B7.load("h1617")
    F = pd.read_csv(OUT / "features_h1617.csv", dtype={"code": str, "window": str, "sample": str}).set_index("key")
    f = F.reindex(_key(meta).values)
    assert f.part.notna().all()
    X = np.column_stack([np.zeros(len(meta))] + [d[h] for h in CAND[1:]])
    P = dict(X=X, w=meta.window.astype(str).values, year=(f.issue.values // 10000).astype(int), code=meta.code.astype(str).values,
             F=f.reset_index(drop=True), cost=cost)
    rng = np.random.default_rng(2290)
    rows, yrows, crows = [], [], []
    for dim in DIMS:
        lab = labels(P, dim)
        for g in sorted(set(lab) - {""}):
            sel = lab == g
            ex = np.mean([X[sel & (P["w"] == wv)].mean(0) for wv in np.unique(P["w"][sel])], axis=0)
            V = books(X, P["w"], sel, N_BOOK, DRAWS, rng)
            for j, h in enumerate(CAND):
                rows.append(dict(dim=dim, group=g, rule=h, mean_exact=ex[j], p_even=float((V[:, j] >= 0).mean()), n=int(sel.sum())))
        if dim in ("市值", "流动性", "涨跌停天数", "方差比", "波动率"):
            for h in ("每 10 天（随机相位）｜收盘", "LMKW η1000｜盘中"):
                j = CAND.index(h)
                for y in sorted(set(P["year"])):
                    k = P["year"] == y
                    nl, nh = int((k & (lab == "低")).sum()), int((k & (lab == "高")).sum())
                    if nl and nh:
                        lo, hi = X[k & (lab == "低"), j].mean(), X[k & (lab == "高"), j].mean()
                        yrows.append(dict(dim=dim, rule=h, year=int(y), low=lo, high=hi, high_minus_low=hi - lo, n_low=nl, n_high=nh))
    S = pd.read_csv(OUT / "select.csv")
    for _, r in S[S.chosen != DAILY].iterrows():
        lab = labels(P, r.dim)
        x = X[:, CAND.index(r.chosen)]
        crows.append(dict(dim=r.dim, group=r.group, chosen=r.chosen, **evaluate(P, x, sel=lab == r.group)))
    for nm, df in (("h1617_groups", rows), ("h1617_years", yrows), ("h1617_chosen", crows)):
        pd.DataFrame(df).to_csv(OUT / f"{nm}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    G = pd.DataFrame(rows)
    print(G[G.rule.isin(["每 10 天（随机相位）｜收盘", "LMKW η1000｜盘中", "LMKW η1000｜收盘"])].pivot_table(index=["dim", "group"], columns="rule", values="mean_exact").round(1).to_string())
    print(pd.DataFrame(yrows).pivot_table(index=["dim", "rule"], columns="year", values="high_minus_low").round(1).to_string())
    print(pd.DataFrame(crows).round(3).to_string(index=False))


if __name__ == "__main__":
    {"feat": feat, "main": main, "placebo": placebo, "roll": roll,
     # 看了 n = 30 的结果以后加的（n = 30 时全体同一条就是每日对冲，比较退化）：n = 100 的安慰剂，只做方差比和行业
     "years": years,
     "feat_h1617": lambda: feat(("h1617",), "features_h1617.csv"), "h1617": h1617,      # 第 229 步
     "placebo100": lambda: placebo(n=100, dims=["方差比", "行业 6 类"], tag="_n100")}[sys.argv[1]]()
