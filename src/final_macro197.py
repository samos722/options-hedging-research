"""第 197 步（研究日志第 197 步登记）：VIX、离岸人民币、美股时段的 ASHR / FXI。
一、剩余期限波动的预测（照第 155 步 `final_macro.forecast`）；二、附加条件（照第 189 步 `final_event189`），call 第一次做全套，新 5 个条件 call 和雪球都做。

python -m src.final_macro197 forecast          # → p3/final_macro197/forecast197_{new3,all8}.csv …
S178_SPREAD=0 python -m src.final_macro197 run call
S178_SPREAD=0 python -m src.final_macro197 run sb
python -m src.final_macro197 judge call | judge sb
不改 final_event189、final_macro、final_intraday178：要用它们的函数时，只在本进程里把 E.OUT 指到本步的目录（输入文件用软链接）。
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_event189 as E
from .p3 import OUTD

OUT = OUTD / "final_macro197"
SRC189 = OUTD / "final_event189"
USFX = C.DATA_DIR / "us_fx197"
SETS = {"sb": ("sb_final_real", "sb_final_fresh"), "call": ("call172_real", "call172_fresh")}
RULES = {"sb": E.RULES,
         "call": {"盘中规则": ("ww", dict(ww_gamma=1000.0), True), "收盘规则": ("ww", dict(ww_gamma=1000.0), False)}}
REF = {"sb": E.REF178B, "call": {"盘中规则": "WW γ1000｜盘中", "收盘规则": "WW γ1000｜收盘", "每日对冲": "每日 delta｜收盘"}}
NEW = ["V1", "V2", "U1", "U2", "U3"]
OLD14 = ["A1", "A2", "A3", "B1", "B2", "C1", "C2", "D1", "D2", "D3", "D4", "E1", "F1", "F2"]
CONDS = {"call": OLD14 + NEW, "sb": NEW}
G4 = E.G4


def _setup():
    """本步的输出目录；第 189 步的输入（美股指数、华尔街见闻日历、合约日期）软链接过来，E 的函数读写都在这里。"""
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ["us_index.csv", "ws"] + [f"dates_{n}.npy" for s in SETS.values() for n in s]:
        dst = OUT / f
        if not dst.exists():
            assert (SRC189 / f).exists(), f
            os.symlink(SRC189 / f, dst)
    E.OUT = OUT


# ─────────────────────────── 新数据 → 序列 ───────────────────────────
def _rd(nm):
    return pd.read_csv(USFX / f"{nm}.csv", parse_dates=["date"], encoding="utf-8-sig").set_index("date").sort_index()


def series():
    """→ dict：日期是数据自己的日期（美股 / 外汇），值都是"到这一天为止"的。"""
    vix = _rd("vix").close
    cnh = _rd("usdcnh").close
    spx = pd.read_csv(SRC189 / "us_index.csv", parse_dates=["date"], encoding="utf-8-sig").set_index("date").spx.dropna()
    S = {"vix_lvl": vix, "vix_chg": np.log(vix).diff().abs().dropna(), "cnh_chg": np.log(cnh).diff().abs().dropna()}
    for nm in ("ashr", "fxi"):
        x = _rd(nm)
        S[f"{nm}_oc"] = np.log(x.close / x.open).abs().dropna()
    S["spx"], S["cnh"] = spx, cnh
    return S


def _prev(ser, dd):
    """A 股日期 dd（datetime64[D]）→ 严格早于 dd 的最近一个数据日期的值（同第 189 步 B1 的对齐）。"""
    idx = ser.index.values.astype("datetime64[D]")
    pos = np.searchsorted(idx, dd, side="left") - 1
    v = ser.values[np.clip(pos, 0, len(ser) - 1)].astype(float)
    v[pos < 0] = np.nan
    return v


THR = {"V1": ("vix_lvl", 0.80), "V2": ("vix_chg", 0.90), "U1": ("cnh_chg", 0.90), "U2": ("ashr_oc", 0.90), "U3": ("fxi_oc", 0.90)}


def thresholds(S=None):
    S = S or series()
    return {k: float(S[s][(S[s].index >= "2016-01-01") & (S[s].index <= "2020-12-31")].quantile(q)) for k, (s, q) in THR.items()}


def flags_new(dates):
    S = series()
    th = thresholds(S)
    ok = ~np.isnat(dates)
    F = {}
    for k, (s, _) in THR.items():
        f = np.zeros(dates.shape, bool)
        v = _prev(S[s], dates[ok])
        f[ok] = np.nan_to_num(v, nan=-np.inf) > th[k]
        F[k] = f
    return F


# ─────────────────────────── 一、剩余期限波动的预测 ───────────────────────────
def _new_market(index):
    """A 股日期 index → 新 3 个变量（t 收盘时已知：t 之前最后一个美股交易日 / 外汇日 K）。"""
    from . import p3_step78 as S78
    S = series()
    dd = pd.DatetimeIndex(index).values.astype("datetime64[D]")
    spx_rv = S78._past(S78._rets(S["spx"]), 21)
    r = np.log(S["cnh"]).diff()                                  # 汇率不用股票的 20.5% 清洗
    cnh_rv = r.rolling(21, min_periods=17).std() * np.sqrt(C.DAYS)
    return pd.DataFrame({"vix": np.log(_prev(S["vix_lvl"], dd)),
                         "spx_rv": np.log(np.clip(_prev(spx_rv.dropna(), dd), 0.02, None)),
                         "cnh_rv": np.log(np.clip(_prev(cnh_rv.dropna(), dd), 1e-3, None))}, index=index)


def forecast():
    from . import final_macro as FM
    OUT.mkdir(parents=True, exist_ok=True)
    old_market, old_out = FM._market, FM.OUT

    def market(codes):
        M, rets = old_market(codes)
        return M.join(_new_market(M.index)), rets
    FM._market, FM.OUT = market, OUT
    try:
        FM.forecast(("vix", "spx_rv", "cnh_rv"), "_new3")
        FM.forecast(("mkt_rv", "turnover", "qvix", "epu", "ind_rv", "vix", "spx_rv", "cnh_rv"), "_all8")
    finally:
        FM._market, FM.OUT = old_market, old_out
    for tag in ("_new3", "_all8"):
        for fn in (f"forecast155{tag}.csv", f"forecast155{tag}_coef.csv", f"check_forecast155{tag}.csv"):
            (OUT / fn).rename(OUT / fn.replace("155", "197"))


# ─────────────────────────── 二、附加条件 ───────────────────────────
def _spec(cond, intra, Fl):
    """→ (force_close, force_open, mult)。同第 189 步 E._spec，只是"盘中 / 收盘"按规则本身判断（call 的规则名不同）。"""
    if cond in ("B1", "B2", "V2", "U1", "U2", "U3"):
        return (None, Fl[cond], None) if intra else (Fl[cond], None, None)
    if cond in ("C1", "C2", "F1", "F2", "A1", "A2", "A3"):
        return Fl[cond], None, None
    if cond == "D1":
        return None, None, np.where(Fl["D_hi"], 0.5, 1.0).astype(np.float32)
    if cond == "D2":
        return None, None, np.where(Fl["D_lo"], 1.5, 1.0).astype(np.float32)
    if cond == "D3":
        return None, None, np.where(Fl["D_hi"], 0.5, np.where(Fl["D_lo"], 1.5, 1.0)).astype(np.float32)
    if cond in ("D4", "E1", "V1"):
        return None, None, np.where(Fl[cond], 0.5, 1.0).astype(np.float32)
    raise ValueError(cond)


def run(prod):
    from . import final_intraday178 as F178
    from . import final_eval as FE
    assert not F178.SPREAD, "要设 S178_SPREAD=0（同第 178b 步）"
    _setup()
    torch.set_num_threads(8)
    conds = CONDS[prod]
    if any(c in E.CAL for c in conds) and not all((OUT / f"flags_cal_{n}.npz").exists() for n in SETS[prod]):
        E.SETS = SETS[prod]
        E.flags_cal_build()                                     # 照第 189 步的日历，写 OUT/flags_cal_{set}.npz
    chk = []
    for name in SETS[prod]:
        D = F178.load(prod, name, "late", spread=False)
        B, meta = D["B"], D["meta"]
        dates = np.load(OUT / f"dates_{name}.npy")
        codes = meta.code.astype(str).str.zfill(6).values
        Fl = E.flags_basic(dates, codes)
        Fl.update(flags_new(dates))
        if any(c in E.CAL for c in conds):
            Fl.update(np.load(OUT / f"flags_cal_{name}.npz"))
        grp = E._grp(meta)
        live = (B["mask"].numpy() > 0) & ~np.isnat(dates)
        z = np.load(F178.OUT / f"pnl_{prod}_late_{name}.npz")
        P, DL = {"grp": grp, "own": FE.own_ret(B)}, {}
        P["每日对冲|p"] = z[REF[prod]["每日对冲"]]
        t0 = time.time()
        with torch.no_grad():
            base = {}
            for rule, (kind, prm, intra) in RULES[prod].items():
                o = F178.pnl(D, kind, prm, intra=intra, ret_daily=True)
                d = float(np.abs(o["p"].numpy() - z[REF[prod][rule]]).max() * 1e4)
                chk.append(dict(set=name, rule=rule, check="不加条件 vs 第 178b 步存的逐份损益，最大差（bp）", value=d))
                assert d < 1e-3, (name, rule, d)
                base[rule] = o["pd"].numpy()
                for k in ("p", "c", "c_fee", "c_imp", "ntr", "v_all", "dev"):
                    P[f"{rule}|基础|{k}"] = o[k].numpy()
            for cond in conds:
                for rule, (kind, prm, intra) in RULES[prod].items():
                    fc, fo, mu = _spec(cond, intra, Fl)
                    tt = lambda a: None if a is None else torch.from_numpy(np.ascontiguousarray(a))
                    o = F178.pnl(D, kind, prm, intra=intra, ret_daily=True, force_close=tt(fc), force_open=tt(fo), mult=tt(mu))
                    for k in ("p", "c", "c_fee", "c_imp", "ntr", "v_all", "dev"):
                        P[f"{rule}|{cond}|{k}"] = o[k].numpy()
                    diff = (o["pd"].numpy() - base[rule]) * 1e4
                    for g in G4:
                        sel = grp == g
                        if sel.any():
                            a = E._agg_daily(diff[sel], dates[sel])
                            DL[f"{rule}|{cond}|{g}|d"] = a.index.values.astype("datetime64[D]")
                            DL[f"{rule}|{cond}|{g}|v"] = a.values
                            DL[f"{rule}|{cond}|{g}|n"] = np.array([int(sel.sum())])
                    flag = fc if fc is not None else fo if fo is not None else (mu != 1.0)
                    P[f"{rule}|{cond}|trig"] = np.array([float(flag[live].mean())])
                    print(prod, name, cond, rule, f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(OUT / f"pnl_{prod}_{name}.npz", **P)
        np.savez_compressed(OUT / f"daily_{prod}_{name}.npz", **DL)
        del D
    pd.DataFrame(chk).to_csv(OUT / f"check_{prod}.csv", index=False, encoding="utf-8-sig")


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p); out = np.empty(m); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * p[i])); out[i] = run_max
    return out


def judge(prod):
    """同第 189 步 E.judge（三条判定、按日期聚合的 NW t），按产品读本步的文件；Holm：call 单独一族，雪球并上第 189–190 步的 64 个。"""
    from scipy.stats import norm
    frames, DLs = [], []
    for name in SETS[prod]:
        P = dict(np.load(OUT / f"pnl_{prod}_{name}.npz", allow_pickle=True))
        X = pd.DataFrame({"grp": P["grp"].astype(str), "own": P["own"], "每日对冲": P["每日对冲|p"] * 1e4})
        for k, v in P.items():
            if k.endswith("|p") and k != "每日对冲|p":
                X[k[:-2]] = v * 1e4
            elif k.endswith("|c") or k.endswith("|ntr") or k.endswith("|c_fee"):
                X[k] = v * (1e4 if (k.endswith("|c") or k.endswith("|c_fee")) else 1.0)
        X.attrs["trig"] = {kk: float(P[kk][0]) for kk in P if kk.endswith("|trig")}
        frames.append(X)
        DLs.append(dict(np.load(OUT / f"daily_{prod}_{name}.npz", allow_pickle=True)))
    X = pd.concat(frames, ignore_index=True)
    assert set(G4) <= set(X.grp.unique()), X.grp.unique()
    b = X["每日对冲"]
    fin = np.isfinite(X.own.values)
    sl = lambda x, s: float(np.polyfit(X.own.values[s & fin], x.values[s & fin], 1)[0])
    rows = []
    for rule in RULES[prod]:
        x0 = X[f"{rule}|基础"]
        for cfg in [c for c in X.columns if c.startswith(rule + "|") and c.count("|") == 1]:
            cond = cfg.split("|")[1]
            x = X[cfg]
            r = dict(rule=rule, cond=cond)
            c1 = c2 = eff = True
            for g in G4:
                s = (X.grp == g).values
                r[f"得分差|{g}"] = E._score(x[s]) - E._score(b[s])
                r[f"条件作用|{g}"] = E._score(x[s]) - E._score(x0[s])
                r[f"均值作用|{g}"] = float((x - x0)[s].mean())
                r[f"斜率|{g}"], r[f"每日斜率|{g}"] = sl(x, s), sl(b, s)
                c1 &= r[f"得分差|{g}"] > 1e-9
                c2 &= abs(r[f"斜率|{g}"]) <= abs(r[f"每日斜率|{g}"]) + 1e-9
                eff &= r[f"条件作用|{g}"] > 0
            s711 = X.grp.str.startswith("711").values
            r["判定1"], r["判定2"], r["四组都变好"] = c1, c2, eff
            r["711 平均多赚（比每日）"] = float((x - b)[s711].mean())
            r["711 条件作用 均值"] = float((x - x0)[s711].mean())
            r["711 条件作用 标准差"] = float(x[s711].std() - x0[s711].std())
            r["711 条件作用 得分"] = float(E._score(x[s711]) - E._score(x0[s711]))
            r["711 条件作用 尾部"] = float(E._cvar(x[s711].values) - E._cvar(x0[s711].values))
            r["711 成本变化"] = float((X[f"{cfg}|c"] - X[f"{rule}|基础|c"])[s711].mean())
            r["711 手续费变化"] = float((X[f"{cfg}|c_fee"] - X[f"{rule}|基础|c_fee"])[s711].mean())
            r["711 成交天数变化"] = float((X[f"{cfg}|ntr"] - X[f"{rule}|基础|ntr"])[s711].mean())
            if cond == "基础":
                r["NW t"], r["触发天数占比"] = np.nan, 0.0
            else:
                parts, n711 = [], 0
                for DL in DLs:
                    for g in G4[:2] + G4[3:]:
                        k = f"{rule}|{cond}|{g}"
                        if f"{k}|d" in DL:
                            parts.append(pd.Series(DL[f"{k}|v"], index=pd.DatetimeIndex(DL[f"{k}|d"])))
                            n711 += int(DL[f"{k}|n"][0])
                a = pd.concat(parts, axis=1).fillna(0.0).sum(1).sort_index() / n711
                r["NW t"] = E._nw_t(a.values)
                r["按日期聚合的均值核对"] = float(a.sum())
                tv = [(fr.attrs["trig"].get(f"{rule}|{cond}|trig", np.nan), len(fr)) for fr in frames]
                r["触发天数占比"] = float(sum(v * n for v, n in tv) / sum(n for _, n in tv))
            rows.append(r)
    T = pd.DataFrame(rows)
    Ef = T[T.cond != "基础"].copy()
    Ef["p 单边"] = norm.sf(Ef["NW t"])
    if prod == "call":
        Ef["p Holm"] = _holm(Ef["p 单边"].values)
        Ef["Holm 族大小"] = len(Ef)
    else:
        old = pd.read_csv(SRC189 / "effect.csv", encoding="utf-8-sig")
        old = old[~old.cond.astype(str).str.startswith("X")]
        pall = np.r_[old["p 单边"].values, Ef["p 单边"].values]
        Ef["p Holm"] = _holm(pall)[len(old):]
        Ef["Holm 族大小"] = len(pall)
    Ef["有用"] = Ef["四组都变好"] & (Ef["NW t"] >= 2) & Ef["判定2"]
    T.to_csv(OUT / f"table_{prod}.csv", index=False, encoding="utf-8-sig")
    Ef.to_csv(OUT / f"effect_{prod}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    cols = ["rule", "cond", "触发天数占比", "711 条件作用 均值", "NW t", "p Holm", "711 条件作用 标准差", "711 条件作用 得分", "711 条件作用 尾部", "711 成本变化"] \
        + [f"条件作用|{g}" for g in G4] + ["判定1", "判定2", "有用"]
    print("Holm 族大小", int(Ef["Holm 族大小"].iloc[0]))
    print(Ef[cols].round(3).to_string())
    return T, Ef


def reversal():
    """登记的读法：B 类新条件（V2、U1–U3）触发日上，个股隔夜跳空是不是在盘中回吐（同第 189 步 b1_reversal.py：开盘到收盘收益对隔夜跳空的截面斜率），
    以及条件作用里落在触发当天的占比（按日期聚合的 711 三组、两条规则）。只描述。用雪球 2021 年以后两组的存续日，按"股票 × 日期"去重。"""
    from . import final_intraday178 as F178
    _setup()
    rows = []
    for name in SETS["sb"]:
        D = F178.load("sb", name, "late", spread=False)
        S = D["B"]["S"].numpy().astype(np.float64); R0 = D["I"]["R"][:, :, 0].numpy().astype(np.float64); have = D["I"]["have"].numpy()
        dates = np.load(OUT / f"dates_{name}.npy")
        codes = D["meta"].code.astype(str).str.zfill(6).values
        Fl = flags_new(dates)
        Fl["B1"] = E.flags_basic(dates, codes)["B1"]
        ok = have[:, 1:] & ~np.isnat(dates[:, 1:]) & (S[:, :-1] > 0) & (R0[:, 1:] > 0)
        df = dict(code=np.repeat(codes[:, None], S.shape[1] - 1, 1)[ok], date=dates[:, 1:][ok],
                  gap=np.log(S[:, 1:] * R0[:, 1:] / S[:, :-1])[ok], intra=np.log(1.0 / R0[:, 1:])[ok])
        df.update({k: v[:, 1:][ok] for k, v in Fl.items()})
        rows.append(pd.DataFrame(df))
        del D
    X = pd.concat(rows).drop_duplicates(["code", "date"])
    X = X[np.isfinite(X.gap) & np.isfinite(X.intra) & (X.gap.abs() < 0.2) & (X.intra.abs() < 0.2)]
    out = []
    for lab in ["B1", "V2", "U1", "U2", "U3"]:
        for part, s in (("触发日", X[lab]), ("其余日子", ~X[lab])):
            x = X[s]
            g = x.groupby("date").apply(lambda z: np.polyfit(z.gap, z.intra, 1)[0] if len(z) > 30 and z.gap.std() > 0 else np.nan).dropna()
            out.append(dict(cond=lab, part=part, stock_days=len(x), days=len(g), slope_mean=float(g.mean()),
                            t=float(g.mean() / (g.std() / np.sqrt(len(g)))), gap_abs_median=float(x.gap.abs().median())))
    trig_days = {k: set(X.loc[X[k], "date"].values.astype("datetime64[D]")) for k in ["V2", "U1", "U2", "U3"]}
    for prod in ("sb", "call"):
        DLs = [dict(np.load(OUT / f"daily_{prod}_{n}.npz", allow_pickle=True)) for n in SETS[prod]]
        for rule in RULES[prod]:
            for c, days in trig_days.items():
                parts = [pd.Series(DL[f"{rule}|{c}|{g}|v"], index=DL[f"{rule}|{c}|{g}|d"]) for DL in DLs for g in G4[:2] + G4[3:] if f"{rule}|{c}|{g}|d" in DL]
                a = pd.concat(parts, axis=1).fillna(0.0).sum(1)
                on = np.isin(a.index.values.astype("datetime64[D]"), np.array(sorted(days), dtype="datetime64[D]"))
                out.append(dict(cond=c, part=f"{prod}｜{rule}｜作用落在触发当天的占比", value=float(a[on].sum() / a.sum()) if a.sum() != 0 else np.nan,
                                on=float(a[on].sum()), total=float(a.sum())))
    R = pd.DataFrame(out)
    R.to_csv(OUT / "reversal.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())


def follow(prod="call", rule="收盘规则", cond="C2"):
    """登记的读法：降风险一类的条件过了，要看只算手续费的口径（main=False；注意这个口径同时去掉了涨跌停限制，第 194 步）、逐年同不同号；
    另报作用落在哪几天（被标记的收盘之后第一个存续日 vs 其余），以及同样的动作在另一个产品上的符号（第 189 步表）。只描述。"""
    from . import final_intraday178 as F178
    _setup()
    torch.set_num_threads(8)
    kind, prm, intra = RULES[prod][rule]
    rows, yr = [], []
    for name in SETS[prod]:
        D = F178.load(prod, name, "late", spread=False)
        meta = D["meta"]
        dates = np.load(OUT / f"dates_{name}.npy")
        codes = meta.code.astype(str).str.zfill(6).values
        Fl = E.flags_basic(dates, codes)
        Fl.update(flags_new(dates))
        if cond in E.CAL:
            Fl.update(np.load(OUT / f"flags_cal_{name}.npz"))
        fc, fo, mu = _spec(cond, intra, Fl)
        tt = lambda a: None if a is None else torch.from_numpy(np.ascontiguousarray(a))
        grp = E._grp(meta)
        P = dict(np.load(OUT / f"pnl_{prod}_{name}.npz", allow_pickle=True))
        x, x0, b = P[f"{rule}|{cond}|p"] * 1e4, P[f"{rule}|基础|p"] * 1e4, P["每日对冲|p"] * 1e4
        with torch.no_grad():
            f0 = F178.pnl(D, kind, prm, intra=intra, main=False)["p"].numpy() * 1e4
            f1 = F178.pnl(D, kind, prm, intra=intra, main=False, force_close=tt(fc), force_open=tt(fo), mult=tt(mu))["p"].numpy() * 1e4
            o0 = F178.pnl(D, kind, prm, intra=intra, ret_daily=True)
            o1 = F178.pnl(D, kind, prm, intra=intra, ret_daily=True, force_close=tt(fc), force_open=tt(fo), mult=tt(mu))
        dd = (o1["pd"].numpy() - o0["pd"].numpy()) * 1e4                 # [N, T] 每天的损益差
        flag = fc if fc is not None else fo
        nxt = np.zeros_like(flag); nxt[:, 1:] = flag[:, :-1]               # 被标记的收盘之后第一个存续日
        s711 = np.char.startswith(grp.astype(str), "711")
        rows.append(dict(set=name, n711=int(s711.sum()), d_fee_only=float((f1 - f0)[s711].sum()), d_main=float((x - x0)[s711].sum()),
                         on_flag_day=float(dd[s711][flag[s711]].sum()), on_next_day=float(dd[s711][nxt[s711]].sum()), total_daily=float(dd[s711].sum())))
        for g in np.unique(grp):
            for w in np.unique(meta.window.astype(str)):
                s = (grp == g) & (meta.window.astype(str).values == w)
                if s.sum() < 50:
                    continue
                yr.append(dict(grp=g, window=w, n=int(s.sum()), d_mean=float((x - x0)[s].mean()),
                               d_score=float(E._score(x[s]) - E._score(x0[s])), d_sd=float(x[s].std() - x0[s].std()),
                               score_vs_daily=float(E._score(x[s]) - E._score(b[s])), base_vs_daily=float(E._score(x0[s]) - E._score(b[s])),
                               d_fee_only=float((f1 - f0)[s].mean())))
        del D
    R = pd.DataFrame(rows)
    n = R.n711.sum()
    summ = dict(prod=prod, rule=rule, cond=cond, d_main_711=R.d_main.sum() / n, d_fee_only_711=R.d_fee_only.sum() / n,
                share_flag_day=R.on_flag_day.sum() / R.total_daily.sum(), share_next_day=R.on_next_day.sum() / R.total_daily.sum())
    Y = pd.DataFrame(yr)
    tag = f"{prod}_{rule}_{cond}"
    Y.to_csv(OUT / f"follow_{tag}_by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summ]).to_csv(OUT / f"follow_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.Series(summ).to_string())
    print(Y.round(2).to_string(index=False))


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "reversal":
        reversal()
        sys.exit()
    if k == "follow":
        follow(*sys.argv[2:5])
        sys.exit()
    if k == "forecast":
        forecast()
    elif k == "run":
        run(sys.argv[2])
    elif k == "judge":
        judge(sys.argv[2])
    elif k == "flags":
        _setup()
        S = series(); th = thresholds(S)
        print({k_: round(v, 5) for k_, v in th.items()})
        for name in SETS["sb"][:1] + SETS["call"][:1]:
            dates = np.load(OUT / f"dates_{name}.npy")
            ok = ~np.isnat(dates) & (dates >= np.datetime64("2021-01-01"))
            F = flags_new(dates)
            Fb = E.flags_basic(dates, np.array(["000001"] * dates.shape[0]))
            print(name, {k_: round(float(v[ok].mean()), 4) for k_, v in F.items()},
                  "与 B1 重叠（触发日里同时 B1 的占比）", {k_: round(float((v & Fb["B1"])[ok].sum() / max(v[ok].sum(), 1)), 3) for k_, v in F.items()})
