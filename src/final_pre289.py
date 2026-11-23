# -*- coding: utf-8 -*-
"""第 289 步（研究日志"第 289 步登记"）：2016 年以前的真正样本外——2013–2015 年起息的 1 年期平值 call，推荐规则照搬（规则同第 281 / 288 步）。
建合约、跑都要设 S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext（src/fetch_pre289.py 拼的：2016 年以前的新浪日线 + 现有数据）。
    S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_pre289 same     # 自查 (3)
    （同上）-m src.final_pre289 build [进程数]        # → dl9_callH1315_real.npz
    （同上）-m src.final_pre289 check                 # 自查 (4)：日期对得上、份数
    （同上）-m src.final_pre289 run                   # → runs_h1315.npz
    （同上）-m src.final_pre289 run_b                 # 第 289b 步 → runs_h1315_b.npz；book_b → summary_b.csv、by_year_b.csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_pre289 book    # → summary.csv、by_year.csv
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .p3 import OUTD

OUT = OUTD / "final_pre289"
NAME = "callH1315_real"
KIND = "2013–2015"
PART = "h1315"
MONTHS = [f"{y}-{m:02d}" for y in (2013, 2014, 2015) for m in range(1, 13)]
EV = ((20150615, 20150930), (20160104, 20160107))       # 事先定的两段大行情：股灾两波、熔断
SEED = 2364
DRAWS = 500
BUDGET = 41.5
RULES = ("每 10 天", "每 10 天 + 最后交易日 0.10", "每 15 天 + 最后交易日 0.10", "只在最后交易日检查的 0.05 带")      # 同第 281 / 288 步


def _ext():
    assert "data_ext" in str(C.DATA_DIR), f"要设 S289_DATA_DIR（现在 DATA_DIR = {C.DATA_DIR}）"


def _issue(close, vol, rr, min_after=22):
    """同 p3_step64._issue（每月第一个交易日起息；起息前至少 60 个交易日收益、起息后至少 min_after 天、当天有波动），月份换成 2013–2015。"""
    idx = close.index
    out = {}
    for mth in MONTHS:
        y, m = int(mth[:4]), int(mth[5:])
        sel = idx[(idx.year == y) & (idx.month == m)]
        if len(sel) == 0:
            continue
        t0 = sel[0]
        if rr.index.searchsorted(t0) < 60 or len(idx) - idx.get_loc(t0) < min_after or not np.isfinite(vol.loc[t0]):
            continue
        out[mth] = t0
    return out


def _one(args):
    """同 final_call172._one 的 2016–2017 分支，起息月换成 2013–2015。"""
    from . import final_call172 as F172
    from . import p3_dl9 as D9
    code, sample, kind, market, seed, wins = args
    m = D9._market(code, market, seed)
    if m is None:
        return []
    cl, F, lim, vol = m
    rr = np.log(cl).diff().dropna()
    out = []
    for w, t0 in _issue(cl, vol, rr, 22).items():
        p, Fe, e, end = F172._call_path(cl, vol, F, t0)
        out.append(D9._rec(p, Fe, lim, market == "real", dict(sample=sample, kind=kind, code=code, window=w, seed=seed, market=market, end=end)))
    return out


def _codes():
    from . import grid711 as G
    return pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()


def build(procs=8):
    from multiprocessing import Pool
    from . import final_call172 as F172
    from . import p3_dl9 as D9
    _ext()
    jobs = [(c, "711", KIND, "real", -1, None) for c in _codes()]
    t0 = time.time()
    with Pool(procs, initializer=F172._init_real) as pool:
        recs = [r for rr in pool.imap_unordered(_one, jobs, chunksize=4) for r in rr]
    recs.sort(key=lambda r: (str(r["code"]), str(r["window"])))       # 行序固定（第 288 步的教训：多进程的先后不固定）
    D9._save(recs, NAME)
    print(NAME, len(recs), "份", round(time.time() - t0), "秒", flush=True)


def same(n=30):
    """自查 (3)：用 data_ext 走现有流程重建前 n 只股票的 call172_fresh（起息都在 2018 年以后，250 天波动窗口只用到 2016 年以后的数据），跟现有的逐份比 S、delta、opt。"""
    from . import final_call172 as F172
    from . import final_core as FC
    _ext()
    F172._init_real()
    _, meta = FC.load("call172_fresh")
    with np.load(OUTD / "dl9_call172_fresh.npz") as zz:
        Z = {k: zz[k] for k in ("S", "delta", "opt")}
    key = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(meta.code.astype(str), meta.window.astype(str)))}
    worst, cnt, miss = 0.0, 0, 0
    for c in _codes()[:n]:
        for r in F172._one((c, "711", "其余月份", "real", -1, None)):
            i = key.get((str(r["code"]), str(r["window"])))
            if i is None:
                miss += 1
                continue
            for k in ("S", "delta", "opt"):
                a = np.asarray(r[k], float)
                b = Z[k][i].astype(float)
                m_ = min(len(a), len(b))
                worst = max(worst, float(np.nanmax(np.abs(a[:m_] - b[:m_]))))
            cnt += 1
    print("自查 (3)：对比份数", cnt, "对不上的", miss, "最大差", worst, flush=True)


def load():
    from . import final_core as FC
    from . import final_intraday178 as E
    B, meta = FC.load(NAME)
    Z = E._state_call(B)
    return dict(prod="call", name=NAME, part=PART, B=B, meta=meta, I={}, Z=Z, zak_close=None, idx=np.arange(len(meta)))


def date_mat(D):
    """每份合约每一步对应的日期（股票自己的交易日，从起息日数起）；同时核对 S = 收盘 / 起息日收盘。"""
    from . import stock_pipeline as P
    from .data import blended_hv
    meta = D["meta"]
    live = D["B"]["mask"].numpy() > 0
    S = D["B"]["S"].numpy().astype(np.float64)
    T = live.shape[1]
    out = np.full(live.shape, -1, dtype=np.int64)
    worst = 0.0
    cache = {}
    for i in range(len(meta)):
        c = str(meta.code.iloc[i])
        if c not in cache:
            cl, _ = P._load(c)
            vol = blended_hv(cl)
            cl = cl[vol.notna()]
            cache = {c: cl}
        cl = cache[c]
        y, m = int(meta.window.iloc[i][:4]), int(meta.window.iloc[i][5:])
        sel = np.where((cl.index.year == y) & (cl.index.month == m))[0]
        p0 = int(sel[0])
        L = int(live[i].sum())
        dts = cl.index[p0:p0 + L]
        assert len(dts) == L, (c, meta.window.iloc[i], len(dts), L)
        out[i, :L] = dts.strftime("%Y%m%d").astype(int)
        x = cl.values[p0:p0 + L] / cl.values[p0]
        worst = max(worst, float(np.abs(x - S[i, :L]).max()))
    out[~live] = -1
    return out, worst


def check():
    """自查 (4)：份数（按起息年）、日期对得上（S = 收盘 / 起息日收盘）、到期、停牌。"""
    _ext()
    OUT.mkdir(parents=True, exist_ok=True)
    D = load()
    meta = D["meta"]
    dm, worst = date_mat(D)
    live = D["B"]["mask"].numpy() > 0
    print("份数", len(meta), "按起息年", meta.window.str[:4].value_counts().sort_index().to_dict(), "股票数", meta.code.nunique(), flush=True)
    print("S 跟 收盘 / 起息日收盘 的最大差", worst, "；起息日最早 / 最晚", dm[:, 0].min(), dm[:, 0].max(), "；最后一天最晚", dm.max(), flush=True)
    gap = []
    for i in range(len(meta)):
        d = pd.to_datetime(dm[i, live[i]].astype(str))
        gap.append(int((np.diff(d.values).astype("timedelta64[D]").astype(int) > 10).sum()))
    gap = np.array(gap)
    print("存续期里有 > 10 天停牌的合约", int((gap > 0).sum()), "份（", round(float((gap > 0).mean()) * 100, 1), "%）", flush=True)
    np.save(OUT / "dm.npy", dm)


def run():
    from . import final_intraday178 as E
    from .final_tplus201 import _phase
    from .final_wk257 import last_days
    _ext()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    L = last_days()
    D = load()
    N_ = D["B"]["S"].shape[0]
    live = D["B"]["mask"].numpy() > 0
    dm, worst = date_mat(D)
    assert worst < 1e-4, worst
    mk = torch.from_numpy(np.isin(dm, L) & live)
    drop = np.zeros(dm.shape, bool)
    for a, b in EV:
        drop |= (dm >= a) & (dm <= b)
    z = {}
    with torch.no_grad():
        o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
        g0 = o0["pd"].double().numpy()
        specs = {RULES[0]: (dict(n=10, phase=_phase(10, NAME, N_)), None),
                 RULES[1]: (dict(n=10, phase=_phase(10, NAME, N_)), 0.10),
                 RULES[2]: (dict(n=15, phase=_phase(15, NAME, N_)), 0.10),
                 RULES[3]: (dict(n=10 ** 7, phase=0), 0.05)}
        for lab, (prm, h) in specs.items():
            o = E.pnl(D, "every_r", prm, intra=False, idle=0, ret_daily=True, **({} if h is None else dict(band_close=(mk, h))))
            dd = (o["pd"].double().numpy() - g0) * 1e4
            z[f"d|{lab}"] = dd.sum(1)
            z[f"x|{lab}"] = np.where(drop, 0.0, dd).sum(1)
            z[f"ntr|{lab}"] = o["ntr"].double().numpy()
            z[f"c|{lab}"] = o["c"].double().numpy()
            z[f"dd|{lab}"] = dd.astype(np.float32)
            print(lab, round(float(z[f"d|{lab}"].mean()), 2), flush=True)
    z["c0"] = o0["c"].double().numpy()
    z["p0"] = o0["p"].double().numpy()
    z["days"] = live.sum(1)
    z["window"] = D["meta"].window.astype(str).values
    z["code"] = D["meta"].code.astype(str).values
    z["dm"] = dm
    np.savez_compressed(OUT / f"runs_{PART}.npz", **z)


RULES_B = ("每 5 天 + 最后交易日 0.05", "每 5 天 + 最后交易日 0.10", "每 7 天 + 最后交易日 0.05", "每 7 天 + 最后交易日 0.10",
           "每 10 天 + 最后交易日 0.05", "每天检查的 0.05 带（30 天上限）")      # 第 289b 步（描述）：同第 281b 步的格子（每 10 天 + 0.10 第 289 步已有）


RULES_C = ("每 20 天 + 最后交易日 0.075", "每 15 天 + 最后交易日 0.075")      # 第 303 步：50 只推荐那一片的另外两格


def run_c():
    """第 303 步：同 run_b 的写法，规则换成 RULES_C。"""
    global RULES_B
    keep = RULES_B
    RULES_B = RULES_C
    try:
        run_b(tag="_c")
    finally:
        RULES_B = keep


def run_b(tag="_b"):
    """第 289b 步：2013–2015 年要多勤才过（描述；规则同第 281b 步，每天检查的带同 final_tenor281：dtol h = 0.05、idle = 30、第一次 30 天点强制调）。"""
    from . import final_intraday178 as E
    from .final_tplus201 import _phase
    from .final_wk257 import last_days
    _ext()
    torch.set_num_threads(4)
    L = last_days()
    D = load()
    N_ = D["B"]["S"].shape[0]
    live = D["B"]["mask"].numpy() > 0
    dm, worst = date_mat(D)
    assert worst < 1e-4, worst
    mk = torch.from_numpy(np.isin(dm, L) & live)
    drop = np.zeros(dm.shape, bool)
    for a, b in EV:
        drop |= (dm >= a) & (dm <= b)
    ph30 = _phase(30, NAME, N_)
    first = (30 - ph30) % 30
    first[first == 0] = 30
    fc = np.zeros(live.shape, dtype=bool)
    fc[np.arange(N_), np.minimum(first, live.shape[1] - 1)] = True
    fc &= live
    z = {}
    with torch.no_grad():
        o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
        g0 = o0["pd"].double().numpy()
        for lab in RULES_B:
            if lab.startswith("每天检查"):
                o = E.pnl(D, "dtol", dict(h=0.05), intra=False, idle=30, ret_daily=True, force_close=torch.from_numpy(fc))
            else:
                n = int(lab.split()[1]); h = float(lab.split()[-1])
                o = E.pnl(D, "every_r", dict(n=n, phase=_phase(n, NAME, N_)), intra=False, idle=0, ret_daily=True, band_close=(mk, h))
            dd = (o["pd"].double().numpy() - g0) * 1e4
            z[f"d|{lab}"] = dd.sum(1)
            z[f"x|{lab}"] = np.where(drop, 0.0, dd).sum(1)
            z[f"ntr|{lab}"] = o["ntr"].double().numpy()
            z[f"c|{lab}"] = o["c"].double().numpy()
            print(lab, round(float(z[f"d|{lab}"].mean()), 2), flush=True)
    z["c0"] = o0["c"].double().numpy()
    z["days"] = live.sum(1)
    z["window"] = D["meta"].window.astype(str).values
    z["code"] = D["meta"].code.astype(str).values
    np.savez_compressed(OUT / f"runs_{PART}{tag}.npz", **z)


def run_risk():
    """第 292b 步：第 282 步的 R1 风险带（只在最后交易日检查，|q − δ| × S × σ > h₀ × 倍数 才调回 δ；h₀ 用第 282 步的 calib.json）放到 2013–2015 年。"""
    import json
    from . import final_intraday178 as E
    from .final_wk257 import last_days
    _ext()
    torch.set_num_threads(4)
    h0 = json.load(open(OUTD / "final_risk282" / "calib.json"))["h0"]
    L = last_days()
    D = load()
    live = D["B"]["mask"].numpy() > 0
    dm, worst = date_mat(D)
    assert worst < 1e-4, worst
    mk = torch.from_numpy(np.isin(dm, L) & live)
    drop = np.zeros(dm.shape, bool)
    for a, b in EV:
        drop |= (dm >= a) & (dm <= b)
    Ssd = (D["B"]["S"].double() * D["B"]["sd"].double()).clamp(min=1e-6)
    z = {}
    with torch.no_grad():
        o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
        g0 = o0["pd"].double().numpy()
        for mlt in (0.8, 1.0):
            lab = f"风险带 h₀×{mlt:g}"
            o = E.pnl(D, "every_r", dict(n=10 ** 7, phase=0), intra=False, idle=0, ret_daily=True, band_close=(mk, (h0 * mlt) / Ssd))
            dd = (o["pd"].double().numpy() - g0) * 1e4
            z[f"d|{lab}"] = dd.sum(1)
            z[f"x|{lab}"] = np.where(drop, 0.0, dd).sum(1)
            z[f"ntr|{lab}"] = o["ntr"].double().numpy()
            z[f"c|{lab}"] = o["c"].double().numpy()
            print(lab, round(float(z[f"d|{lab}"].mean()), 2), flush=True)
    z["c0"] = o0["c"].double().numpy()
    z["days"] = live.sum(1)
    z["window"] = D["meta"].window.astype(str).values
    z["code"] = D["meta"].code.astype(str).values
    np.savez_compressed(OUT / f"runs_{PART}_risk.npz", **z)


def book_big():
    """第 300 步（描述）：同第 289 / 289b 步的逐份结果，按同一套抽法（种子 2364）抽 150、200 只。"""
    rows = []
    for tag, rules in (("", RULES), ("_b", RULES_B)):
        z = dict(np.load(OUT / f"runs_{PART}{tag}.npz", allow_pickle=True))
        w = z["window"].astype(str)
        wins = sorted(set(w))
        perm = _perm(w, wins)
        yr = np.array([int(v[:4]) for v in wins])
        uy = np.unique(yr)
        okf = lambda A_: (np.quantile(A_, 0.05) >= -BUDGET) and (A_.mean() >= 0)
        for lab in rules:
            d, x = z[f"d|{lab}"], z[f"x|{lab}"]
            for nb in (50, 100, 150, 200):
                V = np.array([d[np.where(w == wv)[0][perm[wv][:, :nb]]].mean(1) for wv in wins])
                Vx = np.array([x[np.where(w == wv)[0][perm[wv][:, :nb]]].mean(1) for wv in wins])
                rb = np.random.default_rng(2891)
                rows.append(dict(rule=lab, n=nb, mean=V.mean(), sd=V.std(), q05=np.quantile(V, 0.05), q05_x=np.quantile(Vx, 0.05), worst_batch=V.mean(1).min(),
                                 p_batch=np.mean([okf(V[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)]),
                                 p_year=np.mean([okf(V[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "summary_big.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(G.round(1).to_string(index=False))


def _perm(w, wins):
    rs = np.random.default_rng(SEED)
    return {wv: np.argsort(rs.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}


def book(tag=""):
    z = dict(np.load(OUT / f"runs_{PART}{tag}.npz", allow_pickle=True))
    rules = RULES if tag == "" else (RULES_B if tag == "_b" else (RULES_C if tag == "_c" else ("风险带 h₀×0.8", "风险带 h₀×1")))
    w = z["window"].astype(str)
    wins = sorted(set(w))
    perm = _perm(w, wins)
    c0, days = z["c0"], z["days"]
    yr = np.array([int(v[:4]) for v in wins])
    uy = np.unique(yr)
    okf = lambda A: (np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0)
    rows, yrows = [], []
    for lab in rules:
        d, x, ntr, c = z[f"d|{lab}"], z[f"x|{lab}"], z[f"ntr|{lab}"], z[f"c|{lab}"]
        for nb in (50, 100):
            V, Vx = [], []
            for wv in wins:
                ii = np.where(w == wv)[0]
                pl = ii[perm[wv][:, :min(nb, len(ii))]]
                V.append(d[pl].mean(1))
                Vx.append(x[pl].mean(1))
            V, Vx = np.array(V), np.array(Vx)
            rb = np.random.default_rng(2891)
            row = dict(rule=lab, n=nb, mean=V.mean(), sd=V.std(), q05=np.quantile(V, 0.05), mean_x=Vx.mean(), q05_x=np.quantile(Vx, 0.05),
                       tr=((ntr - 1).clip(min=0) / days * 252).mean(), cost=c.mean() / c0.mean(), c0_bp=c0.mean() * 1e4, nwin=len(wins),
                       min_names=int(min((w == wv).sum() for wv in wins)),
                       p_batch=np.mean([okf(V[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)]),
                       p_year=np.mean([okf(V[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)]),
                       p_batch_x=np.mean([okf(Vx[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)]))
            rows.append(row)
            for y in uy:
                m = yr == y
                yrows.append(dict(rule=lab, n=nb, year=int(y), mean=V[m].mean(), sd=V[m].std(), q05=np.quantile(V[m], 0.05), mean_x=Vx[m].mean(), q05_x=np.quantile(Vx[m], 0.05),
                                  worst_batch=V[m].mean(1).min(), nwin=int(m.sum())))
    G = pd.DataFrame(rows)
    Y = pd.DataFrame(yrows)
    G.to_csv(OUT / f"summary{tag}.csv", index=False, encoding="utf-8-sig")
    Y.to_csv(OUT / f"by_year{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(G.round(2).to_string(index=False))
    print(Y.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "same":
        same()
    elif cmd == "check":
        check()
    elif cmd == "run":
        run()
    elif cmd == "run_b":
        run_b()
    elif cmd == "book_b":
        book("_b")
    elif cmd == "run_c":
        run_c()
    elif cmd == "book_c":
        book("_c")
    elif cmd == "book_big":
        book_big()
    elif cmd == "run_risk":
        run_risk()
    elif cmd == "book_risk":
        book("_risk")
    else:
        book()
