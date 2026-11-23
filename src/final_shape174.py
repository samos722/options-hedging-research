"""第 174 步（研究日志第 174 步登记）：多种曲面形状混在一起训练，网络看得到 / 看不到曲面参数，检验"新曲面也能给出带"。

形状：在第 146 步的倾斜曲面上改两处——微笑强度 s（iv'(κ) = 平值 × (iv(κ) / 平值)^s）、期限斜率 t（各期限平值 / 12 个月平值 = 现在比例的 t 次方）；
(s, t) = (1, 1) 就是现在的倾斜曲面（表名后缀 tilt）。模拟器同第 173b 步（σ_ts 每天重算），每份合约用自己那种形状的表和局部波动网格。

S122_MODEL=lv S122_CAP=1 python -m src.final_shape174 arb            # 每种形状的 SVI 无套利、局部方差检查 → p3/final_shape174/arb.csv
S122_MODEL=lv S122_CAP=1 python -m src.final_shape174 selfcheck      # (1, 1) 用新代码重建一档表、网格，跟现有的比
S122_MODEL=lv S122_CAP=1 python -m src.final_shape174 tables [进程数] # 12 种新形状的表（24 张 / 种）和局部波动网格
S122_MODEL=lv S122_CAP=1 python -m src.final_shape174 data [进程数]   # → dl9_sb_SH174_{train,val}、dl9_sb_SH174_test_{形状}，另存 *_extra.npz（vega、s、t）
"""
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import p3_lv as L
from .p3 import OUTD

OUT = OUTD / "final_shape174"
BASE_SHAPE = L.SHAPE.copy()                                  # 各期限平值 / 12 个月平值（第 78 步）
TRAIN_SHAPES = [(s, t) for s in (0.5, 1.0, 1.5) for t in (0.0, 1.0, 2.0)]
TEST_SHAPES = [(0.75, 0.5), (1.25, 0.5), (0.75, 1.5), (1.25, 1.5)]
ALL_SHAPES = TRAIN_SHAPES + TEST_SHAPES
BASE = (1.0, 1.0)
PERIOD = "2016–2020"
SHORT = 20


def tag(s, t):
    return f"s{s:g}t{t:g}"


def suffix(s, t):
    return "tilt" if (s, t) == BASE else f"tilt_{tag(s, t)}"


def grid_path(s, t):
    return OUTD / ("dl16_lvgrid_tilt.npz" if (s, t) == BASE else f"dl16_lvgrid_tilt_{tag(s, t)}.npz")


def set_shape(s, t, suf=None):
    """进程里换成形状 (s, t)：倾斜的微笑再按 s 变形、期限比例取 t 次方、表名后缀。"""
    from . import p3_step146 as S146
    S146.patch()
    L.SHAPE = BASE_SHAPE ** t
    base = S146.smile_iv_tilt
    if s == 1.0:
        L.smile_iv = base
    else:
        def smile_s(z, scale, T, kgrid, _b=base, _s=s):
            iv = np.asarray(_b(z, scale, T, kgrid), float)
            a = float(_b(z, scale, T, [0.0])[0])
            return a * (iv / a) ** _s
        L.smile_iv = smile_s
    sf = suf or suffix(s, t)
    L._suffix = lambda period=None, _sf=sf: _sf


# ───────────────────────── 检查：无套利、局部方差 ─────────────────────────
def _arb_one(args):
    from . import p3_dl16 as D16
    s, t = args
    set_shape(s, t)
    rows = []
    for v in (0.15, 0.40, 0.85):
        lv, sv = L.local_vol(v)
        bf, ca = sv.butterfly(), sv.calendar()
        g = np.array([lv(D16.XG, d / C.DAYS) for d in range(0, D16.NDAY, 10)])
        core = (D16.XG >= 0.6) & (D16.XG <= 1.3)                           # 雪球有影响的价格段（敲入线 0.75、敲出线 1.0 附近）
        gc = g[:, core]
        rows.append(dict(s=s, t=t, vol=v, butterfly_min=float(min(bf.values())), calendar_min=float(min(ca.values())),
                         lv_min=float(np.nanmin(g)), lv_max=float(np.nanmax(g)), lv_nan=int(np.isnan(g).sum()),
                         core_lv_min=float(gc.min()), core_lv_max=float(gc.max()), core_clipped=float(((gc <= 0.0051) | (gc >= 2.999)).mean()),
                         atm_1m=float(v * L.SHAPE[0])))
    return rows


def arb(procs=7):
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(procs) as pool:
        R = pd.DataFrame([r for rr in pool.map(_arb_one, ALL_SHAPES) for r in rr])
    R.to_csv(OUT / "arb.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))


def selfcheck():
    """(1, 1) 用 set_shape 重建 vol 40%、票息 0 的一档表和局部波动网格，跟现有的倾斜表、网格逐点比。"""
    from . import p3_dl16 as D16
    set_shape(*BASE, suf="tilt")
    v = 0.40
    out = L.slice_tables(v, 0.0, period=PERIOD)
    with np.load(C.TABLE_DIR / "snowball_lvtilt_c0.npz") as z:
        j = int(np.argmin(np.abs(z["vols"] - v)))
        d = {k: float(np.abs(out[k] - z[k][j]).max()) for k in L.KEYS}
    _, g = D16._grid_one(v)
    with np.load(OUTD / "dl16_lvgrid_tilt.npz") as z:
        j = int(np.argmin(np.abs(z["vols"] - v)))
        dg = float(np.abs(g - z["sig"][j]).max())
    print("表（vol 40%、票息 0）跟现有倾斜表的最大差：", d, "；局部波动网格最大差：", dg)


# ───────────────────────── 建表、局部波动网格 ─────────────────────────
def _table_task(args):
    s, t, v, c = args
    set_shape(s, t)
    t0 = time.time()
    return s, t, v, c, L.slice_tables(v, c, period=PERIOD), time.time() - t0


def _grid_task(args):
    from . import p3_dl16 as D16
    s, t, v = args
    set_shape(s, t)
    return s, t, v, D16._grid_one(v)[1]


def _save_tables(s, t, res):
    vols = np.array(C.VOL_GRID)
    for c in (0.0, C.SB_C_REF):
        arr = {k: np.stack([res[(v, c)][k] for v in vols]) for k in L.KEYS}
        for tg in ("pre", "post"):                                         # 同 p3_lv.add_greeks
            arr[f"{tg}_gamma"] = np.gradient(arr[f"{tg}_delta"].astype(float), L.XS, axis=2).astype(np.float32)
            arr[f"{tg}_vega"] = np.gradient(arr[f"{tg}_value"].astype(float), vols, axis=0).astype(np.float32)
        path = C.TABLE_DIR / f"snowball_lv{suffix(s, t)}_c{int(round(c * 100))}.npz"
        np.savez_compressed(path, vols=vols, days=L.DAYS, xs=L.XS, coupon=c, **arr)
        print("saved", path, flush=True)


def tables(procs=7):
    from . import p3_dl16 as D16
    done = lambda sh: all((C.TABLE_DIR / f"snowball_lv{suffix(*sh)}_c{c}.npz").exists() for c in (0, int(round(C.SB_C_REF * 100))))
    shapes = [sh for sh in ALL_SHAPES if sh != BASE and not done(sh)]           # 已经建好的形状跳过（可以中断后接着建）
    gshapes = [sh for sh in ALL_SHAPES if sh != BASE and not grid_path(*sh).exists()]
    vols = list(C.VOL_GRID)
    print("要建表的形状：", [tag(*sh) for sh in shapes], "；要建网格的：", [tag(*sh) for sh in gshapes], flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        G = {}
        for s, t, v, sig in pool.imap_unordered(_grid_task, [(s, t, v) for s, t in gshapes for v in vols]):
            G.setdefault((s, t), {})[v] = sig
            if len(G[(s, t)]) == len(vols):
                np.savez_compressed(grid_path(s, t), vols=np.array(vols), xs=D16.XG, sig=np.stack([G[(s, t)][v] for v in vols]))
                print("网格", tag(s, t), round(time.time() - t0), "秒", flush=True)
                del G[(s, t)]
        res = {}
        tasks = [(s, t, v, c) for s, t in shapes for c in (0.0, C.SB_C_REF) for v in vols]
        for s, t, v, c, out, sec in pool.imap_unordered(_table_task, tasks):
            res.setdefault((s, t), {})[(v, c)] = out
            print(f"  {tag(s, t)} vol {v:.2f} 票息 {c:.2f}：{sec:.0f} 秒（累计 {time.time() - t0:.0f} 秒）", flush=True)
            if len(res[(s, t)]) == 2 * len(vols):
                _save_tables(s, t, res.pop((s, t)))


# ───────────────────────── 模拟数据 ─────────────────────────
def assign(code, window, seed):
    """训练、验证合约分到 9 种训练形状之一：按（股票、窗口、种子）的 CRC32 取模（固定、可重现）。"""
    return zlib.crc32(f"{code}|{window}|{seed}|174".encode()) % len(TRAIN_SHAPES)


def _init_data(s, t):
    from . import final_ts173 as T
    from . import p3_dl16 as D16
    set_shape(s, t)
    L.initw_lv()                                                          # 雪球表换成这个形状的局部波动表
    D16._G["g"] = dict(np.load(grid_path(s, t)))
    T._S.update(short=SHORT, phi=T._phi())


def _one(args):
    """同 final_ts173._one_sim，只出分到这个形状的合约；另存 vega、s、t。"""
    from . import final_ts173 as T
    from . import p3_dl9 as D9
    from . import report_snowball as RS
    from . import stock_pipeline as P
    from .call_compare import _windows
    from .data import blended_hv
    code, sample, kind, wins, seeds, s, t, k_shape = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    adv = amount.rolling(20, min_periods=5).mean().shift(1)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if w not in wins:
            continue
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is None:
            continue
        t0 = widx[0]
        v0 = float(vol.loc[t0])
        salt = sum(ord(ch) for ch in w)
        for sd in seeds:
            if k_shape is not None and assign(code, w, sd) != k_shape:
                continue
            cl, lim, sg, nfb = T.simulate_ts(close, code, t0, v0, sd, salt)
            sgn = np.sign(np.log(cl).diff().fillna(0.0))
            F = {"adv": adv.reindex(cl.index), "fz": pd.Series(np.where(lim.values != 0, sgn.values, 0.0), index=cl.index),
                 "dir_snowball": pd.Series(0.0, index=cl.index)}
            p, Fe, e, end = RS._contract_path(cl, sg, F, t0)
            r = D9._rec(p, Fe, lim, False, dict(sample=sample, kind=kind, code=code, window=w, seed=sd, market=f"SH174_{tag(s, t)}", end=end))
            r["vega"] = p["vega"].values.astype(np.float32)
            r["shape"] = (s, t)
            out.append(r)
    return out


def _save(recs, name):
    from . import p3_dl4 as D4
    from . import p3_dl9 as D9
    D9._save(recs, name)
    n = len(recs)
    vega = np.zeros((n, D4.TMAX), np.float32)
    for i, r in enumerate(recs):
        T = min(len(r["vega"]), D4.TMAX)
        vega[i, :T] = r["vega"][:T]
    st = np.array([r["shape"] for r in recs], np.float32)
    np.savez_compressed(OUTD / f"dl9_{name}_extra.npz", vega=vega, s=st[:, 0], t=st[:, 1])


def data(procs=7):
    from . import grid711 as G
    from . import p3_dl16 as D16
    from .clv_holdout import holdout_codes
    from .p3_step55 import TEST
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    t00 = time.time()
    for name, wins_seeds in (("train", ((D16.TRAIN_JAN, "1 月起息"), (D16.TRAIN_JUL, "7 月起息"), D16.TRAIN_SEEDS)),
                             ("val", ((D16.TRAIN_JAN, "1 月起息"), (D16.TRAIN_JUL, "7 月起息"), (D16.VAL_SEED,)))):
        (wj, kj), (wl, kl), seeds = wins_seeds
        recs = []
        for k, (s, t) in enumerate(TRAIN_SHAPES):
            jobs = [(c, "711", kj, wj, seeds, s, t, k) for c in main] + [(c, "711", kl, wl, seeds, s, t, k) for c in main]
            with Pool(procs, initializer=_init_data, initargs=(s, t)) as pool:
                part = [r for rr in pool.imap_unordered(_one, jobs, chunksize=4) for r in rr]
            recs += part
            print(f"  {name} {tag(s, t)}：{len(part)} 份（累计 {time.time() - t00:.0f} 秒）", flush=True)
        _save(recs, f"sb_SH174_{name}")
        del recs
    for s, t in ALL_SHAPES:                                                # 检验：每种形状一份，711 只 1 月起息，种子 4
        jobs = [(c, "711", "1 月起息", TEST[("711", "1 月起息")], (D16.TEST_SEED,), s, t, None) for c in main]
        with Pool(procs, initializer=_init_data, initargs=(s, t)) as pool:
            recs = [r for rr in pool.imap_unordered(_one, jobs, chunksize=4) for r in rr]
        _save(recs, f"sb_SH174_test_{tag(s, t)}")
        print(f"  test {tag(s, t)}：{len(recs)} 份（累计 {time.time() - t00:.0f} 秒）", flush=True)




# ───────────────────────── 网络的额外输入 ─────────────────────────
ARMS = {"v8r": (), "v8p": ("s", "t"), "v8g": ("hs", "vega"), "v8pg": ("s", "t", "hs", "vega")}


def nfeat(arm):
    return 5 + len(ARMS[arm])


def extra(name, B, arm, s=None, t=None, vega=None):
    """arm 的额外输入（N × T × k，float32 张量）：s − 1、t − 1（形状参数居中）；WW 半宽 × 10（截到 0–2）；vega（截到 ±2）。
    训练、验证、模拟检验集从 dl9_{name}_extra.npz 读；真实回测传 s、t、vega 进来。"""
    import torch
    cols = ARMS[arm]
    if not cols:
        return None
    N, T = B["S"].shape
    if s is None:
        with np.load(OUTD / f"dl9_{name}_extra.npz") as z:
            s, t, vega = z["s"], z["t"], z["vega"]
    s = np.broadcast_to(np.asarray(s, np.float32).reshape(-1, 1), (N, T)) if np.ndim(s) <= 1 else s
    t = np.broadcast_to(np.asarray(t, np.float32).reshape(-1, 1), (N, T)) if np.ndim(t) <= 1 else t
    f = {"s": s - 1.0, "t": t - 1.0, "hs": np.clip(B["hs"].numpy() * 10.0, 0.0, 2.0), "vega": np.clip(np.asarray(vega, np.float32), -2.0, 2.0)}
    return torch.from_numpy(np.ascontiguousarray(np.stack([f[c] for c in cols], -1), dtype=np.float32))


# ───────────────────────── 评价 ─────────────────────────
def real_vega(n):
    """真实回测的 vega 输入：原形状（倾斜表）在 σ_ts（第 173 步，短期 20 日）处的 vega，按 dl9_sb_final_{n} 的顺序 → OUT/real_vega_{n}.npz。"""
    f = OUT / f"real_vega_{n}.npz"
    if f.exists():
        return np.load(f)["vega"]
    from . import final_b as FB
    from . import final_dh as DH
    from . import final_ts173 as T
    from . import stock_pipeline as P
    DH._init_real()
    tab = P._G["tables"]["snowball"]
    g, meta = FB.load(n)
    rm = pd.read_csv(OUTD / f"dl9_sb_final_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    key = lambda mm: mm["sample"] + "|" + mm["kind"] + "|" + mm["code"] + "|" + mm["window"]
    jj = pd.Series(np.arange(len(meta)), index=key(meta)).loc[key(rm)].values
    with np.load(T.OUT / f"ts{SHORT}_targets_{n}.npz") as z:
        vts = np.empty_like(z["vol"])
        vts[jj] = z["vol"]
    Tn = g["S"].shape[1]
    live = (g["mask"] > 0) & ~((g["roll"] > 0) & (np.arange(Tn)[None, :] > 0))
    i, t = np.where(live)
    vg = np.zeros(g["S"].shape, np.float32)
    vg[i, t] = T._greek(tab, "vega", g["ki"][i, t] > 0, vts[i, t].astype(np.float64), g["d"][i, t], g["x"][i, t].astype(np.float64), g["cp"][i, t].astype(np.float64))
    out = vg[jj]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, vega=out)
    return out


def _ens_models():
    from . import final_dh as DH
    from . import final_eval as FE
    arms = tuple(ARMS)
    M = {(a, k): DH.load_model(f"ntb_cao_s{k}_{a}", DH.best_epoch(f"ntb_cao_s{k}_{a}")) for a in arms for k in range(3)}
    E = {a: FE.Ensemble([M[(a, k)] for k in range(3)]) for a in arms}
    E["v7"] = FE.Ensemble([DH.load_model(f"ntb_cao_s{k}_v7", DH.best_epoch(f"ntb_cao_s{k}_v7")) for k in range(5)])
    E["v2"] = FE.Ensemble([DH.load_model(f"ntb_cao_s{k}_v2", DH.best_epoch(f"ntb_cao_s{k}_v2")) for k in range(5)])
    return M, E


def evaluate():
    """模型里：13 种形状的检验集（4 种没见过）；真实："2021 年以后"四组 + 711 只三组合起来。→ OUT/eval174.csv、select.json"""
    import json
    import torch
    from . import final_core as FC
    from . import final_eval as FE
    from . import final_ts173 as T
    torch.set_num_threads(4)
    M, E = _ens_models()
    arms = tuple(ARMS)
    rows = []

    def with_x(name, B, a, **kw):
        X = extra(name, B, a, **kw)
        return B if X is None else dict(B, F=torch.cat([B["F"], X], -1))

    for s, t in ALL_SHAPES:
        name = f"sb_SH174_test_{tag(s, t)}"
        B, meta = FC.load(name)
        res = {}
        with torch.no_grad():
            res["每日 delta"] = FC.pnl(B, "daily", main=True)
            res["对称 WW 带"] = FC.pnl(B, "ww", main=True)
            res["不交易带 _v7 集成"] = FC.pnl(B, "net", E["v7"], main=True)
            for a in arms:
                Ba = with_x(name, B, a)
                res[f"{a} 集成"] = FC.pnl(Ba, "net", E[a], main=True)
                for k in range(3):
                    res[f"{a} 种子 {k}"] = FC.pnl(Ba, "net", M[(a, k)], main=True)
        lab = "没见过的形状" if (s, t) in TEST_SHAPES else "训练形状"
        rows += [dict(r, s=s, t=t) for r in T._score_rows(res, None, FE.own_ret(B), "每日 delta", [(tag(s, t), np.arange(len(meta)))], lab)]
        del B, res
    comb = {}
    for name in ("sb_final_real", "sb_final_fresh"):
        n = name.replace("sb_final_", "")
        B, meta = FC.load(name)
        with np.load(T.OUT / f"ts{SHORT}_targets_{n}.npz") as z:
            F = B["F"].clone()
            F[..., 2] = torch.from_numpy(z["vol"])
            Bts = dict(B, delta=torch.from_numpy(z["delta"]), hs=torch.from_numpy(z["hs"]), F=F)
        vg = real_vega(n)
        res = {}
        with torch.no_grad():
            res["每日 delta"] = FC.pnl(B, "daily", main=True)
            res["对称 WW 带"] = FC.pnl(B, "ww", main=True)
            res["期限结构 delta"] = FC.pnl(Bts, "daily", main=True)
            res["期限结构 delta + WW 带"] = FC.pnl(Bts, "ww", main=True)
            res["不交易带 _v2 集成"] = FC.pnl(B, "net", E["v2"], main=True)
            res["不交易带 _v7 集成"] = FC.pnl(Bts, "net", E["v7"], main=True)
            for a in arms:
                Ba = with_x(name, Bts, a, s=np.ones(len(meta)), t=np.ones(len(meta)), vega=vg)
                res[f"{a} 集成"] = FC.pnl(Ba, "net", E[a], main=True)
                for k in range(3):
                    res[f"{a} 种子 {k}"] = FC.pnl(Ba, "net", M[(a, k)], main=True)
        groups = []
        for smp, knd in FE.GROUPS_LATE:
            if (name == "sb_final_real") != (knd != FE.LATE):
                continue
            idx = np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0] if knd == FE.LATE else \
                np.where(((meta["sample"].astype(str) == smp) & (meta.kind == knd)).values)[0]
            groups.append((f"{smp} {knd}", idx))
        rows += T._score_rows(res, None, FE.own_ret(B), "每日 delta", groups, "真实")
        for lab, idx in groups:
            if lab.startswith("711"):
                for h, o in res.items():
                    comb.setdefault(h, []).append((o["p"].numpy()[idx] * 1e4, o["c"].numpy()[idx] * 1e4))
        del B, Bts, res
    P0 = np.concatenate([a for a, _ in comb["每日 delta"]])
    C0 = np.concatenate([c for _, c in comb["每日 delta"]])
    for h, parts in comb.items():
        x, c = np.concatenate([a for a, _ in parts]), np.concatenate([c for _, c in parts])
        rows.append(dict(data="真实", group="711 只三组合起来", rule=h, n=len(x), score=x.mean() - 1.5 * x.std(),
                         d_score=(x.mean() - 1.5 * x.std()) - (P0.mean() - 1.5 * P0.std()), 省成本=C0.mean() - c.mean(),
                         不含成本均值=(x.mean() - P0.mean()) - (C0.mean() - c.mean()), 波动=-1.5 * (x.std() - P0.std()), sd=x.std(),
                         最差5pct差=FC.cvar(x) - FC.cvar(P0)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "eval174.csv", index=False, encoding="utf-8-sig")
    H = R[(R.data == "没见过的形状") & R.rule.str.endswith("集成")].groupby("rule").d_score.mean()
    sel = dict(held_out_mean=H.round(3).to_dict(), selected=str(H.drop("不交易带 _v7 集成", errors="ignore").idxmax()))
    json.dump(sel, open(OUT / "select.json", "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(sel, ensure_ascii=False))
    show = ["对称 WW 带", "期限结构 delta + WW 带", "不交易带 _v2 集成", "不交易带 _v7 集成"] + [f"{a} 集成" for a in arms]
    print(R[R.rule.isin(show)].pivot_table(index="rule", columns=["data", "group"], values="d_score").round(1).T.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    {"arb": lambda: arb(arg), "selfcheck": selfcheck, "tables": lambda: tables(arg), "data": lambda: data(arg), "evaluate": evaluate}[cmd]()
