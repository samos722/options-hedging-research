# -*- coding: utf-8 -*-
"""第 293c 步（研究日志"第 293c 步登记"）：按第二十五轮核对改正第 293 步的退市股数据和做法后重跑。
改的：(1) 退市股的复权价是第一阶段 src/delisted.py::fix_from_raw 用不复权价重建的——单日涨跌超过"涨跌幅 + 1%"一律当除权、收益记 0，
把退市整理期首日的暴跌、低价股按分取整后超过阈值的真实涨跌停也抹掉了；这里恢复两类：数据最后 40 个交易日里被记 0 的日子、
以及变动不超过"前收 × 涨跌幅（四舍五入到分）+ 1 分"的日子（真实涨跌停），其余（送转、长期停牌后复牌）照旧记 0；
(2) 去掉 B 股（200 开头，711 只里没有 B 股）；(3) 补建 1 月、7 月起息的那几批（同 call172_real 的取窗）；
(4) 规则加上 50 只推荐里的每 20 天 + 0.075、每 15 天 + 0.075（711 只这两格另跑）。
data_ext3/ = data_ext/ + 改正后的退市股日线。data/、data_ext/、data_ext2/ 都不改。
    /Users/yrx/opt/anaconda3/bin/python -m src.final_delist293c setup
    S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext3 S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_delist293c build [进程数]
    （同上）-m src.final_delist293c check
    （同上）-m src.final_delist293c run <part>
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_delist293c run711 <part>      # 711 只补两格
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_delist293c book
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_delist293 as D3
from .config import ROOT
from .p3 import OUTD

EXT = ROOT / "data_ext"
EXT3 = ROOT / "data_ext3"
SPLIT = ("stocks", "stocks_raw", "stocks_ohlc")
OUT = OUTD / "final_delist293" / "c"
NAMES = {"h1617": "call293c_h1617", "fresh": "call293c_fresh", "real": "call293c_real"}
SEED = 2393
DRAWS = 500
BUDGET = 41.5
LATE0 = "2021-01"
RULES = D3.RULES + ("每 20 天 + 最后交易日 0.075", "每 15 天 + 最后交易日 0.075")
EXTRA = RULES[4:]
KEYS_OF = {"h1617": ("h1617",), "early": ("fresh",), "late": ("real", "fresh")}


def codes():
    return [c for c in D3.codes() if not c.startswith("200")]


def _fix(c):
    """改正后的复权收盘（起点 100）和修正的天数。"""
    raw = pd.read_csv(ROOT / "data" / "stocks_delisted_raw" / f"{c}.csv")
    raw = raw[raw.close > 0].reset_index(drop=True)
    old = pd.read_csv(ROOT / "data" / "stocks_delisted" / f"{c}.csv")
    old = old[old.close > 0].reset_index(drop=True)
    assert list(raw.date) == list(old.date), c
    px = raw.close.astype(float)
    r = px.pct_change()
    gem = c.startswith(("300", "301", "302"))
    pct = np.where(gem & (pd.to_datetime(raw.date) >= "2020-08-24"), 0.20, 0.10)
    ex = (r.abs() > pct + 0.01).values
    r0 = r.where(~ex, 0.0).fillna(0.0)
    rebuilt = 100 * (1 + r0).cumprod()
    err = float(np.abs(rebuilt.values / old.close.values - 1).max())          # 原数据就是这样重建的（自查）
    n_after = len(raw) - 1 - np.arange(len(raw))
    prev = px.shift(1).values
    lim_move = np.round(prev * pct, 2) + 0.01 + 1e-9
    true_limit = np.abs(px.values - prev) <= lim_move
    restore = ex & ((n_after <= 40) | true_limit)
    r1 = r.where(~ex | restore, 0.0).fillna(0.0)
    out = old.copy()
    out["close"] = (100 * (1 + r1).cumprod()).values
    return out, raw, int(ex.sum()), int((ex & (n_after <= 40)).sum()), int((ex & true_limit & ~(n_after <= 40)).sum()), err


def setup():
    EXT3.mkdir(exist_ok=True)
    for e in EXT.iterdir():
        dst = EXT3 / e.name
        if e.name in SPLIT or dst.exists() or dst.is_symlink():
            continue
        dst.symlink_to(e.resolve())
    for s in SPLIT:
        (EXT3 / s).mkdir(exist_ok=True)
        for f in (EXT / s).glob("*.csv"):
            dst = EXT3 / s / f.name
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(f.resolve())
    rows = []
    for c in codes():
        a, raw, nex, nend, nlim, err = _fix(c)
        a.to_csv(EXT3 / "stocks" / f"{c}.csv", index=False)
        pd.DataFrame(dict(date=a.date, open=a.close, high=a.close, low=a.close, close=a.close)).to_csv(EXT3 / "stocks_ohlc" / f"{c}.csv", index=False)
        pd.DataFrame(dict(date=raw.date, open=raw.close, high=raw.close, low=raw.close, close=raw.close, volume=np.nan, amount=raw.amount)).to_csv(EXT3 / "stocks_raw" / f"{c}.csv", index=False)
        rows.append(dict(code=c, zeroed=nex, restored_end40=nend, restored_limit=nlim, rebuild_err=err))
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "fix.csv", index=False, encoding="utf-8-sig")
    print("退市股（去掉 B 股）", len(R), "只；原来记 0 的天", int(R.zeroed.sum()), "；恢复：最后 40 个交易日", int(R.restored_end40.sum()),
          "、其余真实涨跌停", int(R.restored_limit.sum()), "；原数据重建自查最大相对差", float(R.rebuild_err.max()), flush=True)


def _ext3():
    assert "data_ext3" in str(C.DATA_DIR), f"要设 S289_DATA_DIR=.../data_ext3（现在 {C.DATA_DIR}）"


def build(procs=6):
    from multiprocessing import Pool
    from . import final_call172 as F172
    from . import p3_dl9 as D9
    from .p3_step55 import TEST
    _ext3()
    cs = codes()
    sets = {"h1617": [(c, "711", "2016–2017", "real", -1, None) for c in cs],
            "fresh": [(c, "711", "其余月份", "real", -1, None) for c in cs],
            "real": [(c, "711", "1 月起息", "real", -1, TEST[("711", "1 月起息")]) for c in cs] + [(c, "711", "7 月起息", "real", -1, TEST[("711", "7 月起息")]) for c in cs]}
    for key, jobs in sets.items():
        t0 = time.time()
        with Pool(procs, initializer=D3._init) as pool:
            recs = [r for rr in pool.imap_unordered(F172._one, jobs, chunksize=2) for r in rr]
        for r in recs:
            r["sample"] = "退市"                     # 取窗按 711 的规则，标签改成退市
        recs.sort(key=lambda r: (str(r["kind"]), str(r["code"]), str(r["window"])))
        D9._save(recs, NAMES[key])
        print(NAMES[key], len(recs), "份", round(time.time() - t0), "秒", flush=True)


def load(key, part):
    from . import final_core as FC
    from . import final_intraday178 as E
    B, meta = FC.load(NAMES[key])
    w = meta.window.astype(str).values
    if key == "fresh" and part == "late":
        idx = np.where(w >= LATE0)[0]
    elif key == "fresh" and part == "early":
        idx = np.where(w < LATE0)[0]
    else:
        idx = np.arange(len(meta))
    Z = E._state_call(B)
    Z = {k: v[idx] for k, v in Z.items()}
    B = FC.sub(B, torch.from_numpy(idx))
    meta = meta.iloc[idx].reset_index(drop=True)
    return dict(prod="call", name=NAMES[key], part=part, B=B, meta=meta, I={}, Z=Z, zak_close=None, idx=idx)


def _date_mat(D):
    """同 final_delist293.date_mat，但起息日按 kind 取：1 月 / 7 月起息的 window 是 '2021' / '2021-07' / 'last1y'，起息日直接用合约第一天的股价对齐（S = 收盘 / 起息日收盘）。"""
    from . import stock_pipeline as P
    from .data import blended_hv
    meta = D["meta"]
    live = D["B"]["mask"].numpy() > 0
    S = D["B"]["S"].numpy().astype(np.float64)
    out = np.full(live.shape, -1, dtype=np.int64)
    worst, cache = 0.0, {}
    for i in range(len(meta)):
        c = str(meta.code.iloc[i])
        if c not in cache:
            cl, _ = P._load(c)
            cache = {c: cl[blended_hv(cl).notna()]}
        cl = cache[c]
        L = int(live[i].sum())
        wv = str(meta.window.iloc[i])
        if len(wv) == 7 and wv[4] == "-" and str(meta.kind.iloc[i]) in ("2016–2017", "其余月份"):
            y, m = int(wv[:4]), int(wv[5:7])
            cand = [int(np.where((cl.index.year == y) & (cl.index.month == m))[0][0])]
        else:
            # 1 / 7 月起息：在股价序列里找跟 S 路径（收盘 / 起息日收盘）对得上的起点
            x = S[i, :min(L, 30)]
            cand = []
            for p0 in range(len(cl) - L + 1):
                seg = cl.values[p0:p0 + len(x)] / cl.values[p0]
                if np.abs(seg - x).max() < 1e-4:
                    cand.append(p0)
            assert len(cand) >= 1, (c, wv)
        p0 = cand[0]
        dts = cl.index[p0:p0 + L]
        assert len(dts) == L
        out[i, :L] = dts.strftime("%Y%m%d").astype(int)
        worst = max(worst, float(np.abs(cl.values[p0:p0 + L] / cl.values[p0] - S[i, :L]).max()))
    return out, worst


def check():
    _ext3()
    for key in ("h1617", "fresh", "real"):
        D = load(key, "all")
        dm, worst = _date_mat(D)
        m = D["meta"]
        print(NAMES[key], "份数", len(m), "股票", m.code.nunique(), "窗口", sorted(set(m.window.astype(str)))[:6], "…；结束方式", m["end"].astype(str).value_counts().to_dict(),
              "；S 对齐最大差", worst, flush=True)


def _specs(name, N_):
    from .final_tplus201 import _phase
    return {RULES[0]: (dict(n=10, phase=_phase(10, name, N_)), None),
            RULES[1]: (dict(n=10, phase=_phase(10, name, N_)), 0.10),
            RULES[2]: (dict(n=15, phase=_phase(15, name, N_)), 0.10),
            RULES[3]: (dict(n=10 ** 7, phase=0), 0.05),
            RULES[4]: (dict(n=20, phase=_phase(20, name, N_)), 0.075),
            RULES[5]: (dict(n=15, phase=_phase(15, name, N_)), 0.075)}


def _run_one(D, dm, part, specs, z):
    from . import final_intraday178 as E
    from .final_opt255 import EV, M4
    from .final_wk257 import last_days
    L = last_days()
    live = D["B"]["mask"].numpy() > 0
    mk = torch.from_numpy(np.isin(dm, L) & live)
    drop = ((dm >= EV[0]) & (dm <= EV[1])) if part == "late" else (np.isin(dm, M4) if part == "early" else np.zeros(dm.shape, bool))
    with torch.no_grad():
        o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
        g0 = o0["pd"].double().numpy()
        for lab, (prm, h) in specs.items():
            o = E.pnl(D, "every_r", prm, intra=False, idle=0, ret_daily=True, **({} if h is None else dict(band_close=(mk, h))))
            dd = (o["pd"].double().numpy() - g0) * 1e4
            z.setdefault(f"d|{lab}", []).append(dd.sum(1))
            z.setdefault(f"x|{lab}", []).append(np.where(drop, 0.0, dd).sum(1))
            z.setdefault(f"ntr|{lab}", []).append(o["ntr"].double().numpy())
    z.setdefault("days", []).append(live.sum(1))


def run(part):
    _ext3()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    z = {}
    for key in KEYS_OF[part]:
        D = load(key, part)
        dm, worst = _date_mat(D)
        assert worst < 1e-3, worst
        _run_one(D, dm, part, _specs(NAMES[key], D["B"]["S"].shape[0]), z)
        z.setdefault("window", []).append(D["meta"].window.astype(str).values)
        z.setdefault("code", []).append(D["meta"].code.astype(str).values)
        print(part, key, len(D["meta"]), flush=True)
    np.savez_compressed(OUT / f"runs_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def run711(part):
    """711 只补跑每 20 天 + 0.075、每 15 天 + 0.075（读数据、相位同第 288 步平值那组）。"""
    from . import final_strike288 as S8
    from .final_hol253 import date_mat
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    z = {}
    for name in S8.names("K100")[part]:
        D = S8.load(name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        N_ = D["B"]["S"].shape[0]
        dm = date_mat(D, part, keep)
        zz = {}
        sp = {k: v for k, v in _specs(name, N_).items() if k in EXTRA}
        _run_one(D, dm, part, sp, zz)
        for k, v in zz.items():
            z.setdefault(k, []).append(v[0][keep])
        z.setdefault("window", []).append(D["meta"].window.astype(str).values[keep])
        z.setdefault("code", []).append(D["meta"].code.astype(str).values[keep])
        print(part, name, flush=True)
    np.savez_compressed(OUT / f"runs711x_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def book():
    rows = []
    for part in ("h1617", "early", "late"):
        a = dict(np.load(OUTD / "final_strike288" / f"runs_K100_{part}.npz", allow_pickle=True))
        ax = dict(np.load(OUT / f"runs711x_{part}.npz", allow_pickle=True))
        assert (a["window"] == ax["window"]).all() and (a["code"] == ax["code"]).all()
        a.update({k: v for k, v in ax.items() if k.startswith(("d|", "x|"))})
        b = dict(np.load(OUT / f"runs_{part}.npz", allow_pickle=True))
        wa, wb = a["window"].astype(str), b["window"].astype(str)
        wins = sorted(set(wa))
        for lab in RULES:
            for nb in (50, 100):
                for tag in ("711", "711+退市"):
                    rs = np.random.default_rng(SEED)
                    V, Vx, share, per = [], [], [], []
                    for wv in wins:
                        da, xa = a[f"d|{lab}"][wa == wv], a[f"x|{lab}"][wa == wv]
                        if tag == "711":
                            dd, xx, isd = da, xa, np.zeros(len(da), bool)
                        else:
                            db, xb = b[f"d|{lab}"][wb == wv], b[f"x|{lab}"][wb == wv]
                            dd, xx = np.r_[da, db], np.r_[xa, xb]
                            isd = np.r_[np.zeros(len(da), bool), np.ones(len(db), bool)]
                        pl = np.argsort(rs.random((DRAWS, len(dd))), axis=1)[:, :min(nb, len(dd))]
                        v = dd[pl].mean(1)
                        V.append(v); Vx.append(xx[pl].mean(1)); share.append(isd[pl].mean()); per.append(v)
                    V, Vx = np.concatenate(V), np.concatenate(Vx)
                    r = dict(part=part, rule=lab, n=nb, pool=tag, mean=V.mean(), sd=V.std(), q05=np.quantile(V, 0.05), mean_x=Vx.mean(), q05_x=np.quantile(Vx, 0.05),
                             share_delisted=float(np.mean(share)), nwin_with=int(sum(s > 0 for s in share)))
                    if part == "late":
                        per = np.array(per)
                        yr = np.array([2025 if v == "last1y" else int(v[:4]) for v in wins])
                        uy = np.unique(yr)
                        rb = np.random.default_rng(2881)
                        okf = lambda A_: (np.quantile(A_, 0.05) >= -BUDGET) and (A_.mean() >= 0)
                        r["p_batch"] = np.mean([okf(per[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)])
                        r["p_year"] = np.mean([okf(per[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])
                    rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(G.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup":
        setup()
    elif cmd == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "check":
        check()
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "run711":
        run711(sys.argv[2])
    else:
        book()
