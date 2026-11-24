"""敲出每日观察的雪球（敲入 75% 每日、敲出 100% 每日观察，一年期）。两个版本：
  kod   ：从第 1 天起每日观察敲出（没有锁定期，极端情形：股价一收在起息价之上就敲出、续作）；
  kod3m ：锁定 3 个月（63 个交易日）后每日观察，市场上更常见的做法。
卖出雪球的增益大多落在敲出线附近及以上（月度观察时股价可以在
敲出线上方停留到下一个观察日），每日观察时这块区域基本消失，是对规则的压力测试。
用与基准表相同的方法（op 库 BS 有限差分、公允票息，ko_observation_frequency='daily'）建表，写到新文件名
data/tables/snowball_bs_kod_c{0,20}.npz，不改动已有的表；然后重跑卖出雪球的最终规则、WW γ100 + 条件、第一版、每日对冲。
主样本 711 只 + 另外 249 只。只有手续费。

python -m src.variant_kod build [kod3m]      # 每个约 8 分钟
python -m src.variant_kod [kod3m]            # 回测
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import pricing as PR
from . import backtest as B
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_holdout import holdout_codes
from .variant_tables import VariantTable

OUT = G.OUT
LOCK = {"kod": 1, "kod3m": 63}             # 第一个敲出观察日（交易日序号）


def _patch_obs(first):
    """op 库的观察日：'daily_lock' = 从第 first 天起每日观察（只在本进程里替换 utility.get_observation_dates）。"""
    if str(C.OP_REPO) not in sys.path:
        sys.path.insert(0, str(C.OP_REPO))
    import utility
    if getattr(utility, "_orig_obs", None) is None:
        utility._orig_obs = utility.get_observation_dates

    def obs(maturity, freq):
        if freq == "daily_lock":
            return np.arange(first, int(round(float(maturity) * 252)) + 1, dtype=int)
        return utility._orig_obs(maturity, freq)
    utility.get_observation_dates = obs


def _op_pm_daily(vol, coupon):
    if str(C.OP_REPO) not in sys.path:
        sys.path.insert(0, str(C.OP_REPO))
    from pricing_manager import PricingManager as PM
    pm = PM("snowball", "bs")
    pm.create_market(spot=1.0, r=C.R, q=C.Q, vol=float(vol))
    pm.create_product(knock_out=C.SB_KO, knock_in=C.SB_KI, coupon_rate=float(coupon), strike=C.SB_STRIKE, maturity=C.SB_T,
                      ko_observation_frequency="daily_lock")
    return pm


def _set_daily(tag="kod"):
    _patch_obs(LOCK[tag])
    PR._op_pm = _op_pm_daily
    B.KO_DAYS = set(range(LOCK[tag], B.MAT_DAY + 1))


def build(tag, processes=12):
    _set_daily(tag)
    vols, days, xs = np.array(C.VOL_GRID), np.arange(int(C.SB_T * C.DAYS)), PR.s_axis()
    keys = [f"{t}_{k}" for t in ("pre", "post") for k in ("value", "delta", "gamma", "vega")]
    for coupon in (0.0, C.SB_C_REF):
        arr = {k: np.zeros((len(vols), len(days), len(xs))) for k in keys}
        tasks = [(vv, int(d), coupon) for vv in vols for d in days]
        vi = {vv: i for i, vv in enumerate(vols)}
        with Pool(processes, initializer=_set_daily, initargs=(tag,)) as pool:
            for vv, d, out in pool.imap_unordered(PR._snowball_slice, tasks, chunksize=4):
                for k in keys:
                    arr[k][vi[vv], d] = out[k]
        path = C.TABLE_DIR / f"snowball_bs_{tag}_c{int(round(coupon * 100))}.npz"
        np.savez_compressed(path, vols=vols, days=days, xs=xs, coupon=coupon, **{k: a.astype(np.float32) for k, a in arr.items()})
        print("saved", path, flush=True)


def _init(tag):
    P._init()
    _set_daily(tag)
    P._G["tables"]["snowball"] = VariantTable(tag)


def process(args):
    from .final_rules import RULES, W30, strong_dir
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    d = strong_dir(code, close, amount)["snowball"]
    rules = RULES["snowball"] + [replace(W30, name="WW γ100 + 上限 5% + 条件", gamma_ra=100, state_col="dir", state_mode="force")]
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("snowball", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"] = d.reindex(widx).values
        for rule in rules:
            out.append((sample, code, w, rule.name, run_rule(p, rule, C.COST_BASE).pnl.sum(), int((p.event == "KO").sum()), float(p.coupon.iloc[0])))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    tag = "kod3m" if "kod3m" in sys.argv else "kod"
    if "build" in sys.argv:
        build(tag)
        sys.exit()
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=_init, initargs=(tag,)) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "rule", "pnl", "n_ko", "coupon"])
    d.to_parquet(OUT / f"variant_{tag}.parquet")
    key = ["sample", "code", "window"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, rule), h in d[d.rule != "daily"].groupby(["sample", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d["sample"] == smp) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        out.append(dict(sample=smp, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()), n_years=int(y.notna().sum()),
                        worst_year=y.min(), tail_worst=min(tails), ko_per_year=h.n_ko.mean(), coupon_median=h.coupon.median()))
    o = pd.DataFrame(out)
    o.to_csv(OUT / f"variant_{tag}.csv", index=False)
    print(o.round(3).to_string(index=False))
