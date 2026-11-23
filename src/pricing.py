"""Greeks 查表：雪球（op 库 BS 有限差分）+ 欧式 call（BS 解析）。

表的维度：vol × 已过交易日 d × 现货/期初 x。
  雪球存两张：pre（尚未敲入）与 post（已敲入，只剩 OTU − UOP）。
所有数值均为**持有人**视角、名义本金 = 1、现货归一到 S0 = 1：
  value、delta(∂V/∂x)、gamma(∂²V/∂x²)、vega(∂V/∂σ，σ 为小数)
theta 不单独存，回测里用同一张表 V(d+1) − V(d) 得到（单位：每交易日），
与价格逐日重估完全一致。
"""
import sys
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

from . import config as C

# 2026-11-05：op 引擎修好观察日后的 Rannacher 之后，表的网格从 step=2000 / time_step=4 加密到 8000 / 16。
# 雪球（vol 40%）在到期前一天 / 观察日前一天的障碍附近，2000/4 相对 16000/32 差到 20bp 以上，8000/16 在 2bp 以内
# （见 docs/第三阶段_研究日志.md "定价引擎（op）的雪球数值问题"）。旧表在 data/tables/old_cn_2000x4/。
FD_KW = dict(alpha=1, fd_scheme="CN", step=8000, max_multiplier=4, time_step=16)
S_STEP = 0.0025


def s_axis():
    fine = np.arange(C.S_LO, C.S_MID, S_STEP)
    coarse = np.arange(C.S_MID, C.S_HI + 1e-9, 0.01)
    return np.round(np.concatenate([fine, coarse]), 6)


# ─────────────────────────── op 库封装 ───────────────────────────
def _op_pm(vol, coupon):
    if str(C.OP_REPO) not in sys.path:
        sys.path.insert(0, str(C.OP_REPO))
    from pricing_manager import PricingManager as PM
    pm = PM("snowball", "bs")
    pm.create_market(spot=1.0, r=C.R, q=C.Q, vol=float(vol))
    pm.create_product(knock_out=C.SB_KO, knock_in=C.SB_KI, coupon_rate=float(coupon),
                      strike=C.SB_STRIKE, maturity=C.SB_T)
    return pm


def fair_coupon(vol=0.20, lo=0.0, hi=0.6, tol=1e-5):
    """期初 PV(四条腿) = 0 的票息，即 票据价格 = 面值。"""
    f = lambda c: float(_op_pm(vol, c).price_fd(**FD_KW))
    flo, fhi = f(lo), f(hi)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (fhi > 0):
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def _strip(s, y, level, hw_nodes=4, span_nodes=14):
    """障碍附近的节点是被网格离散化的 δ 函数，不是对冲比例 —— 同侧线性外推抹掉
    （与 op/hedging_comparison/hedge_engine.strip_barrier_spikes 同一做法）。"""
    y = y.copy()
    ds = float(np.median(np.diff(s)))
    hw, span = hw_nodes * ds, span_nodes * ds
    below = s <= level
    for mask in (below, ~below):
        idx = np.where(mask)[0]
        dist = np.abs(s[idx] - level)
        bad, clean = idx[dist <= hw], idx[(dist > hw) & (dist <= hw + span)]
        if bad.size and clean.size >= 3:
            k, b = np.polyfit(s[clean], y[clean], 1)
            y[bad] = k * s[bad] + b
    return y


def _snowball_slice(args):
    vol, day, coupon = args
    pm = _op_pm(vol, coupon)
    g = pm.price_fd_greeks(as_of=float(day), **FD_KW)
    s_ref = np.asarray(g["s_grid"], float)
    legs = g["legs"]

    def leg(name, key):
        return np.interp(s_ref, np.asarray(legs[name]["s_grid"], float),
                         np.asarray(legs[name][key], float))

    out = {}
    pre = {k: np.asarray(g[k + "_grid"], float) for k in ("value", "delta", "gamma", "vega")}
    post = {k: leg("otu", k + "_grid") - leg("uop", k + "_grid")
            for k in ("value", "delta", "gamma", "vega")}
    xs = s_axis()
    for tag, dct, levels in (("pre", pre, (C.SB_KI, C.SB_KO)), ("post", post, (C.SB_KO,))):
        for k, arr in dct.items():
            if k != "value":
                for lv in levels:
                    arr = _strip(s_ref, arr, lv)
            out[f"{tag}_{k}"] = np.interp(xs, s_ref, arr)
    return vol, day, out


def build_snowball_table(processes=12, coupon=0.0, name=None, verbose=True):
    """单一票息的雪球表。价值对票息严格线性（票息只线性进入 DNT/OTU 两条腿），
    所以只需建 c=0 与 c=SB_C_REF 两张，任意票息线性组合（见 SnowballTable）。"""
    name = name or f"snowball_bs_c{int(round(coupon * 100))}"
    if verbose:
        print(f"snowball table {name}: coupon = {coupon:.4%}", flush=True)
    vols, days, xs = np.array(C.VOL_GRID), np.arange(int(C.SB_T * C.DAYS)), s_axis()
    keys = [f"{t}_{k}" for t in ("pre", "post") for k in ("value", "delta", "gamma", "vega")]
    arr = {k: np.zeros((len(vols), len(days), len(xs))) for k in keys}
    tasks = [(v, int(d), coupon) for v in vols for d in days]
    vi = {v: i for i, v in enumerate(vols)}
    with Pool(processes) as pool:
        for n, (v, d, out) in enumerate(pool.imap_unordered(_snowball_slice, tasks, chunksize=4)):
            for k in keys:
                arr[k][vi[v], d] = out[k]
            if verbose and n % 500 == 0:
                print(f"  {n}/{len(tasks)}", flush=True)
    path = C.TABLE_DIR / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vols=vols, days=days, xs=xs, coupon=coupon,
                        **{k: v.astype(np.float32) for k, v in arr.items()})
    return path


# ─────────────────────────── 欧式 call（BS 解析） ───────────────────────────
def bs_call_greeks(x, tau, vol, k=C.CALL_K, r=C.R, q=C.Q):
    x = np.asarray(x, float)
    tau = np.maximum(tau, 1e-8)
    sq = vol * np.sqrt(tau)
    d1 = (np.log(x / k) + (r - q + 0.5 * vol ** 2) * tau) / sq
    d2 = d1 - sq
    value = x * np.exp(-q * tau) * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d2)
    delta = np.exp(-q * tau) * norm.cdf(d1)
    gamma = np.exp(-q * tau) * norm.pdf(d1) / (x * sq)
    vega = x * np.exp(-q * tau) * norm.pdf(d1) * np.sqrt(tau)
    return value, delta, gamma, vega


def build_call_table():
    vols, days, xs = np.array(C.VOL_GRID), np.arange(int(C.CALL_T * C.DAYS)), s_axis()
    shape = (len(vols), len(days), len(xs))
    arr = {k: np.zeros(shape) for k in ("value", "delta", "gamma", "vega")}
    for i, v in enumerate(vols):
        for d in days:
            tau = C.CALL_T - d / C.DAYS
            for k, a in zip(arr, bs_call_greeks(xs, tau, v)):
                arr[k][i, d] = a
    path = C.TABLE_DIR / "call_bs.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vols=vols, days=days, xs=xs, **{k: v.astype(np.float32) for k, v in arr.items()})
    return path


# ─────────────────────────── 查表 ───────────────────────────
@dataclass
class GreekTable:
    vols: np.ndarray
    xs: np.ndarray
    data: dict          # key -> (n_vol, n_day, n_x)

    @classmethod
    def load(cls, name):
        z = np.load(C.TABLE_DIR / f"{name}.npz")
        data = {k: z[k] for k in z.files if k not in ("vols", "days", "xs", "coupon")}
        t = cls(z["vols"], z["xs"], data)
        t.coupon = float(z["coupon"]) if "coupon" in z.files else None
        return t

    def lookup(self, key, vol, day, x):
        """vol 线性插值（越界截断）、day 取整、x 线性插值。"""
        v = float(np.clip(vol, self.vols[0], self.vols[-1]))
        j = int(np.clip(np.searchsorted(self.vols, v) - 1, 0, len(self.vols) - 2))
        w = (v - self.vols[j]) / (self.vols[j + 1] - self.vols[j])
        a = self.data[key]
        xc = float(np.clip(x, self.xs[0], self.xs[-1]))
        lo = np.interp(xc, self.xs, a[j, day])
        hi = np.interp(xc, self.xs, a[j + 1, day])
        return (1 - w) * lo + w * hi


class SnowballTable:
    """L(c) = L(0) + c/c_ref · [L(c_ref) − L(0)]，对 value/delta/gamma/vega 都精确成立。"""

    def __init__(self):
        self.t0 = GreekTable.load("snowball_bs_c0")
        self.t1 = GreekTable.load(f"snowball_bs_c{int(round(C.SB_C_REF * 100))}")
        self.c_ref = self.t1.coupon
        self.vols, self.xs = self.t0.vols, self.t0.xs

    def lookup(self, key, vol, day, x, c):
        a = self.t0.lookup(key, vol, day, x)
        b = self.t1.lookup(key, vol, day, x)
        return a + c / self.c_ref * (b - a)

    def fair_coupon(self, vol):
        """起息日（d=0, x=1, 未敲入）四条腿 PV = 0 的票息。"""
        a = self.t0.lookup("pre_value", vol, 0, 1.0)
        b = self.t1.lookup("pre_value", vol, 0, 1.0)
        return float(-a / (b - a) * self.c_ref)


if __name__ == "__main__":
    print(build_call_table())
    print(build_snowball_table(coupon=0.0))
    print(build_snowball_table(coupon=C.SB_C_REF))
