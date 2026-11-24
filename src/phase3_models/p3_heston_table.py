"""第 74 步：Heston 下雪球的 delta 表（带教 2026-11-05 第 1 条；见 docs/第三阶段_研究日志.md）。

op 库的 Heston 有限差分，Douglas 全隐式 ADI（adi_theta = 1），一次向后推进记下每个交易日的 (S/S0, v) 网格，
沿 S 方向差分得到 delta，插到表的轴上：√θ（12 档，同 BS 表）× 交易日 × √v / √θ × S/S0。
敲入前 = 四条腿合起来的雪球；敲入后 = OTU − UOP。票息在 0 和 SB_C_REF 两张之间线性插（价值对票息线性）。
参数 κ、ξ、ρ 用第 71 步的模拟矩估计（outputs/stocks/grid711/p3/dl9_heston.json）。

python -m src.p3_heston_table check     # 网格、收敛、ξ→0 对 BS
python -m src.p3_heston_table build [进程数] [scaled]   # → data/tables/snowball_heston[_si]_c{0,20}.npz（scaled：ξ ∝ √θ）
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from . import config as C
from .pricing import _strip, GreekTable
from .p3 import OUTD

HES = json.load(open(OUTD / "dl9_heston.json"))
KAPPA, XI, RHO = float(HES["kappa"]), float(HES["xi"]), float(HES["rho"])
VOL_MED = 0.441                                   # 第 71 步 640 只 2016–2020 年化波动中位数
SCALED = False                                    # True：ξ = ξ_rel·√θ，ξ_rel = XI / VOL_MED（见日志"第 74 步开跑后补充"）


def _xi(theta_vol):
    return XI / VOL_MED * theta_vol if SCALED else XI
FD = dict(step=[3200, 60], time_step=16)        # 每个交易日 16 步；S 方向 3200 点（观察日前一天的收敛，见日志）
MM = [4, 5]
V0_MULT = 2.0                                     # 网格的 v 方向上限 = 5 × (2·√θ)²，√v 到 4.5 倍 √θ
RATIO = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0])
XS = np.round(np.concatenate([np.arange(0.10, 1.60, 0.005), np.arange(1.60, 3.0 + 1e-9, 0.02)]), 6)
DAYS = np.arange(int(C.SB_T * C.DAYS))
KEYS = ("pre_value", "pre_delta", "pre_mvdelta", "post_value", "post_delta", "post_mvdelta")


def _op():
    if str(C.OP_REPO) not in sys.path:
        sys.path.insert(0, str(C.OP_REPO))
    from pricing_manager import PricingManager as PM
    from engines.finite_difference import FiniteDifferenceEngine as FDE
    return PM, FDE


def _pm(theta_vol, coupon, xi=None, rho=RHO, kappa=KAPPA):
    PM, _ = _op()
    xi = _xi(theta_vol) if xi is None else xi
    pm = PM("snowball", "Heston")
    pm.create_market(spot=1.0, r=C.R, q=C.Q, v0=V0_MULT * theta_vol, theta=theta_vol, kappa=kappa, sigma=xi, rho=rho)
    pm.create_product(knock_out=C.SB_KO, knock_in=C.SB_KI, coupon_rate=float(coupon), strike=C.SB_STRIKE, maturity=C.SB_T)
    return pm


def legs_by_day(theta_vol, coupon, days=DAYS, fd=FD, **kw):
    """{腿: (x, y, {天: 价值网格 (len x, len y)})}。"""
    _, FDE = _op()
    pm = _pm(theta_vol, coupon, **kw)
    out = {}
    for k, lp in pm._snowball_leg_managers().items():
        eng = FDE(2, 1, fd_scheme="Do", time_step=fd["time_step"] * 252, step=fd["step"], option=lp.option, market=lp.market,
                  model=lp.model, max_multiplier=lp._fd_max_multiplier(MM), hotspot=lp._fd_hotspot(), adi_theta=1.0,
                  record_days=list(days))
        x, y, _ = eng.grid
        x, y = np.asarray(x, float), np.asarray(y, float)
        rec = {int(round(d)): np.asarray(u, float).reshape(len(x), len(y), order="F") for d, u in eng.recorded.items()}
        out[k] = (x, y, rec)
    return out, pm.option.LEG_SIGNS


def _on_axes(x, y, V, theta_vol):
    """一条腿某一天的价值网格 → (价值, ∂V/∂S, ∂V/∂v) 在 (RATIO, XS) 上。导数在原网格上差分再插值。"""
    D = np.gradient(V, x, axis=0)
    E = np.gradient(V, y, axis=1)
    vt = (RATIO * theta_vol) ** 2
    out = []
    for A in (V, D, E):
        Av = np.array([np.interp(vt, y, A[i]) for i in range(len(x))])     # (len x, n_ratio)
        out.append(np.array([np.interp(XS, x, Av[:, j]) for j in range(len(RATIO))]))
    return out                                                              # 每个 (n_ratio, n_x)


def slice_tables(theta_vol, coupon, days=DAYS, fd=FD, **kw):
    legs, signs = legs_by_day(theta_vol, coupon, days, fd, **kw)
    n = (len(days), len(RATIO), len(XS))
    out = {k: np.zeros(n, np.float32) for k in KEYS}
    xi = kw.get("xi", None)
    rx = kw.get("rho", RHO) * (_xi(theta_vol) if xi is None else xi) / XS   # ρξ / S（S0 = 1）
    for i, d in enumerate(days):
        per = {k: _on_axes(x, y, rec[int(d)], theta_vol) for k, (x, y, rec) in legs.items()}
        for tag, comb in (("pre", signs), ("post", {"otu": 1, "uop": -1})):
            v = sum(s * per[k][0] for k, s in comb.items())
            dS = sum(s * per[k][1] for k, s in comb.items())
            dv = sum(s * per[k][2] for k, s in comb.items())
            mv = dS + rx[None, :] * dv
            for j in range(len(RATIO)):
                for lv in ((C.SB_KI, C.SB_KO) if tag == "pre" else (C.SB_KO,)):
                    dS[j] = _strip(XS, dS[j], lv)
                    mv[j] = _strip(XS, mv[j], lv)
            out[f"{tag}_value"][i], out[f"{tag}_delta"][i], out[f"{tag}_mvdelta"][i] = v, dS, mv
    return out


def _task(args):
    global SCALED
    v, c, SCALED = args
    t0 = time.time()
    return v, c, slice_tables(v, c), time.time() - t0


def build(procs=6):
    vols = np.array(C.VOL_GRID)
    for c in (0.0, C.SB_C_REF):
        arr = {k: np.zeros((len(vols), len(DAYS), len(RATIO), len(XS)), np.float32) for k in KEYS}
        with Pool(procs) as pool:
            for v, cc, out, sec in pool.imap_unordered(_task, [(v, c, SCALED) for v in vols]):
                i = int(np.where(vols == v)[0][0])
                for k in arr:
                    arr[k][i] = out[k]
                print(f"  √θ {v:.2f} 票息 {cc:.2f}：{sec:.0f} 秒", flush=True)
        path = C.TABLE_DIR / f"snowball_heston{'_si' if SCALED else ''}_c{int(round(c * 100))}.npz"
        np.savez_compressed(path, vols=vols, days=DAYS, ratio=RATIO, xs=XS, coupon=c, kappa=KAPPA, xi=XI, rho=RHO, scaled=SCALED, **arr)
        print("saved", path, flush=True)


class HestonTable:
    """delta(√θ, 天, √v/√θ, x, 票息)：√θ、比值、x 线性插值，天取整，票息线性。"""

    def __init__(self, keys=("pre_delta", "pre_mvdelta", "post_delta", "post_mvdelta"), scaled=False):
        need = set(keys) | {"vols", "days", "ratio", "xs", "coupon"}
        tag = "_si" if scaled else ""
        z0 = np.load(C.TABLE_DIR / f"snowball_heston{tag}_c0.npz")
        z1 = np.load(C.TABLE_DIR / f"snowball_heston{tag}_c{int(round(C.SB_C_REF * 100))}.npz")
        self.t0 = {k: z0[k] for k in z0.files if k in need}
        self.t1 = {k: z1[k] for k in z1.files if k in need}
        self.vols, self.ratio, self.xs = self.t0["vols"], self.t0["ratio"], self.t0["xs"]
        self.c_ref = float(self.t1["coupon"])

    @staticmethod
    def _w(grid, v):
        v = float(np.clip(v, grid[0], grid[-1]))
        j = int(np.clip(np.searchsorted(grid, v) - 1, 0, len(grid) - 2))
        return j, (v - grid[j]) / (grid[j + 1] - grid[j])

    def _one(self, a, vol, day, ratio, x):
        j, w = self._w(self.vols, vol)
        k, u = self._w(self.ratio, ratio)
        xc = float(np.clip(x, self.xs[0], self.xs[-1]))
        f = lambda jj, kk: np.interp(xc, self.xs, a[jj, day, kk])
        lo = (1 - u) * f(j, k) + u * f(j, k + 1)
        hi = (1 - u) * f(j + 1, k) + u * f(j + 1, k + 1)
        return (1 - w) * lo + w * hi

    def lookup(self, key, vol, day, ratio, x, c):
        a = self._one(self.t0[key], vol, day, ratio, x)
        b = self._one(self.t1[key], vol, day, ratio, x)
        return a + c / self.c_ref * (b - a)


def check():
    """1) v 方向网格；2) 网格加密一倍 delta 变多少；3) ξ → 0 时对 BS 表。√θ = 40%、票息 30%，第 0、100、230 天。"""
    days = [0, 100, 230]
    legs, _ = legs_by_day(0.40, 0.30, days=days)
    y = legs["dnt"][1]
    print("v 网格点数", len(y), "√v 前 15 个", np.round(np.sqrt(y[:15]), 3), "√θ=0.40 以下的点数", int((y < 0.16).sum()))
    t = time.time()
    a = slice_tables(0.40, 0.30, days=days)
    print("基准网格", round(time.time() - t), "秒")
    t = time.time()
    b = slice_tables(0.40, 0.30, days=days, fd=dict(step=[800, 120], time_step=16))
    print("加密网格", round(time.time() - t), "秒")
    z = slice_tables(0.40, 0.30, days=days, xi=0.02, rho=0.0)
    from .pricing import SnowballTable
    bs = SnowballTable()
    j1 = int(np.where(RATIO == 1.0)[0][0])
    for i, d in enumerate(days):
        for x in (0.78, 0.85, 0.95, 0.99, 1.02, 1.10):
            m = int(np.argmin(np.abs(XS - x)))
            print(f"第 {d:3d} 天 x {x:.2f}：Heston {a['pre_delta'][i, j1, m]:+.4f}  加密 {b['pre_delta'][i, j1, m]:+.4f}  "
                  f"ξ→0 {z['pre_delta'][i, j1, m]:+.4f}  BS 表 {bs.lookup('pre_delta', 0.40, d, x, 0.30):+.4f}  "
                  f"|  √v=0.6√θ {a['pre_delta'][i, 2, m]:+.4f}  √v=1.5√θ {a['pre_delta'][i, 9, m]:+.4f}")
    print("起息日价值（x=1，√v=√θ）：Heston", round(float(a["pre_value"][0, j1, np.argmin(np.abs(XS - 1.0))]), 5),
          "加密", round(float(b["pre_value"][0, j1, np.argmin(np.abs(XS - 1.0))]), 5),
          "ξ→0", round(float(z["pre_value"][0, j1, np.argmin(np.abs(XS - 1.0))]), 5), "BS 表", round(bs.lookup("pre_value", 0.40, 0, 1.0, 0.30), 5))


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == "scaled":
        SCALED = True
    {"check": check, "build": lambda: build(int(sys.argv[2]) if len(sys.argv) > 2 else 6)}[sys.argv[1]]()
