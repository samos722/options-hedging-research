"""思路2：greeks 分解的逐日 P&L 回测 + 可参数化的对冲规则。

记账（每份合约名义本金 = 1，现金口径）：
  · 指数在每个回测窗口起点归一：S_t = 收盘 / 窗口首日收盘
  · 合约 x = S_t / S0（S0 = 起息日 S），表里的 greek 是对 x 的；换成对 S 的：
        δ_S = δ_x / S0,  Γ_S = Γ_x / S0²
  · 对冲持仓 q（指数份数），目标 q* = −side·δ_S，净 delta = side·δ_S + q
  · 日 P&L = 期权重估 side·(V_{t+1} − V_t) + 对冲 q·ΔS − 资金成本 r·q·S·dt − 交易成本 λ·|Δq|·S
  · greeks 分解：side·[δ_x·Δx + ½Γ_x·Δx² + θ + ν·Δσ]，θ = V(d+1) − V(d)（同一张表），残差单列
  · 雪球敲出/到期：当日结算，并在同一收盘以新 S0 续作（窗口内始终有仓位）

side = +1 持有人（买雪球 → 大部分区域 short gamma；买 call → long gamma）
side = −1 发行人（卖雪球 → 大部分区域 long gamma；卖 call → short gamma）
"""
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from . import config as C
from .data import blended_hv
from .pricing import GreekTable, SnowballTable, bs_call_greeks

HEDGE_MODEL = "lv"      # 只认 "lv" / "bs"（option_path 里 assert）； 第 162 步："bs" 时对冲者的 delta / gamma / vega 从 BS 表（tables["snowball_bs"]）查，票息、估值不变；默认 "lv" 时代码路径不变
HEDGE_VOL_MULT = 1.0     # 第 159 步（稳健性，最终方案第五节第 5 条）：对冲者估的 vol = 真实用的 vol × 这个数；只改雪球的 delta / gamma / vega，票息、估值（期权损益）、成本用的 sd 都不变
KO_DAYS = set(range(21, int(C.SB_T * C.DAYS) + 1, 21))
MAT_DAY = int(C.SB_T * C.DAYS)
DT = 1.0 / C.DAYS


# ───────────────────────── 期权路径（与对冲规则无关，预先算好） ─────────────────────────
def option_path(structure: str, side: int, S: pd.Series, vol: pd.Series, tables: dict) -> pd.DataFrame:
    """沿真实路径逐日给出：期权损益、greeks、目标对冲、状态特征。"""
    s = (S / S.iloc[0]).values
    sig = vol.values
    n = len(s)
    tab = tables["snowball"]

    def issue_coupon(t):
        """票息 = 合约条款：起息日按当日 vol 定公允票息，存续期固定（或按 config 固定为一个数）。"""
        if isinstance(C.SB_COUPON, (int, float)):
            return float(C.SB_COUPON)
        if isinstance(C.SB_COUPON, tuple) and C.SB_COUPON[0] == "fair_cap":   # 公允票息，但不超过上限
            return min(tab.fair_coupon(sig[t]), float(C.SB_COUPON[1]))
        return tab.fair_coupon(sig[t])

    rows = []
    s0, d0, ki = s[0], 0, False         # 合约状态
    cp = issue_coupon(0) if structure == "snowball" else 0.0

    def greeks(t, s0_, d_, ki_):
        x = s[t] / s0_
        if structure == "snowball":
            p = "post" if ki_ else "pre"
            g = {k: tab.lookup(f"{p}_{k}", sig[t], d_, x, cp) for k in ("value", "delta", "gamma", "vega")}
            if HEDGE_VOL_MULT != 1.0 or HEDGE_MODEL != "lv":
                assert HEDGE_MODEL in ("lv", "bs"), HEDGE_MODEL
                th = tables["snowball_bs"] if HEDGE_MODEL == "bs" else tab
                g.update({k: th.lookup(f"{p}_{k}", sig[t] * HEDGE_VOL_MULT, d_, x, cp) for k in ("delta", "gamma", "vega")})
            g["value_next"] = (tab.lookup(f"{p}_value", sig[t], d_ + 1, x, cp) if d_ + 1 < MAT_DAY
                               else _sb_payoff(x, ki_, cp, MAT_DAY))
        else:
            # 欧式 call：与查表同一 BS 公式，直接解析求值（个股可能涨出表的现货区间）
            tau = C.CALL_T - d_ / C.DAYS
            g = dict(zip(("value", "delta", "gamma", "vega"),
                         (float(v) for v in bs_call_greeks(x, tau, sig[t]))))
            g["value_next"] = float(bs_call_greeks(x, max(tau - DT, 1e-6), sig[t])[0])
        g["x"] = x
        return g

    g = greeks(0, s0, 0, False)
    for t in range(n):
        rec = dict(t=t, S=s[t], vol=sig[t], roll=(t == 0), event="")
        if t > 0:
            d = t - d0
            x = s[t] / s0
            ki_new = ki or (structure == "snowball" and x <= C.SB_KI)
            ko = structure == "snowball" and d in KO_DAYS and x >= C.SB_KO
            mat = (structure == "snowball" and d >= MAT_DAY) or \
                  (structure == "call" and C.CALL_ROLL and d >= int(round(C.CALL_T * C.DAYS)))
            dx = x - g["x"]
            gp = g                                    # 昨日 greeks（昨日状态）
            if ko or mat:
                v_new = _sb_payoff(x, ki_new, cp, d, ko=ko) if structure == "snowball" else max(x - C.CALL_K, 0.0)
                rec["event"] = "KO" if ko else "MAT"
            else:
                g = greeks(t, s0, d, ki_new)
                v_new = g["value"]
                if ki_new and not ki:
                    rec["event"] = "KI"
            rec["opt_pnl"] = side * (v_new - gp["value"])
            rec["pnl_delta"] = side * gp["delta"] * dx
            rec["pnl_gamma"] = side * 0.5 * gp["gamma"] * dx ** 2
            rec["pnl_theta"] = side * (gp["value_next"] - gp["value"])
            rec["pnl_vega"] = side * gp["vega"] * (sig[t] - sig[t - 1])
            ki = ki_new
            if ko or mat:                              # 当日收盘续作新合约
                s0, d0, ki = s[t], t, False
                cp = issue_coupon(t)
                g = greeks(t, s0, 0, False)
                rec["roll"] = True
        rec.update(x=g["x"], d=t - d0, ki=ki, s0=s0, coupon=cp, value=g["value"],
                   delta_x=g["delta"], gamma_x=g["gamma"], vega=g["vega"],
                   q_target=-side * float(np.clip(g["delta"], -C.DELTA_CAP, C.DELTA_CAP)) / s0,
                   capped=abs(g["delta"]) > C.DELTA_CAP,
                   gamma_cash=side * g["gamma"] / s0 ** 2,
                   near_ki=structure == "snowball" and not ki and g["x"] < C.SB_KI * 1.03)
        rows.append(rec)
    df = pd.DataFrame(rows, index=S.index).fillna({"opt_pnl": 0.0, "pnl_delta": 0.0, "pnl_gamma": 0.0,
                                                    "pnl_theta": 0.0, "pnl_vega": 0.0})
    resid = df.opt_pnl - df[["pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega"]].sum(axis=1)
    # 敲入/敲出/到期当天价值跳变，greeks 泰勒展开解释不了 —— 单列为事件损益
    df["pnl_event"] = np.where(df.event != "", resid, 0.0)
    df["pnl_resid"] = resid - df.pnl_event
    df["ret"] = np.log(df.S).diff().fillna(0.0)
    df["sd_daily"] = df.vol / np.sqrt(C.DAYS)
    if C.LOTS:                                   # 一手在 q 单位下有多大：股数 = q × 名义本金 / 期初价格（续作后口径不变）
        df["lot_q"] = C.LOT * float(S.iloc[0]) / C.NOTIONAL
    if C.LIMIT_TRADE and isinstance(S.name, str):  # 收盘涨停买不进、跌停卖不出（S.name = 股票代码，见 stock_pipeline._load）
        from .limits import limit_dir
        ld = limit_dir(S.name)
        if ld is not None:
            df["limit_dir"] = ld.reindex(S.index).fillna(0).astype(int).values
    return df


def _sb_payoff(x, ki, coupon, d, ko=False):
    """四条腿合计（不含本金）：敲出付 c·d/252；到期未敲入付 c·T；已敲入付 −max(1−x,0)。"""
    if ko or x >= C.SB_KO:
        return coupon * d / C.DAYS
    if not ki:
        return coupon * C.SB_T
    return -max(C.SB_STRIKE - x, 0.0)


# ───────────────────────── 对冲规则 ─────────────────────────
@dataclass(frozen=True)
class Rule:
    name: str
    kind: str = "daily"           # daily | every_k | band | ww | partial
    k: int = 1                    # every_k：每 k 天
    band: float = 0.0             # band：净 delta 容忍带宽（占名义本金）
    gamma_ra: float = 10.0        # ww：风险厌恶系数
    to_center: bool = False       # 触发后调到目标（True）还是调到带边（False，WW 最优）
    edge_frac: float = 1.0        # 触发后调到"目标 + edge_frac × 半宽"（1 = 带边，0 = 带中心，等同 to_center）
    max_days: Optional[int] = None    # 最多容忍不对冲的天数（思路1 的 k*）
    vr_kappa: float = 0.0         # 趋势调节：带宽 × VR^{±κ}（long gamma 取 +，short gamma 取 −）
    news_sigma: Optional[float] = None  # 当日 |涨跌| > n·σ（"新闻/跳空"代理）→ 强制对冲
    news_skip_limit: bool = False       # 大波动强制只看非涨跌停日（需要 path 有 is_limit 列）
    barrier_zone: Optional[str] = None  # 雪球距 KI < 3% 时：'force' 强制对冲 / 'freeze' 带宽 ×3
    risk_limit: Optional[float] = None  # 净 delta 绝对上限（占名义本金）
    risk_limit_long: Optional[float] = None   # 净多头上限（不设则用 risk_limit）：A 股向上跳空多于向下，可让多头一侧更宽
    risk_limit_short: Optional[float] = None  # 净空头上限（不设则用 risk_limit）
    ko_zone_cap: Optional[float] = None  # 雪球未敲入且 S/S0 ≥ 95%（近 KO / KO 上方）时改用的净 delta 上限；0 = 该区域每日对冲
    cap_vol_ref: Optional[float] = None  # 设了则上限按波动缩放：上限 × cap_vol_ref / 当日 vol（限制在 0.5–3 倍），让一天的风险大致相同
    asym: float = 1.0             # long γ 带宽 × asym、short γ 带宽 ÷ asym（个股短期动量 → long γ 可延迟）
    event_force: bool = False     # 个股财报披露前 3 个交易日内强制对冲（预约披露日事先公告）
    exec_lag: int = 0             # 执行延迟：0 = 当日收盘成交；1 = t 日决策、t+1 日成交（起息/续作仍当日建仓）
    lag_exec: str = "close"       # exec_lag=1 时在次日 'close' 收盘 / 'open' 开盘成交（开盘遇同向涨跌停则顺延到当日收盘）
    limit_freeze: Optional[str] = None  # 涨跌停日不调仓（另一方向本就成交不了）：'full' 完全不动 / 'cap' 只调回净 delta 上限内
    adj: float = 1.0              # partial：每天把缺口调掉 adj 比例（线性冲击 / 二次成本下的最优形式）
    freeze_exec: str = "close"    # 涨跌停日推迟的调仓在次日 'close' 收盘 / 'open' 开盘（集合竞价）成交；open 需要 path 有 open 列
    freeze_sealed: bool = False   # 只在收盘封板（涨停收于最高、跌停收于最低）时推迟；需要 sealed 列
    freeze_skip_limit_open: bool = False  # 次日开盘仍在同向涨跌停（集合竞价可见）→ 开盘不成交，交给当日收盘的规则判断
    freeze_max_days: Optional[int] = None  # 连续涨跌停时最多推迟几天（尾盘执行时，超过后即使仍封板也照常调仓）
    bigmove_freeze: Optional[float] = None  # 未封板的大涨大跌（|涨跌| ≥ 此值，创业板 2020-08-24 后加倍）次日常反转：推迟"顺着涨跌方向"的那笔（涨后买、跌后卖），守上限
    bigmove_drop_maxturn: Optional[float] = None  # 大跌时只在 log(换手 / 20 日均值) ≤ 此值时推迟（放量大跌次日延续，不推迟）；需要 turn_s 列
    sector_crash_freeze: Optional[float] = None  # 同行业跌停占比 ≥ 此值、本股下跌但未跌停：次日常反弹，推迟"卖出"（守上限）；需要 sector_dn 列
    holiday_force: bool = False   # 长假（休市 ≥ 4 个自然日）前最后一个交易日尾盘调到目标；需要 pre_holiday 列
    fee_band: str = "asym"        # WW 带宽用的费率：'asym' 按方向（卖万7 / 买万2），'sym' 用平均费率（两侧等宽，去掉偏多的 β）
    freeze_breadth_max: Optional[float] = None  # 全市场同向涨跌停占比超过此值（系统性事件，次日常反转）时照常调仓；需要 limit_breadth 列
    state_col: Optional[str] = None   # path 里"明日预期方向"列（−1/0/+1，收盘可得）：未调仓的净 delta 与预期方向相反 → 调到目标；相同 → 保留（仍受上限约束）
    state_mode: str = "both"          # 'force' 只做前者 / 'freeze' 只做后者 / 'both'
    state_trade_frac: float = 0.0     # freeze 的日子仍执行基准那笔的这个比例（0 = 完全不调）
    state_scale: bool = False         # True：state_col 的绝对值（0–1）是强度，force 只走到目标的这个比例（默认关：一律走到目标）
    freeze_col: Optional[str] = None  # path 里另一列"明日预期方向"，只用于推迟：未调仓的净 delta 与预期方向相同 → 今天不调（仍守上限）；默认不用
    tilt_col: Optional[str] = None    # path 里"目标偏移"列（股数）：调仓决策以"对冲目标 + 偏移"为中心（信号偏移带）；净 delta 上限等仍以对冲目标为准；默认不用
    hw_col: Optional[str] = None      # path 里"带宽半宽"列（股数）：kind="ww" 时用它代替 WW 公式（如 Zakamouline 近似解）；默认不用
    adj_col: Optional[str] = None     # path 里"逐日调整比例"列：kind="partial" 时用它代替固定的 adj（按流动性自适应的拆单）；默认不用
    build_days: Optional[int] = None  # 起息 / 续作日不一次调到目标，而是 k 个收盘均分剩余缺口（第 j 天调掉 1/(k−j)）；这几天不受上限和状态条件约束；默认不用
    max_phi: Optional[float] = None   # 普通日单笔不超过 20 日均成交额的这个比例（需要 path 有 adv 列；优先于净 delta 上限；起息 / 续作 / 建仓期不受限）；默认不用
    build_phi: Optional[float] = None # 起息 / 续作日起每天成交不超过 20 日均成交额的这个比例，直到调到目标（期间不受上限和状态条件约束）；默认不用
    cap_col: Optional[str] = None     # path 里"上限倍数"列：当天的净 delta 上限 = risk_limit × 该列（如风险高时 0.5、低时 1.5）；默认不用
    istop_col: Optional[str] = None   # 盘中触价买单（估算用，超出"只在尾盘对冲"）：path 要有 {前缀}_hit / _px / _tgt 三列；当天触发就按 _px 买到 _tgt，再走收盘的规则；默认不用
    band_fee_only: bool = False       # kind="ww"：带宽只用手续费（不加典型一笔的冲击），比例成本定带、冲击定速度（Liu–Muhle-Karbe–Weber 2017）；默认不用
    hwm_col: Optional[str] = None     # kind="ww"：path 里"带宽倍数"列，WW 半宽 × 该列（要卖的一侧；hwm_col_buy 不设时两侧都用它）；默认不用
    hwm_col_buy: Optional[str] = None # kind="ww"：要买的一侧的带宽倍数列；默认不用


def ww_halfwidth(lam, S, gamma_cash, gamma_ra):
    """Whalley–Wilmott 渐近最优不交易带（份数）：(3λSΓ²/(2γ))^{1/3}"""
    return (1.5 * lam * S * gamma_cash ** 2 / gamma_ra) ** (1.0 / 3.0)


def impact_rate(phi, sd, eta=None):
    """冲击成本率（占成交金额）。phi = 成交金额 / 20 日均成交额，sd = 日波动。
    form = "sqrt"（默认）：η·σ·√φ。
    form = "crossover"（Bucci 等 2019 PRL；Zarinelli 等 2015）：φ < φ* 时线性 η·σ·φ/√φ*，φ ≥ φ* 时平方根 η·σ·√φ；φ* = C.IMPACT["q_star"]。"""
    eta = C.IMPACT["eta"] if eta is None else eta
    if C.IMPACT.get("form", "sqrt") == "crossover":
        return eta * sd * np.sqrt(phi) * np.minimum(1.0, np.sqrt(phi / C.IMPACT.get("q_star", 1e-3)))
    return eta * sd * np.sqrt(phi)


def run_rule(path: pd.DataFrame, rule: Rule, lam: float, vr_trailing: Optional[pd.Series] = None):
    """lam > 0：统一单边成本率；
    lam == FEE_LAM：实际手续费，买入万 2、卖出万 7（WW 带两侧按各自方向的费率定宽）；
    lam == IMPACT_LAM：手续费 + 平方根冲击成本（需 path 有 adv 列）。"""
    n = len(path)
    impact = lam == C.IMPACT_LAM
    fee = lam in (C.FEE_LAM, C.IMPACT_LAM)
    imp_eff = np.zeros(n)
    if impact:
        N, eta = C.IMPACT["notional"], C.IMPACT["eta"]
        adv = np.maximum(path.adv.values, 1e6)
        sdd = path.sd_daily.values
        # WW 带宽用"典型一笔（2% 名义本金）"的冲击成本率
        imp_eff = impact_rate(0.02 * N / adv, sdd, eta)
    S, qt, gc = path.S.values, path.q_target.values, path.gamma_cash.values
    roll, ret, sd = path.roll.values, path.ret.values, path.sd_daily.values
    near_ki_arr = path.near_ki.values
    vol_arr = path.vol.values
    ko_zone = ((path.x.values >= 0.95) & ~path.ki.values.astype(bool)) if ("ki" in path and rule.ko_zone_cap is not None) else np.zeros(n, bool)
    lim_dir = path.limit_dir.values if "limit_dir" in path else np.zeros(n)
    big_dir = np.zeros(n)
    if rule.bigmove_freeze is not None:
        r_s = np.expm1(ret)
        th = rule.bigmove_freeze * (path.bigmove_mult.values if "bigmove_mult" in path else 1.0)
        big_dir = np.where((lim_dir == 0) & (r_s >= th), 1, np.where((lim_dir == 0) & (r_s <= -th), -1, 0))
    if rule.sector_crash_freeze is not None:
        crash = (lim_dir == 0) & (ret < 0) & (path.sector_dn.values >= rule.sector_crash_freeze)
        big_dir = np.where(crash, -1, big_dir)
    if rule.bigmove_drop_maxturn is not None:
        heavy = np.nan_to_num(path.turn_s.values, nan=0.0) > rule.bigmove_drop_maxturn
        big_dir = np.where((big_dir == -1) & heavy, 0, big_dir)
    pre_ev = path.pre_event.values if "pre_event" in path else np.zeros(n, bool)
    pre_hol = path.pre_holiday.values if "pre_holiday" in path else np.zeros(n, bool)
    st_dir = path[rule.state_col].values if rule.state_col is not None else None
    fz_dir = path[rule.freeze_col].values if rule.freeze_col is not None else None
    tilt = path[rule.tilt_col].values if rule.tilt_col is not None else np.zeros(n)
    hwc = path[rule.hw_col].values if rule.hw_col is not None else None
    hwm_s = path[rule.hwm_col].values if rule.hwm_col is not None else None
    hwm_b = path[rule.hwm_col_buy].values if rule.hwm_col_buy is not None else hwm_s
    adjc = path[rule.adj_col].values if rule.adj_col is not None else None
    capc = path[rule.cap_col].values if rule.cap_col is not None else None
    if rule.istop_col is not None:
        st_hit = path[f"{rule.istop_col}_hit"].values.astype(bool)
        st_px = path[f"{rule.istop_col}_px"].values
        st_tgt = path[f"{rule.istop_col}_tgt"].values
    intraday = np.zeros(n)
    lot = float(path.lot_q.iloc[0]) if "lot_q" in path else None
    rnd = (lambda v: v) if lot is None else (lambda v: round(v / lot) * lot)   # 持仓按手取整
    fsell = path.fee_sell.values if "fee_sell" in path else np.full(n, C.FEE_SELL)   # 可按日给卖出费率（印花税分段）
    news_excl = path.is_limit.values.astype(bool) if (rule.news_skip_limit and "is_limit" in path) else None
    vr =vr_trailing.reindex(path.index).fillna(1.0).values if vr_trailing is not None else np.ones(n)
    frz = lim_dir
    if rule.limit_freeze and rule.freeze_breadth_max is not None:
        frz = np.where(path.limit_breadth.values <= rule.freeze_breadth_max, frz, 0)
    if rule.limit_freeze and rule.freeze_sealed:
        frz = np.where(path.sealed.values, frz, 0)
    lag_open = bool(rule.exec_lag) and rule.lag_exec == "open"
    O = path.open.values if ((rule.limit_freeze and rule.freeze_exec == "open") or lag_open) else None
    open_lim = (path.open_limit.values if (O is not None and (rule.freeze_skip_limit_open or lag_open))
                else np.zeros(n))
    pend_dir = 0                      # 推迟那笔对应的涨跌停方向
    build_left = 0                    # 建仓期还剩几天（build_days）
    adv_cap = (np.maximum(path.adv.values, 1e6) / C.IMPACT["notional"]) if (rule.max_phi is not None or rule.build_phi is not None) else None
    phi_build = False                 # build_phi：建仓（按成交额上限）还没做完
    frozen_run = 0                    # 已连续推迟的天数

    q = np.zeros(n)
    qo = np.full(n, np.nan)           # 当日开盘成交后的持仓（没有开盘成交为 nan）
    cost = np.zeros(n)
    traded = np.zeros(n, bool)
    last_trade, qp = 0, 0.0
    sched_ok = 0                      # 每 k 天：上一次“该调仓、但取整后目标没变”的日子（算作已调）
    pending = None
    pend_open = None

    def execute(t, qp, want):
        """按 want 成交（涨停买不进、跌停卖不出 → 该方向顺延），返回成交后持仓。"""
        nonlocal last_trade
        if lim_dir[t] > 0 and want > qp:
            want = qp
        elif lim_dir[t] < 0 and want < qp:
            want = qp
        if abs(want - qp) > 1e-12:
            notl = abs(want - qp) * S[t]
            if fee:
                rate = C.FEE_BUY if want > qp else fsell[t]
                if impact:
                    if C.IMPACT.get("form", "sqrt") == "linear":   # 与平方根模型在 2% 名义本金处相等，只改变形状
                        rate += eta * sdd[t] * np.sqrt(0.02 * N / adv[t]) * (notl / 0.02)
                    else:
                        rate += impact_rate(notl * N / adv[t], sdd[t], eta)
            else:
                rate = lam
            cost[t] += rate * notl
            traded[t] = True
            last_trade = t
            return want
        return qp

    for t in range(n):
        tgt = qt[t]
        aim = tgt + tilt[t]                            # 调仓决策的中心（不设 tilt_col 时就是对冲目标）
        if rule.exec_lag and pending is not None and lag_open:   # 昨日的决策今日开盘成交
            blocked = (open_lim[t] > 0 and pending > qp) or (open_lim[t] < 0 and pending < qp)
            if not blocked:
                notl = abs(pending - qp) * O[t]
                rate = (C.FEE_BUY if pending > qp else fsell[t]) if fee else lam
                if impact:
                    rate += impact_rate(notl * N / adv[t], sdd[t], eta)
                cost[t] += rate * notl
                traded[t] = True
                last_trade = t
                qp = pending
                qo[t] = qp
                pending = None
        if rule.exec_lag and pending is not None:      # 昨日的决策今日成交（开盘封死时顺延到收盘）
            qp = execute(t, qp, pending)
            pending = None
        if pend_open is not None and open_lim[t] != 0 and open_lim[t] == pend_dir:
            pend_open = None                           # 开盘仍封在同向涨跌停：不成交，交给今日收盘的规则（若再封板则继续推迟）
        if pend_open is not None:                      # 昨日涨跌停推迟的调仓，今日开盘集合竞价成交
            if abs(pend_open - qp) > 1e-12:
                notl = abs(pend_open - qp) * O[t]
                rate = (C.FEE_BUY if pend_open > qp else fsell[t]) if fee else lam
                if impact:
                    rate += impact_rate(notl * N / adv[t], sdd[t], eta)
                cost[t] += rate * notl
                traded[t] = True
                last_trade = t
                qp = pend_open
            qo[t] = qp
            pend_open = None
        if rule.istop_col is not None and t > 0 and st_hit[t] and st_tgt[t] > qp + 1e-12:
            buy = rnd(st_tgt[t]) - qp
            if buy > 1e-12:
                notl = buy * st_px[t]
                rate = C.FEE_BUY if fee else lam
                if impact:
                    rate += impact_rate(notl * N / adv[t], sdd[t], eta)
                cost[t] += rate * notl
                intraday[t] += buy * (S[t] - st_px[t])
                traded[t] = True
                last_trade = t
                qp = qp + buy
        force = roll[t] or t == 0
        if rule.build_days and rule.build_days > 1 and force:
            build_left = rule.build_days
        if rule.build_phi is not None and force:
            phi_build = True
        building = build_left > 0 or phi_build
        if building:
            force = False
        if rule.max_days is not None and t - last_trade >= rule.max_days:
            force = True
        if rule.news_sigma is not None and abs(ret[t]) > rule.news_sigma * sd[t] and not (news_excl is not None and news_excl[t]):
            force = True
        if rule.event_force and pre_ev[t]:
            force = True
        if rule.holiday_force and pre_hol[t]:
            force = True
        near_ki = near_ki_arr[t]
        mult = 1.0
        if rule.vr_kappa:
            mult *= float(np.clip(vr[t] ** (np.sign(gc[t]) * rule.vr_kappa), 0.5, 2.0))
        if rule.asym != 1.0:
            mult *= rule.asym if gc[t] > 0 else 1.0 / rule.asym
        if near_ki and rule.barrier_zone == "force":
            force = True
        if near_ki and rule.barrier_zone == "freeze":
            mult *= 3.0

        if phi_build:
            mx = rule.build_phi * adv_cap[t] / S[t]
            new = qp + float(np.clip(aim - qp, -mx, mx))
            if abs(aim - qp) <= mx:
                phi_build = False
        elif building:
            new = qp + (aim - qp) / build_left
            build_left -= 1
        elif rule.kind == "daily" or force:
            new = aim
        elif rule.kind == "every_k":
            if t - max(last_trade, sched_ok) >= rule.k:
                new = aim
                if abs(rnd(aim) - qp) < 1e-12:        # 按手取整后不用调：这一天也算调过，避免调仓日整体往后挪
                    sched_ok = t
            else:
                new = qp
        elif rule.kind == "partial":
            new = qp + (adjc[t] if adjc is not None else rule.adj) * (aim - qp)
        else:
            if rule.kind == "band":
                h = rule.band * mult / S[t]
            else:
                gap0 = qp - aim          # >0：对冲过多，需卖出；<0：需买入
                if fee:
                    f_dir = (C.FEE_BUY + fsell[t]) / 2 if rule.fee_band == "sym" else (
                        fsell[t] if gap0 > 0 else C.FEE_BUY)
                    lam_t = f_dir + (0.0 if rule.band_fee_only else imp_eff[t])
                else:
                    lam_t = lam
                h = (hwc[t] if hwc is not None else ww_halfwidth(lam_t, S[t], gc[t], rule.gamma_ra)) * mult
                if hwm_s is not None:                  # 网络给的带宽倍数（按要成交的方向）
                    h *= hwm_s[t] if gap0 > 0 else hwm_b[t]
            gap = qp - aim
            if abs(gap) <= h:
                new = qp
            else:
                new = aim if rule.to_center else aim + np.sign(gap) * h * rule.edge_frac
                a_ = adjc[t] if adjc is not None else rule.adj   # adj_col 只在 kind="partial" 用过；ww 里不设时行为不变
                if a_ != 1.0:                          # 带 + 部分调整：触发后只走到目标位置的 a_ 比例（拆单）
                    new = qp + a_ * (new - qp)
        if st_dir is not None and not force and not building and st_dir[t] != 0 and abs(qp - tgt) > 1e-12:   # 强制调仓日（起息 / 续作 / 最多 k 天 / 事件）不受状态条件影响
            # 明日暴露 ≈ (q − q*)·ΔS：不调仓时的净 delta 与预期方向相反 → 调到目标；相同 → 保留
            if st_dir[t] * (qp - tgt) < 0 and rule.state_mode in ("force", "both"):
                new = new + min(1.0, abs(st_dir[t])) * (tgt - new) if rule.state_scale else tgt
            elif st_dir[t] * (qp - tgt) > 0 and rule.state_mode in ("freeze", "both"):
                new = qp + rule.state_trade_frac * (new - qp)
        if fz_dir is not None and not force and not building and fz_dir[t] * (qp - tgt) > 0:
            new = qp
        if rule.risk_limit is not None:
            scale = 1.0 if rule.cap_vol_ref is None else float(np.clip(rule.cap_vol_ref / vol_arr[t], 0.5, 3.0))
            if capc is not None:
                scale *= capc[t]
            lim_hi = scale * (rule.risk_limit_long if rule.risk_limit_long is not None else rule.risk_limit) / S[t]
            lim_lo = scale * (rule.risk_limit_short if rule.risk_limit_short is not None else rule.risk_limit) / S[t]
            if ko_zone[t]:
                lim_hi = lim_lo = rule.ko_zone_cap / S[t]
            if not building:                           # 建仓期不受上限约束
                new = float(np.clip(new, tgt - lim_lo, tgt + lim_hi))
        if rule.max_phi is not None and not force and not building and not (roll[t] or t == 0):
            mx = rule.max_phi * adv_cap[t] / S[t]
            new = float(np.clip(new, qp - mx, qp + mx))
        new = rnd(new)
        can_freeze = rule.limit_freeze and frz[t] != 0 and not (roll[t] or t == 0)
        if can_freeze and rule.freeze_max_days is not None and frozen_run >= rule.freeze_max_days:
            can_freeze = False                         # 已推迟够天数：今天尾盘照常调仓
        frozen_run = frozen_run + 1 if can_freeze else 0
        if can_freeze:
            # 涨停日卖出 / 跌停日买入虽可成交，但次日大概率延续 —— 推迟到下一个交易日
            executable = (frz[t] > 0 and new < qp) or (frz[t] < 0 and new > qp)
            if O is not None and t + 1 < n and executable:
                pend_open = new                        # 只把"能成交但推迟"的那一笔挪到次日开盘
                pend_dir = frz[t]
            new = qp
            if rule.limit_freeze == "cap" and rule.risk_limit is not None:
                new = float(np.clip(qp, tgt - lim_lo, tgt + lim_hi))
        if big_dir[t] != 0 and not (roll[t] or t == 0) and (new - qp) * big_dir[t] > 0:
            # 涨后买 / 跌后卖：未封板的大幅变动次日常反转，推迟这一笔（只调回上限以内）
            if rule.risk_limit is not None:
                new = float(np.clip(qp, tgt - lim_lo, tgt + lim_hi))
            else:
                new = qp
        new = rnd(new)
        if rule.exec_lag and not (roll[t] or t == 0):
            if abs(new - qp) > 1e-12:
                pending = new                          # 明日收盘成交
        else:
            pending = None
            qp = execute(t, qp, new)
        q[t] = qp

    hedge_pnl = np.zeros(n)
    hedge_pnl[1:] = q[:-1] * np.diff(S) - C.R * DT * q[:-1] * S[:-1]
    if O is not None:                                  # 有开盘成交的日子：昨收→今开用旧持仓，今开→今收用新持仓
        k = np.where(~np.isnan(qo))[0]
        k = k[k > 0]
        hedge_pnl[k] = (q[k - 1] * (O[k] - S[k - 1]) + qo[k] * (S[k] - O[k])
                        - C.R * DT * q[k - 1] * S[k - 1])
    hedge_pnl = hedge_pnl + intraday                   # 盘中触价买单当天的损益（买入价到收盘价）
    out = pd.DataFrame(dict(q=q, net_delta=(q - qt) * S, cost=cost, traded=traded,
                            hedge_pnl=hedge_pnl), index=path.index)
    out["gross_pnl"] = path.opt_pnl.values + hedge_pnl
    out["pnl"] = out.gross_pnl - cost
    return out


def trailing_vr(close: pd.Series, k=5, lookback=120) -> pd.Series:
    r = np.log(close).diff()
    rk = r.rolling(k).sum()
    return (rk.rolling(lookback).var() / (k * r.rolling(lookback).var())).rename("vr")


# ───────────────────────── 批量 ─────────────────────────
def windows(index: pd.DatetimeIndex, min_days: int = 200):
    """自然年窗口（交易日 > min_days 才保留）+ 近 1 年。退市检验用 min_days=60 保留退市前的残年。"""
    out = {}
    for y in C.YEARS:
        m = index.year == y
        if m.sum() > min_days:
            out[str(y)] = index[m]
    a, b = pd.Timestamp(C.LAST_1Y[0]), pd.Timestamp(C.LAST_1Y[1])
    out["last1y"] = index[(index >= a) & (index <= b)]
    return out


def load_tables():
    return {"snowball": SnowballTable(), "call": GreekTable.load("call_bs")}


def build_paths(px: pd.DataFrame, tables=None):
    tables = tables or load_tables()
    paths, vrs = {}, {}
    for code in px:
        close = px[code].dropna()
        vol = blended_hv(close)
        vrs[code] = trailing_vr(close)
        for w, idx in windows(close.index).items():
            idx = idx[vol.reindex(idx).notna().values]
            if len(idx) < 150:
                continue
            for structure in ("snowball", "call"):
                for side in (+1, -1):
                    paths[(code, w, structure, side)] = option_path(
                        structure, side, close.loc[idx], vol.loc[idx], tables)
    return paths, vrs


def summarize(path, res):
    pnl = res.pnl
    eq = pnl.cumsum()
    return dict(pnl=pnl.sum(), cost=res.cost.sum(), gross=res.gross_pnl.sum(),
                n_trades=int(res.traded.sum()), sd_ann=pnl.std() * np.sqrt(C.DAYS),
                maxdd=float((eq - eq.cummax()).min()),
                avg_abs_net_delta=res.net_delta.abs().mean(),
                p99_abs_net_delta=res.net_delta.abs().quantile(0.99))
