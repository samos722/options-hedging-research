"""第 91 步：call 报告的规则族在 BS delta 和局部波动 delta 下重比（见 docs/第三阶段_研究日志.md）。
第 96 步（偏斜的剂量检验）也用这里的 process，只换表和规则（MODE = "96"）。

python -m src.p3_step91 run [进程数]
python -m src.p3_step91 sum
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, impact_rate
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .p3 import OUTD, zak_cols, COND_F, LAM_AVG, W18
from .p3_base import zak
from .pricing import GreekTable
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step74 as S74
from . import report_call as RC
from . import report_snowball as RS
from .p3_timing import transform

BS, LV = S74.BS, "局部波动"
ZK = "Zakamouline γ1000 + 上限 5%"
KEYR = ("每日对冲", ZK)


def _rules91():
    out = []
    for name, fam, rule, prep, key in RC.SPECS:
        if fam == "加条件":
            continue
        r2 = rule if rule.kind == "every_k" else replace(rule, name=rule.name + "_m7", max_days=7)
        out.append((name, fam, r2))
    return out


MODES = {
    "91": dict(tables={BS: None, LV: "call_lv"}, rules=_rules91(), tag="step91"),
    "96": dict(tables={BS: None, "d=0（对称）": "call_lvd0", "d=0.5": "call_lvd50", "d=1（原样）": "call_lv"},
               rules=[("每日对冲", "基准", Rule("daily")),
                      ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
               tag="step96", main_only=True),
    # 第 96b 步：只有期限形状（正态样本，微笑平）
    "96b": dict(tables={BS: None, "只有期限形状（正态）": "call_lvg", "d=0（对称）": "call_lvd0", "d=1（原样）": "call_lv"},
                rules=[("每日对冲", "基准", Rule("daily")),
                       ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
                tag="step96b", main_only=True),
    # 第 97 步：对照——只是"多拿一点股票"？BS delta 加常数（第 83 步局部波动平均多 1.45 个百分点）
    "97": dict(tables={BS: None, LV: "call_lv", "BS + 1.45 点": ("shift", 0.0145), "BS + 3 点": ("shift", 0.03)},
               rules=[("每日对冲", "基准", Rule("daily")),
                      ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
               tag="step97", main_only=True),
    # 第 108 步：只留局部波动的形状（减掉平均多拿的 1.45 点）
    "108": dict(tables={BS: None, LV: "call_lv", "局部波动 − 1.45 点": ("lvshift", "call_lv", -0.0145)},
                rules=[("每日对冲", "基准", Rule("daily")),
                       ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
                tag="step108_call", main_only=True),
    # 第 109 步：对冲用的 vol 估错 ±10%
    "109": dict(tables={BS: None, LV: "call_lv", "BS × 0.9": ("bsscale", 0.9), "局部波动 × 0.9": ("lvscale", "call_lv", 0.9),
                        "BS × 1.1": ("bsscale", 1.1), "局部波动 × 1.1": ("lvscale", "call_lv", 1.1)},
                rules=[("每日对冲", "基准", Rule("daily")),
                       ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
                tag="step109", main_only=True),
    # 第 98 步：数据驱动的最小方差 delta（Hull–White 2017），系数见 p3/step98_mv.json
    "98": dict(tables={BS: None, LV: "call_lv", "最小方差 delta": ("mv", "step98_mv.json")},
               rules=[("每日对冲", "基准", Rule("daily")),
                      ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
               tag="step98", main_only=True),
}
_T = {}


def _init(mode):
    S55._init()
    _T["mode"] = mode
    for n, t in MODES[mode]["tables"].items():
        if isinstance(t, str):
            _T[n] = GreekTable.load(t)
        elif isinstance(t, tuple) and t[0] in ("lvshift", "lvscale"):
            _T[n] = GreekTable.load(t[1])
        elif isinstance(t, tuple) and t[0] == "mv":
            import json
            _T[n] = json.load(open(OUTD / t[1]))


def process(args):
    code, sample, kind = args
    cfg = MODES[_T["mode"]]
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RC._features(code, close, amount), code, close, amount, "none")
    rows = []
    for w, widx in _windows(close, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in ["2016", "2017"] + W18:
            continue
        if w in ("2016", "2017") and sample == "711" and kind == "1 月起息":
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        Fw = {k: v.reindex(widx) for k, v in F.items()}
        p = RC._path(code, close, vol, widx, Fw)
        pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
        S = p.S.values
        q_tab = p.q_target.values.copy()
        x, d, sig, s0 = p.x.values, p.d.values, p.vol.values, p.s0.values
        tg = {}
        for n, t in cfg["tables"].items():
            if isinstance(t, tuple) and t[0] == "shift":   # BS delta + c（delta 单位），同样按上限截断
                tg[n] = np.clip(q_tab * s0 + t[1], -C.DELTA_CAP, C.DELTA_CAP) / s0
                continue
            if isinstance(t, tuple) and t[0] == "lvscale":   # 第 109 步：局部波动表，vol × k
                tg[n] = np.array([float(np.clip(_T[n].lookup("delta", sig[t_] * t[2], int(min(d[t_], 251)), x[t_]), -C.DELTA_CAP, C.DELTA_CAP)) / s0[t_]
                                  for t_ in range(len(p))])
                continue
            if isinstance(t, tuple) and t[0] == "bsscale":   # 第 109 步：BS delta，vol × k
                from .pricing import bs_call_greeks
                tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
                tg[n] = np.clip(bs_call_greeks(x, tau, sig * t[1])[1], -C.DELTA_CAP, C.DELTA_CAP) / s0
                continue
            if isinstance(t, tuple) and t[0] == "lvshift":   # 第 108 步：局部波动 delta + 常数
                tg[n] = np.array([float(np.clip(_T[n].lookup("delta", sig[t_], int(min(d[t_], 251)), x[t_]) + t[2], -C.DELTA_CAP, C.DELTA_CAP)) / s0[t_]
                                  for t_ in range(len(p))])
                continue
            if isinstance(t, tuple) and t[0] == "mv":      # 第 98 步
                from .p3_step98 import mv_delta
                tg[n] = np.clip(mv_delta(p, _T[n]), -C.DELTA_CAP, C.DELTA_CAP) / s0
                continue
            tg[n] = q_tab if t is None else np.array(
                [float(np.clip(_T[n].lookup("delta", sig[t_], int(min(d[t_], 251)), x[t_]), -C.DELTA_CAP, C.DELTA_CAP)) / s0[t_] for t_ in range(len(p))])
        own = float(np.log(S[-1] / S[0]))
        scen = S74.SCEN[:1] if cfg.get("main_only") else S74.SCEN
        for sc, lam, prm in scen:
            if prm is not None:
                C.IMPACT.update(prm)
            lam_x = LAM_AVG + (impact_rate(0.02 * C.IMPACT["notional"] / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
                               if prm is not None else 0.0)
            p["q_target"] = q_tab                 # 带的中心偏移按 BS 目标算
            if cfg.get("t_from_d"):               # 第 115 步：续作后剩余期限按合约内天数算
                t_save = p.t.values.copy()
                p["t"] = p.d.values
            zak_cols(p, lam_x)
            if cfg.get("t_from_d"):
                p["t"] = t_save
            for tname, q in tg.items():
                for hname, fam, rule in cfg["rules"]:
                    if sc != "主口径" and hname not in KEYR:
                        continue
                    p["dir"] = Fw["dir_call"].fillna(0.0).values
                    p["q_target"] = q
                    b = run_rule(p, rule, lam)
                    pb = b.pnl.values + pi
                    rows.append(S55._row("call", sample, kind, code, w, sc, f"{tname} | {hname}", pb, b, S, RC._fees(b.q.values, S),
                                         target=tname, hedger=hname, family=fam, own=own, q_mean=float(np.mean(q - q_tab) * 100)))
            C.IMPACT.update(C.IMPACT_CAL)
        p["q_target"] = q_tab
    return rows


def run(procs=8, mode="91"):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + [(c, "另外249", "1 月起息") for c in RS.holdout_codes()]
    rows = []
    with Pool(procs, initializer=_init, initargs=(mode,)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 200 == 0:
                print("job", i, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / f"{MODES[mode]['tag']}_contracts.parquet")
    print("contracts", len(d))


def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


def summ():
    d = pd.read_parquet(OUTD / "step91_contracts.parquet")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 400)
    m = d[d.scenario == "主口径"]
    rows = []
    for (smp, knd), g in m.groupby(["sample", "kind"]):
        for (tn, hn), h in g.groupby(["target", "hedger"]):
            hi = h.set_index(["code", "window"])
            dl = g[(g.target == tn) & (g.hedger == "每日对冲")].set_index(["code", "window"]).pnl.reindex(hi.index)
            bs = g[(g.target == BS) & (g.hedger == hn)].set_index(["code", "window"]).pnl.reindex(hi.index)
            gain = (hi.pnl - dl).groupby(level="window").mean()
            sd_b = hi.pnl.groupby(level="window").std()
            sd_bs = bs.groupby(level="window").std()
            rows.append(dict(sample=smp, kind=knd, target=tn, hedger=hn, family=h.family.iloc[0], n=len(h), cost=h.cost.mean(), err=h.err.mean(),
                             sd=h.pnl.std(), cvar5=_cvar(h.pnl), mean=h.pnl.mean(),
                             gain_daily=gain.mean(), gain_pos=f"{int((gain > 0).sum())}/{len(gain)}",
                             d_sd_bs=h.pnl.std() - bs.std(), d_cvar_bs=_cvar(h.pnl) - _cvar(bs.dropna()), d_mean_bs=(hi.pnl - bs).mean(),
                             sd_lower_batches=f"{int((sd_b < sd_bs).sum())}/{len(sd_b)}"))
    T = pd.DataFrame(rows)
    for (smp, knd, tn), t in T.groupby(["sample", "kind", "target"]):
        fr = [not ((t.cost <= r.cost) & (t.err <= r.err) & ((t.cost < r.cost) | (t.err < r.err))).any() for _, r in t.iterrows()]
        T.loc[t.index, "frontier"] = fr
        T.loc[t.index, "rank_sd"] = t.sd.rank().astype(int)
        T.loc[t.index, "rank_cvar"] = (-t.cvar5).rank().astype(int)
    T.to_csv(OUTD / "step91_grid.csv", index=False, encoding="utf-8-sig")
    print("== 主口径：每条规则、两种目标（d_*_bs = 局部波动 − BS，同一规则；gain_daily = 相对同一目标下的每日对冲）")
    print(T.sort_values(["sample", "kind", "target", "err"]).round(2).to_string(index=False))
    # 判定 1：局部波动对每条规则是否都更稳（三组标准差都更低）
    lv = T[T.target == LV]
    v1 = lv.groupby("hedger").agg(all_lower=("d_sd_bs", lambda s: bool((s < 0).all())), d_sd_max=("d_sd_bs", "max"), d_sd_mean=("d_sd_bs", "mean"),
                                  d_cvar_min=("d_cvar_bs", "min"), d_mean_min=("d_mean_bs", "min"))
    print("\n== 判定 1：局部波动 − BS（同一规则，三组）"); print(v1.round(2).to_string())
    # 判定 2：推荐规则
    z = T[T.hedger == ZK][["sample", "kind", "target", "frontier", "gain_daily", "gain_pos", "rank_sd", "rank_cvar"]]
    print("\n== 判定 2：Zakamouline γ1000 + 7 天"); print(z.round(2).to_string(index=False))
    # 判定 3：各目标下风险最低
    b3 = T.loc[T.groupby(["sample", "kind", "target"]).sd.idxmin(), ["sample", "kind", "target", "hedger", "sd", "cvar5", "mean"]]
    b4 = T.loc[T.groupby(["sample", "kind", "target"]).cvar5.idxmax(), ["sample", "kind", "target", "hedger", "sd", "cvar5", "mean"]]
    print("\n== 判定 3：标准差最低"); print(b3.round(2).to_string(index=False))
    print("== 最差 5% 最好"); print(b4.round(2).to_string(index=False))
    # 只算手续费口径
    f = d[d.scenario == "只算手续费"]
    print("\n== 只算手续费（每日、Zakamouline γ1000）")
    print(f.groupby(["sample", "kind", "target", "hedger"]).agg(sd=("pnl", "std"), cvar5=("pnl", _cvar), mean=("pnl", "mean"), cost=("cost", "mean")).round(2).to_string())
    # 判定 4：对照第 83 步
    try:
        o = pd.read_parquet(OUTD / "step83_contracts.parquet")
        o = o[(o.scenario == "主口径") & o.hedger.str.startswith("B")]
        a = m[m.hedger == ZK]
        k = ["sample", "kind", "code", "window", "target"]
        j = a.set_index(k).pnl.to_frame("p91").join(o.set_index(k).pnl.rename("p83"), how="inner")
        print("\n== 判定 4：与第 83 步 B（主口径）对照：", len(j), "份，最大差", float((j.p91 - j.p83).abs().max()))
    except Exception as e:
        print("对照失败", e)


if __name__ == "__main__":
    md = sys.argv[3] if len(sys.argv) > 3 else "91"
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 8, md)
    else:
        summ()
