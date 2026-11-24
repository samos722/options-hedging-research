"""第 58 步：卖出 call 在没有漂移的模拟市场里（诊断，2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。

模拟器同 src/p3_sim.synth（第 52 步）；call 路径、成本口径、权利金利息同 src/report_call。
python -m src.p3_sim_call run [进程数]
python -m src.p3_sim_call sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import stock_pipeline as P
from .backtest import option_path, run_rule, Rule, impact_rate
from .call_compare import _windows
from .clv_holdout import holdout_codes
from .data import blended_hv
from .final_rules import RULES, strong_dir
from .p3 import OUTD, W18, SCEN, LAM_AVG, zak_cols, cvar
from .p3_base import zak
from .p3_step27 import TEST
from . import p3_sim as SIM

CAP = 0.05
INC = "现任：每日 + 强收不追"
SPECS = [("每日对冲", Rule("daily")), (INC, RULES["call"][2]),
         ("WW γ300 + 上限 5%", Rule("ww300", kind="ww", gamma_ra=300, risk_limit=CAP)),
         ("Zakamouline γ1000 + 上限 5%", zak(1000, risk_limit=CAP)),
         ("手续费带 γ_b1000 + 上限 5%", Rule("fb1000c", kind="ww", gamma_ra=1000, band_fee_only=True, fee_band="asym", risk_limit=CAP)),
         ("拆单 50% + 上限 5%", Rule("p50", kind="partial", adj=0.5, risk_limit=CAP)),
         ("每 2 天 + 上限 5%", Rule("ev2", kind="every_k", k=2, risk_limit=CAP))]


def paths(code, sample, kind, seed, close, amount):
    if seed < 0:
        cl = close
        lim = pd.Series(P._limit_dir(code, np.log(close).diff().fillna(0.0)), index=close.index)
    else:
        cl, lim = SIM.synth(code, close, seed)
    vol = blended_hv(cl)
    rr = np.log(cl).diff().dropna()
    adv = amount.rolling(20, min_periods=5).mean().shift(1)
    out = []
    for w, widx in _windows(cl, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in ["2016", "2017"] + W18:
            continue
        if w in ("2016", "2017") and sample == "711" and kind == "1 月起息":
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or cl.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        S = cl.loc[widx].rename(code if seed < 0 else None)
        p = option_path("call", -1, S, vol.loc[widx], P._G["tables"])
        if seed >= 0:
            p["limit_dir"] = lim.reindex(widx).values.astype(int)
        p["adv"] = adv.reindex(widx).bfill().values
        p["dir"] = 0.0
        out.append((w, p))
    return out


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    dirc = strong_dir(code, close, amount)["call"]
    out = []
    for seed in (-1,) + SIM.SEEDS:
        for w, p in paths(code, sample, kind, seed, close, amount):
            pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
            st = dict(n_lim=int((p.limit_dir != 0).sum()) if "limit_dir" in p else 0, ac1=float(p.ret.autocorr(1)) if p.ret.std() > 0 else np.nan,
                      rv=float(p.ret.std() * np.sqrt(C.DAYS)))
            runs = [(n, r, "真实·关条件" if seed < 0 else "模拟", False) for n, r in SPECS]
            if seed < 0:
                runs.append((INC, RULES["call"][2], "真实·条件照旧", True))
            for sc, lam, prm in SCEN:
                if prm is not None:
                    C.IMPACT.update(prm)
                lam_x = LAM_AVG + (impact_rate(0.02 * C.IMPACT["notional"] / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
                                   if prm is not None else 0.0)
                zak_cols(p, lam_x)
                for name, rule, data, cond in runs:
                    p["dir"] = dirc.reindex(p.index).fillna(0.0).values if cond else 0.0
                    b = run_rule(p, rule, lam)
                    pb = b.pnl.values + pi
                    row = dict(sample=sample, kind=kind, code=code, window=w, data=data, seed=seed, scenario=sc, rule=name,
                               pnl=pb.sum() * 1e4, cost=b.cost.sum() * 1e4, n_trades=int(b.traded.sum()),
                               err=float(pb.std(ddof=1)) * np.sqrt(len(pb)) * 1e4)
                    if name == "每日对冲" and sc == "主口径":
                        row.update(st)
                    out.append(row)
                C.IMPACT.update(C.IMPACT_CAL)
    return out


def run(procs=12):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "另外249", "1 月起息") for c in holdout_codes()]
    rows = []
    with Pool(procs, initializer=p3_init) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 200 == 0:
                print("job", i, flush=True)
    pd.DataFrame(rows).to_parquet(OUTD / "step58_contracts.parquet")
    print("rows", len(rows))


def p3_init():
    from . import p3
    p3._initw()


def summ():
    d = pd.read_parquet(OUTD / "step58_contracts.parquet")
    pd.set_option("display.width", 250)
    q = d[(d.rule == "每日对冲") & (d.scenario == "主口径") & (d.data != "真实·条件照旧") & (d["sample"] == "711")]
    v = q.groupby("data")[["err", "cost", "n_lim", "ac1", "rv"]].mean()
    print("== 模拟器检查（711 只 1 月起息，每日对冲，主口径，全部窗口）"); print(v.round(3).to_string())
    print("模拟 / 真实：误差 %.2f，成本 %.2f，涨跌停天数 %.2f" % tuple(v.loc["模拟", k] / v.loc["真实·关条件", k] for k in ("err", "cost", "n_lim")))
    rows = []
    for (smp, kd), wins in [(k, v_) for k, v_ in TEST.items() if k in (("711", "1 月起息"), ("另外249", "1 月起息"))]:
        h = d[(d["sample"] == smp) & (d.kind == kd) & d.window.isin(wins)]
        base = h[h.rule == "每日对冲"].groupby(["data", "seed", "scenario", "code", "window"])[["pnl", "err", "cost"]].first()
        for (data, sc, rule), g in h.groupby(["data", "scenario", "rule"]):
            bd = "真实·关条件" if data == "真实·条件照旧" else data
            g = g.set_index(["seed", "code", "window"])
            b = base.xs((bd, sc), level=("data", "scenario")).reindex(g.index)
            by_w = (g.pnl - b.pnl).groupby(level="window").mean()
            rows.append(dict(sample=smp, scenario=sc, rule=rule, data=data, vs_daily=(g.pnl - b.pnl).mean(), win_pos=f"{int((by_w > 0).sum())}/{len(by_w)}",
                             err=g.err.mean() / b.err.mean() - 1, dcost=(g.cost - b.cost).mean(),
                             dcvar5=cvar(g.pnl.values) - cvar(b.pnl.values)))
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "step58_summary.csv", index=False, encoding="utf-8-sig")
    for sc in ("主口径", "只算手续费"):
        print(f"== 相对每日对冲（检验窗口 = 2021 以后，{sc}；bp / 份·年）")
        x = t[t.scenario == sc]
        print(x.pivot_table(index="rule", columns=["sample", "data"], values="vs_daily").round(1).to_string())
        print("对冲误差（相对每日对冲）"); print(x.pivot_table(index="rule", columns=["sample", "data"], values="err").round(3).to_string())
        print("尾部 CVaR5 差"); print(x.pivot_table(index="rule", columns=["sample", "data"], values="dcvar5").round(1).to_string())
        print("成本差"); print(x.pivot_table(index="rule", columns=["sample", "data"], values="dcost").round(1).to_string())


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
