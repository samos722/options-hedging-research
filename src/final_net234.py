# -*- coding: utf-8 -*-
"""第 234 步：组合对冲——同一只股票上不同起息月的合约合在一起成交（研究日志"第 234 步登记"）。目标持仓不变，只改成本的算法。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_net234 run
→ p3/final_net234/cost.csv（每条规则 × 起息频率：逐份 / 合并不抵消 / 净额 三种口径的每份成本）、days.csv（按日子类型拆）
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_group228 as G8
from . import final_intraday178 as E
from . import final_obj217 as O
from .final_tplus201 import _phase
from .p3 import OUTD

OUT = OUTD / "final_net234"
NOT, Y, QS = C.IMPACT_CAL["notional"], C.IMPACT_CAL["eta"], C.IMPACT_CAL["q_star"]
RULES = {"每日 delta｜收盘": ("daily", {}, None), "每 10 天（随机相位）｜收盘": ("every_r", dict(n=10), 0),
         "WW γ1000｜收盘": ("ww", dict(ww_gamma=1000.0), None), "LMKW η1000｜收盘": ("lmkw", dict(eta=1000.0), None)}
FREQ = {"每月起息": set(range(1, 13)), "每季度起息（1、4、7、10 月）": {1, 4, 7, 10}, "每半年起息（1、7 月）": {1, 7}}


def cost_of(a, sd, adv, buy):
    """a = 成交金额（占一份合约名义本金的比例，≥ 0）；同引擎 final_intraday178.pnl 里的 cost()。返回 (手续费, 冲击)，单位同 a。"""
    phi = a * NOT / adv
    imp = Y * sd * np.sqrt(phi + 1e-10) * np.minimum(np.sqrt((phi + 1e-10) / QS), 1.0)
    fee = np.where(buy, C.FEE_BUY, C.FEE_SELL)
    return fee * a, imp * a


def _dates():
    cache = {}

    def get(code):
        if code not in cache:
            d = pd.read_csv(C.DATA_DIR / "stocks" / f"{code}.csv", usecols=["date", "close"])
            d = d[d.close > 0]
            cache[code] = pd.to_datetime(d.date).dt.strftime("%Y%m%d").astype(int).values
        return cache[code]
    return get


def collect(rule):
    """2021 年以后、711 只：每份合约每天收盘的成交（金额，占名义本金）、当天日波动、日成交额、是不是起息日 / 到期以后。"""
    kind, prm, idle = RULES[rule]
    F = pd.read_csv(G8.OUT / "features.csv", dtype={"code": str, "window": str, "sample": str}).set_index("key")
    get = _dates()
    recs, chk = [], []
    for name in E.SETS["call"]["late"]:
        D = E.load("call", name, "late")
        B, meta = D["B"], D["meta"]
        p_ = dict(prm)
        if kind == "every_r":
            p_["phase"] = _phase(prm["n"], name, len(meta))
        kw = {} if idle is None else dict(idle=idle)
        with torch.no_grad():
            o = E.pnl(D, kind, p_, intra=False, ret_trades=True, **kw)
        tr = o["tr"].double().numpy()
        S, sd, adv, m, roll = (B[k].double().numpy() for k in ("S", "sd", "adv", "mask", "roll"))
        a = np.abs(tr) * S
        fee, imp = cost_of(a, sd, adv, tr > 0)
        c_re = ((fee + imp) * (m > 0)).sum(1)
        chk.append(float(np.abs(c_re - o["c"].double().numpy()).max()))
        keep = ((meta["sample"].astype(str) == "711") & (meta.window.astype(str) != "last1y")).values      # 按核对改：去掉近 1 年那批（2025-10 底起息、还没到期，跟 2025-11 那批重叠）
        f = F.reindex(G8._key(meta).values)
        for i in np.where(keep)[0]:
            code = str(meta.code.iloc[i])
            dts = get(code)
            iss = int(f.issue.iloc[i])
            p0 = int(np.searchsorted(dts, iss))
            assert dts[p0] == iss, (code, iss)
            tt = np.where((m[i] > 0) | (tr[i] != 0))[0]
            tt = tt[p0 + tt < len(dts)]
            rr = np.where((roll[i] > 0) & (np.arange(roll.shape[1]) > 0))[0]
            t_end = rr[0] if len(rr) else -1                                       # 按核对改：到期平仓只标到期那一天（roll 在到期以后一直是真）
            recs.append(pd.DataFrame(dict(code=code, didx=p0 + tt, x=tr[i, tt] * S[i, tt], sd=sd[i, tt], adv=adv[i, tt],
                                          start=(tt == 0), end=(tt == t_end), month=iss // 100 % 100, cid=f"{name}|{i}")))
        print(rule, name, "引擎成本自查最大差", f"{max(chk):.2e}", flush=True)
    return pd.concat(recs, ignore_index=True), max(chk)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, drows = [], []
    for rule in RULES:
        R, chk = collect(rule)
        assert chk < 1e-5, chk
        for fq, months in FREQ.items():
            r = R[R.month.isin(months)]
            nC = r.cid.nunique()
            buy = r.x > 0
            f1, i1 = cost_of(r.x.abs().values, r.sd.values, r.adv.values, buy.values)
            g = r.assign(b=np.where(buy, r.x, 0.0), s=np.where(~buy, -r.x, 0.0), st=r.start, en=r.end).groupby(["code", "didx"]).agg(
                b=("b", "sum"), s=("s", "sum"), net=("x", "sum"), sd=("sd", "first"), adv=("adv", "first"), st=("st", "any"), en=("en", "any"), k=("x", "size"))
            fb, ib = cost_of(g.b.values, g.sd.values, g.adv.values, np.ones(len(g), bool))
            fs, is_ = cost_of(g.s.values, g.sd.values, g.adv.values, np.zeros(len(g), bool))
            fn, in_ = cost_of(g.net.abs().values, g.sd.values, g.adv.values, g.net.values > 0)
            tot = lambda v: float(np.sum(v) / nC * 1e4)
            row = dict(rule=rule, freq=fq, n_contract=nC, per_fee=tot(f1), per_imp=tot(i1), gross_fee=tot(fb + fs), gross_imp=tot(ib + is_), net_fee=tot(fn), net_imp=tot(in_),
                       share_days_offset=float(((g.b > 0) & (g.s > 0)).mean()), avg_contracts_per_stockday=float(g.k.mean()))
            row["per"], row["gross"], row["net"] = row["per_fee"] + row["per_imp"], row["gross_fee"] + row["gross_imp"], row["net_fee"] + row["net_imp"]
            rows.append(row)
            typ = np.select([g.st & g.en, g.st, g.en], ["起息 + 到期同一天", "有起息", "有到期平仓"], "平常日子")
            for ty in np.unique(typ):
                k = typ == ty
                drows.append(dict(rule=rule, freq=fq, day_type=ty, n_stockdays=int(k.sum()), saving=float(((fb + fs + ib + is_) - (fn + in_))[k].sum() / nC * 1e4)))
            print(rule, fq, {kk: round(v, 2) for kk, v in row.items() if isinstance(v, float)}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cost.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(drows).to_csv(OUT / "days.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["rule", "freq", "per", "gross", "net", "per_fee", "gross_fee", "net_fee", "per_imp", "gross_imp", "net_imp", "share_days_offset", "avg_contracts_per_stockday"]].round(2).to_string(index=False))
    print(pd.DataFrame(drows).round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
