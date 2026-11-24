"""诊断：对冲目标每天的变化里，vol 更新带来的部分（带教 2026-11-05 第 3 条；见 docs/第三阶段_研究日志.md）。

q_t = delta(S_t, d_t, σ_t)，q̃_t = delta(S_t, d_t, σ_{t−1})。vol 部分 = q_t − q̃_t，股价 + 时间部分 = q̃_t − q_{t−1}。
711 只 1 月起息，雪球（不续作）和 call。手续费按每日对冲、买万 2 卖万 7、名义本金 = 1。
python -m src.p3_volfee
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .pricing import bs_call_greeks
from .p3 import OUTD
from . import report_snowball as RS
from . import report_call as RC


def _fee(dq, S):
    return np.where(dq > 0, C.FEE_BUY, C.FEE_SELL) * np.abs(dq) * S


def _parts(q, qn, S, dsig):
    """q：每天目标；qn：vol 不更新时的目标。返回逐日（t ≥ 1）各部分。"""
    tot = q[1:] - q[:-1]
    vol = q[1:] - qn[1:]
    px = qn[1:] - q[:-1]
    return dict(tot=np.abs(tot).sum(), vol=np.abs(vol).sum(), px=np.abs(px).sum(), opp=float(((vol * px) < 0).sum()), n=len(tot),
                fee_tot=_fee(tot, S[1:]).sum(), fee_px=_fee(px, S[1:]).sum(),
                by=pd.DataFrame(dict(dsig=np.abs(dsig[1:]), vol=np.abs(vol), tot=np.abs(tot))))


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    tab = P._G["tables"]["snowball"]
    out = []
    F = RS._features(code, close, amount)
    for w, widx in _windows(close, "711", "1 月起息").items():
        widx = RS._ok_window(w, widx, "711", "1 月起息", vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        n = min(e, len(p))
        if n < 3:
            continue
        x, d, ki, sig, cp, s0 = (p[c].values[:n] for c in ("x", "d", "ki", "vol", "coupon", "s0"))
        q = p.q_target.values[:n]
        qn = q.copy()
        for t in range(1, n):
            tag = "post" if ki[t] else "pre"
            qn[t] = float(np.clip(tab.lookup(f"{tag}_delta", sig[t - 1], int(d[t]), x[t], cp[t]), -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
        r = _parts(q, qn, p.S.values[:n], np.r_[0.0, np.diff(sig)])
        out.append(dict(struct="snowball", code=code, window=w, **{k: v for k, v in r.items() if k != "by"}, by=r["by"]))
    Fc = RC._features(code, close, amount)
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w in ("2016", "2017"):
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        Fw = {k: v.reindex(widx) for k, v in Fc.items()}
        p = RC._path(code, close, vol, widx, Fw)
        x, sig = p.x.values, p.vol.values
        tau = np.maximum(C.CALL_T - p.d.values / C.DAYS, 1e-6)
        q = p.q_target.values
        qn = q.copy()
        qn[1:] = np.clip(bs_call_greeks(x[1:], tau[1:], sig[:-1])[1], -C.DELTA_CAP, C.DELTA_CAP)
        r = _parts(q, qn, p.S.values, np.r_[0.0, np.diff(sig)])
        out.append(dict(struct="call", code=code, window=w, **{k: v for k, v in r.items() if k != "by"}, by=r["by"]))
    return out


def main():
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(8, initializer=RS._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=4):
            rows += r
    by = pd.concat([r.pop("by").assign(struct=r["struct"]) for r in rows], ignore_index=True)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("合约数", d.groupby("struct").size().to_dict())
    for st, g in d.groupby("struct"):
        s = g[["tot", "vol", "px", "opp", "n", "fee_tot", "fee_px"]].sum()
        print(f"\n== {st}：目标变化 Σ|Δq| 中 vol 部分 / 股价 + 时间部分（同一单位）= {s.vol / s.tot:.2f} / {s.px / s.tot:.2f}；"
              f"两部分方向相反的天数 {s.opp / s.n * 100:.1f}%；每日对冲手续费 {s.fee_tot / len(g) * 1e4:.2f}bp / 份，vol 不更新时 {s.fee_px / len(g) * 1e4:.2f}bp / 份")
        yr = g.assign(y=g.window.str[:4]).groupby("y")[["vol", "tot"]].sum()
        print("  逐年 vol 部分占比", (yr.vol / yr.tot).round(2).to_dict())
        b = by[by.struct == st].copy()
        b["bin"] = pd.cut(b.dsig * 100, [-0.01, 0.1, 0.25, 0.5, 1, 2, 100], labels=["≤0.1", "0.1–0.25", "0.25–0.5", "0.5–1", "1–2", ">2"])
        t = b.groupby("bin", observed=True).agg(days=("vol", "size"), vol=("vol", "sum"), tot=("tot", "sum"))
        t["days%"] = t.days / t.days.sum() * 100
        t["vol 部分占这些天目标变化"] = t.vol / t.tot
        t["占全部 vol 部分%"] = t.vol / t.vol.sum() * 100
        print("  按当天 vol 变化（百分点）分组：")
        print(t.round(2).to_string())
    d.drop(columns=[c for c in d.columns if c == "by"]).to_csv(OUTD / "volfee_contracts.csv", index=False)


if __name__ == "__main__":
    main()
