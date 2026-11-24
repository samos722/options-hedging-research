"""卖出 call：5% 净 delta 上限到底多常卡住（PDF 第 7 页用）。
最终规则：强收日不调的那天，不调时的缺口有多大、多少被 5% 截住；次日暴露损益按"被截 / 没被截"分开。
第一版（WW γ30 + 5% 上限，调回目标）：WW 半宽和 5% 谁更窄；每笔交易是带触发还是上限触发。
711 只 1 月起息，2018–2025 + 近 1 年。

python -m src.call_check_cap
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import option_path, run_rule, ww_halfwidth
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init
from .final_rules import RULES, strong_dir
from .call_compare import _windows, OUT

FIN, V1 = RULES["call"][2], RULES["call"][1]
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
CAP = 0.05
OUTD = OUT / "checks"


def one(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dv_all = strong_dir(code, close, amount)["call"]
    out = []
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w not in W18 or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        dv = dv_all.reindex(widx).fillna(0.0).values
        p["dir"] = dv
        S, qt, gc, roll = p.S.values, p.q_target.values, p.gamma_cash.values, p.roll.values
        n = len(p)
        dS_next = np.r_[np.diff(S), 0.0]
        # ── 最终规则 ──
        b = run_rule(p, FIN, C.COST_BASE)
        q = b.q.values
        qprev = np.r_[0.0, q[:-1]]
        ok = (np.arange(n) > 0) & ~roll.astype(bool)
        skip = ok & (dv != 0) & (dv * (qprev - qt) > 0)
        g_unc = np.abs(qprev - qt) * S                      # 不调时的缺口（% 名义本金）
        capped = skip & (g_unc > CAP + 1e-12)
        nd = (q - qt)                                        # 收盘后留着的净 delta（份）
        e_next = nd * dS_next                                # 次日暴露损益
        e_unc = (qprev - qt) * dS_next                       # 若不截，次日暴露损益（只看一天）
        rec = dict(code=code, window=w, n_days=n, strong=int((dv != 0).sum()), skip=int(skip.sum()),
                   capped=int(capped.sum()),
                   gap_skip_sum=float(g_unc[skip].sum()), gap_capped_sum=float(g_unc[capped].sum()),
                   e_skip_unc=float(e_next[skip & ~capped].sum() * 1e4), e_skip_cap=float(e_next[capped].sum() * 1e4),
                   e_cap_if_uncapped=float(e_unc[capped].sum() * 1e4),
                   days_at_cap=int((np.abs(nd * S) >= CAP - 1e-9).sum()),
                   days_holding=int((np.abs(nd * S) > 1e-9).sum()))
        gaps = g_unc[skip]
        # ── 第一版 ──
        v = run_rule(p, V1, C.COST_BASE)
        qv = v.q.values
        qvp = np.r_[0.0, qv[:-1]]
        gap = qvp - qt
        lam = np.where(gap > 0, C.FEE_SELL, C.FEE_BUY)
        h = ww_halfwidth(lam, S, gc, V1.gamma_ra)           # 份
        band_tr = ok & (np.abs(gap) > h)
        cap_tr = ok & ~band_tr & (np.abs(gap) * S > CAP + 1e-12)
        rec.update(v1_days=int(ok.sum()), v1_h_gt_cap=int((ok & (h * S > CAP)).sum()),
                   v1_h_med=float(np.median((h * S)[ok])), v1_band_tr=int(band_tr.sum()), v1_cap_tr=int(cap_tr.sum()),
                   v1_trades=int(v.traded.values[ok].sum()))
        out.append((rec, gaps))
    return out


if __name__ == "__main__":
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(12, initializer=_init) as pool:
        res = [x for rr in pool.imap_unordered(one, codes, chunksize=8) for x in rr]
    t = pd.DataFrame([a for a, _ in res])
    gaps = np.concatenate([g for _, g in res])
    OUTD.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUTD / "cap_contracts.csv", index=False)
    s = t.sum(numeric_only=True)
    nc = len(t)
    w = t.groupby("window")[["e_skip_unc", "e_skip_cap", "e_cap_if_uncapped"]].mean().reindex(W18)
    pd.DataFrame([dict(n_contract=nc, strong=s.strong / nc, skip=s.skip / nc, capped=s.capped / nc, capped_share=s.capped / s.skip,
                       share_contract_capped=float((t.capped > 0).mean()),
                       gap_p50=np.percentile(gaps, 50) * 100, gap_p75=np.percentile(gaps, 75) * 100, gap_p90=np.percentile(gaps, 90) * 100,
                       e_skip_unc=w.e_skip_unc.mean(), e_skip_cap=w.e_skip_cap.mean(), e_cap_if_uncapped=w.e_cap_if_uncapped.mean(),
                       v1_h_med=float(np.median(t.v1_h_med)) * 100, v1_h_gt_cap=s.v1_h_gt_cap / s.v1_days,
                       v1_trades=s.v1_trades / nc, v1_band_tr=s.v1_band_tr / nc, v1_cap_tr=s.v1_cap_tr / nc)]).to_csv(OUTD / "cap_summary.csv", index=False)
    print("合约-年", nc)
    print("== 最终规则 ==")
    print(f"每份合约一年：强收日 {s.strong / nc:.1f}，不调的天 {s.skip / nc:.1f}，其中被 5% 截住 {s.capped / nc:.2f}（{s.capped / s.skip:.1%}）")
    print(f"收盘留着净 delta 的天 {s.days_holding / nc:.1f}，其中正好在 5% 上限 {s.days_at_cap / nc:.2f}")
    print(f"一年里至少截住一次的合约 {(t.capped > 0).mean():.1%}；截住次数分布", t.capped.value_counts().sort_index().to_dict())
    print("不调那天的缺口（% 名义本金）分位数：", {q: round(float(np.percentile(gaps, q)) * 100, 2) for q in (10, 25, 50, 75, 90, 95, 99)})
    print(f"缺口 > 5% 的比例 {np.mean(gaps > 0.05):.1%}；> 3% {np.mean(gaps > 0.03):.1%}")
    print("次日暴露损益（bp/合约/年，9 窗口平均）：没被截的不调日", round(w.e_skip_unc.mean(), 2),
          "| 被截的不调日（留 5%）", round(w.e_skip_cap.mean(), 2), "| 被截那几天若不截（只看一天）", round(w.e_cap_if_uncapped.mean(), 2))
    print(w.round(2).to_string())
    print("== 第一版 WW γ30 + 5% ==")
    print(f"WW 半宽中位数 {np.median(t.v1_h_med) * 100:.2f}%；半宽 > 5% 的天占 {s.v1_h_gt_cap / s.v1_days:.1%}")
    print(f"每份合约一年：交易 {s.v1_trades / nc:.1f}（不含起息），带触发 {s.v1_band_tr / nc:.1f}，上限触发 {s.v1_cap_tr / nc:.2f}")
