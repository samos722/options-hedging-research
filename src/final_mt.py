"""第 152 步：多重检验 SPA / StepM / MCS（研究日志第 152 步的事先登记）。

python -m src.final_mt run        # → outputs/stocks/grid711/final/mt/{scores,spa,stepm,mcs}_l{6,12,24}.csv、check.csv
样本：711 只、2021-01 到 2025-12 起息（1 月、7 月、其余月份合起来；last1y = 2025-10-30 起息，并进 2025-10）。
时间单位 = 起息月（59 个：7 月起息只有 2021–2024 年，2025-07 没有合约）。分数 = 均值 − 1.5 × 标准差（每份合约的损益，bp）。
分数用影响函数线性化成每月"损失" y_t（平均正好 = −分数），交给 arch 的 SPA（Hansen 2005）、StepM（Romano–Wolf 2005；
这两个先按 Hansen 2005 除以 ω̂，因为 arch 6.3.0 的 studentize 开关不起作用，见 studentized()）、
MCS（Hansen–Lunde–Nason 2011），平稳自助法（Politis–Romano 1994），平均块长 12（敏感性 6、24），10,000 次，种子 0。
检查：线性化的自助标准误 vs 直接重抽起息月重算分数的自助标准误（Romano–Wolf 情形 3.2）。
"""
import sys

import numpy as np
import pandas as pd
from arch.bootstrap import MCS, SPA, StationaryBootstrap, StepM

from .p3 import OUTD

OUT = OUTD.parent / "final"
SETS = ("sb_final_real", "sb_final_fresh")
BASE = "每日 delta"
C_SD = 1.5
REPS = 10000
BLOCKS = (12, 6, 24)
SKIP = ("B check",)                                  # 自查用的对冲（查表 delta = 每日 delta），不算方法


def issue_month(meta):
    w = meta.window.astype(str)
    return np.where(w == "last1y", "2025-10", np.where(w.str.len() == 4, w + "-01", w))


def load():
    """合并样本：每份合约 × 方法 的损益（bp）和起息月。只留两份文件里都有的方法。"""
    Xs, ms, keys = [], [], None
    zs = {}
    for n in SETS:
        zs[n] = np.load(OUT / "pnl" / f"{n}.npz")
        k = [h for h in zs[n].files if not h.startswith(SKIP)]                     # zs[n] 下面会换成 dict
        keys = k if keys is None else [h for h in keys if h in k]
    for n in SETS:                                   # 第 154 步的 HAR 波动 delta（final_macro 存在 final/macro/pnl/；事后波动那个是诊断，不算方法）
        fm = OUT / "macro" / "pnl" / f"{n}.npz"
        if fm.exists():
            zm = np.load(fm)
            zs[n] = {**{h: zs[n][h] for h in zs[n].files}, **{h: zm[h] for h in zm.files if h.startswith("HAR")}}
    keys = [h for h in keys if all(h in zs[n] for n in SETS)] + sorted(set.intersection(*[{h for h in zs[n] if h.startswith("HAR")} for n in SETS]))
    for n in SETS:
        meta = pd.read_csv(OUTD / f"dl9_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        mo = issue_month(meta)
        sel = (meta["sample"].astype(str) == "711").values & (mo >= "2021-01")
        Xs.append(np.stack([zs[n][h][sel].astype(np.float64) * 1e4 for h in keys], 1))
        ms.append(mo[sel])
    return np.concatenate(Xs), np.concatenate(ms), keys


ALIASES = {}


def dedupe(X, keys):
    """逐份合约损益完全相同的配置是同一个方法（"第 1000 轮"就是选中的检查点、WW γ1000 = 对称 WW 带），只留第一个，别名记在 ALIASES。
    不去重时两两之差恒为 0，MCS 的 T_R 算不下去（arch _compute_r 报 IndexError）。第 152 步登记的补充 2。"""
    seen, keep = {}, []
    ALIASES.clear()
    for j, h in enumerate(keys):
        b = X[:, j].tobytes()
        if b in seen:
            ALIASES[h] = seen[b]
        else:
            seen[b] = h
            keep.append(j)
    return X[:, keep], [keys[j] for j in keep]


def linearize(X, mon):
    """φ_i = 分数 + (p_i − m) − 1.5·[(p_i − m)² − v]/(2·sd)；y_t = −(T/N)·Σ_{i∈t} φ_i。"""
    N = len(X)
    m, v = X.mean(0), X.var(0)
    sd = np.sqrt(v)
    score = m - C_SD * sd
    phi = score + (X - m) - C_SD * ((X - m) ** 2 - v) / (2 * sd)
    months, t = np.unique(mon, return_inverse=True)
    T = len(months)
    S0 = np.bincount(t, minlength=T).astype(float)
    S1 = np.zeros((T, X.shape[1]))
    S2 = np.zeros((T, X.shape[1]))
    P = np.zeros((T, X.shape[1]))
    np.add.at(S1, t, X)
    np.add.at(S2, t, X ** 2)
    np.add.at(P, t, phi)
    y = -(T / N) * P
    return dict(score=score, m=m, sd=sd, y=y, months=months, S0=S0, S1=S1, S2=S2)


def se_check(L, keys, block, reps=REPS, seed=0):
    """θ_s = 分数_s − 分数_基准 的自助标准误：线性化 vs 直接重算（同一组重抽的起息月）。"""
    T = len(L["months"])
    bs = StationaryBootstrap(block, np.arange(T), seed=seed)
    Cnt = np.zeros((reps, T))
    for r, (pos, _) in enumerate(bs.bootstrap(reps)):
        Cnt[r] = np.bincount(pos[0], minlength=T)
    j = keys.index(BASE)
    lin = -(Cnt @ L["y"]) / T                          # 每次重抽的分数（线性化）
    N_ = Cnt @ L["S0"]
    m_ = (Cnt @ L["S1"]) / N_[:, None]
    v_ = (Cnt @ L["S2"]) / N_[:, None] - m_ ** 2
    dirs = m_ - C_SD * np.sqrt(np.maximum(v_, 0))
    th_lin = lin - lin[:, [j]]
    th_dir = dirs - dirs[:, [j]]
    return th_lin.std(0), th_dir.std(0), th_dir.mean(0)


def stepm_direct(L, keys, block, size=0.05, reps=REPS, seed=0):
    """第 152 步登记的补充 3：线性化检查超 10% 时，StepM 改成直接对分数做自助法（Romano–Wolf 2005 情形 3.2）。
    θ*_s = 重抽起息月后重算的分数差（同 se_check 的 th_dir），除以它的自助标准差 se_s；中心化照 arch 的 consistent
    （t_s ≥ −√(2·loglog n) 的减 θ̂_s，更差的不减；Hansen 2005），逐步剔除照 arch StepM.compute。"""
    T = len(L["months"])
    bs = StationaryBootstrap(block, np.arange(T), seed=seed)
    Cnt = np.zeros((reps, T))
    for r, (pos, _) in enumerate(bs.bootstrap(reps)):
        Cnt[r] = np.bincount(pos[0], minlength=T)
    j = keys.index(BASE)
    N_ = Cnt @ L["S0"]
    m_ = (Cnt @ L["S1"]) / N_[:, None]
    v_ = (Cnt @ L["S2"]) / N_[:, None] - m_ ** 2
    dirs = m_ - C_SD * np.sqrt(np.maximum(v_, 0))
    th = np.delete(dirs - dirs[:, [j]], j, axis=1)
    th_hat = np.delete(L["score"] - L["score"][j], j)
    se = th.std(0)
    t = th_hat / se
    valid = t >= -np.sqrt(2 * np.log(np.log(T)))
    Z = (th - np.where(valid, th_hat, 0.0)) / se
    others = [h for h in keys if h != BASE]
    active = np.ones(len(others), bool)
    better, steps = np.zeros(len(others), bool), []
    while active.any():
        crit = np.percentile(Z[:, active].max(1), 100 * (1 - size))
        new = active & (t > crit)
        steps.append((float(crit), int(new.sum())))
        if not new.any():
            break
        better |= new
        active &= ~new
    return pd.DataFrame(dict(method=others, d_score=th_hat, se_dir=se, t_dir=t, consistent_valid=valid, superior=better)), steps


def run_stepm_direct(loader=None, out=None):
    """第 152 步登记的补充 3：块长 24 用直接自助法的 StepM（正式）；块长 12、6 也跑，只用来跟 arch 的结果核对代码。
    loader / out：第 152b 步换方法全集、换输出目录用（默认 = 第 152 步原样）。"""
    X, mon, keys0 = (loader or load)()
    X, keys = dedupe(X, keys0)
    L = linearize(X, mon)
    O = out or (OUT / "mt")
    for block in (24, 12, 6):
        D, steps = stepm_direct(L, keys, block)
        A = pd.read_csv(O / f"stepm_l{block}.csv").set_index("method")
        D["superior_arch"] = D.method.map(A.superior)
        D.to_csv(O / f"stepm_direct_l{block}.csv", index=False)
        sd, sa = set(D.method[D.superior]), set(D.method[D.superior_arch.astype(bool)])
        print(f"块长 {block}：直接自助法 显著好于每日 delta {len(sd)} 个，arch {len(sa)} 个；只在直接版 {sorted(sd - sa)}；只在 arch {sorted(sa - sd)}；逐步的临界值 {steps}", flush=True)


class MCSLowMem(MCS):
    """第 152b 步：arch 6.3.0 MCS 的 T_R 法，同样的运算、同样的顺序，只是省内存（逐份 / 分块算，不另存标准化后的副本，
    淘汰时不对整个 reps × k × k 数组做花式索引复制）。arch 原版在 190 个方法时峰值约 9–12GB，11-11 17:23 机器因内存不足重启。
    数值跟原版逐位相同（逐元素运算和 max 不依赖顺序；方差按 axis 0 逐行累加，跟 numpy 对 axis 0 的归约顺序相同）——用 check_lowmem() 验证。"""
    CHUNK = 250

    def _compute_r(self) -> None:
        losses = self._losses_arr
        mean_losses = losses.mean(0)[:, None]
        loss_diffs = mean_losses - mean_losses.T
        bm = np.zeros((self.reps, self.k, self.k))
        for j, data in enumerate(self.bootstrap.bootstrap(self.reps)):
            bs_index = data[0][0]
            self._bootstrap_indices.append(np.asarray(bs_index, dtype=int))
            mls = losses[bs_index].mean(0)[:, None]
            bm[j] = mls - mls.T
        bm -= loss_diffs
        acc = np.zeros((self.k, self.k))
        for j in range(self.reps):
            acc += bm[j] ** 2
        variances = acc / self.reps
        variances += np.eye(self.k)
        self._variances = variances
        sq = np.sqrt(variances)
        std_loss_diffs = loss_diffs / sq
        bm /= sq                                                   # 就地标准化（= 原版的 std_bs_mean_losses）
        included = np.ones(self.k, dtype=np.bool_)
        eliminated = []
        while included.sum() > 1:
            indices = np.argwhere(included)
            idx = indices.flatten()
            included_loss_diffs = std_loss_diffs[indices, indices.T]
            test_stat = np.max(included_loss_diffs)
            sim = np.empty(self.reps)
            for a in range(0, self.reps, self.CHUNK):
                sub = bm[a:a + self.CHUNK][:, idx][:, :, idx]
                sim[a:a + self.CHUNK] = np.max(np.max(sub, 2), 1)
            pval = (test_stat < sim).mean()
            loc = np.argwhere(included_loss_diffs == test_stat)
            i = loc.squeeze()[0]
            eliminated.append((indices.flat[i], pval))
            included[indices.flat[i]] = False
        indices = np.argwhere(included).flatten()
        for ind in indices:
            eliminated.append((ind, 1.0))
        self._pvalues = self._format_pvalues(eliminated)


def check_lowmem(n_methods=60, block=12, reps=2000):
    """MCSLowMem vs arch 原版：同一批损失、同一种子，T_R 的 p 值应逐位相同。"""
    X, mon, keys0 = load()
    X, keys = dedupe(X, keys0)
    L = linearize(X, mon)
    Lp = pd.DataFrame(L["y"], columns=keys).iloc[:, :n_methods]
    a = MCS(Lp, size=0.10, reps=reps, block_size=block, method="R", bootstrap="stationary", seed=0)
    a.compute()
    b = MCSLowMem(Lp, size=0.10, reps=reps, block_size=block, method="R", bootstrap="stationary", seed=0)
    b.compute()
    pa, pb = a.pvalues["Pvalue"], b.pvalues["Pvalue"].reindex(a.pvalues.index)
    print(f"{n_methods} 个方法、{reps} 次：p 值最大差 {float((pa - pb).abs().max())}，逐位相同 {bool((pa.values == pb.values).all())}，"
          f"淘汰顺序相同 {list(a.pvalues.index) == list(b.pvalues.index)}，方差最大差 {float(np.abs(a._variances - b._variances).max())}", flush=True)


def studentized(yb, ym, block):
    """arch 6.3.0 的 SPA、StepM 不按 studentize 除标准误（这个开关只改了说明文字，统计量仍是未标准化的均值差；见研究日志第 152 步）。
    照 Hansen 2005 的 studentized 统计量：先用 arch 自己的平稳自助法核估计（SPA._compute_variance，即 Hansen 2005 的 ω̂²）
    算每个方法 d_k = 基准损失 − 方法损失 的长期方差，把 d_k 除以 ω̂_k，再交给 arch（基准 = 0，方法 = −d_k/ω̂_k）。
    这样 arch 算的就是 √n·d̄*_k/ω̂_k 的自助分布，consistent 的门槛也正好变成 Hansen 的 −√(2·loglog n / n)。"""
    s = SPA(yb, ym, block_size=block, reps=10, bootstrap="stationary", seed=0)
    s._compute_variance()
    om = np.sqrt(s._loss_diff_var)
    d = (yb.values[:, None] - ym.values) / om
    return (pd.Series(np.zeros(len(d)), index=yb.index, name=BASE), pd.DataFrame(-d, columns=ym.columns, index=ym.index), om)


def run(loader=None, out=None):
    """loader / out：第 152b 步换方法全集、换输出目录用（默认 = 第 152 步原样）。"""
    X, mon, keys0 = (loader or load)()
    X, keys = dedupe(X, keys0)
    L = linearize(X, mon)
    O = out or (OUT / "mt")
    O.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(config=list(ALIASES), same_as=list(ALIASES.values()))).to_csv(O / "aliases.csv", index=False)
    j = keys.index(BASE)
    print(f"合并样本 {len(X)} 份合约，{len(L['months'])} 个起息月（{L['months'][0]} 到 {L['months'][-1]}），"
          f"跑过的配置 {len(keys0)} 个（含每日 delta），去掉完全相同的 {len(ALIASES)} 个，方法 {len(keys)} 个", flush=True)
    chk = [dict(check="跑过的配置 / 去重后的方法（都含每日 delta）", value=f"{len(keys0)} / {len(keys)}"),
           dict(check="y_t 的平均 + 分数（应为 0），最大绝对值 bp", value=float(np.abs(L["y"].mean(0) + L["score"]).max())),
           dict(check="每月合约数 最少 / 最多", value=f"{int(L['S0'].min())} / {int(L['S0'].max())}")]
    # 跟 final_eval 的分组结果对一下：711 只 1 月起息（real 里的 1 月起息）
    sb = pd.read_csv(OUT / "b" / "summary_b.csv")
    sb = sb[(sb.set == "sb_final_real") & (sb["sample"].astype(str) == "711") & (sb.kind == "1 月起息") & (sb.conv == "主口径")].set_index("rule")
    z = np.load(OUT / "pnl" / "sb_final_real.npz")
    meta = pd.read_csv(OUTD / "dl9_sb_final_real_meta.csv", dtype={"code": str, "window": str, "sample": str})
    g = ((meta["sample"].astype(str) == "711") & (meta.kind == "1 月起息")).values
    dif = [abs((z[h][g].astype(np.float64) * 1e4).mean() - C_SD * (z[h][g].astype(np.float64) * 1e4).std() - sb.loc[h, "score"]) for h in keys if h in sb.index]
    chk.append(dict(check=f"711 只 1 月起息：分数 vs summary_b.csv，最大差 bp（{len(dif)} 个方法）", value=float(max(dif))))
    S = pd.DataFrame(dict(method=keys, mean=L["m"], sd=L["sd"], score=L["score"], d_score=L["score"] - L["score"][j]))
    for block in BLOCKS:
        se_l, se_d, mu_d = se_check(L, keys, block)
        S[f"se_lin_l{block}"] = se_l
        S[f"se_dir_l{block}"] = se_d
        ok = np.delete(np.abs(se_l / se_d - 1), j)
        chk.append(dict(check=f"块长 {block}：线性化 / 直接 标准误之比 − 1，最大绝对值（除基准）", value=float(ok.max())))
        others = [h for h in keys if h != BASE]
        Lp = pd.DataFrame(L["y"], columns=keys)
        yb, ym = Lp[BASE], Lp[others]
        b0, m0, om = studentized(yb, ym, block)
        se_om = om / np.sqrt(len(yb))
        se_bs = np.delete(se_l, j)
        chk.append(dict(check=f"块长 {block}：Hansen 核估计的标准误 / 自助标准误 − 1，最大绝对值", value=float(np.abs(se_om / se_bs - 1).max())))
        tstat = np.sqrt(len(yb)) * (yb.values[:, None] - ym.values).mean(0) / om
        S[f"t_l{block}"] = np.insert(tstat, j, np.nan)
        spa = SPA(b0, m0, block_size=block, reps=REPS, bootstrap="stationary", studentize=False, seed=0)
        spa.compute()
        pd.DataFrame([dict(block=block, n_models=len(others), max_t=float(tstat.max()), **{f"p_{k}": float(v) for k, v in spa.pvalues.items()})]).to_csv(O / f"spa_l{block}.csv", index=False)
        st = StepM(b0, m0, size=0.05, block_size=block, reps=REPS, bootstrap="stationary", studentize=False, seed=0)
        st.compute()
        sup = set(st.superior_models or [])
        pd.DataFrame(dict(method=others, t=tstat, superior=[h in sup for h in others])).to_csv(O / f"stepm_l{block}.csv", index=False)
        res = {}
        for meth in ("R", "max"):
            mc = (MCSLowMem if meth == "R" else MCS)(Lp, size=0.10, reps=REPS, block_size=block, method=meth, bootstrap="stationary", seed=0)   # 第 152b 步：T_R 用省内存版（数值相同）
            mc.compute()
            res[meth] = mc.pvalues["Pvalue"]
        M = pd.DataFrame(dict(method=keys)).set_index("method")
        M["p_R"], M["p_max"] = res["R"], res["max"]
        M["in_R"], M["in_max"] = M.p_R > 0.10, M.p_max > 0.10
        M.reset_index().to_csv(O / f"mcs_l{block}.csv", index=False)
        print(f"块长 {block}：SPA p = {dict((k, round(float(v), 4)) for k, v in spa.pvalues.items())}；StepM 显著好于每日 delta：{sorted(sup) if sup else '没有'}；"
              f"MCS(T_R) 留下 {int(M.in_R.sum())} / {len(M)}，MCS(T_max) 留下 {int(M.in_max.sum())} / {len(M)}", flush=True)
    S.to_csv(O / "scores.csv", index=False)
    pd.DataFrame(chk).to_csv(O / "check.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(chk).to_string(index=False))
    print(S.round(2).sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "stepm_direct": run_stepm_direct, "check_lowmem": check_lowmem}[sys.argv[1]]()
