# Curves, the comparison with existing backtests and the interval picked by the registered rule, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ratio51 import GROUPS, K, MONTHS, OUT, ROOT, SERIES  # noqa: E402

BACKTESTS = ROOT / "outputs" / "20261125_cn_module96"
S = {k: j for j, k in enumerate(SERIES)}
YEARS = np.array(MONTHS) // 100
ERAS = {"2013-2016": (2013, 2016), "2017-2020": (2017, 2020), "2021-2025": (2021, 2025)}
TESTED = (5, 10, 15, 20)
# "registered" counts every quote day; "tradable" was added after its results and treats limit-close days as untradable
VARIANTS = {"registered": "sums", "tradable": "sums_tradable"}


def saved(mean, variant, own=False):
    """Linear fee saved against daily. The tradable table already stores the saving; the registered one stores the fee itself."""
    row = mean[S["fee_own" if own else "fee"]]
    return row if variant == "tradable" else mean[S["fee"], 0] - row


def curves(a, variant):
    """One row per interval from the monthly sums a: (months, series, K)."""
    mean = a.mean(axis=0) * 1e4
    first = 0.5 * (mean[S["daily2"]] - mean[S["block2"]])
    fee = saved(mean, variant)
    return pd.DataFrame(dict(k=np.arange(1, K + 1), vr_total=a[:, S["total"]].sum(axis=0) / a[:, S["total"], 0].sum(), vr_market=a[:, S["market"]].sum(axis=0) / a[:, S["market"], 0].sum(),
                             vr_specific=a[:, S["specific"]].sum(axis=0) / a[:, S["specific"], 0].sum(), vr_gamma=a[:, S["block2"]].sum(axis=0) / a[:, S["daily2"]].sum(axis=0),
                             first_order_bp=first, path_bp=mean[S["path"]], fee_saved_bp=fee, net_first_bp=first + fee, net_path_bp=mean[S["path"]] + fee,
                             daily_gamma_loss_bp=0.5 * mean[S["daily2"], 0]))


def backtest(g):
    """Realised parts of the plain staggered Delta rules against daily, per tested interval."""
    unit = GROUPS[g] * 300.0
    rows = {k: [] for k in TESTED}
    for m in MONTHS:
        with np.load(BACKTESTS / f"{m}.npz") as f:
            ids = f["ids"].tolist()
            base = f[g][:, 96]
            for k in TESTED:
                rows[k].append((f[g][:, ids.index(f"{k}RD-00")] - base) / unit)
    out = []
    for k, v in rows.items():
        d = np.concatenate(v)
        gain = d[:, 0]
        out.append(dict(group=g, k=k, real_gain_bp=gain.mean(), real_stock_bp=d[:, 4].mean(), real_linear_saved_bp=-d[:, 1].mean(), real_impact_saved_bp=-d[:, 2].mean(),
                        real_funding_bp=-d[:, 3].mean(), real_paired_es_bp=np.sort(gain)[: len(gain) // 20].mean(), real_gain_sd_bp=gain.std()))
    return pd.DataFrame(out)


def main():
    table, eras, checks, best = [], [], [], []
    real = {g: backtest(g) for g in GROUPS}
    for variant, name in VARIANTS.items():
        sums = np.load(OUT / f"{name}.npz")
        for g in GROUPS:
            a = sums[g]
            c = curves(a, variant).assign(group=g, variant=variant)
            table.append(c)
            for era, (lo, hi) in ERAS.items():
                e = curves(a[(YEARS >= lo) & (YEARS <= hi)], variant)
                eras.append(e[e.k.isin((2, 5, 10, 15, 20, 30))].assign(group=g, variant=variant, era=era))
            mean = a.mean(axis=0) * 1e4
            own = pd.DataFrame(dict(group=g, variant=variant, k=np.arange(1, K + 1), first_own_bp=0.5 * (mean[S["daily2_own"]] - mean[S["block2_own"]]), path_own_bp=mean[S["path_own"]],
                                    fee_own_bp=saved(mean, variant, own=True)))
            checks.append(real[g].merge(own, on=["group", "k"]).merge(c[["k", "first_order_bp", "path_bp", "fee_saved_bp"]], on="k"))
            for column in ("net_first_bp", "net_path_bp"):
                top = c[column].max()
                best.append(dict(group=g, variant=variant, basis=column, max_bp=top, k_max=int(c.k[c[column].idxmax()]), k_90=int(c.k[c[column] >= 0.9 * top].min()) if top > 0 else 1,
                                 interior=bool(c[column].idxmax() < K - 1), at_5=c[column][4], at_10=c[column][9], at_15=c[column][14], at_20=c[column][19], at_30=c[column][29],
                                 daily_gamma_loss_bp=0.5 * mean[S["daily2"], 0]))
    cols = ["variant", "group", "k", "vr_total", "vr_market", "vr_specific", "vr_gamma", "first_order_bp", "path_bp", "fee_saved_bp", "net_first_bp", "net_path_bp", "daily_gamma_loss_bp"]
    pd.concat(table)[cols].to_csv(HERE / "curves.csv", index=False, float_format="%.5f")
    pd.concat(eras)[cols[:2] + ["era"] + cols[2:]].to_csv(HERE / "eras.csv", index=False, float_format="%.5f")
    pd.concat(checks).to_csv(HERE / "validation.csv", index=False, float_format="%.4f")
    pd.DataFrame(best).to_csv(HERE / "optimum.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    t = pd.concat(table)
    for variant in VARIANTS:
        v = t[(t.variant == variant) & t.k.isin((2, 3, 5, 10, 15, 20, 30))]
        for column in ("vr_total", "vr_market", "vr_specific", "vr_gamma", "net_first_bp", "net_path_bp"):
            print(variant, column)
            print(v.pivot(index="group", columns="k", values=column).reindex(list(GROUPS)).round(3 if column.startswith("vr") else 1).to_string())
    c = pd.concat(checks)
    print(c[c.variant == "tradable"].drop(columns=["variant", "real_funding_bp", "real_gain_sd_bp"]).round(1).to_string())
    print(pd.DataFrame(best).query("variant == 'tradable'").round(1).to_string())
    e = pd.concat(eras)
    print(e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="vr_specific").reindex(list(GROUPS)).round(3).to_string())
    print(e[(e.variant == "tradable") & (e.k == 10)].pivot(index="group", columns="era", values="net_path_bp").reindex(list(GROUPS)).round(1).to_string())


if __name__ == "__main__":
    main()
