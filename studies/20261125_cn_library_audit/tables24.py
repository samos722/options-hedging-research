"""Identity, alias, monotonicity and outlier checks on the committed study 23 tables."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261124_cn_full_library"
GROUPS = ["r50", "r100", "large", "small", "highvol", "lowvol", "C03", "C08", "C02", "C04"]
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)


def main():
    a = pd.read_csv(SRC / "annual.csv.gz")
    c = pd.read_csv(SRC / "catalog.csv").set_index("sid")
    alias = pd.read_csv(SRC / "aliases.csv")
    print("rows", len(a), "labels", a.sid.nunique(), "groups", a.group.nunique(), "years", a.year.nunique())
    print("missing cells", 1841 * 130 - len(a), "non-finite", int((~np.isfinite(a.select_dtypes(float))).sum().sum()))
    b = a.groupby(["group", "year"]).books.agg(["min", "max"])
    print("books per group-year vary inside a cell:", int((b["min"] != b["max"]).sum()), b["max"].unique())
    # daily labels
    daily = c.index[c.rule.eq("daily") | c.instruction.str.contains("每只股票每天按当日目标")]
    print("daily labels", list(daily), a[a.sid.isin(daily)][["gain_bp", "tail_gain_bp", "saved_bp"]].abs().max().to_dict())
    wide = a.pivot_table(index="sid", columns=["group", "year"], values=["gain_bp", "tail_gain_bp", "saved_bp"])
    # registered aliases
    bad = [(x, y) for x, y in alias.itertuples(index=False) if not np.allclose(wide.loc[x], wide.loc[y], atol=1e-6)]
    print("registered aliases", len(alias), "that differ", bad)
    # unregistered identical labels
    key = wide.round(6).apply(lambda r: hash(r.values.tobytes()), axis=1)
    dup = key[key.duplicated(keep=False)]
    sets = [list(v.index) for _, v in dup.groupby(dup) if len(v) > 1]
    known = {frozenset(t) for t in alias.itertuples(index=False)}
    extra = [s for s in sets if not any(frozenset((x, y)) in known for x in s for y in s if x != y)]
    print("identical-result sets", len(sets), "distinct results", key.nunique(), "sets with no registered alias", len(extra))
    for s in extra[:12]:
        print("   ", s, "|", " || ".join(c.loc[s, "rule"]))
    # monotone fee savings in band width (weekend bands, daily bands)
    full = a.assign(w=a.books).groupby(["group", "sid"]).apply(lambda d: pd.Series(dict(
        gain=np.average(d.gain_bp, weights=d.w), saved=np.average(d.saved_bp, weights=d.w), lin=np.average(d.linear_saved_bp, weights=d.w),
        tail_min=d.tail_gain_bp.min(), tail_max=d.tail_gain_bp.max(), joint=int(((d.gain_bp >= 0) & (d.tail_gain_bp > 0)).sum()))))
    for fam in (["week00", "week025", "week03", "week05", "week075", "week08", "week10"], ["band005", "band01", "band02", "band03", "band05", "band08"],
                ["every2", "every3", "every5", "every7", "every10", "every15", "every20", "every30", "every40", "every60"]):
        sids = [c.index[(c.rule == r) & (c.stage == 20)][0] for r in fam]
        t = full.saved.unstack("sid")[sids].loc[GROUPS]
        print("fee saved bp", fam, "monotone in every group:", bool((t.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()))
        print(t.round(1).to_string(header=False))
    # no hedge / hold to expiry
    for r in ("no_stock", "open_close"):
        s = c.index[c.rule == r][0]
        print(r, full.xs(s, level="sid").loc[GROUPS, ["gain", "saved", "tail_min"]].round(0).T.to_string())
    # r50 vs r100 for per-stock rules
    s20 = c.index[c.stage == 20]
    d = (full.gain.unstack("group").loc[s20, "r50"] - full.gain.unstack("group").loc[s20, "r100"]).abs()
    print("r50 vs r100 full-period gain, stage 20: median abs diff", round(d.median(), 3), "labels above 2 bp", int((d > 2).sum()))
    print(pd.concat([d[d > 2].round(1), c.rule], axis=1, join="inner").sort_values(0, ascending=False).head(12).to_string())
    # savings larger than the daily cost are impossible; linear savings cannot exceed total by construction? list extremes
    print("largest fee saving bp", full.saved.max().round(1), "| smallest", full.saved.min().round(1), full.saved.idxmin())
    print("cells where linear saving exceeds total saving by >0.5bp (impact cost higher than daily):", int((a.linear_saved_bp - a.saved_bp > 0.5).sum()))
    # outliers
    top = a.reindex(a.tail_gain_bp.abs().sort_values(ascending=False).index).head(12)
    print(top.assign(rule=top.sid.map(c.rule))[["group", "year", "sid", "rule", "gain_bp", "tail_gain_bp", "saved_bp"]].round(1).to_string(index=False))
    top = a.reindex(a.gain_bp.sort_values(ascending=False).index).head(8)
    print(top.assign(rule=top.sid.map(c.rule))[["group", "year", "sid", "rule", "gain_bp", "tail_gain_bp", "saved_bp"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
