# Gate, walk-forward choice of the ranking key and full-sample selection among settings without an ETF leg.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
sys.path.insert(0, str(HERE.parent / "20261125_cn_factor_fix"))
GROUPS = ["r50", "r100", "large", "small", "highvol", "lowvol", "C03", "C08", "C02", "C04"]
pd.set_option("display.width", 250)


def annual():
    """Corrected yearly gains of all 1,841 settings (study 25 code), cached locally."""
    path = OUT / "annual.parquet"
    if not path.exists():
        import diff25

        new, cat = diff25.table()
        OUT.mkdir(parents=True, exist_ok=True)
        new.to_parquet(path)
    f = pd.read_parquet(path)
    cat = pd.read_csv(HERE.parent / "20261124_cn_full_library" / "catalog.csv").set_index("sid")
    stage, name = f.sid.map(cat.stage), f.sid.map(cat.rule)
    f["etf"] = ((stage == 20) & name.str.startswith("ETF")) | ((stage == 21) & ~name.str.contains("_none_")) | ((stage == 22) & ~name.str.endswith("-none"))
    f["ok"] = (f.gain_new >= 0) & (f.tail_new > 0)
    f["books"] = np.where(f.year.isin([2016, 2025]), 5500, 6000)
    return f, cat


def choose(v, key):
    """v: rows of one group restricted to the years in use. Returns the chosen sid or None."""
    by = v.groupby("sid")
    passed = by.ok.all()
    if not passed.any():
        return None
    margin = by.tail_new.min()[passed]
    gain = (by.apply(lambda x: np.average(x.gain_new, weights=x.books), include_groups=False))[passed]
    t = pd.DataFrame(dict(margin=margin, gain=gain)).reset_index()
    order = ["margin", "gain", "sid"] if key == "A" else ["gain", "margin", "sid"]
    return t.sort_values(order, ascending=[False, False, True]).sid.iloc[0]


def main():
    f, cat = annual()
    s = f[~f.etf]
    universe = cat.loc[sorted(s.sid.unique()), ["stage", "rule", "instruction"]]
    universe.to_csv(HERE / "universe.csv", encoding="utf-8")
    print("settings without ETF", len(universe))
    rows = []
    for key in "AB":
        for g in GROUPS:
            v = s[s.group == g]
            for year in range(2017, 2026):
                sid = choose(v[v.year <= year - 2], key)
                test = v[(v.year == year) & (v.sid == sid)]
                rows.append(dict(key=key, group=g, year=year, sid=sid or "daily", passed=bool(test.ok.iloc[0]) if sid else None,
                                 gain_bp=test.gain_new.iloc[0] if sid else 0.0, tail_gain_bp=test.tail_new.iloc[0] if sid else 0.0))
    w = pd.DataFrame(rows)
    w.to_csv(HERE / "walk_forward.csv", index=False, float_format="%.4f")
    live = w[w.sid != "daily"]
    score = live.groupby("key").passed.agg(["sum", "size"]).assign(daily=w[w.sid == "daily"].groupby("key").size()).fillna(0)
    print(score)
    print(live.assign(passed=live.passed.astype(int)).pivot_table(index="group", columns="key", values="passed", aggfunc="sum").loc[GROUPS].T.to_string())
    print(live.assign(passed=live.passed.astype(int)).pivot_table(index="year", columns="key", values="passed", aggfunc="sum").T.to_string())
    use = "B" if score.loc["B", "sum"] > score.loc["A", "sum"] else "A"
    print("key in use:", use)
    picks = []
    for g in GROUPS:
        v = s[s.group == g]
        years = v.groupby("sid").ok.sum()
        row = dict(group=g, key=use, qualifying=int((years == 13).sum()))
        for key in "AB":
            sid = choose(v, key)
            tag = "pick" if key == use else "other"
            if sid is None:
                row.update({tag: "daily"})
                continue
            x = v[v.sid == sid]
            row.update({tag: sid, tag + "_rule": cat.rule[sid], tag + "_gain_bp": np.average(x.gain_new, weights=x.books), tag + "_saved_bp": np.average(x.saved_new, weights=x.books),
                        tag + "_min_tail_bp": x.tail_new.min(), tag + "_weak_year": int(x.loc[x.tail_new.idxmin(), "year"]), tag + "_min_mean_bp": x.gain_new.min()})
        best = v.groupby("sid").ok.sum().sort_values(ascending=False)
        row["most_years_any"] = int(best.iloc[0])
        picks.append(row)
    p = pd.DataFrame(picks)
    p.to_csv(HERE / "picks.csv", index=False, float_format="%.6f")
    print(p.round(3).to_string(index=False))
    for sid in pd.unique(p[["pick", "other"]].to_numpy().ravel()):
        if sid != "daily":
            print(sid, cat.rule[sid], "|", cat.instruction[sid])
    # shared-rule view: settings by group-years passed
    total = s.groupby("sid").ok.sum().sort_values(ascending=False)
    full = (s.groupby(["sid", "group"]).ok.sum() == 13).groupby("sid").sum()
    top = pd.DataFrame(dict(group_years=total, groups_all_13=full)).sort_values(["group_years", "groups_all_13"], ascending=False).head(15)
    top["rule"] = cat.rule[top.index]
    top.to_csv(HERE / "shared.csv", float_format="%.4f")
    print(top.to_string())


if __name__ == "__main__":
    main()
