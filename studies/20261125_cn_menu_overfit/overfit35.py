# Walk-forward comparison: pick from the 497 stock-only settings, pick from the six-rule menu of study 34, or fix one rule.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
from select32 import GROUPS, annual  # noqa: E402  corrected yearly table of all settings

MENU = ["R20-255", "R20-504", "R20-500", "R20-545", "R21-287", "R20-440"]
TEST = range(2017, 2026)
pd.set_option("display.width", 250)


def pick(train):
    """Setting that passes every training year with the highest book-weighted mean gain; (None, nan) if none passes."""
    by = train.groupby("sid")
    ok = by.ok.all()
    if not ok.any():
        return None, np.nan
    gain = (train.gain_new * train.books).groupby(train.sid).sum() / by.books.sum()
    gain = gain[ok].sort_index()
    sid = gain.idxmax()
    return sid, gain[sid]


def main():
    f, cat = annual()
    f = f[~f.etf]
    assert f.sid.nunique() == 497 and set(MENU) <= set(f.sid)
    rows = []
    for g in GROUPS:
        v = f[f.group == g]
        for year in TEST:
            now = v[v.year == year].set_index("sid")
            for way, pool in (("library", v), ("menu", v[v.sid.isin(MENU)])):
                sid, before = pick(pool[pool.year <= year - 2])
                if sid is None:
                    rows.append(dict(way=way, group=g, year=year, sid="daily", passed=np.nan, gain_bp=0.0, tail_bp=0.0, train_gain_bp=np.nan))
                else:
                    rows.append(dict(way=way, group=g, year=year, sid=sid, passed=float(now.ok[sid]), gain_bp=now.gain_new[sid], tail_bp=now.tail_new[sid], train_gain_bp=before))
            for sid in MENU:
                rows.append(dict(way="fixed " + sid, group=g, year=year, sid=sid, passed=float(now.ok[sid]), gain_bp=now.gain_new[sid], tail_bp=now.tail_new[sid], train_gain_bp=np.nan))
    w = pd.DataFrame(rows)
    w.to_csv(HERE / "walk_forward.csv", index=False, float_format="%.4f")
    live = w[w.sid != "daily"]
    s = pd.DataFrame(dict(group_years=w.groupby("way").size(), on_daily=(w.sid == "daily").groupby(w.way).sum(), taking_part=live.groupby("way").size(), passed=live.groupby("way").passed.sum(),
                          gain_bp=w.groupby("way").gain_bp.mean(), tail_bp=w.groupby("way").tail_bp.mean(), worst_tail_bp=w.groupby("way").tail_bp.min(),
                          shrink_bp=(live.train_gain_bp - live.gain_bp).groupby(live.way).mean(), rules_per_group=live.groupby(["way", "group"]).sid.nunique().groupby("way").mean()))
    s["rule"] = [cat.rule.get(k.replace("fixed ", ""), "") for k in s.index]
    s = s.loc[["library", "menu"] + ["fixed " + k for k in MENU]]
    s.to_csv(HERE / "summary.csv", float_format="%.4f")
    print(s.round(2).to_string())
    for name, col in (("by_year", "year"), ("by_group", "group")):
        t = live.pivot_table(index="way", columns=col, values="passed", aggfunc="sum").loc[s.index]
        if col == "group":
            t = t[GROUPS]
        t.to_csv(HERE / f"passed_{name}.csv", float_format="%.0f")
        print(t.fillna(-1).astype(int).to_string())
    print(w[w.way.isin(["library", "menu"])].pivot_table(index=["way", "group"], columns="year", values="sid", aggfunc="first").loc[["menu"]].to_string())
    # full-sample screen of the menu, for comparison with study 34
    rows = []
    for g in GROUPS:
        v = f[(f.group == g) & f.sid.isin(MENU)]
        for sid, x in v.groupby("sid"):
            rows.append(dict(group=g, sid=sid, rule=cat.rule[sid], passed_years=int(x.ok.sum()), gain_bp=np.average(x.gain_new, weights=x.books), saved_bp=np.average(x.saved_new, weights=x.books),
                             min_tail_bp=x.tail_new.min(), weak_year=int(x.loc[x.tail_new.idxmin(), "year"])))
    screen = pd.DataFrame(rows)
    screen.to_csv(HERE / "menu_screen.csv", index=False, float_format="%.6f")
    best = screen[screen.passed_years == 13].sort_values(["gain_bp", "sid"], ascending=[False, True]).groupby("group").head(1).set_index("group").reindex(GROUPS)
    best["qualified"] = screen[screen.passed_years == 13].groupby("group").size().reindex(GROUPS).fillna(0).astype(int)
    print(best.round(3).to_string())
    print(screen.pivot(index="sid", columns="group", values="passed_years").loc[MENU, GROUPS].assign(total=lambda t: t.sum(axis=1)).to_string())
    theirs = HERE.parent / "20261125_cn_simple_menu"
    if (theirs / "screen.csv").exists():
        a = pd.read_csv(theirs / "screen.csv").merge(screen, on=["group", "sid"], suffixes=("_34", ""))
        p = pd.read_csv(theirs / "picks.csv").set_index("group").sid.reindex(GROUPS)
        mine = best.sid.fillna("R20-311")
        check = dict(rows=len(a), passed_years_equal=bool((a.passed_years_34 == a.passed_years).all()), gain_gap=float((a.gain_bp_34 - a.gain_bp).abs().max()),
                     saved_gap=float((a.saved_bp_34 - a.saved_bp).abs().max()), min_tail_gap=float((a.min_tail_bp_34 - a.min_tail_bp).abs().max()), picks_equal=bool((p == mine).all()))
        pd.Series(check).to_csv(HERE / "check_34.csv", header=False)
        print(check)


if __name__ == "__main__":
    main()
