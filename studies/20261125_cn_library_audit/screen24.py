"""In-sample description of the 1,841 settings: group-years passed out of 130, and which settings are simple."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261124_cn_full_library"
sys.path.insert(0, str(HERE.parent / "20261124_cn_963_intraday"))
from rules import GRID, PERIOD, REG, SPECS, WW  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)


def main():
    a = pd.read_csv(SRC / "annual.csv.gz")
    c = pd.read_csv(SRC / "catalog.csv").set_index("sid")
    a["ok"] = (a.gain_bp >= 0) & (a.tail_gain_bp > 0)
    per = a.groupby(["sid", "group"]).ok.sum().unstack()
    s = pd.DataFrame(dict(
        passed=a.groupby("sid").ok.sum(), since2017=a[a.year >= 2017].groupby("sid").ok.sum(),
        mean_ok=a.assign(k=a.gain_bp >= 0).groupby("sid").k.sum(), min_years=per.min(axis=1), groups_13=(per == 13).sum(axis=1),
        gain_bp=a.groupby("sid").apply(lambda d: np.average(d.gain_bp, weights=d.books)),
        saved_bp=a.groupby("sid").apply(lambda d: np.average(d.saved_bp, weights=d.books)),
        worst_tail_bp=a.groupby("sid").tail_gain_bp.min(), worst_mean_bp=a.groupby("sid").gain_bp.min()))
    s["stage"], s["rule"], s["instruction"] = c.stage, c.rule, c.instruction
    simple = {k for k, v in SPECS.items() if not k.startswith("_") and v[0] in (REG, WW, PERIOD, GRID) and v[7] == 0}
    s["simple"] = (s.stage == 20) & s.rule.isin(simple)
    # An ETF leg is read from the setting name; the instruction text of the no-overlay settings also mentions ETF.
    s["etf"] = ((s.stage == 20) & s.rule.str.startswith("ETF")) | ((s.stage == 21) & ~s.rule.str.contains("_none_")) | ((s.stage == 22) & ~s.rule.str.endswith("-none"))
    s = s.sort_values(["passed", "gain_bp"], ascending=False)
    s.to_csv(HERE / "screen.csv", float_format="%.4f")
    cols = ["rule", "passed", "since2017", "mean_ok", "min_years", "groups_13", "gain_bp", "saved_bp", "worst_tail_bp", "etf", "simple"]
    print("settings", len(s), "simple", int(s.simple.sum()), "with ETF", int(s.etf.sum()))
    print("passed distribution", s.passed.describe().round(1).to_dict())
    print(s[cols].head(25).round(1).to_string())
    print(s[s.simple][cols].head(20).round(1).to_string())
    print(s[~s.etf & ~s.simple][cols].head(12).round(1).to_string())
    for sid in s.head(6).index:
        print(sid, s.instruction[sid])
    print(s.groupby("stage")[["passed", "gain_bp", "saved_bp"]].median().round(1).to_string())
    print("ETF vs none, median passed:", s.groupby("etf").passed.median().to_dict(), "max", s.groupby("etf").passed.max().to_dict())


if __name__ == "__main__":
    main()
