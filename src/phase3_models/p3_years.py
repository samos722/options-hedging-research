"""第三阶段推荐规则的逐年表现（2026-11-02）：711 只 1 月起息，每个窗口比现任多赚、最差 5% 相对现任（主口径和只算手续费）。

python -m src.p3_years
"""
import pandas as pd

from .p3 import OUTD, INCUMBENT, cvar
from .p3_recstats import REC


def main():
    rows = []
    for st, (tag, rule) in REC.items():
        d = pd.read_parquet(OUTD / f"{tag}_contracts.parquet")
        d = d[(d.structure == st) & (d["sample"] == "711") & (d.kind == "1 月起息")]
        for (sc, w), h in d.groupby(["scenario", "window"]):
            pv = h.pivot_table(index="code", columns="rule", values="pnl")
            rows.append(dict(structure=st, rule=rule, scenario=sc, window=w, vs_inc=(pv[rule] - pv[INCUMBENT[st]]).mean(),
                             d_cvar5_inc=cvar(pv[rule].dropna()) - cvar(pv[INCUMBENT[st]].dropna()), n=len(pv)))
    r = pd.DataFrame(rows)
    r.to_csv(OUTD / "rec_years.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(r[r.scenario == "主口径"].pivot(index="window", columns="structure", values="vs_inc").round(1).to_string())


if __name__ == "__main__":
    main()
