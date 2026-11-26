# K1-K4 and the two supplementary attributions: compare the independent replay with studies 26 and 27.

import json
import sys

import numpy as np
import pandas as pd

from replay30 import FIXED, HERE, MONTHS, OUT, PICKS, ROOT

sys.path.insert(0, str(HERE.parent / "20261125_cn_factor_fix"))
S26 = ROOT / "outputs" / "20261125_cn_portfolio_picks"
S27 = HERE.parent / "20261125_cn_book_cases"
SIZE = dict(r50=50, r100=100, large=100, small=100, highvol=100, lowvol=100, C03=50, C08=50, C02=50, C04=50)
AFFECTED = set(json.loads((HERE.parent / "20261125_cn_factor_fix" / "affected_months.json").read_text()))
YEARS = np.array(MONTHS) // 100
BUCKETS = ["under 2%", "2% to 5%", "5% to 9%", "9% and above"]
pd.set_option("display.width", 250)


def es(x):
    x = np.sort(np.asarray(x).reshape(-1))
    assert len(x) % 20 == 0
    return x[: len(x) // 20].mean()


def stack(folder, g):
    parts = []
    for m in MONTHS:
        with np.load(folder / f"{m}.npz") as f:
            parts.append(f[g])
    return np.stack(parts)


def gates():
    """K1: flags of the ten picks and the number of qualifying settings, from the corrected library table of study 25."""
    import diff25

    new, cat = diff25.table()
    new["ok"] = (new.gain_new >= 0) & (new.tail_new > 0)
    years = new.groupby(["group", "sid"]).ok.sum()
    picks = pd.read_csv(HERE.parent / "20261125_cn_portfolio_picks" / "picks.csv").set_index("group")
    ref = pd.read_csv(S27 / "metrics.csv").set_index("group")
    rows = []
    for g in SIZE:
        sid = picks.sid[g]
        v = new[(new.group == g) & (new.sid == sid)]
        rows.append(dict(group=g, sid=sid, years_passed=int(years[(g, sid)]), qualifying=int((years[g] == 13).sum()), qualifying_27=int(ref.eligible_settings[g]),
                         min_tail_gain_bp=v.tail_new.min(), min_tail_27=ref.min_year_es_margin_bp[g], weak_year=int(v.loc[v.tail_new.idxmin(), "year"]),
                         weak_year_27=int(ref.weak_margin_year[g]), min_mean_gain_bp=v.gain_new.min(), min_mean_27=ref.min_year_mean_gain_bp[g]))
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "gate_check.csv", index=False, float_format="%.6f")
    print(f.round(4).to_string(index=False))


def table():
    """K2: the ten-row table from the per-book cash ledgers of study 26."""
    ref = pd.read_csv(S27 / "metrics.csv").set_index("group")
    rows = []
    for g, n in SIZE.items():
        cash = stack(S26, g) / (n * 300.0)
        gain = cash[:, :, 1, 0] - cash[:, :, 0, 0]
        saved = cash[:, :, 0, 1] - cash[:, :, 1, 1]
        tails = {y: (es(cash[YEARS == y, :, 1, 0]), es(cash[YEARS == y, :, 0, 0])) for y in range(2013, 2026)}
        worst = min(tails, key=lambda y: tails[y][0])
        mine = dict(gain_bp=gain.mean(), saved_bp=saved.mean(), abs_worst_year=worst, abs_rule_es_bp=tails[worst][0], abs_daily_es_bp=tails[worst][1], paired_es_bp=es(gain))
        for k, v in mine.items():
            rows.append(dict(group=g, item=k, mine=v, study27=ref.loc[g, k], gap=abs(v - ref.loc[g, k])))
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "table_check.csv", index=False, float_format="%.9f")
    print("K2 largest gap", f.gap.max())


def reconcile():
    """K3: per-book net, cost and flat fee of the independent replay against study 26 (full) or the study-25 stock-leg caches."""
    rows = []
    for g, (sid, cover) in PICKS.items():
        mine = stack(OUT / "real", g)
        mine = np.stack([mine[..., 0], mine[..., 1] + mine[..., 2], mine[..., 1]], axis=-1)
        ref = stack(S26, g)
        row = dict(group=g, sid=sid, coverage=cover, books=mine.shape[0] * mine.shape[1], daily_gap_cny=np.abs(mine[:, :, 0] - ref[:, :, 0]).max())
        if cover == "full":
            row["rule_gap_cny"] = np.abs(mine[:, :, 1] - ref[:, :, 1]).max()
        else:
            sub = "20261124_cn_tail_repair" if g == "r100" else "20261124_cn_full_library/21"
            gap = 0.0
            for k, m in enumerate(MONTHS):
                with np.load((FIXED if m in AFFECTED else ROOT / "outputs") / sub / f"{m}.npz") as f:
                    j = f["names"].tolist().index("A15W_100_none_0_none")
                    gap = max(gap, np.abs(mine[k, :, 1, :2] - f[g][:, j, :2]).max())
            row["rule_gap_cny"] = gap
        rows.append(row)
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.9f")
    print(f.to_string(index=False))


def attribution():
    """K4, B1, B2."""
    ref = pd.read_csv(S27 / "sources.csv").set_index("group")
    rows, buckets, shuffles = [], [], []
    for g, (sid, cover) in PICKS.items():
        unit = SIZE[g] * 300.0
        a = stack(OUT / "real", g) / unit
        d = a[:, :, 1] - a[:, :, 0]
        over, under = d[..., 5:9].sum(-1), d[..., 9:13].sum(-1)
        total = stack(S26, g) / unit
        gain = (total[:, :, 1, 0] - total[:, :, 0, 0]) if cover != "full" else d[..., 0]
        low = np.argsort(gain.reshape(-1), kind="stable")[: gain.size // 20]
        items = dict(linear_saved_bp=-d[..., 1], impact_saved_bp=-d[..., 2], stock_bp=d[..., 4], over_bp=over, under_bp=under, stock_funding_bp=-d[..., 3])
        if cover == "full":
            items = dict(gain_bp=d[..., 0], **items)
        else:  # fees of the stock leg only: the ETF fees are in study 27's saving, so compare the ETF remainder instead
            items.pop("linear_saved_bp"), items.pop("impact_saved_bp")
            items["etf_and_its_cash_bp"] = gain - d[..., 0]
        for k, v in items.items():
            if k == "etf_and_its_cash_bp":
                r = ref.loc[g]
                theirs = r.etf_bp + r.etf_funding_bp + (r.linear_saved_bp + r.impact_saved_bp) - (-(d[..., 1] + d[..., 2])).mean()
                tail = r.tail_etf_bp + r.tail_etf_funding_bp + (r.tail_linear_saved_bp + r.tail_impact_saved_bp) - (-(d[..., 1] + d[..., 2])).reshape(-1)[low].mean()
            else:
                theirs, tail = ref.loc[g, k], ref.loc[g, "tail_" + k]
            rows.append(dict(group=g, item=k, mine=v.mean(), study27=theirs, gap=abs(v.mean() - theirs), tail_mine=v.reshape(-1)[low].mean(), tail_study27=tail,
                             tail_gap=abs(v.reshape(-1)[low].mean() - tail)))
        counts = dict(positive_stock_months=(d[..., 4].mean(1) > 0).sum(), positive_over_months=(over.mean(1) > 0).sum(), positive_under_months=(under.mean(1) > 0).sum(),
                      tail_over_negative=(over.reshape(-1)[low] < 0).sum(), tail_under_negative=(under.reshape(-1)[low] < 0).sum())
        for k, v in counts.items():
            rows.append(dict(group=g, item=k, mine=float(v), study27=float(ref.loc[g, k]), gap=abs(float(v) - ref.loc[g, k])))
        assert abs(d[..., 5:].sum(-1) - d[..., 4]).max() < 1e-6
        for b, name in enumerate(BUCKETS):
            buckets.append(dict(group=g, next_move=name, over_bp=d[..., 5 + b].mean(), under_bp=d[..., 9 + b].mean()))
        real = dict(group=g, path="real", saved_bp=-(d[..., 1] + d[..., 2]).mean(), stock_bp=d[..., 4].mean(), over_bp=over.mean(), under_bp=under.mean(),
                    funding_bp=-d[..., 3].mean(), stock_leg_gain_bp=d[..., 0].mean())
        shuffles.append(real)
        for s in range(3):
            q = stack(OUT / f"shuffle{s}", g) / unit
            q = q[:, :, 1] - q[:, :, 0]
            shuffles.append(dict(group=g, path=f"shuffled {s}", saved_bp=-(q[..., 1] + q[..., 2]).mean(), stock_bp=q[..., 4].mean(), over_bp=q[..., 5:9].sum(-1).mean(),
                                 under_bp=q[..., 9:13].sum(-1).mean(), funding_bp=-q[..., 3].mean(), stock_leg_gain_bp=q[..., 0].mean()))
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "attribution_check.csv", index=False, float_format="%.9f")
    print("K4 largest gap", f.gap.max(), "tail", f.tail_gap.max())
    print(f[f.gap > 1e-6].to_string(index=False))
    b = pd.DataFrame(buckets)
    b["total_bp"] = b.over_bp + b.under_bp
    b.to_csv(HERE / "buckets.csv", index=False, float_format="%.4f")
    print(b.pivot(index="group", columns="next_move", values="total_bp").loc[list(PICKS), BUCKETS].round(2).to_string())
    print(b.pivot(index="group", columns="next_move", values="over_bp").loc[list(PICKS), BUCKETS].round(2).to_string())
    print(b.pivot(index="group", columns="next_move", values="under_bp").loc[list(PICKS), BUCKETS].round(2).to_string())
    s = pd.DataFrame(shuffles)
    s.to_csv(HERE / "shuffle.csv", index=False, float_format="%.4f")
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["table", "reconcile", "attribution", "gates"]:
        dict(table=table, reconcile=reconcile, attribution=attribution, gates=gates)[name]()
