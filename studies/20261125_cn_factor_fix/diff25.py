# Score all 1,841 settings on the rebuilt caches (old caches for unaffected months) and compare with report 23.

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs"
NEW = OUT / HERE.name
SRC = HERE.parent / "20261124_cn_full_library"
GROUPS = {"r50": 50, "r100": 100, "large": 100, "small": 100, "highvol": 100, "lowvol": 100, "C03": 50, "C08": 50, "C02": 50, "C04": 50}
STORES20 = ("books_final", "risk", "etf_verified", "retry")
AFFECTED = set(json.loads((HERE / "affected_months.json").read_text()))
pd.set_option("display.width", 250)


def months(year):
    return [100 * year + k for k in range(1, 12 if year == 2025 else 13) if 100 * year + k != 201601]


def place(relative, m):
    new = NEW / relative / f"{m}.npz"
    if m in AFFECTED:
        assert new.exists(), new
        return new
    return OUT / relative / f"{m}.npz"


def folder(stage, group):
    if group in ("r100", "C03"):
        return "20261124_cn_tail_repair" if stage == 21 else "20261124_cn_tail_frontier"
    return f"20261124_cn_full_library/{stage}"


def stats(cash):
    net = cash[:, :, 0]
    k = len(net) // 20
    return net.mean(axis=0), np.sort(net, axis=0)[:k].mean(axis=0), cash[:, :, 1].mean(axis=0)


def table():
    cat = pd.read_csv(SRC / "catalog.csv")
    sid = {(s, r): i for i, s, r in cat[["sid", "stage", "rule"]].itertuples(index=False)}
    rows = []
    for year in range(2013, 2026):
        for g, n in GROUPS.items():
            unit = n * 300.0
            base = None
            for store in STORES20:
                parts = []
                for m in months(year):
                    with np.load(place(f"20261124_cn_963_intraday/{store}", m)) as f:
                        names = f["names"].tolist()
                        parts.append(f[g])
                mean, tail, cost = stats(np.concatenate(parts))
                if store == "books_final":
                    j = names.index("daily")
                    base = (mean[j], tail[j], cost[j])
                for j, name in enumerate(names):
                    if (20, name) in sid:
                        rows.append((g, year, sid[(20, name)], (mean[j] - base[0]) / unit, (tail[j] - base[1]) / unit, (base[2] - cost[j]) / unit))
            for stage in (21, 22):
                parts = []
                for m in months(year):
                    with np.load(place(folder(stage, g), m)) as f:
                        names = f["names"].tolist()
                        parts.append(f[g])
                mean, tail, cost = stats(np.concatenate(parts))
                for j, name in enumerate(names):
                    rows.append((g, year, sid[(stage, name)], (mean[j] - base[0]) / unit, (tail[j] - base[1]) / unit, (base[2] - cost[j]) / unit))
        print(year, flush=True)
    return pd.DataFrame(rows, columns=["group", "year", "sid", "gain_new", "tail_new", "saved_new"]), cat.set_index("sid")


def main():
    new, cat = table()
    ref = pd.read_csv(SRC / "annual.csv.gz")
    f = ref.merge(new, on=["group", "year", "sid"], validate="one_to_one")
    assert len(f) == len(ref) == len(new)
    f["d_gain"], f["d_tail"], f["d_saved"] = f.gain_new - f.gain_bp, f.tail_new - f.tail_gain_bp, f.saved_new - f.saved_bp
    f["ok"] = (f.gain_bp >= 0) & (f.tail_gain_bp > 0)
    f["ok_new"] = (f.gain_new >= 0) & (f.tail_new > 0)
    q = lambda s: {k: round(float(s.abs().quantile(v)), 4) for k, v in (("median", 0.5), ("p99", 0.99), ("p999", 0.999), ("max", 1.0))}
    summary = dict(cells=len(f), affected_months=len(AFFECTED), cells_changed=int(((f.d_gain.abs() > 1e-9) | (f.d_tail.abs() > 1e-9)).sum()),
                   gain_change_bp=q(f.d_gain), tail_change_bp=q(f.d_tail), saved_change_bp=q(f.d_saved),
                   flags_flipped=int((f.ok != f.ok_new).sum()), pass_to_fail=int((f.ok & ~f.ok_new).sum()), fail_to_pass=int((~f.ok & f.ok_new).sum()))
    by_group = f.groupby("group").agg(max_gain=("d_gain", lambda s: s.abs().max()), max_tail=("d_tail", lambda s: s.abs().max()),
                                      flipped=("ok", lambda s: int((s != f.loc[s.index, "ok_new"]).sum()))).loc[list(GROUPS)]
    by_year = f.groupby("year").agg(max_gain=("d_gain", lambda s: s.abs().max()), max_tail=("d_tail", lambda s: s.abs().max()),
                                    flipped=("ok", lambda s: int((s != f.loc[s.index, "ok_new"]).sum())))
    by_group.to_csv(HERE / "change_by_group.csv", float_format="%.5f")
    by_year.to_csv(HERE / "change_by_year.csv", float_format="%.5f")
    flips = f[f.ok != f.ok_new].assign(rule=lambda v: v.sid.map(cat.rule))
    flips[["group", "year", "sid", "rule", "gain_bp", "gain_new", "tail_gain_bp", "tail_new", "ok", "ok_new"]].to_csv(HERE / "flipped_cells.csv", index=False, float_format="%.5f")
    big = f.reindex(f.d_tail.abs().sort_values(ascending=False).index).head(40).assign(rule=lambda v: v.sid.map(cat.rule))
    big[["group", "year", "sid", "rule", "gain_bp", "gain_new", "tail_gain_bp", "tail_new", "d_tail"]].to_csv(HERE / "largest_changes.csv", index=False, float_format="%.5f")
    summary["cells_tail_change_above_half_bp"] = int((f.d_tail.abs() > 0.5).sum())
    summary["cells_tail_change_above_2bp"] = int((f.d_tail.abs() > 2).sum())
    summary["settings_with_tail_change_above_2bp"] = sorted(f[f.d_tail.abs() > 2].sid.map(cat.rule).unique().tolist())
    stage, rule = f.sid.map(cat.stage), f.sid.map(cat.rule)
    stock_only = ~(((stage == 20) & rule.str.startswith("ETF")) | ((stage == 21) & ~rule.str.contains("_none_")) | ((stage == 22) & ~rule.str.endswith("-none")))
    summary["max_tail_change_without_etf_bp"] = round(float(f[stock_only].d_tail.abs().max()), 4)
    summary["max_tail_change_with_etf_bp"] = round(float(f[~stock_only].d_tail.abs().max()), 4)
    summary["largest_margin_among_flipped_bp"] = round(float(np.minimum(f[f.ok != f.ok_new].tail_gain_bp.abs(), f[f.ok != f.ok_new].gain_bp.abs()).max()), 4)
    # selection of report 23 on both tables
    dec = pd.read_csv(SRC / "decisions.csv").set_index("group")
    rows = []
    for g, v in f.groupby("group"):
        w = v.books
        old_years = v.groupby("sid").ok.sum()
        new_years = v.groupby("sid").ok_new.sum()
        old_gain = v.assign(x=v.gain_bp * w).groupby("sid").x.sum() / v.groupby("sid").books.sum()
        new_gain = v.assign(x=v.gain_new * w).groupby("sid").x.sum() / v.groupby("sid").books.sum()
        pub = dec.winner[g]
        best = new_gain[new_years == 13].idxmax() if (new_years == 13).any() else "daily"
        pv = v[v.sid == pub]
        rows.append(dict(group=g, published=pub, published_rule=cat.rule[pub], years_before=int(old_years[pub]), years_after=int(new_years[pub]),
                         gain_before=old_gain[pub], gain_after=new_gain[pub], min_tail_before=pv.tail_gain_bp.min(), min_tail_after=pv.tail_new.min(),
                         weak_year_after=int(pv.loc[pv.tail_new.idxmin(), "year"]), passing_before=int((old_years == 13).sum()), passing_after=int((new_years == 13).sum()),
                         best_after=best, best_gain_after=float(new_gain[best]) if best != "daily" else 0.0,
                         same_winner=bool(best != "daily" and abs(new_gain[best] - new_gain[pub]) < 1e-7 and new_years[pub] == 13)))
    winners = pd.DataFrame(rows).set_index("group").loc[list(GROUPS)]
    winners.to_csv(HERE / "winners.csv", float_format="%.5f")
    summary["winners_unchanged"] = int(winners.same_winner.sum())
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(by_group.round(4).to_string())
    print(by_year.round(4).to_string())
    print(winners.round(4).to_string())
    print(flips[["group", "year", "sid", "rule", "tail_gain_bp", "tail_new", "gain_bp", "gain_new"]].round(4).head(40).to_string(index=False))


if __name__ == "__main__":
    main()
