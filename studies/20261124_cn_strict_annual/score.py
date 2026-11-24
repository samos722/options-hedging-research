"""Score complete issuance years separately, then rank only fixed rules that pass every year."""
import numpy as np
import pandas as pd
import argparse

from replay import CACHE, HERE, RULES, ex, obj

YEARS = range(2013, 2026)


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.9f")


def yearly():
    rows = []
    for year in YEARS:
        months = range(1, 12 if year == 2025 else 13)
        groups = {g: [] for g in obj.GROUPS}
        for m in months:
            with np.load(CACHE / f"{year * 100 + m}.npz") as z:
                np.testing.assert_array_equal(z["rules"], RULES)
                for g in groups:
                    assert z[g].shape == (500, len(RULES), 2)
                    groups[g].append(z[g])
        for g, parts in groups.items():
            a = np.concatenate(parts)
            n = len(a)
            names = 60 if g == "div" else 50 if g == "r50" or g.startswith("ind_") else 100
            unit = names * ex.NOTIONAL / 10000
            net, fee = a[:, :, 0], a[:, :, 1]
            assert np.isfinite(a).all()
            k = n // 20
            tail = np.sort(net, axis=0)[:k].mean(axis=0)
            mean = net.mean(axis=0)
            gain = (net - net[:, :1]).mean(axis=0) / unit
            saved = (fee[:, :1] - fee).mean(axis=0) / unit
            for j, r in enumerate(RULES):
                rows.append(dict(group=g, rule=r, year=year, books=n, tail_books=k, names=names,
                                 mean_cny=mean[j], tail_cny=tail[j], daily_tail_cny=tail[0],
                                 gain_bp=gain[j], saved_bp=saved[j], other_bp=gain[j]-saved[j],
                                 tail_gain_bp=(tail[j]-tail[0])/unit))
    return pd.DataFrame(rows)


def compile_tables(annual):
    rows = []
    for (g, rule), v in annual.groupby(["group", "rule"], sort=False):
        assert set(v.year) == set(YEARS) and len(v) == len(YEARS)
        assert (v.books == np.where(v.year == 2025, 5500, 6000)).all() and (v.tail_books == v.books // 20).all()
        floor = v.loc[v.tail_gain_bp.idxmin()]
        row = dict(group=g, rule=rule, periods=len(v), passed=int((v.tail_gain_bp > 0).sum()),
                   books=int(v.books.sum()), worst_year=int(floor.year), worst_tail_bp=floor.tail_gain_bp)
        for col in ("mean_cny", "gain_bp", "saved_bp", "other_bp", "tail_cny", "tail_gain_bp"):
            row[col] = np.average(v[col], weights=v.tail_books if col.startswith("tail_") else v.books)
        row["saved_share_pct"] = 100 * row["saved_bp"] / row["gain_bp"] if row["gain_bp"] else np.nan
        row["saved_cny"] = row["saved_bp"] * v.names.iloc[0] * ex.NOTIONAL / 10000
        rows.append(row)
    summary = pd.DataFrame(rows)
    decisions = []
    for group, v in summary.groupby("group", sort=False):
        eligible = v[(v.rule != "daily") & (v.passed == len(YEARS)) & (v.worst_tail_bp > 0)]
        chosen = (eligible.sort_values(["gain_bp", "rule"], ascending=[False, True]).iloc[0]
                  if len(eligible) else v[v.rule == "daily"].iloc[0])
        decisions.append(dict(**chosen.to_dict(), eligible=len(eligible),
                              status="qualified" if len(eligible) else "no_qualifying_alternative"))
    return summary, pd.DataFrame(decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Compare recalculated results with published CSVs")
    args = parser.parse_args()
    annual = yearly()
    summary, decisions = compile_tables(annual)
    for table, name in ((annual, "annual.csv"), (summary, "summary.csv"), (decisions, "decisions.csv")):
        if args.check:
            pd.testing.assert_frame_equal(table, pd.read_csv(HERE / name), atol=2e-8, rtol=1e-14)
        else:
            save(table, name)
    print(decisions[["group", "rule", "passed", "gain_bp", "saved_bp", "worst_tail_bp"]].to_string(index=False))
