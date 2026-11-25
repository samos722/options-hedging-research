"""Annual separately sorted expected shortfalls and full-book cash attribution."""

import argparse
from contextlib import ExitStack
import numpy as np
import pandas as pd
from cohorts import CACHE, GROUPS, N
from market_sources import HERE
from book_cash import MENU

STORES = ("books_final", "risk", "etf_verified", "retry")
YEARS = range(2013, 2026)
LABELS = MENU + ["friday_retry_delta", "friday_retry_edge"]


def months(y):
    return [y * 100 + k for k in range(1, 12 if y == 2025 else 13) if y * 100 + k != 201601]


def score_store(folder, y):
    dates = months(y)
    paths = [CACHE / folder / f"{m}.npz" for m in dates]
    if not all(x.is_file() for x in paths):
        return
    result = []
    with ExitStack() as stack:
        src = [stack.enter_context(np.load(path)) for path in paths]
        labels = src[0]["names"].tolist()
        assert all(a["names"].tolist() == labels for a in src)
        for g, n in GROUPS.items():
            money = np.concatenate([a[g] for a in src])
            num = len(money)
            count = num // 20
            assert num == len(dates) * 500 and money.shape == (num, len(labels), 3)
            assert (
                np.isfinite(money).all()
                and np.all(money[:, :, 1] + 1e-5 >= money[:, :, 2])
                and np.all(money[:, :, 2] >= -1e-7)
            )
            net, cost, linear = money.mean(axis=0).T
            bottom = np.partition(money[:, :, 0], count - 1, axis=0)[:count].mean(axis=0)
            result.append(
                pd.DataFrame(
                    dict(
                        group=g,
                        year=y,
                        rule=labels,
                        books=num,
                        tail_books=count,
                        mean_cny=net,
                        tail_cny=bottom,
                        cost_cny=cost,
                        linear_cny=linear,
                    )
                )
            )
    return pd.concat(result)


def family(r):
    if r == "daily":
        return "每日对冲"
    if r.startswith("ETF"):
        return r[:9] + " 叠加"
    if r in (
        "risk_rank",
        "net_edge",
        "sector_edge",
        "liquid_edge",
        "drawdown_ww",
        "branch_final",
        "branch_g025",
        "E20",
    ):
        return "组合风险触发"
    if "retry" in r:
        return "涨停补仓"
    if r.startswith(
        (
            "split_",
            "even_",
            "b015_",
            "b020_",
            "b025_",
            "bww_",
            "band_week_",
            "week_bi_",
            "wed_week_",
            "replace_",
            "daily25_",
            "daily50_",
            "daily75_",
        )
    ) or r in ("mid_band", "bi_rotate", "corr_rotate", "corr_band", "half5", "beta5", "rotate3"):
        return "相关性、分组与轮换"
    if any(k in r.lower() for k in ("gamma", "stack", "policy", "market", "stress", "e1r", "idio", "lag")):
        return "市场、Gamma 与因子"
    if "ww" in r.lower():
        return "WW 动态条带"
    if r.startswith(("every", "grid_", "period", "m5_", "m10_", "m20_", "m40_")) or r in (
        "five",
        "seven",
        "open_close",
        "no_stock",
    ):
        return "定期检查及错峰"
    return "固定条带与部分调仓"


def summarize(a, complete=True):
    base = a[a.rule.eq("daily")].set_index(["group", "year"])
    f = a.join(
        base[["mean_cny", "tail_cny", "cost_cny", "linear_cny"]], on=["group", "year"], rsuffix="_daily"
    ).copy()
    unit = f.group.map(GROUPS) * N / 10000
    f["gain_bp"] = (f.mean_cny - f.mean_cny_daily) / unit
    f["tail_gain_bp"] = (f.tail_cny - f.tail_cny_daily) / unit
    f["saved_bp"] = (f.cost_cny_daily - f.cost_cny) / unit
    f["linear_saved_bp"] = (f.linear_cny_daily - f.linear_cny) / unit
    f["impact_saved_bp"] = f.saved_bp - f.linear_saved_bp
    f["holding_bp"] = ((f.mean_cny + f.cost_cny) - (f.mean_cny_daily + f.cost_cny_daily)) / unit
    np.testing.assert_allclose(f.gain_bp, f.saved_bp + f.holding_bp, atol=1e-11)
    f["mean_pass"] = f.gain_bp >= 0
    f["tail_pass"] = f.tail_gain_bp > 0
    f["joint"] = f.mean_pass & f.tail_pass
    keys = ["group", "rule"]
    by = f.groupby(keys, sort=False)
    metrics = [
        "gain_bp",
        "saved_bp",
        "linear_saved_bp",
        "impact_saved_bp",
        "holding_bp",
        "mean_cny",
        "cost_cny",
    ]
    avg = f[keys + metrics].copy()
    avg[metrics] = avg[metrics].mul(f.books, axis=0)
    s = avg.groupby(keys).sum().div(by.books.sum(), axis=0)
    for k in ("mean_pass", "tail_pass", "joint"):
        s[k + "_years"] = by[k].sum()
    s["worst_mean_bp"] = by.gain_bp.min()
    s["worst_tail_bp"] = by.tail_gain_bp.min()
    keyyear = lambda idx: f.loc[idx.to_numpy(), keys + ["year"]].set_index(keys).year
    s["worst_mean_year"] = keyyear(by.gain_bp.idxmin())
    s["worst_tail_year"] = keyyear(by.tail_gain_bp.idxmin())
    s["years"] = by.year.nunique()
    s["books"] = by.books.sum()
    s["eligible"] = s.joint_years.eq(13) & s.years.eq(13)
    s = s.reset_index()
    s["family"] = s.rule.map(family)
    s["saved_share_pct"] = 100 * s.saved_bp / s.gain_bp.replace(0, np.nan)
    s["gain_cny"] = s.gain_bp * s.group.map(GROUPS) * N / 10000
    s["saved_cny"] = s.saved_bp * s.group.map(GROUPS) * N / 10000
    s = s.sort_values(
        ["group", "eligible", "joint_years", "gain_bp", "worst_tail_bp", "rule"],
        ascending=[True, False, False, False, False, True],
    )
    if complete:
        assert (s.years == 13).all() and (s.books == 77000).all() and set(s.rule) == set(LABELS)
        assert all(len(v) == len(LABELS) for _, v in s.groupby("group"))
        assert not f.duplicated(keys + ["year"]).any()
    return f, s


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--preview", action="store_true")
    args = arg.parse_args()
    folder = CACHE / "scores"
    folder.mkdir(exist_ok=True)
    frames = []
    for y in YEARS:
        for store in STORES:
            p = folder / f"{store}_{y}.parquet"
            if not p.exists():
                a = score_store(store, y)
                if a is not None:
                    a.to_parquet(p, index=False)
            if p.exists():
                frames.append(pd.read_parquet(p))
            elif not args.preview:
                raise ValueError(f"Missing {store} {y}")
    annual, s = summarize(pd.concat(frames, ignore_index=True), not args.preview)
    dest = folder if args.preview else HERE
    annual.sort_values(["group", "year", "rule"]).to_csv(
        dest / "annual.csv", index=False, lineterminator="\n", float_format="%.9f"
    )
    s.to_csv(dest / "all_rules.csv", index=False, lineterminator="\n", float_format="%.9f")
    s.groupby(["group", "family"], sort=False).head(1).to_csv(
        dest / "family_leaders.csv", index=False, lineterminator="\n", float_format="%.9f"
    )
    passing = s[s.eligible]
    passing.to_csv(dest / "passing.csv", index=False, lineterminator="\n", float_format="%.9f")
    w = []
    for g in GROUPS:
        group = s[s.group.eq(g)]
        valid = group[group.eligible]
        winner = (valid.iloc[0] if len(valid) else group[group.rule.eq("daily")].iloc[0]).to_dict()
        winner["passing"] = len(valid)
        winner["etf_passing"] = valid.rule.str.startswith("ETF").sum()
        ed = group[group.rule.str.startswith("ETF") & group.years.eq(13)]
        if len(ed):
            etf = ed.iloc[0]
            for c in ("rule", "joint_years", "gain_bp", "saved_bp", "worst_mean_bp", "worst_tail_bp"):
                winner["etf_" + c] = etf[c]
        w.append(winner)
    pd.DataFrame(w).to_csv(dest / "decisions.csv", index=False, lineterminator="\n", float_format="%.9f")
    print(
        pd.DataFrame(w)[
            ["group", "rule", "passing", "etf_passing", "gain_bp", "saved_bp", "worst_tail_bp"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
