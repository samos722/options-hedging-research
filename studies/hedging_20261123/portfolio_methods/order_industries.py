"""Run concentrated and style-matched dispersed books on official publication-dated labels."""
import numpy as np
import pandas as pd
from data_sources.industry_history import load_industries
from order_selection import replay_book
from size_execution import prepared_books
from split_policy import HERE


def main():
    # The archived calendar is the same calendar used by prepared_books, including unsampled dates.
    calendar = pd.DatetimeIndex(pd.read_csv(HERE/"size_execution_coverage.csv").signal.unique())
    # Include all six-digit tickers in the existing source-verified price universe.
    from provider_audit import OUT
    import json
    universe = []
    for manifest in sorted(OUT.glob("csmar_universe_*_manifest.json")):
        universe.extend(json.loads(manifest.read_text())["codes"])
    assert len(set(universe))==711
    labels = load_industries(calendar,sorted(set(universe)))
    status, diagnostics = [], {}
    def groups(adv,cap,date):
        classes = labels.loc[date].reindex(adv.index).dropna()
        for sector in ["C39","C38","C27"]:
            pool = classes.index[classes.eq(sector)]
            other = classes[classes.ne(sector)]
            rng = np.random.default_rng([2026112310,date.toordinal(),int(sector[1:])])
            ordered = rng.permutation(pool)
            for n in [50,100]:
                key = (str(date.date()),sector,n)
                meta = dict(signal=key[0],sector=sector,names=n,eligible_sector=len(pool))
                if len(pool)<n:
                    reason = "insufficient_sector_members" if len(classes) else "no_published_labels"
                    status.append(dict(**meta,status=reason))
                    continue
                target = ordered[:n]
                styles = np.log(pd.DataFrame({"adv":adv,"cap":cap}).loc[classes.index]).astype(float)
                std = (styles-styles.mean())/styles.std()
                other_styles = std.loc[other.index].to_numpy()
                candidates = other.index.to_numpy()
                sectors = other.to_numpy()
                allowed = np.ones(len(other),dtype=bool)
                selected = []
                counts = {}
                for vec in std.loc[target].to_numpy():
                    if not allowed.any():
                        break
                    distance = ((other_styles-vec)**2).sum(1)
                    idx = np.argmin(np.where(allowed,distance,np.inf))
                    selected.append(candidates[idx])
                    allowed[idx] = False
                    code = sectors[idx]
                    counts[code] = counts.get(code,0)+1
                    if counts[code] == n//10:
                        allowed[sectors==code] = False
                if len(selected)<n:
                    status.append(dict(**meta,status="insufficient_matching_support"))
                    continue
                assert len(set(selected))==n and not set(selected).intersection(target)
                difference = abs(std.loc[selected].mean()-std.loc[target].mean())
                diagnostics[key] = dict(control_industries=len(counts),largest_control_weight=max(counts.values())/n,
                    adv_difference_sd=difference["adv"],cap_difference_sd=difference["cap"])
                status.append(dict(**meta,status="formed",**diagnostics[key]))
                yield "concentrated",sector,n,target
                yield "dispersed",sector,n,np.asarray(selected)
    rows = []
    for entry,cov,path in prepared_books(group_builder=groups):
        if path is None:
            raise ValueError(f"Formed industry book has missing evaluation data: {entry}")
        for r in replay_book(entry,cov,path,150e6):
            rows.append(dict(signal=entry["signal"],sector=entry["cap_band"],book=entry["adv_band"],names=entry["names"],
                             **{m:r[m] for m in ["rule","D_bp","cost_saved_bp","net_gain_bp","daily_fills","alt_fills",
                                                  "daily_loss_bp","alt_loss_bp","residual_bp"]}))
    cover = pd.DataFrame(status)
    cover.to_csv(HERE/"order_industry_coverage.csv",index=False)
    data = pd.DataFrame(rows)
    data.to_csv(HERE/"order_industry_windows.csv.gz",index=False,float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    data["method"] = data.rule.where(~data.rule.str.startswith("random"),"random")
    assert len(data)==cover.status.eq("formed").sum()*10
    s = data.groupby(["sector","book","names","method"],as_index=False).agg(windows=("signal","nunique"),
        rms_bp=("D_bp",lambda v:np.sqrt((v*v).mean())),cost_saved_bp=("cost_saved_bp","mean"),
        net_gain_bp=("net_gain_bp","mean"),alt_fills=("alt_fills","mean"),daily_fills=("daily_fills","mean"))
    s.to_csv(HERE/"order_industry_summary.csv",index=False)
    print(s.query("method=='marginal'").round(2).to_string(index=False))


if __name__=="__main__":
    main()
