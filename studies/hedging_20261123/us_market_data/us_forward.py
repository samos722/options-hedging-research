"""Frozen 2023 monthly US listed-call replication. Raw WRDS rows stay local."""
from provider_audit import OUT
from us_option_pilot import cached, fetch_book

ROOT = OUT / "us_forward_2023"
WINDOWS = [
    ("2023-01-03", "2023-01-18"), ("2023-02-01", "2023-02-15"),
    ("2023-03-01", "2023-03-15"), ("2023-04-03", "2023-04-18"),
    ("2023-05-01", "2023-05-15"), ("2023-06-01", "2023-06-15"),
    ("2023-07-03", "2023-07-18"), ("2023-08-01", "2023-08-15"),
    ("2023-09-01", "2023-09-18"), ("2023-10-02", "2023-10-16"),
    ("2023-11-01", "2023-11-15"), ("2023-12-01", "2023-12-15"),
]


def calendar():
    frame = cached("crsp_market_calendar",
                   "SELECT date FROM crsp.dsi WHERE date BETWEEN %s AND %s ORDER BY date",
                   ("2023-01-01", "2023-12-31"), ROOT)
    dates = frame.date.tolist()
    windows = {}
    for start, end in WINDOWS:
        month = [d for d in dates if d[:7] == start[:7]]
        assert month[0] == start and month[10] == end
        windows[start] = month[:11]
    return windows


def fetch(start, end):
    result = fetch_book(start, end, ROOT / start)
    print(start, "eligible", len(result[0]), "selected", len(result[1]), flush=True)
    return result


def summarize(windows):
    import pandas as pd

    complete = windows.loc[windows.complete_for_marked_replay]
    shared = complete.groupby("start").names.nunique()
    shared_dates = shared.index[shared.eq(2)]
    rows = []
    for scope, sample in [("all_complete", complete),
                          ("both_sizes_complete", complete.loc[complete.start.isin(shared_dates)])]:
        for n in [50, 100]:
            group = sample.loc[sample.names.eq(n)]
            for policy in ["carry", "skip"]:
                prefix = policy + "_"
                row = dict(sample=scope, names=n, missing_delta_policy=policy, registered_windows=len(WINDOWS),
                           complete_windows=len(group))
                if not group.empty:
                    relative = group[prefix+"relative_net_gain_bp"]
                    row["positive_relative_windows"] = int((relative>0).sum())
                    for key in ["relative_net_gain_bp", "daily_spread_bp", "alternate_spread_bp",
                                "spread_saved_bp", "daily_tickets", "alternate_tickets", "daily_marked_pnl_bp",
                                "alternate_marked_pnl_bp", "daily_buyback_pnl_bp", "alternate_buyback_pnl_bp"]:
                        row["mean_"+key] = group[prefix+key].mean()
                    row["mean_before_stock_spread_relative_bp"] = (relative-group[prefix+"spread_saved_bp"]).mean()
                    for key in ["relative_net_gain_bp","daily_marked_pnl_bp","alternate_marked_pnl_bp",
                                "daily_buyback_pnl_bp","alternate_buyback_pnl_bp"]:
                        worst = group.loc[group[prefix+key].idxmin()]
                        row["worst_"+key] = worst[prefix+key]
                        row["worst_"+key+"_start"] = worst.start
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    import pandas as pd
    from split_policy import HERE
    from us_option_pilot import book_summary

    calendar_dates = calendar()
    frames = []
    for start, end in WINDOWS:
        bundle = fetch(start, end)
        frame = book_summary(*bundle, calendar_dates[start])
        frame.insert(0, "end", end)
        frame.insert(0, "start", start)
        frames.append(frame)
    windows = pd.concat(frames, ignore_index=True)
    assert len(windows)==2*len(WINDOWS) and not windows.duplicated(["start","names"]).any()
    windows.to_csv(HERE/"us_forward_windows.csv",index=False)
    summary = summarize(windows)
    summary.to_csv(HERE/"us_forward_summary.csv",index=False)
    print(windows[["start","names","status","carry_relative_net_gain_bp"]].to_string(index=False))
    print(summary.loc[summary["sample"].eq("all_complete"), [
        "names","missing_delta_policy","complete_windows","positive_relative_windows","mean_relative_net_gain_bp",
        "mean_spread_saved_bp","worst_relative_net_gain_bp","worst_relative_net_gain_bp_start"]].to_string(index=False))


if __name__=="__main__":
    main()
