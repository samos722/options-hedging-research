"""Show where the A-share hedging research stands and check the published tables, from any working directory."""

import argparse
import csv
import subprocess
import sys
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
ANNUAL = STUDIES / "20261123_cn_book_risk"
FRONTIER = STUDIES / "20261124_cn_frequency_frontier"
ONE_SIDED = STUDIES / "20261124_cn_one_sided"
OBJECTIVE = STUDIES / "20261124_cn_annual_objective"
EXECUTION = STUDIES / "20261124_cn_execution"
RECHECK = STUDIES / "20261124_cn_recheck"
STRICT = STUDIES / "20261124_cn_strict_annual"
ELECTRONICS = STUDIES / "20261124_cn_electronics_rotation"
UPLIFT = STUDIES / "20261124_cn_portfolio_uplift"
TRIGGER = STUDIES / "20261124_cn_book_trigger"
ATTRIBUTION = STUDIES / "20261124_cn_winner_attribution"
COHORTS = STUDIES / "20261124_cn_2014_2017"
FEES = STUDIES / "20261124_cn_fee_objective"
FEE_PNL = STUDIES / "20261124_cn_fee_annual_pnl"
MONTHLY_GATES = STUDIES / "20261124_cn_monthly_gates"
INTRADAY = STUDIES / "20261124_cn_963_intraday"


TAIL_REPAIR = STUDIES / "20261124_cn_tail_repair"
TAIL_FRONTIER = STUDIES / "20261124_cn_tail_frontier"
FULL_LIBRARY = STUDIES / "20261124_cn_full_library"
PORTFOLIO_PICKS = STUDIES / "20261125_cn_portfolio_picks"
BOOK_CASES = STUDIES / "20261125_cn_book_cases"
MECHANISMS = STUDIES / "20261125_cn_mechanisms"
SIMPLE_MENU = STUDIES / "20261125_cn_simple_menu"
FILTERED_LIBRARY = STUDIES / "20261125_cn_filtered_library"
RULE_PARAMETERS = STUDIES / "20261125_cn_rule_parameters"
FACTORIAL_GRID = STUDIES / "20261125_cn_factorial288"
WEEKEND_SCHEDULE = STUDIES / "20261125_cn_weekend_risk_half"
BETA_LIMITS = STUDIES / "20261125_cn_beta_limits"
MODULE_GRID = STUDIES / "20261125_cn_module96"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def status():
    """Show only the current stock-only recommendations and explicitly mark daily fallbacks."""
    print("当前纯股票推荐（44 号）。账本与沪深 300 两种 beta 各 96 格，共用 48 条关闭限额的规则，共 144 个候选。")
    for row in rows(MODULE_GRID / "picks.csv"):
        result = "无合格替代，沿用每日" if row["id"] == "daily" else "13/13 起息年双过"
        weekend = "开" if row["weekend"] == "True" else "关"
        schedule = "每日" if row["id"] == "daily" else f'{row["period"]} 日{row["schedule"]}'
        print(f'  {row["name"]} | {schedule}，{row["action"]} | '
              f'周末{weekend}，beta {row["beta_factor"]} | 较每日 {float(row["gain_bp"]):+.2f} bp | {result}')


def historical_status():
    """Reproduce the previously published study readout."""
    rank = next(r for r in rows(MECHANISMS / "industrial_summary.csv") if r["metric"] == "advantage_net_bp")
    print(f'Report 28: controlled tests of bands, scheduling and dependence. Same-count industrial '
          f'stock selection adds {float(rank["mean"]):.3f} bp per book versus uniform selection.')
    metrics = rows(BOOK_CASES / "metrics.csv")
    tails = [float(r["paired_es_bp"]) for r in metrics]
    print(f"Report 27: {len(metrics)} fixed rules, 20 cases traced to actual constituents. "
          f"Mean bottom-5% paired differences range from {min(tails):.2f} to {max(tails):.2f} book bp.")
    print("Report 26: one interpretable candidate per portfolio, checked on the corrected price panel.")
    for r in rows(PORTFOLIO_PICKS / "picks.csv"):
        print(f'  {r["group"]:9s} | {r["sid"]} | {r["joint_years"]}/13 years'
              f' | gain {float(r["gain_bp"]):+.2f} bp | costs saved {float(r["saved_bp"]):+.2f} bp'
              f' | month bootstrap {float(r["boot_pass"]):.1%}')
    print("Report 23: all ten portfolios ranked on the same 1,841 settings after annual mean and tail gates.")
    for r in rows(FULL_LIBRARY / "decisions.csv"):
        print(f'  {r["group"]:9s} | {r["winner_rule"]} | gain vs daily {float(r["gain_bp"]):+.2f} bp'
              f' | vs prior {float(r["increment_gain_bp"]):+.2f} bp, of which costs {float(r["increment_saved_bp"]):+.2f} bp')
    print("Report 22: registered joint improvements over report 21, same books and close execution.")
    for r in rows(TAIL_FRONTIER / "decisions.csv"):
        if r["role"] == "joint":
            print(f'  {r["group"]:9s} | {r["rule"]} | gain {float(r["gain_bp"]):+.2f} bp'
                  f' | costs saved {float(r["saved_bp"]):+.2f} bp | minimum tail {float(r["min_tail_gain_bp"]):+.4f} bp'
                  f' | joint month bootstrap {float(r["bootstrap_rate"]):.1%}')
    print("Report 21: targeted rerun of the two report-20 daily decisions.")
    for r in rows(TAIL_REPAIR / "decisions.csv"):
        print(f'  {r["group"]:9s} | {r["rule"]} | {r["qualifiers"]} alternatives pass | gain {float(r["gain_bp"]):+.2f} bp | minimum tail {float(r["min_tail_gain_bp"]):+.4f} bp')
    print("Report 20: 963-stock roster, 14:30 Delta and close execution. Annual mean >= daily and annual tail > daily.")
    print("77,000 books per group. 2016 and 2025 each have 5,500 books.")
    for r in rows(INTRADAY / "decisions.csv"):
        print(f'  {r["group"]:9s} | {r["rule"]:26s} | {r["passing"]} alternatives pass | gain {float(r["gain_bp"]):+.2f} bp | costs saved {float(r["saved_bp"]):+.2f} bp')
    print("Earlier roster and earlier execution clock (report 10):")
    print("Annual sample: 6,000 books (2025: 5,500 books).")
    for r in rows(UPLIFT / "decisions.csv"):
        if r["status"] != "qualified":
            print(f'  {r["group"]:9s} | no qualifying alternative; daily benchmark')
            continue
        print(f'  {r["group"]:9s} | {r["rule"]:18s} | {r["passed"]}/{r["periods"]}'
              f' | gain {float(r["gain_bp"]):+7.2f} bp | fees {float(r["saved_bp"]):+6.2f} bp'
              f' ({float(r["saved_share_pct"]):.1f}%) | worst annual tail {float(r["worst_tail_bp"]):+.4f} bp'
              f' | vs incumbent {float(r["uplift_bp"]):+.2f} bp')
    challengers = [r for r in rows(TRIGGER/"summary.csv") if r["rule"] not in ("daily","current")]
    qualified = [r for r in challengers if r["replacement_candidate"]=="True"]
    print(f"Report 11 book triggers: {len(qualified)} of {len(challengers)} matched challengers beat report 10 mean and pass every annual tail.")
    for r in qualified:
        print(f'  {r["group"]} | {r["rule"]} | incremental {float(r["uplift_bp"]):+.2f} bp'
              f' | extra fee saving {float(r["incremental_saved_bp"]):+.2f} bp | bootstrap joint {float(r["joint_rate"]):.1%}')
    print("Frozen rules, report 12 cash attribution and selection risk: studies/20261124_cn_winner_attribution/results.md")
    print("Report 14, maximum trading-cost saving under the same annual tail constraint:")
    for r in rows(FEES / "decisions.csv"):
        print(f'  {r["group"]:9s} | {r["rule"]:22s} | saved {float(r["saved_bp"]):.2f} bp'
              f' | weakest tail {float(r["worst_tail_bp"]):+.2f} bp | month bootstrap {float(r["all13_rate"]):.1%}')
    print("Report 15, maximum trading-cost saving with annual mean net P&L >= daily and tail > daily in every year:")
    for r in rows(FEE_PNL / "decisions.csv"):
        print(f'  {r["group"]:9s} | {r["rule"]:22s} | saved {float(r["saved_bp"]):.2f} bp'
              f' | weakest mean {float(r["worst_mean_bp"]):+.2f} bp | weakest tail {float(r["worst_tail_bp"]):+.2f} bp'
              f' | joint month bootstrap {float(r["joint_all13_rate"]):.1%}')
    monthly = rows(MONTHLY_GATES / "decisions.csv")
    perfect = sum(int(r["monthly_perfect"]) for r in monthly)
    best_count = max(int(r["best_months"]) for r in monthly)
    print(f"Report 19: {perfect} settings pass every issuance month. Best among annual qualifiers: {best_count}/155 months.")
    print("Evidence levels and next research task: HANDOFF.md")


def check_low_turnover_case():
    case = STUDIES / "20261124_cn_low_turnover_case"
    s, = rows(case / "summary.csv")
    annual = rows(case / "annual.csv")
    chosen = {r["year"]:r for r in rows(FEE_PNL / "selected_annual.csv") if r["group"]=="small"}
    assert len(annual)==len(chosen)==13 and sum(int(r["books"]) for r in annual)==int(s["books"])==77500
    def equal(a,b):
        assert isclose(float(a),float(b),rel_tol=0,abs_tol=2e-6), (a,b)
    def total(r,*keys):
        return sum(float(r[k]) for k in keys)
    for r in [s,*annual,*rows(case/"calendar.csv")]:
        equal(r["holding"],total(r,"skipped_sell","skipped_buy","last_fill_gap"))
        equal(r["holding"],total(r,"more_up","more_down","less_up","less_down"))
        equal(r["net"],total(r,"holding","financing","linear","impact"))
    for r in annual:
        c = chosen[r["year"]]
        equal(r["net"],c["gain_bp"])
        equal(r["tail_gain"],c["tail_gain_bp"])
        equal(total(r,"linear","impact"),c["saved_bp"])
    bands = rows(case/"variance_risk.csv")
    assert len(bands)==4 and sum(int(b["books"]) for b in bands)==77500
    for b in [s,*bands]:
        equal(b["rule_mean"],total(b,"premium","payoff","stock","funding","cost"))
        equal(b["net"],float(b["rule_mean"])-float(b["daily_mean"]))
    for key in ("net","rule_mean","daily_mean","rule_loss","underperform"):
        equal(s[key],sum(int(b["books"])*float(b[key]) for b in bands)/77500)
    timing = {r["year"]:r for r in rows(case/"timing_control.csv")}
    assert set(timing)==set(chosen)|{"0"}
    for r in [*annual,dict(s,year="0")]:
        t = timing[r["year"]]
        for cash,old in (("sell_cash","skipped_sell"),("buy_cash","skipped_buy"),("anchor_cash","last_fill_gap")):
            equal(t[cash],r[old])
        equal(t["control_holding"],total(t,"control_sell","control_buy","control_anchor"))
        equal(t["holding"],total(t,"control_holding","timing_difference"))
        equal(t["post_sell_return_bp"],float(t["sell_cash"])/float(t["sell_exposure"]))
        equal(t["post_buy_return_bp"],-float(t["buy_cash"])/float(t["buy_exposure"]))
    recent = rows(case/"carry_comparison.csv")
    assert [r["year"] for r in recent]==["2025","2026"]
    for r in recent:
        equal(r["net"],total(r,"holding","financing","linear","impact"))
    tickets = rows(case/"trade_examples.csv")
    assert len(tickets)==2 and float(tickets[0]["stock_difference_cny"])>0>float(tickets[1]["stock_difference_cny"])
    for r in tickets:
        assert abs(int(r["shares"])*(float(r["next_price"])-float(r["price"]))-float(r["stock_difference_cny"]))<=.02
    path = rows(case/"inventory_path.csv")
    daily_pos = band_pos = cumulative_cash = 0
    for r in path:
        daily_pos += int(r["daily_order"])
        band_pos += int(r["ww_order"])
        assert (daily_pos,band_pos,band_pos-daily_pos)==tuple(int(r[k]) for k in ("daily_filled_shares","ww_filled_shares","filled_gap"))
        cumulative_cash += float(r["holding_difference_cny"])
        equal(cumulative_cash,r["cumulative_cny"])
    by_date = {r["date"]:r for r in path}
    assert by_date["20240104"]["filled_gap"]=="1600" and by_date["20240105"]["filled_gap"]=="4100"
    assert abs(float(by_date["20240105"]["holding_difference_cny"])-416)<.02
    stats = rows(case/"inventory_stats.csv")
    assert {int(r["year"]) for r in stats}==set(range(2013,2026))|{0}
    for r in stats:
        assert 0<int(r["median_sessions"])<=int(r["p90_sessions"])
        assert int(r["matched_waits"])>0 and int(r["unmatched_waits"])>=0
        assert all(abs(float(r[k]))<=1 for k in ("stock_prior5","index_prior5","stock_next","index_next","stock_reversal","market_adjusted_next"))
    full_months = [r for r in rows(case/"calendar.csv") if r["full_window"]=="True"]
    from statistics import correlation
    for r in rows(case/"market_correlations.csv"):
        eq = [float(m["csi300_pct"]) for m in full_months]
        if r["feature"]=="index_absolute_return":
            eq = list(map(abs,eq))
        equal(correlation(eq,[float(m["holding"]) for m in full_months]),r["pearson"])
        assert int(r["months"])==len(full_months)
    print("Verified low-turnover inventory, expected fills, matched trades, waiting times and market correlations.")


def check_monthly_low_turnover():
    study = STUDIES / "20261124_cn_low_turnover_monthly"
    monthly = rows(study / "monthly.csv")
    assert [int(r["issued"]) for r in monthly] == [
        year*100+month for year in range(2013,2026)
        for month in range(1,12 if year==2025 else 13)]
    for r in monthly:
        assert (int(r["books"]),int(r["tail_books"])) == (500,25)
        mean = float(r["rule_mean"])-float(r["daily_mean"])
        tail = float(r["rule_tail"])-float(r["daily_tail"])
        assert abs(mean-float(r["mean_gain"]))<1e-8 and abs(tail-float(r["tail_gain"]))<1e-8
        assert r["mean_loss"] == str(mean<0) and r["tail_loss"] == str(tail<0)
        assert r["pass_both"] == str(mean>=0 and tail>0)
    worst = min(monthly,key=lambda r:float(r["tail_gain"]))
    bridges = {r["sample"]:r for r in rows(study / "bridge.csv")}
    tail = bridges["rule_worst_25"]
    assert abs(float(tail["paired"])+float(tail["daily_tail_set_adjustment"])-float(worst["tail_gain"]))<1e-8
    assert abs(float(bridges["all_500"]["paired"])-float(worst["mean_gain"]))<1e-8
    end = rows(study / "daily_path.csv")[-1]
    assert abs(float(end["cum_holding"])-float(tail["holding"]))<1e-8
    assert abs(float(end["cum_net"])-float(tail["paired"]))<1e-8
    for r,c in zip(monthly,rows(study/"corr_months.csv"),strict=True):
        assert r["issued"]==c["issued"] and abs(float(r["tail_gain"])-float(c["tail_gain"]))<1e-8
        assert -1<=float(c["low_rho"])<=float(c["high_rho"])<=1
    april = rows(study/"corr_april.csv")
    stock, = rows(study/"stock_example.csv")
    assert abs(sum(float(r["stock_cash_bp"]) for r in april)-float(stock["stock_month_contribution_bp"]))<1e-7
    for r in april:
        assert abs(float(r["total_cash_bp"])-float(r["stock_cash_bp"])-float(r["rest_cash_bp"]))<1e-8
    print(f"Verified {len(monthly)} monthly P&L and correlation comparisons and the worst cohort cash bridge.")


def check_friday_retry(study, candidate):
    monthly = rows(study / "monthly.csv")
    old = rows(STUDIES / "20261124_cn_low_turnover_monthly" / "monthly.csv")
    for r, ref in zip(monthly,old,strict=True):
        assert r["issued"] == ref["issued"] and int(r["books"])==500 and int(r["tail_books"])==25
        for key, before in (("old_gain","mean_gain"),("old_tail_gain","tail_gain"),("old_saved","saved")):
            assert abs(float(r[key])-float(ref[before]))<1e-7
        assert int(r["blocked_fridays"]) == sum(int(r[k]) for k in ("catchup_fills","cancelled","expired"))
    pooled, = rows(study / "pooled.csv")
    for r in monthly+rows(study / "annual.csv")+[pooled]:
        v = {k:float(x) for k,x in r.items() if not k.endswith("_pass")}
        assert abs(v[candidate+"_gain"] - v[candidate+"_mean"] + v["daily_mean"]) < 1e-7
        assert abs(v[candidate+"_tail_gain"] - v[candidate+"_tail"] + v["daily_tail"]) < 1e-7
        assert abs(v[candidate+"_saved"] - v["daily_cost"] + v[candidate+"_cost"]) < 1e-7
        assert abs(v["mean_change"] - v["stock_change"] - v["funding_change"] - v["savings_change"]) < 1e-7
    assert int(pooled["books"]) == sum(int(r["books"]) for r in monthly)
    print("Verified Friday catch-up monthly controls, pending tickets and relative P&L attribution.")


def check_cohorts():
    source = {(r["group"],r["year"]):r for r in rows(ATTRIBUTION/"annual.csv") if r["year"] in ("2014","2017")}
    annual = rows(COHORTS/"annual.csv")
    assert len(annual)==len(source)==20 and {(r["group"],r["year"]) for r in annual}==set(source)
    realized = defaultdict(float)
    for r in rows(COHORTS/"realized.csv"):
        realized[r["group"],r["year"]] += float(r["gain"])
    for r in annual:
        key = r["group"],r["year"]
        assert int(r["books"])==6000
        for col in ("gain","holding","saved","daily_mean_cny","chosen_mean_cny","tail_gain_bp"):
            assert abs(float(r[col])-float(source[key][col]))<2e-6
        assert abs(float(r["gain"])-realized[key])<2e-7
        assert abs(float(r["holding"])-sum(float(r[c]) for c in ("gap_quotes","limit_quotes","normal_quotes")))<2e-7
    print("Verified report 13 absolute and relative P&L and event-month attribution on both cohorts.")


def check_attribution():
    source = {r["group"]:r for r in rows(UPLIFT/"decisions.csv")}
    summary = rows(ATTRIBUTION/"summary.csv")
    assert len(summary)==10 and {r["group"] for r in summary}==set(source)
    annual = rows(ATTRIBUTION/"annual.csv")
    assert len(annual)==130
    for r in summary+annual:
        def total(*cols):
            return sum(float(r[c]) for c in cols)
        assert abs(total("holding","financing","linear","impact")-float(r["gain"]))<1e-7
        assert abs(total("last_fill_gap","skipped_buy","skipped_sell")-float(r["holding"]))<1e-7
        assert abs(total("last_fill_gap","skipped_1","skipped_2_5","skipped_6_plus")-float(r["holding"]))<1e-7
        assert abs(total("tail_holding","tail_financing","tail_linear","tail_impact","tail_resort")-float(r["tail_gain_bp"]))<1e-7
    for r in summary:
        original = source[r["group"]]
        assert r["rule"]==original["rule"]
        assert isclose(float(r["gain"]),float(original["gain_bp"]),abs_tol=1e-7)
        assert isclose(float(r["saved"]),float(original["saved_bp"]),abs_tol=1e-7)
    print("Verified report 12 cash bridges, trade attribution and annual re-ranked tails.")


def check_triggers():
    by_rule = defaultdict(list)
    for r in rows(TRIGGER/"annual.csv"):
        by_rule[r["group"],r["rule"]].append(r)
    summary = rows(TRIGGER/"summary.csv")
    assert len(summary)==len(by_rule)==50
    for r in summary:
        series = by_rule[r["group"],r["rule"]]
        assert sorted(int(a["year"]) for a in series)==list(range(2013,2026))
        for a in series:
            n = 5500 if a["year"]=="2025" else 6000
            assert n==int(a["books"]) and n//20==int(a["tail_books"])
        for col in ("gain_bp","saved_bp","uplift_bp","incremental_saved_bp","incremental_other_bp"):
            avg = sum(float(a[col])*int(a["books"]) for a in series)/77500
            assert isclose(avg,float(r[col]),abs_tol=2e-8)
        passed = sum(float(a["tail_gain_bp"])>0 for a in series)
        assert int(r["passed"])==passed
        eligible = r["rule"] not in ("daily","current") and passed==13 and float(r["uplift_bp"])>0
        assert eligible==(r["replacement_candidate"]=="True")
        assert 0<=float(r["joint_rate"])<=min(float(r["mean_win_rate"]),float(r["tail_all_rate"]))<=1
        assert abs(float(r["uplift_bp"])-float(r["incremental_saved_bp"])-float(r["incremental_other_bp"]))<2e-8
    print("Verified report 11 matched annual tails, eligibility, bootstrap bounds and incremental cost attribution.")


def check_execution():
    annual = rows(EXECUTION / "annual.csv")
    summary = {(r["group"], r["rule"]): r for r in rows(EXECUTION / "summary.csv")}
    by_series = defaultdict(list)
    assert len(annual) == 10 * 13 * 4 * 2 and len(summary) == 40
    for row in annual:
        year = int(row["year"])
        expected = 5500 if year == 2025 else 6000
        assert int(row["books"]) == int(row["expected"]) == expected
        assert int(row["tail_books"]) == expected // 20 and row["complete"] == "True"
        assert abs(float(row["gain_bp"]) - float(row["saved_bp"]) - float(row["other_bp"])) < 2e-8
        by_series[row["group"], row["rule"], row["mode"]].append(row)
    assert len(by_series) == 80
    for (group, rule, mode), series in by_series.items():
        assert {int(r["year"]) for r in series} == set(range(2013, 2026))
        result = summary[group, rule]
        for col in ("gain_bp", "saved_bp", "other_bp"):
            mean = sum(float(r[col]) * int(r["books"]) for r in series) / 77500
            assert isclose(mean, float(result[f"{mode}_{col}"]), abs_tol=2e-8)
        if rule != "daily":
            count = sum(float(r["tail_gain_bp"]) > 0 for r in series)
            assert count == float(result[f"{mode}_passed"])
    print(f"Verified {len(annual)} execution rows and {len(summary)} portfolio/rule summaries.")


def check_strict(study, groups, rules, decision_name):
    annual = rows(study / "annual.csv")
    summaries = rows(study / "summary.csv")
    decisions = rows(study / decision_name)
    expected = rules if isinstance(rules, dict) else {r["group"]:rules for r in decisions}
    assert Counter(r["group"] for r in summaries) == expected
    assert len(annual) == 13*sum(expected.values())
    assert len({(r["group"], r["rule"]) for r in summaries}) == sum(expected.values())
    assert len(decisions) == groups
    ledger = defaultdict(list)
    for r in annual:
        expected = 5500 if int(r["year"]) == 2025 else 6000
        assert int(r["books"]) == expected and int(r["tail_books"]) == expected // 20
        diff = (float(r["tail_cny"]) - float(r["daily_tail_cny"])) / (int(r["names"]) * 300)
        assert abs(diff - float(r["tail_gain_bp"])) < 1e-7
        ledger[r["group"], r["rule"]].append(r)
    qualified = defaultdict(dict)
    for r in summaries:
        group, rule = r["group"], r["rule"]
        a = ledger[group, rule]
        assert len(a) == 13 and {int(v["year"]) for v in a} == set(range(2013,2026))
        margins = [float(v["tail_gain_bp"]) for v in a]
        assert int(r["passed"]) == sum(x > 0 for x in margins) and min(margins) == float(r["worst_tail_bp"])
        mean = sum(float(v["gain_bp"]) * int(v["books"]) for v in a) / 77500
        assert abs(mean - float(r["gain_bp"])) < 2e-9
        if rule != "daily" and min(margins) > 0:
            qualified[group][rule] = mean
    assert {r["group"] for r in decisions} == {r["group"] for r in summaries}
    assert len({r["group"] for r in decisions}) == groups
    for r in decisions:
        ok = qualified[r["group"]]
        assert int(r["eligible"]) == len(ok)
        assert r["status"] == ("qualified" if ok else "no_qualifying_alternative")
        assert r["rule"] == (min(ok, key=lambda k: (-ok[k], k)) if ok else "daily")
    print(f"Verified {len(annual)} annual board-lot rows and {groups} strict selections ({study.name}).")


def check_rolling():
    dates = {(r["group"], int(r["year"])): int(r["available_after_close"])
             for r in rows(OBJECTIVE / "training_calendar.csv")}
    decisions = rows(OBJECTIVE / "rolling.csv")
    assert len(dates) == 110 and len(decisions) == 300
    keys = {(r["menu"], r["group"], int(r["year"])) for r in decisions}
    groups = {g for g, _ in dates}
    assert keys == {(m, g, y) for m in ("new", "report", "merged") for g in groups for y in range(2016, 2026)}
    for row in decisions:
        year = int(row["year"])
        available = sum(dates[row["group"], y] < year * 10000 + 101 for y in range(2013, year - 1))
        assert int(row["known_years"]) == available


def check_monthly_gates():
    rules = rows(MONTHLY_GATES / "all_rules.csv")
    prior = {(r["group"], r["rule"]): r for r in rows(FEE_PNL / "summary.csv") if r["scope"] == "physical"}
    assert len(rules) == len(prior) == 5430
    assert {(r["group"], r["rule"]) for r in rules} == prior.keys()
    for row in rules:
        ref = prior[row["group"], row["rule"]]
        assert row["annual_pass"] == ref["passed"] and int(row["months"]) == 155
        assert int(row["joint_pass"]) <= min(int(row["mean_pass"]), int(row["tail_pass"]))
    for result in rows(MONTHLY_GATES / "decisions.csv"):
        group = [r for r in rules if r["group"] == result["group"]]
        assert len(group) == 543
        annual = [r for r in group if int(r["annual_pass"]) == 13]
        best = min(annual, key=lambda r: (-int(r["joint_pass"]), -float(r["gain_bp"]), r["rule"]))
        assert (best["rule"], best["joint_pass"]) == (result["best_rule"], result["best_months"])
        assert sum(int(r["joint_pass"]) == 155 for r in group) == int(result["monthly_perfect"])
        assert sum(int(r["tail_pass"]) == 155 for r in group) == int(result["monthly_tail_perfect"])


def check_tail_frontier():
    series = defaultdict(list)
    for r in rows(TAIL_FRONTIER / "annual.csv"):
        series[r["group"], r["rule"]].append(r)
        assert isclose(float(r["gain_bp"]), float(r["holding_bp"]) + float(r["saved_bp"]), abs_tol=2e-8)
    assert len(series) == 2 * 672
    decisions = {(r["group"], r["role"]): r for r in rows(TAIL_FRONTIER / "decisions.csv")}
    for count in rows(TAIL_FRONTIER / "counts.csv"):
        group = count["group"]
        passed = {}
        for (g, rule), annual in series.items():
            if group != g:
                continue
            assert sorted(int(r["year"]) for r in annual) == list(range(2013, 2026))
            assert sum(int(r["books"]) for r in annual) == 77000
            if all(float(r["gain_bp"]) >= 0 and float(r["tail_gain_bp"]) > 0 for r in annual):
                gain = sum(float(r["gain_bp"]) * int(r["books"]) for r in annual) / 77000
                passed[rule] = gain, min(float(r["tail_gain_bp"]) for r in annual)
        prior = decisions[group, "prior"]["rule"]
        base_gain, base_tail = passed[prior]
        better = {k: v for k, v in passed.items() if v[0] > base_gain and v[1] > base_tail}
        assert len(passed) == int(count["pass13"]) and len(better) == int(count["joint_better"])
        assert decisions[group, "joint"]["rule"] == (max(better, key=lambda k: better[k][0]) if better else prior)


def check_book_cases():
    metrics = {r["group"]:r for r in rows(BOOK_CASES / "metrics.csv")}
    sources = rows(BOOK_CASES / "sources.csv")
    assert len(metrics) == len(sources) == 10
    for r in sources:
        m = metrics[r["group"]]
        parts = ("stock_bp", "etf_bp", "stock_funding_bp", "etf_funding_bp", "linear_saved_bp", "impact_saved_bp")
        assert isclose(sum(float(r[key]) for key in parts), float(m["gain_bp"]), abs_tol=1e-7)
        assert isclose(float(r["tail_gain_bp"]), float(m["paired_es_bp"]), abs_tol=1e-7)
        assert int(m["joint_years"]) == 13 and int(m["paired_count"]) == 3850
    book_keys = ("group", "case", "month", "book_number")
    def key(row):
        return tuple(row[col] for col in book_keys)
    ledger = {key(r):r for r in rows(BOOK_CASES / "case_books_cny.csv")}
    groups = defaultdict(dict)
    for r in rows(BOOK_CASES / "case_stock_cny.csv"):
        assert r["code"] not in groups[key(r)]
        groups[key(r)][r["code"]] = float(r["price_cny"])
    trades = rows(BOOK_CASES / "case_trades.csv")
    assert len(trades) == len(ledger) == 20 and {key(r) for r in trades} == set(ledger) == set(groups)
    for r in trades:
        prices = groups[key(r)]
        record = ledger[key(r)]
        assert len(prices) == int(float(metrics[r["group"]]["cny_per_bp"]) / 300)
        assert r["code"] in prices and r["date"] < r["next_date"]
        assert isclose(sum(prices.values()), float(record["stock"]), abs_tol=.002)
        assert isclose(float(record["rule_net"])-float(record["daily_net"]), float(record["gain"]), abs_tol=.002)
        move = float(r["next_close_qfq"]) / float(r["close_qfq"]) - 1
        assert isclose(float(r["gap_value_cny"]) * move, float(r["next_stock_cny"]), abs_tol=.002)


def check(local, books=False):
    subprocess.run([sys.executable, str(STUDIES / "20261126_cn_weekend_beta_size" / "check50.py")], check=True)
    subprocess.run([sys.executable, str(MODULE_GRID / "check44.py"), *(["--books"] if books else [])], check=True)
    extra = ["--local"] if local else []
    subprocess.run([sys.executable, str(BETA_LIMITS / "check42.py")], check=True)
    subprocess.run([sys.executable, str(WEEKEND_SCHEDULE / "check41.py")], check=True)
    subprocess.run([sys.executable, str(FACTORIAL_GRID / "check40.py"), *(["--books"] if books else [])], check=True)
    subprocess.run([sys.executable, str(ROOT / "maintenance/workspace.py"), "check", *extra], check=True)
    subprocess.run([sys.executable, str(FULL_LIBRARY / "check23.py")], check=True)
    menu = {r["sid"] for r in rows(SIMPLE_MENU / "menu.csv")}
    active_rows = rows(FILTERED_LIBRARY / "active.csv")
    excluded_rows = rows(FILTERED_LIBRARY / "excluded.csv")
    active = {r["sid"] for r in active_rows}
    excluded = {r["sid"] for r in excluded_rows}
    assert len(active) == len(active_rows) == 332 and menu.issubset(active)
    parameters = rows(RULE_PARAMETERS / "parameters.csv")
    combos = rows(RULE_PARAMETERS / "combinations.csv")
    assert len(parameters) == len(active) and {r["原规则ID"] for r in parameters} == active
    assert len(combos) == 297 and len({r["结构"] for r in combos}) == 21
    origins = {r["原规则ID"]: r["同参数在池代表ID"] for r in parameters}
    members = [(sid, r["参数代表ID"]) for r in combos for sid in r["对应原ID"].split(" / ")]
    assert len(members) == len(origins) and dict(members) == origins
    historical = {r["sid"]: r["same_results_as"] for r in rows(FULL_LIBRARY / "aliases.csv")}
    assert all(len({historical.get(sid,sid) for sid in r["对应原ID"].split(" / ")}) == 1 for r in combos)
    assert not any("一阶自相关" in r["instruction"] for r in active_rows)
    assert len(excluded) == len(excluded_rows) and active.isdisjoint(excluded)
    assert active | excluded == {r["sid"] for r in rows(FULL_LIBRARY / "catalog.csv")}
    assert Counter(r["status"] for r in excluded_rows) == {
        "ETF 暂停": 1344, "代码分组退出": 92, "抽样顺序分组退出": 1, "自相关选股退出": 72,
    }
    scores = rows(SIMPLE_MENU / "screen.csv")
    picks = rows(SIMPLE_MENU / "picks.csv")
    groups = {r["group"] for r in picks}
    assert len(picks) == len(groups) == 10
    assert len(menu) == 7 and "R20-311" in menu
    assert len(scores) == 60
    assert {(r["group"],r["sid"]) for r in scores} == {(g,s) for g in groups for s in menu-{"R20-311"}}
    for pick in picks:
        eligible = [r for r in scores if r["group"]==pick["group"] and int(r["passed_years"])==13]
        assert int(pick["qualified"]) == len(eligible)
        best = min(eligible,key=lambda r:(-float(r["gain_bp"]),r["sid"])) if eligible else None
        assert pick["sid"] == (best["sid"] if best else "R20-311")
        if best:
            assert all(pick[k]==v for k,v in best.items())
        else:
            assert all(float(pick[k])==0 for k in ("gain_bp","saved_bp","paired_es_bp"))
    check_book_cases()
    curves = rows(MECHANISMS / "path_summary.csv")
    assert len(curves) == 10
    for row in curves:
        assert isclose(float(row["stock"]), float(row["inherited"])+float(row["changed"]), abs_tol=1e-7)
        assert isclose(float(row["changed"]), sum(float(row[k]) for k in ("reversal","continuation","other_new")), abs_tol=1e-7)
    controlled = {r["group"]:r for r in rows(MECHANISMS / "clock_controls.csv") if r["rule"] == "stagger_WW"}
    annual_etf = [r for r in rows(MECHANISMS / "etf_annual_books.csv") if r["year"] == "all"]
    assert len(controlled) == 2 and len(annual_etf) == 3
    for r in rows(MECHANISMS / "pairwise_months.csv"):
        assert isclose(float(r["low_corr_net_bp"]) - float(r["random_expected_net_bp"]),
                       float(r["low_minus_random_net_bp"]), abs_tol=1e-7)
    for row in annual_etf:
        assert isclose(float(row["stock_only_mean_vs_daily_bp"]) + float(row["etf_net_bp"]),
                       float(row["overlay_mean_vs_daily_bp"]), abs_tol=1e-7)
        if row["group"] in controlled:
            assert isclose(float(controlled[row["group"]]["paired_vs_daily_es_bp"]),
                           float(row["stock_only_net_tail_vs_daily_bp"]), abs_tol=1e-7)
    check_tail_frontier()
    annual_new = defaultdict(list)
    for r in rows(TAIL_REPAIR / "annual.csv"):
        annual_new[r["group"], r["rule"]].append(r)
    assert len(annual_new) == 2 * 624 and all(len(v) == 13 for v in annual_new.values())
    for decision in rows(TAIL_REPAIR / "decisions.csv"):
        g = decision["group"]
        passing_new = {rule: sum(float(v["gain_bp"]) * int(v["books"]) for v in series) / 77000
                       for (group, rule), series in annual_new.items() if group == g
                       and all(float(v["gain_bp"]) >= 0 and float(v["tail_gain_bp"]) > 0 for v in series)}
        assert len(passing_new) == int(decision["qualifiers"]) and max(passing_new, key=passing_new.get) == decision["rule"]
    if books:
        subprocess.run([sys.executable, str(FULL_LIBRARY / "recheck23.py")], check=True)
        subprocess.run([sys.executable, str(TAIL_FRONTIER / "verify_frontier.py")], check=True)
        subprocess.run([sys.executable, str(TAIL_REPAIR / "verify_tail.py")], check=True)
    current = rows(INTRADAY / "decisions.csv")
    passing = rows(INTRADAY / "passing.csv")
    assert len(current) == 10
    for row in current:
        group = [v for v in passing if v["group"] == row["group"]]
        assert int(row["passing"]) == len(group) and int(row["books"]) == 77000
        assert all(int(v["joint_years"]) == 13 and float(v["worst_tail_bp"]) > 0 for v in group)
        assert row["rule"] == (group[0]["rule"] if group else "daily")
    if books:
        subprocess.run([sys.executable, str(INTRADAY / "verify.py")], check=True)
    decisions = rows(ANNUAL / "decision_table.csv")
    annual = rows(ANNUAL / "annual.csv")
    assert len(decisions) == 10 and len(annual) == 10 * 25 * 13, "annual report tables changed shape"
    for row in annual:  # net gain is fee saving plus everything else, row by row
        assert abs(float(row["gain_cny"]) - float(row["saved_cny"]) - float(row["other_cny"])) < 1e-3
    menu = rows(FRONTIER / "selection.csv")
    chosen = [r["rule"] for r in menu if r["chosen"] == "True"]
    eligible = [r for r in menu if r["eligible"] == "True"]
    best = max(eligible, key=lambda r: float(r["saved_bp"]))["rule"] if eligible else "daily"
    assert chosen == ([best] if eligible else []), "frontier choice no longer follows the registered rule"
    scored = rows(OBJECTIVE / "annual.csv")
    assert len(scored) == 10 * 39 * 13, "tail-objective table changed shape"
    for row in scored:
        assert abs(float(row["gain_bp"]) - float(row["saved_bp"]) - float(row["other_bp"])) < 2e-4
    verdicts = rows(OBJECTIVE / "second_verdict.csv")
    for row in verdicts:
        qualifies = all(int(row[f"{g}_passed"]) == 13 and float(row[f"{g}_gain_share"]) >= 0.8
                        and float(row[f"{g}_stress_sd_share"]) <= 0.7 for g in ("r50", "r100"))
        assert qualifies == (row["replaces_week05"] == "True")
    check_strict(STRICT, 10, 19, "decisions.csv")
    check_strict(ELECTRONICS, 1, 72, "decision.csv")
    expected = {r["group"]: (134 if r["group"]=="ind_elec" else 81) for r in rows(STRICT/"decisions.csv")}
    check_strict(UPLIFT,10,expected,"decisions.csv")
    previous = {r["group"]:r for r in rows(STRICT/"decisions.csv")+rows(ELECTRONICS/"decision.csv")}
    for r in rows(UPLIFT/"decisions.csv"):
        base = previous[r["group"]]
        assert r["prior_rule"] == base["rule"]
        for col,increment in (("gain_bp","uplift_bp"),("saved_bp","incremental_saved_bp"),("other_bp","incremental_other_bp")):
            assert abs(float(r[col])-float(base[col])-float(r[increment]))<2e-8
    subprocess.run([sys.executable, str(FEES / "verify.py")] + (["--books"] if books else []), check=True)
    subprocess.run([sys.executable, str(FEE_PNL / "verify.py")], check=True)
    check_low_turnover_case()
    check_monthly_low_turnover()
    check_monthly_gates()
    check_friday_retry(STUDIES / "20261124_cn_friday_limit_retry", "retry")
    check_friday_retry(STUDIES / "20261124_cn_friday_ww_edge", "edge")
    check_cohorts()
    check_attribution()
    check_triggers()
    check_execution()
    check_rolling()
    if books:
        subprocess.run([sys.executable, str(MONTHLY_GATES / "monthly_gates.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(STUDIES / "20261124_cn_low_turnover_case" / "analyze.py"), "--replay", "--check"], check=True)
        subprocess.run([sys.executable, str(STUDIES / "20261124_cn_low_turnover_case" / "trade_examples.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(STUDIES / "20261124_cn_low_turnover_case" / "inventory.py"), "--replay", "--check"], check=True)
        for script in ("monthly.py","correlations.py"):
            subprocess.run([sys.executable, str(STUDIES / "20261124_cn_low_turnover_monthly" / script), "--check"], check=True)
        subprocess.run([sys.executable, str(STUDIES / "20261124_cn_friday_limit_retry" / "score.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(STUDIES / "20261124_cn_friday_ww_edge" / "score_edge.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(FEE_PNL / "score.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(RECHECK / "verify_ledgers.py")], check=True)
        subprocess.run([sys.executable, str(STRICT / "score.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(ELECTRONICS / "summarize.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(UPLIFT / "evaluate_uplift.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(TRIGGER / "score_trigger.py"), "--check"], check=True)
        subprocess.run([sys.executable, str(TRIGGER / "verify_trigger.py")], check=True)
        for script in ("attribute.py","selection.py"):
            subprocess.run([sys.executable, str(ATTRIBUTION / script), "--check"], check=True)
        subprocess.run([sys.executable, str(COHORTS / "diagnose.py"), "--check"], check=True)
    print(f"Verified {len(annual)} annual rows, {len(decisions)} picks and the registered frontier choice ({best}).")
    print(f"Verified {len(scored)} tail-objective rows and {len(verdicts)} second-round decisions.")
    status()


def main():
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    current = actions.add_parser("status", help="Print the active stock-only recommendations")
    current.add_argument("--history", action="store_true", help="Show the previous research readout")
    command = actions.add_parser("check", help="Verify links and the committed tables offline")
    command.add_argument("--local", action="store_true", help="Also require current navigation copies beside the repository")
    command.add_argument("--books", action="store_true", help="Recompute joint rankings from local 04/06/07/08/09/10/11/12/13/14/15/16/17/18 book ledgers")
    args = parser.parse_args()
    if args.action == "status":
        if args.history:
            historical_status()
        else:
            status()
    else:
        check(args.local, args.books)


if __name__ == "__main__":
    main()
