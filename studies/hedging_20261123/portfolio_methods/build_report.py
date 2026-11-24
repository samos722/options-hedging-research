"""Build the Chinese research note and its machine-readable decision table."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PARTS = ["h1617", "early", "late", "h1315"]
GROUPS = {
    "r100": ("随机 100 只", "final"), "r50": ("随机 50 只", "N5"),
    "div": ("六行业各 10 只", "split"), "ind_elec": ("电子信息 50 只", "split"),
    "ind_equip": ("装备制造 50 只", "split"), "ind_mat": ("材料化工 50 只", "split"),
    "ind_cons": ("消费 50 只", "split"), "ind_other": ("其他行业 50 只", "split"),
    "small": ("低成交额 100 只", "split"), "large": ("高成交额 100 只", "N7"),
    "lowvol": ("低波动 100 只", "split"), "highvol": ("高波动 100 只", "split"),
}
RULES = {"final": "波动分档＋组合检查", "N5": "全体每五日", "N7": "全体每七日", "split": "半数每五日", "daily": "每日"}


def read(name):
    return pd.read_csv(HERE / name)


def load_results():
    anniv = pd.concat([
        read("anniversary_summary.csv").assign(rule="split"),
        read("random50_anniversary.csv").assign(rule="N5"),
        read("sector_anniversary.csv"), read("anniversary_styles_summary.csv"),
    ], ignore_index=True)
    extra = sorted(HERE.glob("random100_new_*.csv"))
    if extra:
        new = pd.concat([pd.read_csv(f) for f in extra], ignore_index=True).assign(group="r100", rule="final")
        if set(new.query("scope=='full'").part) == set(PARTS):
            anniv = pd.concat([anniv, new], ignore_index=True)
    hist = read("period_metrics.csv").rename(columns={
        "mean": "mean_V", "mean_x":"mean_Vx", "es":"ES", "es_x":"ESx",
        "trades": "mean_Tr", "pass_sample": "point_pass"})
    hist = hist.merge(read("original_costs.csv")[["group", "rule", "part", "mean_cost_saved"]],
                      on=["group", "rule", "part"], how="left")
    split = pd.concat([read("split_phases.csv"), read("sector_summary.csv")], ignore_index=True)
    hist = pd.concat([hist, split[split.k == 0].assign(rule="split")], ignore_index=True)
    return hist, anniv


def records(hist, anniv):
    decisions, performance = [], []
    for group, (name, rule) in GROUPS.items():
        old = hist[(hist.group == group) & (hist.rule == rule)]
        new = anniv[(anniv.group == group) & (anniv.rule == rule)]
        sample = (old if new.empty else new).query("scope == 'full'").set_index("part").loc[PARTS]
        old_prob = old.L12_incl.min()
        new_prob = new.L12_incl.min() if not new.empty else np.nan
        passed = new.point_pass.all() and new_prob >= .90 if not new.empty else None
        selected = "每日" if passed == False else RULES[rule]
        status = "待周年日核验" if passed is None else ("进入执行复验" if passed else "保留每日")
        age = "个股交易日" if new.empty else "周年日"
        decisions.append(dict(group=group, category=name, examined_rule=RULES[rule], selected=selected,
                              status=status, old_L12=old_prob, anniversary_L12=new_prob,
                              anniversary_joint=new.L12_joint.min() if not new.empty else np.nan,
                              metrics_convention=age))
        for part, row in sample.iterrows():
            performance.append(dict(group=group, category=name, selected=selected, examined_rule=RULES[rule],
                convention=age, part=part, mean_net_bp=row.mean_V, tail_es_bp=row.ES,
                mean_without_events=row.mean_Vx, es_without_events=row.ESx,
                cost_saved_bp=row.mean_cost_saved, trades_per_name_year=row.mean_Tr, sd=row.sd))
    return pd.DataFrame(decisions), pd.DataFrame(performance)


def compare_scenarios(selected):
    same = read("dual_objectives.csv")
    later = read("lagged_dual_objectives.csv")
    merged = same.merge(later, on=["group", "rule"], suffixes=("_same", "_later"),
                        validate="one_to_one")
    rows = []
    for row in selected.itertuples():
        pair = merged[merged.group == row.group]
        cross = pair[pair.ranking_eligible_same & pair.ranking_eligible_later &
                     pair.legacy_gate_full & pair.legacy_gate_trim]
        shared = cross[cross.rule != "daily"].rule.tolist() or ["daily"]
        ranks = {}
        for clock in ["same", "later"]:
            for objective in ["cost", "net"]:
                chosen = pair[pair[f"{objective}_rank_{clock}"] == 1]
                ranks[f"{clock}_{objective}_first"] = RULES[chosen.rule.item()]
        rows.append(dict(group=row.group, category=row.category, **ranks,
                         shared_candidate="、".join(RULES[r] for r in shared),
                         scoped_candidates=len(pair), reference_rule_page_2=row.examined_rule,
                         original_reference_L12=row.old_L12,
                         anniversary_reference_L12=row.anniversary_L12,
                         beta_pilot=("待锁名单前瞻验证" if row.group == "small" else
                                     "未达同收盘门槛" if row.group == "ind_equip" else "")))
    return pd.DataFrame(rows)


def tex_rows(frame, perf):
    result, metrics = [], []
    for n, r in enumerate(frame.itertuples(), start=1):
        def either(cost, net):
            return cost if cost == net else f"{cost}／{net}"
        first = either(r.same_cost_first, r.same_net_first)
        later = either(r.later_cost_first, r.later_net_first)
        color = "rust" if r.shared_candidate == "每日" else "teal"
        result.append(f"{n:02} & {r.category} & {first} & {later} & "
                      + rf"\textcolor{{{color}}}{{{r.shared_candidate}}}" + r" \\")
        x = perf[perf.group == r.group].set_index("part").loc[PARTS]
        means = " & ".join(f"{v:+.1f}" for v in x.mean_net_bp)
        es = " / ".join(f"{v:+.1f}" for v in x.loc[["late","h1315"],"tail_es_bp"])
        cost = f"{x.cost_saved_bp.min():.1f}–{x.cost_saved_bp.max():.1f}"
        trades = f"{x.trades_per_name_year.min():.0f}–{x.trades_per_name_year.max():.0f}"
        label = {"全体每五日":"全五","半数每五日":"半五","全体每七日":"全七","波动分档＋组合检查":"分档"}[r.reference_rule_page_2]
        metrics.append(f"{n:02} & {r.category} · {label} & {means} & {es} & {cost} & {trades} "+r"\\")
    return "\n".join(result), "\n".join(metrics)


def figure(data, output):
    fonts = ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
    for family in fonts:
        try:
            findfont(FontProperties(family=family), fallback_to_default=False)
            break
        except ValueError:
            continue
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42})
    colors = ["#426399", "#41857b", "#c68537", "#9d4250"]
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.6), sharex=True, sharey=True)
    groups = ["r50", "ind_elec", "ind_equip", "small"]
    for ax, group in zip(axes.flat, groups):
        x = data[data.group == group].set_index("part").loc[PARTS]
        ax.axhline(0, color="#798694", lw=.6)
        ax.grid(axis="both", color="#e7ebef", lw=.6)
        ax.scatter([0],[0],marker="+",s=80,color="#132f42",zorder=3)
        for j, (part,label,marker) in enumerate(zip(PARTS,["2016–17","2018–20","2021 起","2013–15"],["o","s","^","D"])):
            ax.scatter(x.loc[part,"sd"],x.loc[part,"mean_net_bp"],s=48,marker=marker,
                       color=colors[j],label=label,edgecolors="white",linewidths=.5,zorder=4)
        ax.set_title(GROUPS[group][0]+" · "+RULES[GROUPS[group][1]],fontsize=10, loc="left", color="#17374a")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlim(left=-2); ax.set_ylim(bottom=-3)
    for ax in axes[:,0]: ax.set_ylabel("平均净损益差（bp）",fontsize=9)
    for ax in axes[-1,:]: ax.set_xlabel("账与账之间的标准差（bp）",fontsize=9)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.1,right=.98,top=.93,bottom=.18,hspace=.36,wspace=.16)
    fig.savefig(output)
    plt.close(fig)


def main():
    hist, anniv = load_results()
    selected, perf = records(hist, anniv)
    selected = compare_scenarios(selected)
    selected.to_csv(HERE/"research_decisions.csv",index=False)
    perf.to_csv(HERE/"decision_metrics.csv",index=False)
    table, metrics = tex_rows(selected, perf)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        figure(perf, folder/"dispersion.pdf")
        template = (HERE/"hedging_report.tex").read_text()
        (folder/"hedging_report.tex").write_text(template.replace(r"\input{choices.tex}", table).replace(r"\input{results.tex}", metrics))
        result = subprocess.run(["xelatex","-halt-on-error","-interaction=nonstopmode","hedging_report.tex"],
                                cwd=folder,stdout=subprocess.PIPE, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-3200:])
        shutil.copy(folder/"hedging_report.pdf", HERE/"hedging_report.pdf")


if __name__ == "__main__":
    main()
