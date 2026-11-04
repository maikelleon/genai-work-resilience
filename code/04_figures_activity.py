"""Step 4. Measured exposure by occupational group (replaces the schematic figure),
forest plot of the estimated resilience weights, activity-level AI usage by
dimension, and cross-source validation of the composite index.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
import statsmodels.formula.api as smf

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
INT, TAB, FIG = ROOT / "output/intermediate", ROOT / "output/tables", ROOT / "output/figures"

# One style for every figure: Computer Modern (matches the LaTeX text), text width
TEXTWIDTH_IN = 372.0 / 72.27
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#0b0b0b", "pdf.fonttype": 42,
    "axes.unicode_minus": False, "savefig.dpi": 300,
})
GRID = "#e4e3df"
DIM_COLOR = {"P": "#2a78d6", "S": "#eb6834", "C": "#1baf7a", "J": "#eda100", "R": "#8a8984"}
DIM_NAME = {"P": "Physical embodiment", "S": "Social and emotional context",
            "C": "Novel creativity", "J": "High-stakes judgment", "R": "Routine information work"}
MEASURES = [("beta_human", "Technical exposure (Eloundou et al.)", "#6250d6", "o"),
            ("automation", "Automation potential (Eloundou et al.)", "#008300", "s"),
            ("copilot_applic", "Copilot applicability (Tomlinson et al.)", "#e87ba4", "D")]


def weighted_pct(x, w):
    """Employment-weighted percentile rank (0-100), midpoint convention."""
    order = np.argsort(x.to_numpy())
    xs, ws = x.to_numpy()[order], w.to_numpy()[order]
    cum = np.cumsum(ws)
    below = cum - ws
    # ties share the same percentile
    s = pd.Series(xs)
    first = s.groupby(s).transform(lambda v: v.index.min()).to_numpy()
    last = s.groupby(s).transform(lambda v: v.index.max()).to_numpy()
    pct_sorted = 100 * (below[first] + (cum[last] - below[first]) / 2) / ws.sum()
    out = np.empty_like(pct_sorted)
    out[order] = pct_sorted
    return pd.Series(out, index=x.index)


def style_axis(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def figure_exposure(df, rng):
    d = df.dropna(subset=["emp2021"] + [m for m, *_ in MEASURES]).copy()
    for m, *_ in MEASURES:
        d[m + "_pct"] = weighted_pct(d[m], d["emp2021"])
    rows = []
    for g, sub in d.groupby("major_name"):
        w = sub["emp2021"].to_numpy()
        rec = {"group": g, "n_occ": len(sub), "emp_m": w.sum() / 1e6}
        for m, *_ in MEASURES:
            v = sub[m + "_pct"].to_numpy()
            est = np.average(v, weights=w)
            idx = rng.integers(0, len(sub), size=(2000, len(sub)))
            boots = (v[idx] * w[idx]).sum(1) / w[idx].sum(1)
            rec[m], rec[m + "_lo"], rec[m + "_hi"] = est, *np.percentile(boots, [2.5, 97.5])
        rows.append(rec)
    g = pd.DataFrame(rows).sort_values("beta_human").reset_index(drop=True)
    g.to_csv(TAB / "exposure_by_major_group.csv", index=False)

    short = {"Arts, design, entertainment, sports, and media": "Arts, design, entertainment, and media",
             "Building and grounds cleaning and maintenance": "Building and grounds maintenance",
             "Installation, maintenance, and repair": "Installation, maintenance, and repair",
             "Business and financial operations": "Business and financial operations",
             "Educational instruction and library": "Education and library"}
    legend_label = {"beta_human": "Technical exposure", "automation": "Automation potential",
                    "copilot_applic": "Copilot applicability"}
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 4.7))
    offs = [0.24, 0.0, -0.24]
    for (m, label, col, mk), off in zip(MEASURES, offs):
        y = np.arange(len(g)) + off
        ax.hlines(y, g[m + "_lo"], g[m + "_hi"], color=col, linewidth=0.9)
        ax.plot(g[m], y, mk, color=col, markersize=4.2, markeredgecolor="white",
                markeredgewidth=0.5, label=legend_label[m], linestyle="none")
    ax.axvline(50, color="#52514e", linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_yticks(np.arange(len(g)))
    ax.set_yticklabels([f"{short.get(r.group, r.group)} ({r.emp_m:.1f}M)" for r in g.itertuples()])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(g) - 0.4)
    ax.set_xlabel("Employment-weighted percentile")
    style_axis(ax)
    fig.legend(loc="upper center", ncol=3, frameon=False, handletextpad=0.3,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(FIG / "fig_exposure_by_group.pdf")
    fig.savefig(FIG / "fig_exposure_by_group.png", dpi=200)
    plt.close(fig)

    occ_rho = d[[m for m, *_ in MEASURES]].corr("spearman")
    grp = g[[m for m, *_ in MEASURES]]
    grp_rho = grp.corr("spearman")
    # Kendall's W across the three measures (ranks of 22 groups)
    ranks = grp.rank().to_numpy()
    k, n = ranks.shape[1], ranks.shape[0]
    rs = ranks.sum(1)
    W = 12 * ((rs - rs.mean()) ** 2).sum() / (k ** 2 * (n ** 3 - n))
    return g, occ_rho, grp_rho, W, len(d)


def figure_weights():
    res = pd.read_csv(TAB / "weights_all_specs.csv")
    res = res[res["spec"] == "controls"].set_index("outcome")
    order = ["beta_human", "beta_gpt4", "lm_aioe", "automation", "copilot_applic",
             "copilot_applic_user", "copilot_applic_ai", "aei_observed"]
    labels = {"beta_human": "Technical exposure, human raters",
              "beta_gpt4": "Technical exposure, GPT-4 raters",
              "lm_aioe": "Language-modeling AIOE",
              "automation": "Automation potential",
              "copilot_applic": "Copilot applicability, overall",
              "copilot_applic_user": "Copilot applicability, AI assists",
              "copilot_applic_ai": "Copilot applicability, AI performs",
              "aei_observed": "Observed exposure, Claude"}
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN, 3.2), sharey=True, sharex=True)
    y = np.arange(len(order))[::-1]
    # common axis wide enough for every interval (no clipping)
    lo_all = min(res.loc[order, f"lo_x{k}"].min() for k in "PSCJ")
    hi_all = max(res.loc[order, f"hi_x{k}"].max() for k in "PSCJ")
    xlim = (min(-1.0, np.floor(lo_all * 5) / 5 - 0.1), max(4.4, np.ceil(hi_all * 5) / 5 + 0.1))
    for ax, k in zip(axes, "PSCJ"):
        est = res.loc[order, f"w_x{k}"].to_numpy()
        lo = res.loc[order, f"lo_x{k}"].to_numpy()
        hi = res.loc[order, f"hi_x{k}"].to_numpy()
        ax.axvline(0, color="#52514e", linewidth=0.6)
        ax.hlines(y, lo, hi, color=DIM_COLOR[k], linewidth=1.0)
        ax.plot(est, y, "o", color=DIM_COLOR[k], markersize=4.2, markeredgecolor="white",
                markeredgewidth=0.5)
        ax.set_title(DIM_NAME[k].replace(" and ", " and\n") if k == "S" else DIM_NAME[k].replace(" ", "\n", 1),
                     pad=4)
        style_axis(ax)
        ax.set_xlim(*xlim)
        ax.set_xticks([0, 1, 2, 3, 4])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([labels[o] for o in order])
    fig.supxlabel("Resilience weight $w_k$ (outcome SD per unit time share moved from routine work)",
                  fontsize=8, y=0.015)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
    fig.subplots_adjust(bottom=0.16)
    fig.savefig(FIG / "fig_weights.pdf")
    fig.savefig(FIG / "fig_weights.png", dpi=200)
    plt.close(fig)


def activity_usage(df):
    coding = pd.read_csv(INT / "iwa_coding_final.csv").set_index("IWA")  # adjudicated primary coding
    iwa = pd.read_csv(ROOT / "data_raw/msft/iwa_metrics.csv").set_index("IWA")
    w = pd.read_csv(ROOT / "data_raw/msft/soc_iwa_weights.csv").set_index("SOC Code")
    w = w.div(w.sum(1), axis=0)
    emp = df["emp2021"].reindex(w.index).fillna(0)
    work_share = (w.mul(emp, axis=0).sum(0) / emp.sum()).rename("work_share")
    t = iwa.join(work_share).join(coding[["code"]])
    agg = t.groupby("code").agg(work_share=("work_share", "sum"),
                                conv_user=("share_user", "sum"),
                                conv_ai=("share_ai", "sum"))
    for side in ["user", "ai"]:
        def comp(g, side=side):
            g = g[g[f"completion_{side}"].notna() & (g[f"share_{side}"] > 0)]
            return np.average(g[f"completion_{side}"], weights=g[f"share_{side}"]) if len(g) else np.nan
        agg[f"completion_{side}"] = t.groupby("code").apply(comp, include_groups=False)
        agg[f"ratio_{side}"] = agg[f"conv_{side}"] / agg["work_share"]
    agg = agg.reindex(["P", "S", "C", "J", "R"])
    # One activity dominates the social category on the AI-action side: in a conversation the
    # assistant itself answers the user's question, which the source classification often
    # labels as responding to inquiries. Report the social ratio without it as well.
    single = "4.A.4.a.8.I03"  # Respond to customer problems or inquiries
    for side in ["user", "ai"]:
        conv_s = t.loc[(t["code"] == "S") & (t.index != single), f"share_{side}"].sum()
        work_s = t.loc[(t["code"] == "S") & (t.index != single), "work_share"].sum()
        agg.loc["S", f"ratio_{side}_without_inquiries"] = conv_s / work_s
        agg.loc["S", f"conv_{side}_inquiries_item"] = t.loc[single, f"share_{side}"]
    agg.loc["S", "work_share_inquiries_item"] = t.loc[single, "work_share"]
    agg.to_csv(TAB / "activity_usage_by_dimension.csv")

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.7))
    x = np.arange(5)
    bw = 0.36
    for i, (side, lab, hatch) in enumerate([("user", "AI assists the worker (user goal)", None),
                                            ("ai", "AI performs the activity (AI action)", "////")]):
        vals = agg[f"ratio_{side}"].to_numpy()
        bars = ax.bar(x + (i - 0.5) * (bw + 0.02), vals, width=bw,
                      color=[DIM_COLOR[k] for k in agg.index], alpha=1.0 if i == 0 else 0.55,
                      edgecolor="white", linewidth=0.6, hatch=hatch, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=6.8, color="#0b0b0b")
        # social category without the single activity "Respond to customer problems or inquiries"
        b = bars[1]
        v_ex = agg.loc["S", f"ratio_{side}_without_inquiries"]
        ax.hlines(v_ex, b.get_x() - 0.03, b.get_x() + b.get_width() + 0.03, color="#0b0b0b",
                  linewidth=1.3)
    ax.axhline(1, color="#52514e", linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels([DIM_NAME[k].replace(" and ", " and\n").replace("Physical ", "Physical\n")
                        .replace("Novel ", "Novel\n").replace("High-stakes ", "High-stakes\n")
                        .replace("Routine ", "Routine\n") for k in agg.index])
    ax.set_ylabel("Share of AI conversations\nrelative to share of work time")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(agg[["ratio_user", "ratio_ai"]].max()) * 1.18)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(facecolor="#8a8984", edgecolor="white", label="AI assists the worker"),
                        Patch(facecolor="#8a8984", alpha=0.55, hatch="////", edgecolor="white",
                              label="AI performs the activity"),
                        Line2D([0], [0], color="#0b0b0b", linewidth=1.3,
                               label="Social, without responding to inquiries")],
               loc="upper center", ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_activity_usage.pdf")
    fig.savefig(FIG / "fig_activity_usage.png", dpi=200)
    plt.close(fig)
    return agg


def cross_source_validation(df):
    """Weights fitted on ex ante technical exposure (2023 task ratings) predict
    observed AI use measured independently from 2024 Copilot conversations?"""
    d = df.dropna(subset=["beta_human", "copilot_applic", "automation", "log_wage2021",
                          "job_zone"]).copy()
    for k in "PSCJ":
        d["x" + k] = d[k]
    d = d.drop(columns=["C"])
    r = smf.ols("beta_human ~ xP + xS + xC + xJ", data=d).fit()
    w = {k: -r.params["x" + k] for k in "PSCJ"}
    d["R_index"] = sum(w[k] * d["x" + k] for k in "PSCJ")
    out = {"weights_from_beta": w}
    for target in ["copilot_applic", "copilot_applic_ai", "copilot_applic_user"]:
        out[target] = {
            "rho_R_index": spearmanr(d["R_index"], d[target])[0],
            "rho_nonroutine": spearmanr(d["nonroutine"], d[target])[0],
            "rho_P_only": spearmanr(d["P"], d[target])[0]}
    # residual check: does the index add information beyond the single share?
    d["copilot_z"] = (d["copilot_applic"] - d["copilot_applic"].mean()) / d["copilot_applic"].std()
    m = smf.ols("copilot_z ~ R_index + nonroutine", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["minor"])[0]})
    out["copilot_on_index_and_nonroutine"] = {
        "b_index": m.params["R_index"], "p_index": m.pvalues["R_index"],
        "b_nonroutine": m.params["nonroutine"], "p_nonroutine": m.pvalues["nonroutine"],
        "n": int(m.nobs)}
    return out


def main():
    df = pd.read_csv(INT / "occupations.csv", index_col="soc")
    rng = np.random.default_rng(20261103)
    g, occ_rho, grp_rho, W, n = figure_exposure(df, rng)
    figure_weights()
    agg = activity_usage(df)
    val = cross_source_validation(df)
    summary = {"exposure_fig_n_occupations": n,
               "spearman_occupation_level": occ_rho.round(3).to_dict(),
               "spearman_group_level": grp_rho.round(3).to_dict(),
               "kendall_W_groups": round(float(W), 3),
               "activity_usage": {c: {k: v for k, v in agg[c].round(4).items() if pd.notna(v)}
                                  for c in agg.columns},
               "cross_source_validation": val}
    with open(TAB / "figures_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    pd.set_option("display.width", 220)
    print(g[["group", "n_occ", "emp_m", "beta_human", "automation", "copilot_applic"]].round(1).to_string(index=False))
    print(occ_rho.round(3)); print(grp_rho.round(3)); print("Kendall W", round(W, 3))
    print(agg.round(3).to_string())
    print(json.dumps(val, indent=1, default=float))


if __name__ == "__main__":
    main()
