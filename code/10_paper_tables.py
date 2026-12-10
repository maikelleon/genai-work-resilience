"""Step 10. LaTeX rows for every estimate table in the paper, written from the result files
so that no number in a table is typed by hand.

Writes output/tables/table_rows.tex, which the manuscript reads with \\input{tables/table_rows},
and, for continuity with the first submission, output/tables/tab_robustness.tex and
output/tables/tab_employment.tex.
"""
import sys
import json
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
TAB, INT, RAW = ROOT / "output/tables", ROOT / "output/intermediate", ROOT / "data_raw"

SPECS = [("controls", "Main specification"),
         ("baseline", "No controls"),
         ("controls + major FE", "Major-group fixed effects"),
         ("employment-weighted", "Employment weights"),
         ("controls + telework", "Adding teleworkability"),
         ("borderline items flipped", "Borderline codes flipped"),
         ("GWA-level coding", "GWA-level coding"),
         ("judgment restricted to high stakes", "Stakes-weighted judgment"),
         ("first-pass coding", "First-pass coding")]
LABELS = {"beta_human": "Technical exposure, human raters",
          "beta_gpt4": "Technical exposure, GPT-4 raters",
          "automation": "Automation potential",
          "lm_aioe": "Language-modeling AIOE",
          "copilot_applic": "Copilot applicability, overall",
          "copilot_applic_user": "Copilot applicability, AI assists",
          "copilot_applic_ai": "Copilot applicability, AI performs",
          "aei_observed": "Observed exposure, Claude",
          "aei_automation_share": "Automation share, Claude",
          "robot_exposure": "Robot exposure"}
MACRO = {"beta_human": "BetaHuman", "beta_gpt4": "BetaGptFour", "automation": "Automation",
         "lm_aioe": "LmAioe", "copilot_applic": "CopilotApplic", "copilot_applic_user": "CopilotApplicUser",
         "copilot_applic_ai": "CopilotApplicAi", "aei_observed": "AeiObserved",
         "aei_automation_share": "AeiAutomationShare", "robot_exposure": "RobotExposure"}
DIMNAMES = {"P": "Physical embodiment (P)", "J": "High-stakes judgment (J)",
            "S": "Social and emotional context (S)", "C": "Novel creativity (C)",
            "R": "Routine information work (R)"}


def star(p):
    return "^{**}" if p < 0.01 else ("^{*}" if p < 0.05 else "")


def num(x, d=2):
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def cell(w, p):
    return f"${num(w)}{star(p)}$"


def pval(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def robustness_rows():
    r = pd.read_csv(TAB / "weights_all_specs.csv")
    lines = []
    for spec, label in SPECS:
        row = [label]
        for y in ["beta_human", "copilot_applic"]:
            s = r[(r["outcome"] == y) & (r["spec"] == spec)].iloc[0]
            row += [cell(s[f"w_x{k}"] / 10, s[f"p_x{k}"]) for k in "PSCJ"]
        lines.append(" & ".join(row) + r" \\")
    return lines


def employment_rows():
    o = json.load(open(TAB / "oews_results.json"))

    def fmt(d, scale):
        return f"${num(100 * scale * d['b'])}$ (${num(100 * scale * d['se'])}$)", f"{d['p']:.3f}"

    rows = [("Observed exposure, Claude", "emp_aei_observed_z", "aei_observed_z", 1),
            ("Copilot applicability", "emp_copilot_applic_z", "copilot_applic_z", 1),
            ("Technical exposure", "emp_beta_human_z", "beta_human_z", 1),
            ("Composite index", "emp_R_index", "R_index_z", 1),
            ("Physical embodiment share", "emp_shares", "xP", 0.1),
            ("Social and emotional context share", "emp_shares", "xS", 0.1),
            ("Novel creativity share", "emp_shares", "xC", 0.1),
            ("High-stakes judgment share", "emp_shares", "xJ", 0.1)]
    lines = []
    for i, (label, key, var, scale) in enumerate(rows):
        post, pre = fmt(o[key][var], scale), fmt(o[key + "_placebo_pre"][var], scale)
        if i == 4:
            lines.append(r"\midrule")
        lines.append(f"{label} & {post[0]} & {post[1]} & {pre[0]} & {pre[1]} \\\\")
    pe, pp = o["emp_shares"]["p_equal"], o["emp_shares_placebo_pre"]["p_equal"]
    lines.append(f"Equal weights on the four shares & & {pe:.3f} & & {pp:.3f} \\\\")
    return lines


def full_results_rows(rv):
    lines = []
    for y, label in LABELS.items():
        m = rv["main"][y]
        ws = " & ".join(f"${num(m['x' + k]['w'])}{star(m['x' + k]['p_holm'])}$" for k in "PSCJ")
        lines.append(f"{label} & {m['n']} & {m['clusters']} & ${m['r2']:.2f}$ & {ws} & {pval(m['p_equal'])} \\\\")
        ci = " & ".join("{\\scriptsize [$" + num(m['x' + k]['lo']) + "$, $" + num(m['x' + k]['hi']) + "$]}"
                        for k in "PSCJ")
        lines.append(f"& & & & {ci} & \\\\[1pt]")
    return lines


def contrast_rows(rv):
    by = {}
    for c in rv["contrasts"]:
        by.setdefault(c["outcome"], []).append(c)
    lines = []
    for y, label in LABELS.items():
        a, b = by[y]
        lines.append(f"{label} & {a['a']} $-$ {a['b']} & ${num(a['diff'])}$ & [${num(a['lo'])}$, ${num(a['hi'])}$] & "
                     f"{pval(a['p_holm'])} & ${num(b['diff'])}$ & [${num(b['lo'])}$, ${num(b['hi'])}$] & "
                     f"{pval(b['p_holm'])} \\\\")
    return lines


def cv_rows(rv):
    lines = []
    for y, label in LABELS.items():
        c = rv["cv"][y]
        lines.append(f"{label} & {c['n']} & {c['groups']} & ${num(c['random_gain'])}$ & "
                     f"${num(c['grouped_r2_single'])}$ & ${num(c['grouped_r2_four'])}$ & "
                     f"${num(c['grouped_gain'])}$ & [${num(c['boot_lo'])}$, ${num(c['boot_hi'])}$] & "
                     f"{round(100 * c['boot_positive'])} \\\\")
    return lines


def propagation_rows(rv):
    lines = []
    for y, label in LABELS.items():
        m, p = rv["main"][y], rv["propagation"]["outcomes"][y]
        lines.append(f"{label} & ${num(m['xS']['w'])}$ & [${num(p['S_range'][0])}$, ${num(p['S_range'][1])}$] & "
                     f"${num(p['S_all'])}$ & ${num(m['xJ']['w'])}$ & [${num(p['J_range'][0])}$, "
                     f"${num(p['J_range'][1])}$] & ${num(p['J_all'])}$ & {round(100 * p['S_gt_J'])} \\\\")
    return lines


def confusion_rows():
    a = pd.read_csv(TAB / "validation_confusion_coder_a.csv", index_col=0)
    b = pd.read_csv(TAB / "validation_confusion_coder_b.csv", index_col=0)
    lines = []
    for k in "PJSCR":
        vals = list(a.loc[f"primary {k}"].astype(int)) + list(b.loc[f"primary {k}"].astype(int))
        lines.append(f"{DIMNAMES[k]} & " + " & ".join(str(v) for v in vals) + r" \\")
    return lines


def disputed_rows():
    d = pd.read_csv(TAB / "validation_disagreements.csv")
    occ = pd.read_csv(INT / "occupations.csv", index_col="soc")
    w = pd.read_csv(RAW / "msft/soc_iwa_weights.csv").set_index("SOC Code")
    w = w.div(w.sum(axis=1), axis=0).reindex(occ.index).dropna(how="all").fillna(0.0)
    emp = occ.loc[w.index, "emp2021"]
    share = w.mul(emp, axis=0).sum() / emp.sum() * 100
    d["share"] = d["IWA"].map(share)
    d["order"] = d["code"].map({"R": 0, "S": 1, "P": 2, "J": 3, "C": 4})
    d = d.sort_values(["order", "share"], ascending=[True, False])
    return [f"{t.rstrip('.')} & {c} & {a} & {b} & {m} & {s:.2f} \\\\"
            for t, c, a, b, m, s in d[["title", "code", "coder_a", "coder_b", "majority", "share"]].itertuples(index=False)]


def timing_rows():
    t = json.load(open(TAB / "oews_results.json"))["timing"]
    ms = ["aei_observed_z", "copilot_applic_z", "beta_human_z", "R_index_z"]

    def f(d):
        return f"${num(100 * d['b'])}$ (${num(100 * d['se'])}$)"

    def row(label, key, sub=None):
        return label + " & " + " & ".join(f(t[m][key] if sub is None else t[m][key][sub]) for m in ms) + r" \\"

    def diff(key):
        return "Difference, $p$-value & " + " & ".join(
            f"${num(100 * t[m][key]['diff']['b'])}$, {t[m][key]['diff']['p']:.3f}" for m in ms) + r" \\"
    return [r"\multicolumn{5}{@{}l}{\textit{A. From the event study to the long difference, May 2022 to May 2025}} \\",
            row("Event-study sample, no controls (2025 coefficient)", "event_sample_nocontrols"),
            row("Long-difference sample, no controls", "long_sample_nocontrols"),
            row("Adding wage, Job Zone, and teleworkability", "long_sample_controls"),
            row("Adding the May 2019 to May 2022 change", "long_sample_full"),
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{B. Pooled slopes, three-year changes}} \\",
            row("Slope, May 2019 to May 2022", "pooled", "pre"),
            row("Slope, May 2022 to May 2025", "pooled", "post"),
            diff("pooled"),
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{C. Annual slopes, pre-period after the 2021 methods change}} \\",
            row("Slope, May 2021 to May 2022", "annual", "pre"),
            row("Slope, May 2022 to May 2025, per year", "annual", "post"),
            diff("annual"),
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{D. Crosswalk}} \\",
            row("Single-code units only, specification of panel A, last row", "single_code_full")]


def cps_rows():
    d = json.load(open(TAB / "cps_entry_results.json"))["decomposition"]
    lines = []
    for key, label in [("young", "Share aged 20 to 24 (percentage points)"),
                       ("n_young", "Employment aged 20 to 24 (log points)"),
                       ("n_older", "Employment aged 25 and over (log points)"),
                       ("n_total", "Total employment (log points)")]:
        cells = [d[v][key][c] for v in ["aei_observed_z", "beta_human_z"] for c in ["2020-22", "none", "2021-22"]]
        lines.append(label + " & " + " & ".join(f"${num(100 * x['b'])}{star(x['p'])}$" for x in cells) + r" \\")
        lines.append("& " + " & ".join("{\\scriptsize ($" + num(100 * x['se']) + "$)}" for x in cells) + r" \\[1pt]")
    return lines


def counts(rv):
    occ = pd.read_csv(INT / "occupations.csv", index_col="soc")
    lines = []
    for y, mac in MACRO.items():
        m = rv["main"][y]
        lines.append(f"\\def\\N{mac}{{{int(occ[y].notna().sum())}}}\\def\\M{mac}{{{m['n']}}}\\def\\K{mac}{{{m['clusters']}}}")
    return lines


def block(name, lines):
    return [f"\\def\\{name}{{%"] + lines + ["}"]


def main():
    rv = json.load(open(TAB / "revision_results.json"))
    out = ["%% Generated by code/10_paper_tables.py from the result files; do not edit by hand."]
    out += block("rowsRobustness", robustness_rows())
    out += block("rowsEmployment", employment_rows())
    out += block("rowsFullResults", full_results_rows(rv))
    out += block("rowsContrasts", contrast_rows(rv))
    out += block("rowsCrossValidation", cv_rows(rv))
    out += block("rowsPropagation", propagation_rows(rv))
    out += block("rowsConfusion", confusion_rows())
    out += block("rowsDisputed", disputed_rows())
    out += block("rowsOEWSTiming", timing_rows())
    out += block("rowsCPS", cps_rows())
    out += ["%% Occupations with data, occupations in the main model, and clusters, by outcome"] + counts(rv)
    (TAB / "table_rows.tex").write_text("\n".join(out) + "\n")
    (TAB / "tab_robustness.tex").write_text("\n".join(robustness_rows()) + "\n")
    (TAB / "tab_employment.tex").write_text("\n".join(employment_rows()) + "\n")
    print("wrote", TAB / "table_rows.tex")


if __name__ == "__main__":
    main()
