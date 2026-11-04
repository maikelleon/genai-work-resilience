"""Step 10. LaTeX rows for the paper's estimate tables, written from the result files
so that no number in Tables 3 and 4 is typed by hand.

Writes output/tables/tab_robustness.tex and output/tables/tab_employment.tex.
"""
import sys
import json
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
TAB = ROOT / "output/tables"

SPECS = [("controls", "Main specification"),
         ("baseline", "No controls"),
         ("controls + major FE", "Major-group fixed effects"),
         ("employment-weighted", "Employment weights"),
         ("controls + telework", "Adding teleworkability"),
         ("borderline items flipped", "Borderline codes flipped"),
         ("GWA-level coding", "GWA-level coding"),
         ("judgment restricted to high stakes", "Stakes-weighted judgment"),
         ("first-pass coding", "First-pass coding")]


def star(p):
    return "^{**}" if p < 0.01 else ("^{*}" if p < 0.05 else "")


def cell(w, p):
    return f"${w:.2f}{star(p)}$"


def robustness():
    r = pd.read_csv(TAB / "weights_all_specs.csv")
    lines = []
    for spec, label in SPECS:
        row = [label]
        for y in ["beta_human", "copilot_applic"]:
            s = r[(r["outcome"] == y) & (r["spec"] == spec)].iloc[0]
            row += [cell(s[f"w_x{k}"], s[f"p_x{k}"]) for k in "PSCJ"]
        lines.append(" & ".join(row) + r" \\")
    (TAB / "tab_robustness.tex").write_text("\n".join(lines) + "\n")


def employment():
    o = json.load(open(TAB / "oews_results.json"))

    def fmt(d, scale):
        return f"${100 * scale * d['b']:.2f}$ (${100 * scale * d['se']:.2f}$)", f"{d['p']:.3f}"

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
        post = fmt(o[key][var], scale)
        pre = fmt(o[key + ("_placebo_pre" if key != "emp_shares" else "_placebo_pre")][var], scale)
        if i == 4:
            lines.append(r"\midrule")
        lines.append(f"{label} & {post[0]} & {post[1]} & {pre[0]} & {pre[1]} \\\\")
    pe, pp = o["emp_shares"]["p_equal"], o["emp_shares_placebo_pre"]["p_equal"]
    lines.append(f"Equal weights on the four shares & & {pe:.3f} & & {pp:.3f} \\\\")
    (TAB / "tab_employment.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    robustness()
    employment()
    print((TAB / "tab_robustness.tex").read_text())
    print((TAB / "tab_employment.tex").read_text())
