"""Step 3. Estimate the resilience weights w_k of R = w1 P + w2 S + w3 C + w4 J.

Shares lie on the simplex (P + S + C + J + rho = 1), so rho is the omitted
category and b_k is the change in the outcome from moving the whole of an
occupation's work from routine information work into dimension k. For outcomes
measured as exposure (higher = more exposed), the resilience weight is w_k = -b_k.

Hypotheses tested for each outcome:
  H1  w_k > 0 for each k (each dimension protects relative to routine work)
  H2  w_P = w_S = w_C = w_J (if true, R collapses to a multiple of 1 - rho and the
      four-way distinction carries no information)
Inference: OLS with standard errors clustered by 2018 SOC minor group.
Predictive check: repeated 10-fold cross-validation comparing the four-share
model with a single non-routine share (1 - rho).
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import LinearRegression

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
INT = ROOT / "output/intermediate"
TAB = ROOT / "output/tables"

OUTCOMES = {
    "beta_human": "Technical exposure, human raters (Eloundou et al.)",
    "beta_gpt4": "Technical exposure, GPT-4 raters (Eloundou et al.)",
    "automation": "Automation potential (Eloundou et al.)",
    "copilot_applic": "Observed AI applicability (Tomlinson et al.)",
    "copilot_applic_user": "Observed use: AI assists the worker",
    "copilot_applic_ai": "Observed use: AI performs the activity",
    "lm_aioe": "Language-modeling AIOE (Felten et al.)",
    "aei_observed": "Observed exposure, Claude usage (Massenkoff and McCrory)",
    "aei_automation_share": "Automation share of Claude usage (Anthropic Economic Index)",
    "robot_exposure": "Robot exposure (Anthropic Economic Index)",
}
DIMS = ["xP", "xS", "xC", "xJ"]  # shares of P, S, C, J (rho omitted)


def zscore(s):
    return (s - s.mean()) / s.std()


def fit(df, y, dims, controls="", weights=None, fe=False):
    rhs = " + ".join(dims) + (f" + {controls}" if controls else "") + (" + C(major)" if fe else "")
    cols = [y] + dims + [c.strip() for c in controls.split("+") if c.strip()] + ["minor", "major"]
    if weights:
        cols.append(weights)
    # the creativity share column "C" would shadow the formula function C()
    d = df.dropna(subset=cols).drop(columns=["C"], errors="ignore").copy()
    if weights:
        m = smf.wls(f"{y} ~ {rhs}", data=d, weights=d[weights])
    else:
        m = smf.ols(f"{y} ~ {rhs}", data=d)
    r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["minor"])[0]})
    return r, d


def summarize(r, dims, label, y, spec):
    eq = r.f_test(", ".join(f"{dims[0]} = {k}" for k in dims[1:]))
    row = {"outcome": y, "outcome_label": label, "spec": spec, "n": int(r.nobs),
           "r2": r.rsquared, "F_equal": float(eq.fvalue), "p_equal": float(eq.pvalue)}
    for k in dims:
        row[f"w_{k}"] = -r.params[k]
        row[f"se_{k}"] = r.bse[k]
        row[f"p_{k}"] = r.pvalues[k]
        lo, hi = r.conf_int().loc[k]
        row[f"lo_{k}"], row[f"hi_{k}"] = -hi, -lo
    return row


def cv_compare(df, y, controls=(), n_splits=10, n_repeats=50, seed=20261103):
    cols = [y] + DIMS + ["nonroutine"] + list(controls)
    d = df.dropna(subset=cols)
    yv = d[y].to_numpy()
    sets = {"single non-routine share": ["nonroutine"] + list(controls),
            "four shares": DIMS + list(controls)}
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    res = {k: [] for k in sets}
    for tr, te in rkf.split(d):
        for k, xs in sets.items():
            X = d[xs].to_numpy()
            mdl = LinearRegression().fit(X[tr], yv[tr])
            pred = mdl.predict(X[te])
            sse = ((yv[te] - pred) ** 2).sum()
            sst = ((yv[te] - yv[tr].mean()) ** 2).sum()
            res[k].append(1 - sse / sst)
    out = {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}
    diff = np.array(res["four shares"]) - np.array(res["single non-routine share"])
    out["gain"] = (float(diff.mean()), float(np.mean(diff > 0)))
    return out, len(d)


def main():
    df = pd.read_csv(INT / "occupations.csv", index_col="soc")
    cv_tab = df[["P", "S", "C", "J", "R", "P_desc", "S_desc", "C_desc", "J_desc", "R_desc", "stakes"]].corr()
    cv_tab.loc[["P", "S", "C", "J", "R"], ["P_desc", "S_desc", "C_desc", "J_desc", "R_desc", "stakes"]].round(3) \
        .to_csv(TAB / "convergent_validity.csv")
    for k in "PSCJ":
        df["x" + k] = df[k]
    for y in OUTCOMES:
        df[y] = zscore(df[y])  # outcomes in standard-deviation units
    df["aei_automation_share"] = df["aei_automation_share"]  # share of usage that is automation
    for v in ["log_wage2021", "job_zone", "telework"]:
        df[v + "_z"] = zscore(df[v])

    rows, cv = [], {}
    ctrl = "log_wage2021_z + job_zone_z"
    for y, label in OUTCOMES.items():
        specs = [("baseline", dict()),
                 ("controls", dict(controls=ctrl)),
                 ("controls + major FE", dict(controls=ctrl, fe=True)),
                 ("employment-weighted", dict(controls=ctrl, weights="emp2021")),
                 ("controls + telework", dict(controls=ctrl + " + telework_z"))]
        for spec, kw in specs:
            r, _ = fit(df, y, DIMS, **kw)
            rows.append(summarize(r, DIMS, label, y, spec))
        for suffix, spec in [("_alt", "borderline items flipped"), ("_gwa", "GWA-level coding"),
                             ("_hs", "judgment restricted to high stakes"),
                             ("_orig", "first-pass coding")]:
            d2 = df.copy()
            for k in "PSCJ":
                d2["x" + k] = d2[k + suffix]
            r, _ = fit(d2, y, DIMS, controls=ctrl)
            rows.append(summarize(r, DIMS, label, y, spec))
        cv[y], n = cv_compare(df, y, controls=("log_wage2021_z", "job_zone_z"))
        cv[y]["n"] = n

    res = pd.DataFrame(rows)
    res.to_csv(TAB / "weights_all_specs.csv", index=False)

    # Alternative operationalization: O*NET 31.0 descriptor indices (z-scores)
    drows = []
    for v in ["P_desc", "S_desc", "C_desc", "J_desc", "R_desc"]:
        df[v + "_z"] = zscore(df[v])
    for y, label in OUTCOMES.items():
        r, _ = fit(df, y, ["P_desc_z", "S_desc_z", "C_desc_z", "J_desc_z", "R_desc_z"], controls=ctrl)
        row = {"outcome": y, "n": int(r.nobs), "r2": r.rsquared}
        for k in "PSCJR":
            row[f"b_{k}"] = r.params[f"{k}_desc_z"]
            row[f"p_{k}"] = r.pvalues[f"{k}_desc_z"]
        drows.append(row)
    pd.DataFrame(drows).to_csv(TAB / "descriptor_model.csv", index=False)
    with open(TAB / "cv_results.json", "w") as f:
        json.dump(cv, f, indent=2)

    show = res[res["spec"] == "controls"]
    cols = ["outcome", "n", "r2"] + [f"w_{k}" for k in DIMS] + ["F_equal", "p_equal"]
    pd.set_option("display.width", 250)
    print(show[cols].round(3).to_string(index=False))
    print()
    for y, v in cv.items():
        print(y, {k: tuple(round(x, 3) for x in val) for k, val in v.items() if k != "n"}, "n =", v["n"])


if __name__ == "__main__":
    main()
