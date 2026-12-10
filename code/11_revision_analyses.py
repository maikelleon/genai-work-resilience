"""Step 11. Inference and robustness analyses added in the first revision.

Writes output/tables/revision_results.json with:
  main          weights per 10 percentage points for all ten outcomes (main specification),
                95% clustered intervals, raw p-values, and Holm-adjusted p-values across the
                40 tests of whether each weight differs from zero (the 32 tests on the eight
                language-model outcomes assess H1)
  contrasts     leading minus second dimension and social context minus judgment, with
                Holm adjustment across the 20 contrasts
  propagation   the coders' reading of analytical and managerial activities propagated to
                the 29 candidate activities outside the validation sample
  cv            random and grouped (SOC minor group) ten-fold cross-validation, 50 repetitions,
                and a cluster bootstrap of the grouped design (1,000 samples)
  common_sample weights on the eight language-model outcomes estimated on one common sample
  robot_physical robot exposure of physical work (index divided by the physical task share)
  coverage      coverage of the Claude automation share
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
INT, TAB, RAW = ROOT / "output/intermediate", ROOT / "output/tables", ROOT / "data_raw"
VAL = ROOT / "output/validation"
SEED = 20261103

OUTCOMES = ["beta_human", "beta_gpt4", "automation", "lm_aioe", "copilot_applic",
            "copilot_applic_user", "copilot_applic_ai", "aei_observed",
            "aei_automation_share", "robot_exposure"]
LM_OUTCOMES = OUTCOMES[:8]
DIMS = ["xP", "xS", "xC", "xJ"]
CTRL = ["log_wage2021_z", "job_zone_z"]
VERBS = {"analyze", "evaluate", "determine", "investigate", "advise", "manage", "direct",
         "resolve", "assess", "examine"}
# Two activities that match a verb are not analytical or managerial determinations: their
# objects are computer troubleshooting and educational or vocational counseling.
EXCLUDE = {"Resolve computer problems.", "Advise others on educational or vocational matters."}


def zscore(s):
    return (s - s.mean()) / s.std()


def load():
    df = pd.read_csv(INT / "occupations.csv", index_col="soc")
    for k in "PSCJ":
        df["x" + k] = df[k]
    for y in OUTCOMES:
        df[y] = zscore(df[y])
    for v in ["log_wage2021", "job_zone"]:
        df[v + "_z"] = zscore(df[v])
    return df


def fit(d, y, dims=DIMS, ctrl=CTRL):
    dd = d.dropna(subset=[y] + dims + ctrl + ["minor"]).drop(columns=["C"], errors="ignore")
    r = smf.ols(f"{y} ~ " + " + ".join(dims + ctrl), data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["minor"])[0]})
    return r, dd


def main_estimates(df):
    out, pvals = {}, []
    for y in OUTCOMES:
        r, dd = fit(df, y)
        eq = r.f_test("xP = xS, xP = xC, xP = xJ")
        ci = r.conf_int()
        o = {"n": int(r.nobs), "clusters": int(dd["minor"].nunique()), "r2": r.rsquared,
             "p_equal": float(eq.pvalue)}
        for k in DIMS:
            o[k] = {"w": -r.params[k] / 10, "lo": -ci.loc[k, 1] / 10, "hi": -ci.loc[k, 0] / 10,
                    "se": r.bse[k] / 10, "p": float(r.pvalues[k])}
            pvals.append((y, k, float(r.pvalues[k])))
        out[y] = o
    adj = multipletests([p for _, _, p in pvals], method="holm")[1]
    for (y, k, _), pa in zip(pvals, adj):
        out[y][k]["p_holm"] = float(pa)
    return out


def contrasts(df):
    rows, pv = [], []
    for y in OUTCOMES:
        r, _ = fit(df, y)
        w = {k: -r.params[k] for k in DIMS}
        order = sorted(DIMS, key=lambda k: -w[k])
        cov = r.cov_params()
        for a, b in [(order[0], order[1]), ("xS", "xJ")]:
            diff = w[a] - w[b]
            # w = -beta, so var(w_a - w_b) = var(beta_a - beta_b)
            se = np.sqrt(cov.loc[a, a] + cov.loc[b, b] - 2 * cov.loc[a, b])
            z = diff / se
            p = float(2 * (1 - norm.cdf(abs(z))))
            rows.append({"outcome": y, "a": a[1], "b": b[1], "diff": diff / 10,
                         "lo": (diff - 1.959964 * se) / 10, "hi": (diff + 1.959964 * se) / 10, "p": p})
            pv.append(p)
    adj = multipletests(pv, method="holm")[1]
    for r_, pa in zip(rows, adj):
        r_["p_holm"] = float(pa)
    return rows


def propagation(df, n_rep=1000):
    coding = pd.read_csv(INT / "iwa_coding_final.csv")
    key = pd.read_csv(VAL / "iwa_validation_answer_key.csv")
    sampled = set(key["IWA"])
    verb = coding["title"].str.split().str[0].str.lower()
    cand = coding[(~coding["IWA"].isin(sampled)) & coding["code"].isin(["R", "S"]) & verb.isin(VERBS)
                  & ~coding["title"].isin(EXCLUDE)]
    w = pd.read_csv(RAW / "msft/soc_iwa_weights.csv").set_index("SOC Code")
    w = w.div(w.sum(axis=1), axis=0)
    emp = df["emp2021"]
    W = w.reindex(df.index)[cand["IWA"]].fillna(0.0)
    share = float((W.mul(emp, axis=0).sum().sum()) / emp[W.index].sum())
    src = cand["code"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.random(len(cand)) < rng.random() for _ in range(n_rep)]
    res = {"n_candidates": int(len(cand)), "n_routine": int((src == "R").sum()),
           "n_social": int((src == "S").sum()), "employment_share": share, "outcomes": {}}

    def weights_for(move, d, y):
        dd = d.copy()
        mv = W.loc[:, move].to_numpy()
        from_s = (src[move] == "S")
        dd["xJ"] = dd["J"] + mv.sum(axis=1)
        dd["xS"] = dd["S"] - mv[:, from_s].sum(axis=1)
        sub = dd.dropna(subset=[y] + CTRL)
        X = np.column_stack([np.ones(len(sub)), sub[DIMS].to_numpy(), sub[CTRL].to_numpy()])
        b = np.linalg.lstsq(X, sub[y].to_numpy(), rcond=None)[0]
        return -b[2] / 10, -b[4] / 10   # S and J weights

    for y in OUTCOMES:
        sj = np.array([weights_for(m, df, y) for m in draws])
        s_all, j_all = weights_for(np.ones(len(cand), bool), df, y)
        r_all, _ = fit(df.assign(xJ=df["J"] + W.sum(axis=1).to_numpy(),
                                 xS=df["S"] - W.loc[:, src == "S"].sum(axis=1).to_numpy()), y)
        res["outcomes"][y] = {
            "S_range": [float(np.percentile(sj[:, 0], 2.5)), float(np.percentile(sj[:, 0], 97.5))],
            "J_range": [float(np.percentile(sj[:, 1], 2.5)), float(np.percentile(sj[:, 1], 97.5))],
            "S_all": s_all, "J_all": j_all, "S_gt_J": float(np.mean(sj[:, 0] > sj[:, 1])),
            "n_S_gt_J": int(np.sum(sj[:, 0] > sj[:, 1])),
            "p_equal_all": float(r_all.f_test("xP = xS, xP = xC, xP = xJ").pvalue)}
    return res


def cv_r2(X, y, folds):
    """Pooled out-of-sample R2: errors of all held-out units relative to training means."""
    sse = sst = 0.0
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        Xt = np.column_stack([np.ones(tr.sum()), X[tr]])
        b = np.linalg.lstsq(Xt, y[tr], rcond=None)[0]
        pred = np.column_stack([np.ones(te.sum()), X[te]]) @ b
        sse += ((y[te] - pred) ** 2).sum()
        sst += ((y[te] - y[tr].mean()) ** 2).sum()
    return 1 - sse / sst


def group_folds(groups, rng, k=10):
    u = np.unique(groups)
    perm = rng.permutation(len(u))
    fold_of = dict(zip(u[perm], np.arange(len(u)) % k))
    return np.array([fold_of[g] for g in groups])


def cross_validation(df, n_rep=50, n_boot=1000):
    rng = np.random.default_rng(SEED)
    out = {}
    for y in OUTCOMES:
        d = df.dropna(subset=[y] + DIMS + ["nonroutine"] + CTRL + ["minor"])
        yv = d[y].to_numpy()
        X1 = d[["nonroutine"] + CTRL].to_numpy()
        X4 = d[DIMS + CTRL].to_numpy()
        g = d["minor"].to_numpy()
        rand, grp = [], []
        for _ in range(n_rep):
            f = rng.permutation(len(d)) % 10
            rand.append((cv_r2(X1, yv, f), cv_r2(X4, yv, f)))
            f = group_folds(g, rng)
            grp.append((cv_r2(X1, yv, f), cv_r2(X4, yv, f)))
        rand, grp = np.array(rand), np.array(grp)
        ug = np.unique(g)
        idx = {u: np.where(g == u)[0] for u in ug}
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(ug, size=len(ug), replace=True)
            rows = np.concatenate([idx[u] for u in pick])
            # copies of a resampled group share a fold, so no group is in both training and test data
            f = group_folds(g[rows], rng)
            boot.append(cv_r2(X4[rows], yv[rows], f) - cv_r2(X1[rows], yv[rows], f))
        boot = np.array(boot)
        out[y] = {"n": int(len(d)), "groups": int(len(ug)),
                  "random_gain": float((rand[:, 1] - rand[:, 0]).mean()),
                  "random_reps_positive": int(((rand[:, 1] - rand[:, 0]) > 0).sum()),
                  "grouped_r2_single": float(grp[:, 0].mean()), "grouped_r2_four": float(grp[:, 1].mean()),
                  "grouped_gain": float((grp[:, 1] - grp[:, 0]).mean()),
                  "grouped_reps_positive": int(((grp[:, 1] - grp[:, 0]) > 0).sum()),
                  "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
                  "boot_positive": float((boot > 0).mean())}
    return out


def common_sample(df, main):
    d = df.dropna(subset=LM_OUTCOMES + DIMS + CTRL + ["minor"])
    out = {"n": int(len(d)), "max_abs_change": 0.0}
    for y in LM_OUTCOMES:
        r, _ = fit(d, y)
        for k in DIMS:
            out["max_abs_change"] = max(out["max_abs_change"], abs(-r.params[k] / 10 - main[y][k]["w"]))
    return out


def robot_physical(df):
    raw = pd.read_csv(INT / "occupations.csv", index_col="soc")
    d = df.copy()
    d = d[raw["physical_task_share"] >= 0.2].copy()
    d["robot_phys"] = zscore(raw.loc[d.index, "robot_exposure"] / raw.loc[d.index, "physical_task_share"])
    r, dd = fit(d, "robot_phys")
    ci = r.conf_int()
    return {"n": int(r.nobs), **{k: {"w": -r.params[k] / 10, "lo": -ci.loc[k, 1] / 10,
                                     "hi": -ci.loc[k, 0] / 10, "p": float(r.pvalues[k])} for k in DIMS},
            "corr_physical_share": float(raw["P"].corr(raw["robot_exposure"]))}


def coverage(df):
    raw = pd.read_csv(INT / "occupations.csv", index_col="soc")
    has = raw["aei_automation_share"].notna()
    by = raw.groupby("major_name").apply(lambda g: g["aei_automation_share"].notna().mean(),
                                         include_groups=False)
    return {"with": int(has.sum()), "without": int((~has).sum()),
            "emp_share_without": float(raw.loc[~has, "emp2021"].sum() / raw["emp2021"].sum()),
            "physical_without": float(raw.loc[~has, "P"].mean()),
            "physical_with": float(raw.loc[has, "P"].mean()),
            "coverage_by_group": {k: float(v) for k, v in by.sort_values().items()}}


def main():
    df = load()
    res = {"main": main_estimates(df)}
    res["contrasts"] = contrasts(df)
    res["common_sample"] = common_sample(df, res["main"])
    res["robot_physical"] = robot_physical(df)
    res["coverage"] = coverage(df)
    res["propagation"] = propagation(df)
    res["cv"] = cross_validation(df)
    with open(TAB / "revision_results.json", "w") as f:
        json.dump(res, f, indent=1)
    for y in OUTCOMES:
        m = res["main"][y]
        print(y, m["n"], m["clusters"], round(m["r2"], 2),
              [(round(m[k]["w"], 2), round(m[k]["p_holm"], 3)) for k in DIMS])
    for c in res["contrasts"]:
        print(c["outcome"], c["a"], "-", c["b"], round(c["diff"], 2), round(c["lo"], 2), round(c["hi"], 2),
              round(c["p_holm"], 3))
    print(json.dumps({k: res[k] for k in ["common_sample", "robot_physical", "coverage"]}, indent=0)[:1500])
    p = res["propagation"]
    print("propagation", p["n_candidates"], p["n_routine"], p["n_social"], round(p["employment_share"], 4))
    for y, v in p["outcomes"].items():
        print(y, [round(x, 2) for x in v["S_range"]], round(v["S_all"], 2), [round(x, 2) for x in v["J_range"]],
              round(v["J_all"], 2), v["n_S_gt_J"])
    for y, v in res["cv"].items():
        print(y, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    main()
