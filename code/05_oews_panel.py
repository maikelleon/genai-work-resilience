"""Step 5. Realized employment and wage change, OEWS May 2019 to May 2025.

Panel units: May 2019 and May 2020 estimates use OEWS hybrid codes, and May 2021
onward use 2018 SOC codes with a few OEWS aggregates. A union-find over
(2018 SOC code, hybrid code, OEWS code by year) defines the smallest units that
are comparable in every year; employment is summed within units.

Analyses (units weighted by May 2022 employment, SEs clustered by SOC minor group):
  (a) long differences, 2022-2025, on the four shares (rho omitted), controlling
      for the 2019-2022 change, wages, Job Zone, and teleworkability;
  (b) the same on the composite resilience index R calibrated ex ante on
      technical exposure (an out-of-sample test of the index);
  (c) event study of log employment on exposure x year (reference May 2022).
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW, INT = ROOT / "data_raw", ROOT / "output/intermediate"
TAB, FIG = ROOT / "output/tables", ROOT / "output/figures"
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]


def load_oews(year):
    yy = str(year)[2:]
    d = pd.read_excel(RAW / f"bls/oesm{yy}/oesm{yy}nat/national_M{year}_dl.xlsx", sheet_name=0)
    d.columns = [c.upper() for c in d.columns]
    d = d[d["O_GROUP"].str.lower() == "detailed"].copy()
    d["code"] = d["OCC_CODE"].astype(str).str.strip()
    for c in ["TOT_EMP", "A_MEAN", "A_MEDIAN"]:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    return d.set_index("code")[["OCC_TITLE", "TOT_EMP", "A_MEAN", "A_MEDIAN"]]


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_panel(occ):
    oews = {y: load_oews(y) for y in YEARS}
    hyb = pd.read_excel(RAW / "bls/oes_2019_hybrid_structure.xlsx", sheet_name="OES2019 Hybrid", header=5)
    hyb.columns = [str(c).strip() for c in hyb.columns]
    hyb = hyb.rename(columns={"OES 2019 Estimates Code": "h", "2018 SOC Code": "soc"})[["h", "soc"]]
    hyb = hyb.dropna().astype(str).apply(lambda c: c.str.strip())
    hyb = hyb[hyb["soc"].str.match(r"^\d\d-\d{4}$")]

    uf = UnionFind()
    socs = set(occ.index) | set(hyb["soc"])
    for y in YEARS[2:]:
        socs |= set(oews[y].index)
    for _, r in hyb.iterrows():
        uf.union(("S", r["soc"]), ("H", r["h"]))
    for y in YEARS[2:]:
        codes = set(oews[y].index)
        for s in socs:
            if s in codes:
                uf.union(("S", s), ("Y", y, s))
            elif s[:6] + "0" in codes:          # OEWS aggregate such as 13-1020
                uf.union(("S", s), ("Y", y, s[:6] + "0"))
        for c in codes:                          # aggregate codes link their members
            uf.find(("Y", y, c))
    rows = []
    for node in list(uf.p):
        root = uf.find(node)
        rows.append((root, node))
    comp = pd.DataFrame(rows, columns=["root", "node"])
    comp["unit"] = pd.factorize(comp["root"].astype(str))[0]

    recs = []
    for unit, g in comp.groupby("unit"):
        nodes = g["node"].tolist()
        socs_u = sorted(n[1] for n in nodes if n[0] == "S")
        rec = {"unit": unit, "socs": ";".join(socs_u), "n_soc": len(socs_u)}
        for y in YEARS:
            if y <= 2020:
                codes = [n[1] for n in nodes if n[0] == "H"]
            else:
                codes = [n[2] for n in nodes if n[0] == "Y" and n[1] == y]
            dat = oews[y].reindex(codes)
            ok = len(codes) > 0 and dat["TOT_EMP"].notna().all()
            rec[f"emp{y}"] = dat["TOT_EMP"].sum() if ok else np.nan
            wbill = (dat["TOT_EMP"] * dat["A_MEAN"]).sum() if ok and dat["A_MEAN"].notna().all() else np.nan
            rec[f"meanwage{y}"] = wbill / rec[f"emp{y}"] if ok and rec[f"emp{y}"] > 0 else np.nan
        recs.append(rec)
    panel = pd.DataFrame(recs)

    # unit-level measures: mean over member SOC codes present in the occupation file
    meas = ["P", "S", "C", "J", "R", "beta_human", "copilot_applic", "aei_observed",
            "automation", "job_zone", "telework", "lm_aioe", "R_index"]
    vals = []
    for r in panel.itertuples():
        m = occ.reindex([s for s in r.socs.split(";") if s in occ.index])[meas]
        vals.append(m.mean())
    panel = pd.concat([panel, pd.DataFrame(vals).reset_index(drop=True)], axis=1)
    panel["minor"] = panel["socs"].str[:4]
    panel["major"] = panel["socs"].str[:2]
    return panel


def r_index(occ):
    """Composite index with weights calibrated ex ante on technical exposure."""
    # calibrated on all occupations with the human rating, standardized over the same
    # occupations, as in the no-controls row of the robustness table
    d = occ.dropna(subset=["beta_human"]).copy()
    for k in "PSCJ":
        d["x" + k] = d[k]
    d["y"] = (d["beta_human"] - d["beta_human"].mean()) / d["beta_human"].std()
    d = d.drop(columns=["C"])
    r = smf.ols("y ~ xP + xS + xC + xJ", data=d).fit()
    w = {k: -r.params["x" + k] for k in "PSCJ"}
    return sum(w[k] * occ[k] for k in "PSCJ"), w


def main():
    occ = pd.read_csv(INT / "occupations.csv", index_col="soc")
    occ["R_index"], w = r_index(occ)
    panel = build_panel(occ)
    keep = panel.dropna(subset=[f"emp{y}" for y in YEARS] + ["P", "beta_human"])
    keep = keep[keep[[f"emp{y}" for y in YEARS]].min(axis=1) > 0].copy()
    keep.to_csv(INT / "oews_panel.csv", index=False)

    keep["dpost"] = np.log(keep["emp2025"]) - np.log(keep["emp2022"])
    keep["dpre"] = np.log(keep["emp2022"]) - np.log(keep["emp2019"])
    keep["dpre_short"] = np.log(keep["emp2022"]) - np.log(keep["emp2021"])
    keep["dwage_post"] = np.log(keep["meanwage2025"]) - np.log(keep["meanwage2022"])
    keep["dwage_pre"] = np.log(keep["meanwage2022"]) - np.log(keep["meanwage2019"])
    keep["lwage22"] = np.log(keep["meanwage2022"])
    for v in ["lwage22", "job_zone", "telework", "beta_human", "aei_observed", "copilot_applic", "R_index"]:
        keep[v + "_z"] = (keep[v] - keep[v].mean()) / keep[v].std()
    for k in "PSCJ":
        keep["x" + k] = keep[k]
    d = keep.drop(columns=["C"])
    wts = d["emp2022"]
    cl = {"groups": pd.factorize(d["minor"])[0]}
    out = {"n_units": int(len(d)), "employment_2022_m": float(d["emp2022"].sum() / 1e6),
           "weights_used_for_R_index": w}

    def run(formula, name):
        lhs, rhs = formula.split("~")
        vars_ = [lhs.strip()] + [t.strip() for t in rhs.split("+")]
        dd = d.dropna(subset=vars_)
        r = smf.wls(formula, data=dd, weights=dd["emp2022"]).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["minor"])[0]})
        res = {"n": int(r.nobs), "r2": r.rsquared}
        for p in r.params.index:
            if p != "Intercept":
                lo, hi = r.conf_int().loc[p]
                res[p] = {"b": r.params[p], "se": r.bse[p], "p": r.pvalues[p], "lo": lo, "hi": hi}
        if all(f"x{k}" in r.params.index for k in "PSCJ"):
            t = r.f_test("xP = xS, xP = xC, xP = xJ")
            res["p_equal"] = float(t.pvalue)
        out[name] = res
        return r

    ctrl = "dpre + lwage22_z + job_zone_z + telework_z"
    run(f"dpost ~ xP + xS + xC + xJ + {ctrl}", "emp_shares")
    run("dpre ~ xP + xS + xC + xJ + lwage22_z + job_zone_z + telework_z", "emp_shares_placebo_pre")
    run(f"dpost ~ R_index_z + {ctrl}", "emp_R_index")
    run("dpre ~ R_index_z + lwage22_z + job_zone_z + telework_z", "emp_R_index_placebo_pre")
    for m in ["beta_human_z", "aei_observed_z", "copilot_applic_z"]:
        run(f"dpost ~ {m} + {ctrl}", f"emp_{m}")
        run(f"dpre ~ {m} + lwage22_z + job_zone_z + telework_z", f"emp_{m}_placebo_pre")
    run("dwage_post ~ xP + xS + xC + xJ + dwage_pre + lwage22_z + job_zone_z + telework_z", "wage_shares")
    run("dwage_post ~ beta_human_z + dwage_pre + lwage22_z + job_zone_z + telework_z", "wage_beta")

    # Reconciliation and timing of the employment estimates (Table 9)
    def wfit(formula, data):
        return smf.wls(formula, data=data, weights=data["emp2022"]).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(data["minor"])[0]})

    def bse(r, v):
        return {"b": float(r.params[v]), "se": float(r.bse[v]), "p": float(r.pvalues[v])}

    controls = ["lwage22_z", "job_zone_z", "telework_z"]
    timing = {}
    for v in ["aei_observed_z", "copilot_applic_z", "beta_human_z", "R_index_z"]:
        t = {}
        es_s = d.dropna(subset=[v, "dpost"])
        ld_s = d.dropna(subset=[v, "dpost", "dpre"] + controls)
        t["n_event_sample"], t["n_long_sample"] = int(len(es_s)), int(len(ld_s))
        t["event_sample_nocontrols"] = bse(wfit(f"dpost ~ {v}", es_s), v)
        t["long_sample_nocontrols"] = bse(wfit(f"dpost ~ {v}", ld_s), v)
        t["long_sample_controls"] = bse(wfit(f"dpost ~ {v} + " + " + ".join(controls), ld_s), v)
        t["long_sample_full"] = bse(wfit(f"dpost ~ {v} + dpre + " + " + ".join(controls), ld_s), v)
        for name, ypre, ypost in [("pooled", "dpre", "dpost"), ("annual", "dpre_short", None)]:
            a = ld_s.dropna(subset=[ypre]).copy()
            pre = a.assign(y=a[ypre], post=0.0)
            post = a.assign(y=a["dpost"] / (3.0 if ypost is None else 1.0), post=1.0)
            st = pd.concat([pre, post], ignore_index=True)
            st["m"] = st[v]
            st["m_post"] = st[v] * st["post"]
            for c in controls:
                st[c + "_post"] = st[c] * st["post"]
            r = wfit("y ~ post + m + m_post + " + " + ".join(controls + [c + "_post" for c in controls]), st)
            cv_ = r.cov_params()
            t[name] = {"pre": {"b": float(r.params["m"]), "se": float(r.bse["m"])},
                       "post": {"b": float(r.params["m"] + r.params["m_post"]),
                                "se": float(np.sqrt(cv_.loc["m", "m"] + cv_.loc["m_post", "m_post"]
                                                    + 2 * cv_.loc["m", "m_post"]))},
                       "diff": bse(r, "m_post")}
        t["single_code_full"] = bse(wfit(f"dpost ~ {v} + dpre + " + " + ".join(controls),
                                         ld_s[ld_s["n_soc"] == 1]), v)
        timing[v] = t
    out["timing"] = timing

    # event study
    d = d.assign(w22=d["emp2022"])  # weight column must differ from the melted value columns
    long = d.melt(id_vars=["unit", "minor", "w22", "beta_human_z", "aei_observed_z", "R_index_z"],
                  value_vars=[f"emp{y}" for y in YEARS], var_name="yr", value_name="emp")
    assert long["yr"].nunique() == len(YEARS)
    long["year"] = long["yr"].str[3:].astype(int)
    long["lemp"] = np.log(long["emp"])
    es = {}
    for m in ["beta_human_z", "aei_observed_z", "R_index_z"]:
        terms = []
        for y in YEARS:
            if y != 2022:
                long[f"{m}_{y}"] = long[m] * (long["year"] == y)
                terms.append(f"{m}_{y}")
        ll = long.dropna(subset=[m, "lemp"]).copy()
        # Unit fixed effects are absorbed by within-unit demeaning (weights are constant within
        # units, so the coefficients are unchanged). The fixed effects are nested within the
        # minor-group clusters and are therefore not counted in the finite-sample correction of the
        # clustered standard errors, which then agree with the long differences.
        yd = []
        for y in YEARS[1:]:
            ll[f"yr{y}"] = (ll["year"] == y).astype(float)
            yd.append(f"yr{y}")
        for c in ["lemp"] + terms + yd:
            ll[c] = ll[c] - ll.groupby("unit")[c].transform("mean")
        r = smf.wls("lemp ~ " + " + ".join(terms + yd), data=ll,
                    weights=ll["w22"]).fit(cov_type="cluster",
                                               cov_kwds={"groups": pd.factorize(ll["minor"])[0]})
        es[m] = {y: (0.0, 0.0, 0.0) if y == 2022 else
                 (r.params[f"{m}_{y}"], *r.conf_int().loc[f"{m}_{y}"]) for y in YEARS}
    out["event_study"] = {m: {str(y): v for y, v in s.items()} for m, s in es.items()}
    with open(TAB / "oews_results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    # figure: event study, same style as the other figures
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 8, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
                         "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, ax = plt.subplots(figsize=(372 / 72.27, 2.7))
    styles = {"beta_human_z": ("Technical exposure", "#6250d6", "o", -0.12),
              "aei_observed_z": ("Observed exposure, Claude", "#e34948", "D", 0.0),
              "R_index_z": ("Composite resilience index $R$", "#3d3c3a", "s", 0.12)}
    for m, (lab, col, mk, off) in styles.items():
        x = np.array(YEARS) + off
        b = np.array([es[m][y][0] for y in YEARS]) * 100  # log points
        lo = np.array([es[m][y][1] for y in YEARS]) * 100
        hi = np.array([es[m][y][2] for y in YEARS]) * 100
        ax.vlines(x, lo, hi, color=col, linewidth=0.9)
        ax.plot(x, b, mk, color=col, markersize=4, markeredgecolor="white", markeredgewidth=0.5,
                label=lab, linestyle="none")
    ax.axhline(0, color="#52514e", linewidth=0.6)
    ax.axvline(2022.5, color="#52514e", linewidth=0.6, linestyle=(0, (3, 2)))
    ax.text(2022.55, ax.get_ylim()[1] * 0.92, "ChatGPT released\n(Nov. 2022)", fontsize=7,
            color="#52514e", va="top")
    ax.set_xticks(YEARS)
    ax.set_xticklabels([f"May {y}" for y in YEARS])
    ax.set_ylabel("Log points of employment per SD\n(relative to May 2022)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.legend(loc="upper center", ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIG / "fig_event_study.pdf")
    fig.savefig(FIG / "fig_event_study.png", dpi=200)
    plt.close(fig)

    def show(name, keys):
        r = out[name]
        txt = ", ".join(f"{k}={r[k]['b']:.3f} [{r[k]['lo']:.3f},{r[k]['hi']:.3f}] p={r[k]['p']:.3f}"
                        for k in keys if k in r)
        print(f"{name} (n={r['n']}): {txt}" + (f"; p_equal={r['p_equal']:.3f}" if "p_equal" in r else ""))
    print("units:", out["n_units"], "employment 2022 (M):", round(out["employment_2022_m"], 1))
    show("emp_shares", ["xP", "xS", "xC", "xJ", "dpre"])
    show("emp_shares_placebo_pre", ["xP", "xS", "xC", "xJ"])
    show("emp_R_index", ["R_index_z"])
    show("emp_R_index_placebo_pre", ["R_index_z"])
    for m in ["beta_human_z", "aei_observed_z", "copilot_applic_z"]:
        show(f"emp_{m}", [m]); show(f"emp_{m}_placebo_pre", [m])
    show("wage_shares", ["xP", "xS", "xC", "xJ"])
    show("wage_beta", ["beta_human_z"])
    for m, s in es.items():
        print(m, {y: round(v[0], 3) for y, v in s.items()})


if __name__ == "__main__":
    main()
