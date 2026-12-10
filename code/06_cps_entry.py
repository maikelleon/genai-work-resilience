"""Step 6. Entry-level test with CPS annual averages (BLS Table 11b, 2019-2025).

Outcome: the share of an occupation's employed who are aged 20 to 24 (the closest
CPS band to the 22-25 group studied by Brynjolfsson, Chandar, and Chen and by
Massenkoff and McCrory). Occupations use 2018 Census categories in 2020-2025
(2019 uses 2010 categories and enters only where titles are unchanged).
Census occupations are matched to 2018 SOC codes by normalized title (exact,
then fuzzy at a conservative threshold); exposure is the OEWS-employment-weighted
mean over matched SOC codes.

Design: occupation and year fixed effects, exposure x year interactions
(reference 2022), weights = 2022 employment, SEs clustered by occupation; and a
long difference of the young share, 2022 to 2025, controlling for 2020 to 2022.
"""
import sys
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from rapidfuzz import process, fuzz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW, INT = ROOT / "data_raw", ROOT / "output/intermediate"
TAB, FIG = ROOT / "output/tables", ROOT / "output/figures"
YEARS = list(range(2019, 2026))
MIN_EMP_K = 50  # occupations with at least 50,000 employed in 2022


def norm(t):
    t = str(t).lower().replace("&", "and")
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    t = re.sub(r"\b(and|of|the|or|except|workers|occupations)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_cps(year):
    raw = pd.read_excel(RAW / f"bls/cpsaat11b_{year}.xlsx", header=None)
    start = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Total employed"][0]
    d = raw.iloc[start:, :10].copy()
    d.columns = ["title", "total", "a16_19", "a20_24", "a25_34", "a35_44", "a45_54",
                 "a55_64", "a65p", "median_age"]
    d = d.dropna(subset=["title"])
    d["title"] = d["title"].astype(str).str.strip()
    for c in d.columns[1:9]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["total"])
    d["year"] = year
    return d


def main():
    occ = pd.read_csv(INT / "occupations.csv", index_col="soc")
    soc_titles = occ["title_soc"].dropna()
    targets = {norm(t): s for s, t in soc_titles.items()}
    cps = pd.concat([load_cps(y) for y in YEARS])

    # Census titles from 2022 (2018 Census categories), detailed rows only:
    # a row is detailed if it is not an aggregate heading (aggregate rows end in "occupations")
    t22 = cps[cps["year"] == 2022]
    detailed = t22[~t22["title"].str.lower().str.contains(r"occupations$|^total employed", regex=True)]
    oe22 = pd.read_excel(RAW / "bls/oesm22/oesm22nat/national_M2022_dl.xlsx", sheet_name=0)
    oe22.columns = [c.upper() for c in oe22.columns]
    broad = {norm(t): c for c, t in oe22.loc[oe22["O_GROUP"] == "broad", ["OCC_CODE", "OCC_TITLE"]].values}
    match = {}
    all_other = {norm(re.sub(r",? all other$", "", t, flags=re.I)): s
                 for s, t in soc_titles.items() if re.search(r"all other$", t, flags=re.I)}
    for t in detailed["title"].unique():
        n = norm(t)
        if n in targets:
            match[t] = (targets[n], 100.0, "exact")
            continue
        if t.lower().startswith("other "):
            rest = norm(t[6:])
            if rest in all_other:
                match[t] = (all_other[rest], 100.0, "other -> all other")
                continue
            best = process.extractOne(rest, list(all_other), scorer=fuzz.token_sort_ratio)
            if best and best[1] >= 92:
                match[t] = (all_other[best[0]], best[1], "other -> all other (fuzzy)")
            continue
        best = process.extractOne(n, list(targets), scorer=fuzz.token_sort_ratio)
        if best and best[1] >= 92 and best[0].split()[0] == n.split()[0]:
            match[t] = (targets[best[0]], best[1], "fuzzy")
            continue
        if n in broad:                       # Census category equal to a SOC broad group
            members = [c for c in occ.index if c[:6] == broad[n][:6]]
            if members:
                match[t] = (members, 100.0, "broad group")
    rows = []
    for k, (socs, score, how) in match.items():
        for sc in (socs if isinstance(socs, list) else [socs]):
            rows.append((k, sc, score, how))
    mt = pd.DataFrame(rows, columns=["cps_title", "soc", "score", "how"])
    mt["soc_title"] = mt["soc"].map(soc_titles)
    mt.to_csv(TAB / "cps_title_matches.csv", index=False)

    emp_by_title = detailed.set_index("title")["total"]
    cov = emp_by_title.reindex(mt["cps_title"].unique()).sum() / emp_by_title.sum()

    # exposure measures for matched Census occupations
    meas = ["beta_human", "aei_observed", "copilot_applic", "P", "S", "C", "J", "R"]
    m = mt.merge(occ[meas + ["emp2021"]], left_on="soc", right_index=True, how="left")
    m["emp2021"] = m["emp2021"].fillna(m["emp2021"].median())

    def wavg(g):
        return pd.Series({v: np.average(g[v].dropna(), weights=g.loc[g[v].notna(), "emp2021"])
                          if g[v].notna().any() else np.nan for v in meas})
    m = m.groupby("cps_title").apply(wavg, include_groups=False)

    panel = cps[cps["title"].isin(m.index)].copy()
    panel = panel.merge(m.rename(columns={"C": "Cs"}), left_on="title", right_index=True)
    panel["young"] = panel["a20_24"] / panel["total"]
    panel["young16"] = (panel["a16_19"] + panel["a20_24"]) / panel["total"]
    base = panel[panel["year"] == 2022].set_index("title")["total"].rename("emp22k")
    panel = panel.merge(base, left_on="title", right_index=True)
    panel = panel[panel["emp22k"] >= MIN_EMP_K]
    # 2019 uses 2010 Census categories: keep it only where the same title exists
    panel = panel.dropna(subset=["young"])
    for v in ["beta_human", "aei_observed", "copilot_applic"]:
        s = panel.drop_duplicates("title")[v]
        panel[v + "_z"] = (panel[v] - s.mean()) / s.std()
    out = {"n_occupations": int(panel["title"].nunique()),
           "employment_share_matched_2022": float(cov),
           "employment_2022_in_sample_m": float(panel.drop_duplicates("title")["emp22k"].sum() / 1e3),
           "employment_share_in_sample_2022": float(panel.drop_duplicates("title")["emp22k"].sum()
                                                    / emp_by_title.sum())}

    es = {}
    for v in ["beta_human_z", "aei_observed_z"]:
        p = panel.dropna(subset=[v]).copy()
        p = p[p["year"] >= 2020]  # consistent 2018 Census categories
        terms = []
        for y in range(2020, 2026):
            if y != 2022:
                p[f"x{y}"] = p[v] * (p["year"] == y)
                terms.append(f"x{y}")
        # Occupation fixed effects are absorbed by within-occupation demeaning (weights are constant
        # within occupations, so the coefficients are unchanged). The fixed effects are nested within
        # the occupation clusters and are not counted in the finite-sample correction.
        yd = []
        for y in range(2021, 2026):
            p[f"yr{y}"] = (p["year"] == y).astype(float)
            yd.append(f"yr{y}")
        for c in ["young"] + terms + yd:
            p[c] = p[c] - p.groupby("title")[c].transform("mean")
        r = smf.wls("young ~ " + " + ".join(terms + yd), data=p,
                    weights=p["emp22k"]).fit(cov_type="cluster",
                                             cov_kwds={"groups": pd.factorize(p["title"])[0]})
        es[v] = {y: (0.0, 0.0, 0.0) if y == 2022 else (r.params[f"x{y}"], *r.conf_int().loc[f"x{y}"])
                 for y in range(2020, 2026)}
        post = r.t_test(" + ".join(f"x{y}" for y in [2023, 2024, 2025]) + " = 0")
        es[v]["avg_post"] = (float(post.effect[0]) / 3, float(post.pvalue))

    # long difference 2022 -> 2025 controlling for 2020 -> 2022
    w = panel.pivot_table(index="title", columns="year", values="young")
    w = w.join(panel.drop_duplicates("title").set_index("title")[
        ["emp22k", "beta_human_z", "aei_observed_z", "P", "S", "Cs", "J"]])
    w["dpost"] = w[2025] - w[2022]
    w["dpre"] = w[2022] - w[2020]
    w["minor"] = 0
    ld = {}
    for v in ["beta_human_z", "aei_observed_z"]:
        dd = w.dropna(subset=["dpost", "dpre", v])
        r = smf.wls(f"dpost ~ {v} + dpre", data=dd, weights=dd["emp22k"]).fit(cov_type="HC3")
        ld[v] = {"b": r.params[v], "se": r.bse[v], "p": r.pvalues[v], "n": int(r.nobs),
                 "mean_young_2022": float(np.average(dd[2022], weights=dd["emp22k"]))}
    dd = w.dropna(subset=["dpost", "dpre", "P"])
    r = smf.wls("dpost ~ P + S + Cs + J + dpre", data=dd, weights=dd["emp22k"]).fit(cov_type="HC3")
    ld["shares"] = {k: {"b": r.params[k], "p": r.pvalues[k]} for k in ["P", "S", "Cs", "J"]}
    out["event_study"] = {v: {str(k): val for k, val in s.items()} for v, s in es.items()}
    out["long_difference"] = ld
    # Decomposition of the change in the young share by pre-period control (Table 10)
    panel["older"] = panel["total"] - panel["a16_19"] - panel["a20_24"]
    piv = {name: panel.pivot_table(index="title", columns="year", values=col)
           for name, col in [("young", "young"), ("n_young", "a20_24"), ("n_older", "older"),
                             ("n_total", "total")]}
    base = panel.drop_duplicates("title").set_index("title")[["emp22k", "beta_human_z", "aei_observed_z"]]
    decomp = {}
    for v in ["aei_observed_z", "beta_human_z"]:
        decomp[v] = {}
        for name, pv in piv.items():
            if name == "young":
                lvl = pv
            else:
                lvl = np.log(pv.where(pv > 0))
            dd = base.join(pd.DataFrame({"post": lvl[2025] - lvl[2022], "pre": lvl[2022] - lvl[2020],
                                         "pre_short": lvl[2022] - lvl[2021]}))
            res = {}
            for ctrl, rhs in [("2020-22", " + pre"), ("none", ""), ("2021-22", " + pre_short")]:
                cols = [v, "post"] + ([rhs.strip(" +")] if rhs else [])
                x = dd.dropna(subset=cols)
                r = smf.wls(f"post ~ {v}{rhs}", data=x, weights=x["emp22k"]).fit(cov_type="HC3")
                res[ctrl] = {"b": float(r.params[v]), "se": float(r.bse[v]), "p": float(r.pvalues[v]),
                             "n": int(r.nobs)}
            decomp[v][name] = res
    out["decomposition"] = decomp
    with open(TAB / "cps_entry_results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 8, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
                         "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, ax = plt.subplots(figsize=(372 / 72.27, 2.6))
    styles = {"beta_human_z": ("Technical exposure", "#6250d6", "o", -0.08),
              "aei_observed_z": ("Observed exposure, Claude", "#e34948", "D", 0.08)}
    yrs = list(range(2020, 2026))
    for v, (lab, col, mk, off) in styles.items():
        x = np.array(yrs) + off
        b = np.array([es[v][y][0] for y in yrs]) * 100
        lo = np.array([es[v][y][1] for y in yrs]) * 100
        hi = np.array([es[v][y][2] for y in yrs]) * 100
        ax.vlines(x, lo, hi, color=col, linewidth=0.9)
        ax.plot(x, b, mk, color=col, markersize=4, markeredgecolor="white", markeredgewidth=0.5,
                label=lab, linestyle="none")
    ax.axhline(0, color="#52514e", linewidth=0.6)
    ax.axvline(2022.5, color="#52514e", linewidth=0.6, linestyle=(0, (3, 2)))
    ax.text(2022.55, ax.get_ylim()[1] * 0.95, "ChatGPT released\n(Nov. 2022)", fontsize=7,
            color="#52514e", va="top")
    ax.set_xticks(yrs)
    ax.set_xticklabels([str(y) for y in yrs])
    ax.set_ylabel("Share aged 20 to 24, percentage\npoints per SD (relative to 2022)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.legend(loc="upper center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_entry_level.pdf")
    fig.savefig(FIG / "fig_entry_level.png", dpi=200)
    plt.close(fig)

    print(mt.drop_duplicates("cps_title")["how"].value_counts().to_string())
    print(json.dumps({k: v for k, v in out.items() if k != "event_study"}, indent=1, default=float))
    for v, s in es.items():
        print(v, {k: (round(val[0] * 100, 2), round(val[1] * 100, 2), round(val[2] * 100, 2))
                  if k != "avg_post" else (round(val[0] * 100, 3), round(val[1], 3)) for k, val in s.items()})


if __name__ == "__main__":
    main()
