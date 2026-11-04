"""Step 2. Build the occupation-level analysis file (2018 SOC detailed codes).

Inputs (all public):
  Tomlinson et al. (2026) Working with AI: IWA weights per SOC code, AI
      applicability metrics, physical-task flags.
  Eloundou et al. (2024) GPTs are GPTs: occupation exposure (alpha, beta, gamma;
      human and GPT-4 raters) and task-level automation ratings.
  BLS OEWS May 2021 national estimates (employment and median annual wage).
  Felten, Raj, and Seamans AIOE (2021) and language-modeling AIOE (2023), and
      Dingel and Neiman (2020) teleworkability: 2010 SOC codes, mapped to the 2018
      SOC with the BLS crosswalk (mean over the 2010 codes linked to each 2018 code).
  Anthropic Economic Index: observed exposure (Massenkoff and McCrory 2026),
      automation and augmentation shares by task, robot exposure.
  O*NET 31.0: Job Zones, task statements, and descriptor items for the indices.
The primary activity coding is the first-pass coding (step 1) with the two-of-three
majority codes from the blind human validation (step 8) applied.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
INT = ROOT / "output/intermediate"

MAJOR = {
    "11": "Management", "13": "Business and financial operations",
    "15": "Computer and mathematical", "17": "Architecture and engineering",
    "19": "Life, physical, and social science", "21": "Community and social service",
    "23": "Legal", "25": "Educational instruction and library",
    "27": "Arts, design, entertainment, sports, and media",
    "29": "Healthcare practitioners and technical", "31": "Healthcare support",
    "33": "Protective service", "35": "Food preparation and serving",
    "37": "Building and grounds cleaning and maintenance",
    "39": "Personal care and service", "41": "Sales and related",
    "43": "Office and administrative support", "45": "Farming, fishing, and forestry",
    "47": "Construction and extraction", "49": "Installation, maintenance, and repair",
    "51": "Production", "53": "Transportation and material moving",
}


def num(series):
    """Parse BLS numeric strings ('1,234', '*', '#')."""
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False)
                         .replace({"*": np.nan, "**": np.nan, "#": np.nan, "nan": np.nan}),
                         errors="coerce")


def dimension_shares(weights, coding, col, suffix):
    w = weights.div(weights.sum(axis=1), axis=0)
    codes = coding.set_index("IWA")[col].reindex(w.columns)
    out = pd.DataFrame(index=w.index)
    for k in ["P", "S", "C", "J", "R"]:
        out[f"{k}{suffix}"] = w.loc[:, codes == k].sum(axis=1)
    return out


def main():
    # Primary coding = first-pass coding (step 1) with the two-of-three majority code
    # from the blind human validation (step 8) applied wherever the majority departs
    # from the first pass. The first-pass coding is kept as a robustness check (_orig).
    coding = pd.read_csv(INT / "iwa_coding.csv").rename(columns={"code": "code_orig",
                                                                 "alt_code": "alt_code_orig"})
    adj_path = INT / "iwa_adjudications.csv"
    assert adj_path.exists(), "run step 8 (08_validation_agreement.py) before step 2"
    adj = pd.read_csv(adj_path).set_index("IWA")["adjudicated_code"]
    coding["adjudicated"] = coding["IWA"].isin(adj.index).astype(int)
    coding["code"] = np.where(coding["adjudicated"] == 1, coding["IWA"].map(adj), coding["code_orig"])
    # alternative coding: borderline items flipped, except where the human majority decided
    coding["alt_code"] = np.where(coding["adjudicated"] == 1, coding["code"], coding["alt_code_orig"])
    coding.to_csv(INT / "iwa_coding_final.csv", index=False)
    print("adjudicated changes:", int(coding["adjudicated"].sum()),
          "final counts:", coding["code"].value_counts().to_dict())

    # 1. Dimension shares from IWA weights (Tomlinson et al.)
    w = pd.read_csv(RAW / "msft/soc_iwa_weights.csv").set_index("SOC Code")
    shares = pd.concat([dimension_shares(w, coding, "code", ""),
                        dimension_shares(w, coding, "alt_code", "_alt"),
                        dimension_shares(w, coding, "gwa_level_code", "_gwa"),
                        dimension_shares(w, coding, "code_orig", "_orig")], axis=1)
    assert np.allclose(shares[["P", "S", "C", "J", "R"]].sum(axis=1), 1.0)

    # 2. Observed AI use (Copilot conversations)
    ms = pd.read_csv(RAW / "msft/soc_metrics.csv").set_index("SOC Code")
    ms = ms.join(pd.read_csv(RAW / "msft/ai_applicability_scores.csv")
                 .set_index("SOC Code")["ai_applicability_score"])
    ms = ms.rename(columns={"title": "title_soc",
                            "ai_applicability_score": "copilot_applic",
                            "ai_applicability_score_user": "copilot_applic_user",
                            "ai_applicability_score_ai_nonphysical": "copilot_applic_ai",
                            "coverage_user": "copilot_cov_user",
                            "coverage_ai": "copilot_cov_ai"})
    ms = ms[["title_soc", "copilot_applic", "copilot_applic_user", "copilot_applic_ai",
             "copilot_cov_user", "copilot_cov_ai"]]

    # 3. Technical exposure and automation potential (Eloundou et al.)
    occ = pd.read_csv(RAW / "gpts/data/occ_level.csv")
    occ["soc"] = occ["O*NET-SOC Code"].str[:7]
    expo = occ.groupby("soc")[["human_rating_beta", "dv_rating_beta",
                               "human_rating_alpha", "human_rating_gamma"]].mean()
    expo = expo.rename(columns={"human_rating_beta": "beta_human",
                                "dv_rating_beta": "beta_gpt4",
                                "human_rating_alpha": "alpha_human",
                                "human_rating_gamma": "gamma_human"})
    tasks = pd.read_csv(RAW / "gpts/data/full_onet_data.tsv", sep="\t")[
        ["O*NET-SOC Code", "Task ID", "coreweight"]]
    lab = pd.read_csv(RAW / "gpts/data/full_labelset.tsv", sep="\t")[
        ["O*NET-SOC Code", "Task ID", "automation"]]
    t = tasks.merge(lab, on=["O*NET-SOC Code", "Task ID"], how="inner")
    phys = pd.read_csv(RAW / "msft/physical_tasks.csv").rename(columns={"Physical": "physical"})
    t = t.merge(phys, on="Task ID", how="left")
    t["physical"] = t["physical"].astype(float)
    t["soc"] = t["O*NET-SOC Code"].str[:7]

    def wmean(g, col):
        m = g[col].notna()
        return np.average(g.loc[m, col], weights=g.loc[m, "coreweight"]) if m.any() else np.nan

    by_onet = t.groupby(["soc", "O*NET-SOC Code"]).apply(
        lambda g: pd.Series({"automation": wmean(g, "automation"),
                             "physical_task_share": wmean(g, "physical")}),
        include_groups=False)
    task_soc = by_onet.groupby("soc").mean()

    # 4. Employment and wages (OEWS May 2021, 2018 SOC)
    oe = pd.read_csv(RAW / "gpts/data/national_May2021_dl.csv")
    oe = oe[oe["O_GROUP"] == "detailed"].copy()
    oe["emp2021"] = num(oe["TOT_EMP"])
    med = oe["A_MEDIAN"].astype(str).str.strip()
    oe["wage2021"] = num(oe["A_MEDIAN"])
    oe.loc[med == "#", "wage2021"] = 208000.0  # OEWS 2021 top code for annual wages
    oe = oe.set_index("OCC_CODE")[["OCC_TITLE", "emp2021", "wage2021"]]

    # 5. Job Zone (O*NET 31.0)
    jz = pd.read_csv(RAW / "onet/db_31_0_csv/job_zones.csv")
    jz["soc"] = jz["O*NET-SOC Code"].str[:7]
    jz = jz.groupby("soc")["Job Zone"].mean().rename("job_zone")

    # 6. 2010-SOC measures mapped to 2018 SOC with the BLS crosswalk
    xw = pd.read_excel(RAW / "bls/soc_2010_to_2018_crosswalk.xlsx", header=8)
    xw = xw.rename(columns={"2010 SOC Code": "soc2010", "2018 SOC Code": "soc2018"})[["soc2010", "soc2018"]]
    xw = xw.dropna().astype(str).apply(lambda c: c.str.strip())

    def to2018(series, name):
        m = xw.merge(series.rename("v"), left_on="soc2010", right_index=True, how="inner")
        return m.groupby("soc2018")["v"].mean().rename(name)

    aioe = to2018(pd.read_excel(RAW / "aioe/AIOE_DataAppendix.xlsx", "Appendix A")
                  .set_index("SOC Code")["AIOE"], "aioe")
    lmaioe = to2018(pd.read_excel(RAW / "aioe/Language Modeling AIOE and AIIE.xlsx", "LM AIOE")
                    .set_index("SOC Code")["Language Modeling AIOE"], "lm_aioe")
    tele = to2018(pd.read_csv(RAW / "dn/onet_to_BLS_crosswalk/output/onet_teleworkable_blscodes.csv")
                  .set_index("OCC_CODE")["teleworkable"], "telework")

    # 7. Anthropic Economic Index: observed exposure, usage pattern, robot exposure
    aei_obs = pd.read_csv(RAW / "aei/aei_job_exposure.csv").set_index("occ_code")["observed_exposure"]
    aei_obs = aei_obs.rename("aei_observed")
    robot = pd.read_csv(RAW / "aei/aei_robot_exposure_occupations.csv")
    robot["soc"] = robot["onetsoc_code"].str[:7]
    robot = robot.groupby("soc")["robot_exposure_index"].mean().rename("robot_exposure")
    av = pd.read_csv(RAW / "aei/aei_automation_vs_augmentation_by_task.csv")
    pct = pd.read_csv(RAW / "aei/aei_task_pct_v2.csv")
    av = av.merge(pct, on="task_name", how="left")
    ts = pd.concat([
        pd.read_csv(RAW / "onet/db_31_0_csv/task_statements.csv")[["O*NET-SOC Code", "Task"]],
        pd.read_csv(RAW / "gpts/data/full_onet_data.tsv", sep="\t")[["O*NET-SOC Code", "Task"]]])
    ts["task_name"] = ts["Task"].str.strip().str.lower()
    ts = ts.drop_duplicates(["O*NET-SOC Code", "task_name"])
    m = av.merge(ts, on="task_name", how="inner")
    m["soc"] = m["O*NET-SOC Code"].str[:7]
    m["unfiltered"] = 1 - m["filtered"]
    m["auto_w"] = m["pct"] * (m["directive"] + m["feedback_loop"])
    m["aug_w"] = m["pct"] * (m["task_iteration"] + m["validation"] + m["learning"])
    g = m.groupby("soc").agg(auto_w=("auto_w", "sum"), aug_w=("aug_w", "sum"), pct=("pct", "sum"))
    g = g[(g["auto_w"] + g["aug_w"]) > 0]
    aei_auto = (g["auto_w"] / (g["auto_w"] + g["aug_w"])).rename("aei_automation_share")
    aei_matched = av["task_name"].isin(ts["task_name"]).mean()

    # 8. Descriptor-based indices from O*NET 31.0 (independent of the activity coding)
    wc = pd.read_csv(RAW / "onet/db_31_0_csv/work_context.csv",
                     usecols=["O*NET-SOC Code", "Element ID", "Scale ID", "Data Value"])
    wc = wc[wc["Scale ID"] == "CX"]
    wa = pd.read_csv(RAW / "onet/db_31_0_csv/work_activities.csv",
                     usecols=["O*NET-SOC Code", "Element ID", "Scale ID", "Data Value"])
    wa = wa[wa["Scale ID"] == "IM"]
    ab = pd.read_csv(RAW / "onet/db_31_0_csv/abilities.csv",
                     usecols=["O*NET-SOC Code", "Element ID", "Scale ID", "Data Value"])
    ab = ab[ab["Scale ID"] == "IM"]
    items = pd.concat([wc, wa, ab]).pivot_table(index="O*NET-SOC Code", columns="Element ID",
                                                 values="Data Value", aggfunc="mean")
    zitems = (items - items.mean()) / items.std()
    INDEX_ITEMS = {
        "P_desc": ["4.C.2.d.1.g", "4.C.2.d.1.b", "4.C.2.d.1.d", "4.C.2.d.1.e", "4.C.2.d.1.h",
                   "4.A.3.a.1", "4.A.3.a.2", "1.A.2.a.2"],
        "S_desc": ["4.C.1.a.2.l", "4.C.1.a.4", "4.C.1.b.1.f", "4.C.1.b.1.g", "4.C.1.d.1",
                   "4.A.4.a.4", "4.A.4.a.5", "4.A.4.a.6", "4.A.4.a.7", "4.A.4.b.5"],
        "C_desc": ["4.A.2.b.2", "1.A.1.b.2", "1.A.1.b.1", "4.A.2.b.4"],
        "J_desc": ["4.C.3.a.1", "4.C.3.a.2.a", "4.C.3.a.2.b", "4.C.3.a.4", "4.C.1.c.1",
                   "4.C.1.c.2", "4.A.2.b.1", "4.A.2.a.1"],
        "R_desc": ["4.C.3.b.7", "4.C.3.b.4", "4.C.1.a.2.h", "4.C.2.d.1.a", "4.A.2.a.2",
                   "4.A.3.b.6", "4.A.3.b.1"],
        "stakes": ["4.C.3.a.1", "4.C.3.a.2.a", "4.C.1.c.1", "4.C.1.c.2"],
    }
    alphas = {}
    desc = pd.DataFrame(index=zitems.index)
    for name, cols in INDEX_ITEMS.items():
        missing = [c for c in cols if c not in zitems.columns]
        assert not missing, f"{name}: missing items {missing}"
        sub = zitems[cols]
        desc[name] = sub.mean(axis=1)
        k = len(cols)
        alphas[name] = k / (k - 1) * (1 - sub.var().sum() / sub.sum(axis=1).var())
    desc["soc"] = desc.index.str[:7]
    desc = desc.groupby("soc").mean()

    df = shares.join(ms, how="left").join(expo, how="left").join(task_soc, how="left")
    df = df.join(oe, how="left").join(jz, how="left")
    df = df.join(aioe, how="left").join(lmaioe, how="left").join(tele, how="left")
    df = df.join(aei_obs, how="left").join(aei_auto, how="left").join(robot, how="left")
    df = df.join(desc, how="left")
    pd.Series(alphas).to_csv(INT / "descriptor_index_alphas.csv", header=["cronbach_alpha"])
    print("AEI task statements matched to O*NET:", round(aei_matched, 3))
    print("Cronbach alpha:", {k: round(v, 2) for k, v in alphas.items()})
    df.index.name = "soc"
    df["major"] = df.index.str[:2]
    df["major_name"] = df["major"].map(MAJOR)
    df["minor"] = df.index.str[:4]
    df["log_wage2021"] = np.log(df["wage2021"])
    df["nonroutine"] = 1.0 - df["R"]
    df.to_csv(INT / "occupations.csv")

    print("occupations:", len(df))
    # J restricted to high-stakes occupations: low-stakes judgment returns to the residual
    stakes_pct = df["stakes"].rank(pct=True)
    df["J_hs"] = df["J"] * stakes_pct
    df["R_hs"] = df["R"] + df["J"] * (1 - stakes_pct)
    for k in "PSC":
        df[f"{k}_hs"] = df[k]
    df.to_csv(INT / "occupations.csv")
    cov = df[["beta_human", "automation", "copilot_applic", "emp2021", "wage2021",
              "job_zone", "physical_task_share", "lm_aioe", "aioe", "telework",
              "aei_observed", "aei_automation_share", "robot_exposure", "P_desc", "stakes"]].notna().sum()
    print(cov.to_string())
    print("employment covered (millions):", round(df["emp2021"].sum() / 1e6, 1))
    print(df[["P", "S", "C", "J", "R"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
