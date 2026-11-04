"""Step 1. Code the 332 O*NET Intermediate Work Activities (IWAs) into the four
resilience dimensions of the framework (P, S, C, J) or the routine residual (R).

Rubric (fixed before any outcome data were examined):
  P  Physical embodiment: the activity requires the worker's bodily presence and
     physical action on objects, materials, machinery, vehicles, sites, plants,
     animals, or people's bodies (handling, building, repairing, operating physical
     equipment, physically inspecting, examining, or treating).
  J  High-stakes judgment: the core of the activity is a consequential
     determination for which the worker is accountable (diagnosing, authorizing,
     legal decisions, valuing assets, assessing compliance, evaluating people,
     prescribing, hiring, allocating budgets, professional advice that carries
     liability).
  S  Social and emotional context: the core is direct interpersonal engagement whose
     value depends on trust, empathy, persuasion, or relationship (teaching,
     coaching, counseling, caring, selling, negotiating, mediating, leading and
     supervising people, advocating).
  C  Novel creativity: the core is producing something new that is not specified in
     advance (designing systems, products, structures, or artistic works; developing
     plans, strategies, policies, theories, models, or content).
  R  Routine and codifiable information work (the residual rho): gathering, reading,
     recording, compiling, monitoring, calculating, analyzing, scheduling, or
     transmitting information under established procedures; administrative and
     clerical processing; programming and operating information devices.
Precedence when an activity satisfies more than one definition: P > J > S > C > R.
Operating information devices (office equipment, communications systems,
computers) is R; operating machinery that acts on physical materials, bodies, or
environments is P.

Borderline items carry an alternative code, used in a robustness check that flips
every borderline item at once.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
IWA_FILE = ROOT / "data_raw/msft/iwa_metrics.csv"
OUT = ROOT / "output/intermediate/iwa_coding.csv"

# Default code for every IWA within a Generalized Work Activity (GWA)
GWA_DEFAULT = {
    "4.A.1.a.1": "R", "4.A.1.a.2": "R", "4.A.1.b.1": "R", "4.A.1.b.2": "P",
    "4.A.1.b.3": "R", "4.A.2.a.1": "J", "4.A.2.a.2": "R", "4.A.2.a.3": "R",
    "4.A.2.a.4": "R", "4.A.2.b.1": "J", "4.A.2.b.2": "C", "4.A.2.b.3": "R",
    "4.A.2.b.4": "C", "4.A.2.b.5": "R", "4.A.2.b.6": "R", "4.A.3.a.1": "P",
    "4.A.3.a.2": "P", "4.A.3.a.3": "P", "4.A.3.a.4": "P", "4.A.3.b.1": "R",
    "4.A.3.b.4": "P", "4.A.3.b.6": "R", "4.A.4.a.1": "R", "4.A.4.a.2": "R",
    "4.A.4.a.3": "R", "4.A.4.a.4": "S", "4.A.4.a.5": "S", "4.A.4.a.6": "S",
    "4.A.4.a.7": "S", "4.A.4.a.8": "S", "4.A.4.b.3": "S", "4.A.4.b.4": "S",
    "4.A.4.b.5": "S", "4.A.4.b.6": "R", "4.A.4.c.1": "R", "4.A.4.c.2": "R",
    "4.A.4.c.3": "R",
}

# IWA-level departures from the GWA default
OVERRIDE = {
    "4.A.1.a.1.I23": "S",
    "4.A.1.a.2.I01": "P", "4.A.1.a.2.I05": "P", "4.A.1.a.2.I06": "S",
    "4.A.1.a.2.I07": "P", "4.A.1.a.2.I11": "J",
    "4.A.1.b.1.I01": "P", "4.A.1.b.1.I02": "C",
    "4.A.1.b.2.I02": "R", "4.A.1.b.2.I08": "R",
    "4.A.1.b.3.I01": "P", "4.A.1.b.3.I04": "P", "4.A.1.b.3.I05": "P",
    "4.A.2.a.1.I02": "R", "4.A.2.a.1.I05": "R", "4.A.2.a.1.I07": "R",
    "4.A.2.a.2.I02": "P",
    "4.A.2.a.3.I02": "J", "4.A.2.a.3.I03": "J", "4.A.2.a.3.I04": "P",
    "4.A.2.b.1.I02": "P", "4.A.2.b.1.I07": "R", "4.A.2.b.1.I08": "R",
    "4.A.2.b.1.I09": "R", "4.A.2.b.1.I10": "R", "4.A.2.b.1.I11": "R",
    "4.A.2.b.2.I01": "J",
    "4.A.2.b.6.I01": "C",
    "4.A.3.a.3.I01": "R", "4.A.3.a.3.I10": "R",
    "4.A.3.b.6.I05": "P", "4.A.3.b.6.I16": "C",
    "4.A.4.a.1.I05": "S",
    "4.A.4.a.2.I07": "C", "4.A.4.a.2.I10": "P", "4.A.4.a.2.I12": "S",
    "4.A.4.a.2.I13": "S",
    "4.A.4.a.3.I01": "S",
    "4.A.4.a.5.I02": "P", "4.A.4.a.5.I03": "P", "4.A.4.a.5.I04": "P",
    "4.A.4.a.5.I06": "P", "4.A.4.a.5.I07": "P", "4.A.4.a.5.I08": "R",
    "4.A.4.a.5.I10": "P", "4.A.4.a.5.I11": "P", "4.A.4.a.5.I12": "P",
    "4.A.4.a.8.I01": "P", "4.A.4.a.8.I02": "P", "4.A.4.a.8.I03": "R",
    "4.A.4.b.4.I08": "J", "4.A.4.b.4.I09": "J", "4.A.4.b.4.I14": "J",
    "4.A.4.b.6.I01": "J", "4.A.4.b.6.I07": "S", "4.A.4.b.6.I08": "J",
    "4.A.4.b.6.I10": "S", "4.A.4.b.6.I11": "J",
    "4.A.4.c.1.I05": "P", "4.A.4.c.1.I06": "P",
    "4.A.4.c.2.I01": "J",
    "4.A.4.c.3.I02": "J", "4.A.4.c.3.I03": "P", "4.A.4.c.3.I06": "J",
}

# Borderline items: alternative code and the reason the item is borderline
BORDERLINE = {
    "4.A.1.a.1.I03": ("J", "criminal or legal investigation carries accountability"),
    "4.A.1.a.1.I08": ("P", "earth-science research often requires fieldwork"),
    "4.A.1.a.1.I12": ("S", "patient intake can depend on rapport"),
    "4.A.1.a.1.I23": ("R", "interviewing is also information gathering"),
    "4.A.1.a.2.I01": ("R", "equipment monitoring is increasingly remote"),
    "4.A.1.a.2.I04": ("J", "traffic monitoring is safety-critical for controllers"),
    "4.A.1.a.2.I05": ("J", "clinical monitoring informs consequential decisions"),
    "4.A.1.a.2.I06": ("R", "behavior monitoring can be observational record keeping"),
    "4.A.1.a.2.I11": ("R", "compliance monitoring can be procedural"),
    "4.A.1.b.3.I04": ("J", "property assessment feeds valuation decisions"),
    "4.A.2.a.1.I01": ("S", "needs assessment relies on interpersonal engagement"),
    "4.A.2.a.1.I03": ("S", "student assessment is embedded in teaching"),
    "4.A.2.a.1.I08": ("R", "evaluating scholarly work is also analysis"),
    "4.A.2.a.1.I10": ("R", "feasibility evaluation is also analysis"),
    "4.A.2.a.3.I03": ("R", "financial examination is often procedural checking"),
    "4.A.2.b.1.I02": ("R", "some system diagnosis is digital"),
    "4.A.2.b.1.I04": ("R", "operational methods can be procedural"),
    "4.A.2.b.1.I11": ("C", "editing recordings can be creative"),
    "4.A.2.b.2.I01": ("C", "treatment planning also designs a plan"),
    "4.A.2.b.2.I06": ("R", "database design is highly codified"),
    "4.A.2.b.2.I12": ("R", "promotional materials are often templated"),
    "4.A.2.b.6.I01": ("R", "event planning is partly logistics"),
    "4.A.3.a.3.I01": ("P", "office equipment is physical"),
    "4.A.3.a.3.I10": ("P", "communications equipment is physical"),
    "4.A.4.a.2.I04": ("S", "problem coordination depends on relationships"),
    "4.A.4.a.2.I05": ("J", "conferring on patient care informs clinical decisions"),
    "4.A.4.a.2.I13": ("R", "needs elicitation is also information gathering"),
    "4.A.4.a.3.I02": ("S", "public assistance can depend on rapport"),
    "4.A.4.a.5.I05": ("P", "crisis intervention may require physical response"),
    "4.A.4.a.5.I09": ("P", "special-needs assistance may be physical care"),
    "4.A.4.a.5.I10": ("S", "general assistance is also interpersonal"),
    "4.A.4.a.5.I12": ("J", "treatment involves clinical judgment"),
    "4.A.4.a.6.I03": ("C", "promotion can be content creation"),
    "4.A.4.a.8.I01": ("C", "performance is also artistic creation"),
    "4.A.4.a.8.I03": ("S", "customer problems can require rapport"),
    "4.A.4.b.4.I02": ("R", "committee work can be procedural"),
    "4.A.4.b.4.I04": ("J", "managing operations involves accountable decisions"),
    "4.A.4.b.4.I12": ("J", "directing organizations involves accountable decisions"),
    "4.A.4.b.4.I15": ("J", "safety direction is accountable"),
    "4.A.4.b.4.I16": ("J", "legal direction is accountable"),
    "4.A.4.b.6.I01": ("S", "medical advice depends on patient trust"),
    "4.A.4.b.6.I05": ("J", "business advice can carry accountability"),
    "4.A.4.b.6.I06": ("S", "wellness advice can depend on rapport"),
    "4.A.4.b.6.I08": ("R", "legal information can be codified"),
    "4.A.4.c.1.I06": ("R", "evidence processing is partly documentation"),
    "4.A.4.c.3.I01": ("P", "replenishing can mean physical restocking"),
}

LABELS = {"P": "Physical embodiment", "S": "Social and emotional context",
          "C": "Novel creativity", "J": "High-stakes judgment",
          "R": "Routine information work (residual)"}

# GWA-level baseline: each GWA mapped wholesale, from O*NET's own taxonomy
GWA_LEVEL = {
    "4.A.1.a.1": "R", "4.A.1.a.2": "R", "4.A.1.b.1": "R", "4.A.1.b.2": "P",
    "4.A.1.b.3": "R", "4.A.2.a.1": "J", "4.A.2.a.2": "R", "4.A.2.a.3": "J",
    "4.A.2.a.4": "R", "4.A.2.b.1": "J", "4.A.2.b.2": "C", "4.A.2.b.3": "R",
    "4.A.2.b.4": "C", "4.A.2.b.5": "R", "4.A.2.b.6": "R", "4.A.3.a.1": "P",
    "4.A.3.a.2": "P", "4.A.3.a.3": "P", "4.A.3.a.4": "P", "4.A.3.b.1": "R",
    "4.A.3.b.4": "P", "4.A.3.b.6": "R", "4.A.4.a.1": "R", "4.A.4.a.2": "R",
    "4.A.4.a.3": "R", "4.A.4.a.4": "S", "4.A.4.a.5": "S", "4.A.4.a.6": "S",
    "4.A.4.a.7": "S", "4.A.4.a.8": "S", "4.A.4.b.3": "S", "4.A.4.b.4": "S",
    "4.A.4.b.5": "S", "4.A.4.b.6": "R", "4.A.4.c.1": "R", "4.A.4.c.2": "J",
    "4.A.4.c.3": "R",
}


def main():
    iwa = pd.read_csv(IWA_FILE)[["IWA", "title"]]
    iwa["gwa"] = iwa["IWA"].str[:9]
    missing = set(iwa["gwa"]) - set(GWA_DEFAULT)
    assert not missing, f"GWAs without a default: {missing}"
    unknown = (set(OVERRIDE) | set(BORDERLINE)) - set(iwa["IWA"])
    assert not unknown, f"Coded IWAs not in the IWA file: {unknown}"
    iwa["code"] = [OVERRIDE.get(i, GWA_DEFAULT[g]) for i, g in zip(iwa["IWA"], iwa["gwa"])]
    iwa["borderline"] = iwa["IWA"].isin(BORDERLINE).astype(int)
    iwa["alt_code"] = [BORDERLINE[i][0] if i in BORDERLINE else c
                       for i, c in zip(iwa["IWA"], iwa["code"])]
    iwa["borderline_reason"] = [BORDERLINE[i][1] if i in BORDERLINE else ""
                                for i in iwa["IWA"]]
    bad = iwa[(iwa["borderline"] == 1) & (iwa["alt_code"] == iwa["code"])]
    assert bad.empty, f"Alternative code equals primary code: {bad.IWA.tolist()}"
    iwa["gwa_level_code"] = iwa["gwa"].map(GWA_LEVEL)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    iwa.to_csv(OUT, index=False)
    print(iwa["code"].value_counts().rename(LABELS).to_string())
    print("borderline items:", int(iwa["borderline"].sum()))
    print("agreement of IWA-level and GWA-level codes:",
          round((iwa["code"] == iwa["gwa_level_code"]).mean(), 3))


if __name__ == "__main__":
    main()
