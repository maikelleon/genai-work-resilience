"""Step 7. Blind validation sample of the work-activity coding.

Stratified random sample of 60 IWAs (12 per primary code). Two identical workbooks
(one per coder); the answer key is written separately and never shipped with them.
After return, Cohen's kappa is computed for each coder against the primary coding
and between the two coders (Fleiss' kappa for all three).
"""
import sys
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "output/validation"
KEY = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "output/answer_key"
CODERS = ["coder_A", "coder_B"]  # coder A is the author; coder B is the research assistant

RUBRIC = [
    ("P", "Physical embodiment",
     "The activity requires the worker's bodily presence and physical action on objects, materials, "
     "machinery, vehicles, sites, plants, animals, or people's bodies (handling, building, repairing, "
     "operating physical equipment, physically inspecting, examining, or treating)."),
    ("J", "High-stakes judgment",
     "The core of the activity is a consequential determination for which the worker is accountable "
     "(diagnosing, authorizing, legal decisions, valuing assets, assessing compliance, evaluating "
     "people, prescribing, hiring, allocating budgets, professional advice that carries liability)."),
    ("S", "Social and emotional context",
     "The core is direct interpersonal engagement whose value depends on trust, empathy, persuasion, "
     "or relationship (teaching, coaching, counseling, caring, selling, negotiating, mediating, "
     "leading and supervising people, advocating)."),
    ("C", "Novel creativity",
     "The core is producing something new that is not specified in advance (designing systems, "
     "products, structures, or artistic works; developing plans, strategies, policies, theories, "
     "models, or content)."),
    ("R", "Routine information work",
     "Gathering, reading, recording, compiling, monitoring, calculating, analyzing, scheduling, or "
     "transmitting information under established procedures; administrative and clerical "
     "processing; programming and operating information devices (office equipment, computers, "
     "communications systems)."),
]


def build(path, coder, sample):
    wb = Workbook()
    ws = wb.active
    ws.title = "Coding"
    thin = Side(style="thin", color="BFBFBF")
    ws["A1"] = f"Work-activity coding, {coder}"
    ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = ("Assign each O*NET work activity one code (P, J, S, C, or R) from the drop-down in "
                "column C. Use the definitions on the Rubric sheet. If an activity fits two codes, "
                "apply the order P, then J, then S, then C, then R. Work independently. "
                "About 20 minutes.")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells("A2:D2")
    ws.row_dimensions[2].height = 48
    head = ["#", "O*NET work activity", "Your code", "Note (optional)"]
    for j, h in enumerate(head, start=1):
        c = ws.cell(row=4, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(horizontal="center", vertical="center")
    dv = DataValidation(type="list", formula1='"P,J,S,C,R"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, (_, r) in enumerate(sample.iterrows(), start=1):
        row = 4 + i
        ws.cell(row=row, column=1, value=i).alignment = Alignment(horizontal="center")
        ws.cell(row=row, column=2, value=r["title"]).alignment = Alignment(wrap_text=True)
        code_cell = ws.cell(row=row, column=3)
        code_cell.alignment = Alignment(horizontal="center")
        code_cell.fill = PatternFill("solid", fgColor="FFF2CC")
        dv.add(code_cell)
        for j in range(1, 5):
            ws.cell(row=row, column=j).border = Border(top=thin, bottom=thin, left=thin, right=thin)
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 70
    ws.column_dimensions["C"].width = 11
    ws.column_dimensions["D"].width = 36
    ws.freeze_panes = "A5"

    rb = wb.create_sheet("Rubric")
    rb["A1"] = "Coding rubric (precedence when two codes fit: P, then J, then S, then C, then R)"
    rb["A1"].font = Font(bold=True, size=12)
    for j, h in enumerate(["Code", "Dimension", "Definition"], start=1):
        c = rb.cell(row=3, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
    for i, (code, name, text) in enumerate(RUBRIC, start=4):
        rb.cell(row=i, column=1, value=code).alignment = Alignment(horizontal="center", vertical="top")
        rb.cell(row=i, column=2, value=name).alignment = Alignment(vertical="top", wrap_text=True)
        rb.cell(row=i, column=3, value=text).alignment = Alignment(wrap_text=True, vertical="top")
        rb.row_dimensions[i].height = 62
    rb.column_dimensions["A"].width = 7
    rb.column_dimensions["B"].width = 24
    rb.column_dimensions["C"].width = 90
    wb.save(path)


def main():
    coding = pd.read_csv(ROOT / "output/intermediate/iwa_coding.csv")
    sample = pd.concat([coding[coding["code"] == k].sample(n=12, random_state=20261103)
                        for k in ["P", "J", "S", "C", "R"]])
    sample = sample.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle order
    OUT.mkdir(parents=True, exist_ok=True)
    KEY.mkdir(parents=True, exist_ok=True)
    for coder in CODERS:
        build(OUT / f"{coder}_IWA_Coding.xlsx", coder.replace("_", " "), sample)
    sample[["IWA", "title", "code", "alt_code", "borderline"]].assign(item=range(1, len(sample) + 1)) \
        .to_csv(KEY / "iwa_validation_answer_key.csv", index=False)
    print(sample["code"].value_counts().to_dict(), "borderline in sample:", int(sample["borderline"].sum()))


if __name__ == "__main__":
    main()
