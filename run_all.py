"""Run the full pipeline in order from the raw data.

Usage: python run_all.py
Each step writes its console output to output/logs/<step>.log.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("00_get_data.py", []),                                   # fetch, unzip, verify inputs
    ("01_iwa_coding.py", []),                                 # first-pass activity coding
    ("07_validation_workbook.py", ["output/validation", "output/validation"]),  # blind sample, answer key
    ("08_validation_agreement.py", ["output/validation"]),   # kappa, majority adjudications
    ("02_build_dataset.py", []),                              # occupation file, final coding
    ("03_estimate_weights.py", []),                           # resilience weights, tests, cross-validation
    ("04_figures_activity.py", []),                           # figures 2 to 4, activity usage
    ("05_oews_panel.py", []),                                 # OEWS panel, long differences, event study
    ("06_cps_entry.py", []),                                  # CPS share of workers aged 20 to 24
    ("09_literature_search.py", ["rules"]),                   # literature search screening rules
    ("09_literature_search.py", ["studies"]),                 # merge versions, add other sources
    ("09_literature_search.py", ["prisma"]),                  # screening counts and flow figure
    ("11_revision_analyses.py", []),                          # Holm tests, contrasts, propagation, grouped CV
    ("10_paper_tables.py", []),                               # LaTeX rows for every estimate table
    ("12_paper_figures.py", []),                              # PGFPlots and TikZ code for every figure
]


def main():
    (ROOT / "output/logs").mkdir(parents=True, exist_ok=True)
    for script, extra in STEPS:
        args = [sys.executable, "-I", str(ROOT / "code" / script), str(ROOT)]
        args += [str(ROOT / a) if a.startswith("output/") else a for a in extra]
        name = script[:-3] + ("_" + extra[0] if extra and not extra[0].startswith("output/") else "")
        print("running", script, *extra)
        with open(ROOT / "output/logs" / f"{name}.log", "w") as log:
            subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    print("done; outputs are in output/")


if __name__ == "__main__":
    main()
