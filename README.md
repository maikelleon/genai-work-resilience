# Which Work Resists Generative AI? Replication package

Data and code for the paper *Which Work Resists Generative AI? Estimating Task-Based Resilience from Exposure and Usage*. The package rebuilds every number, table, and figure in the paper from public raw data. It is written in Python only.

## What the pipeline does

1. Codes the 332 O\*NET intermediate work activities (IWAs) into five dimensions: physical embodiment (P), high-stakes judgment (J), social and emotional context (S), novel creativity (C), and routine information work (R).
2. Draws a blind stratified sample of 60 activities for two human coders, computes agreement, and applies the two-of-three majority code where the coders jointly depart from the first pass. The resulting majority-adjudicated coding is the primary coding; the first-pass coding is a robustness check.
3. Builds dimension shares for 785 detailed 2018 SOC occupations and merges ten exposure and AI-use outcomes, wages, Job Zones, teleworkability, and O\*NET 31.0 descriptor indices.
4. Estimates the resilience weights of R = w_P P + w_S S + w_C C + w_J J, tests equal weights, and compares out-of-sample fit with a single nonroutine share.
5. Links OEWS May 2019 to May 2025 into an occupation panel and estimates long differences and event studies of employment and wages; uses CPS Table 11b for the share of workers aged 20 to 24.
6. Documents the literature search (OpenAlex): the retrieved records, the screening rules and decisions, the merged list of included studies, the screening counts, and the flow figure.
7. Writes the rows of the paper's estimate tables directly from the result files.

## How to run

```
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the steps in this order: 00 (fetch, unzip, and verify inputs), 01, 07, 08, 02, 03, 04, 05, 06, 09, 10. A full run takes about one minute on a laptop. Step 00 downloads three small files from GitHub (see below); everything else is in `data_raw/`. Every input is checked against the SHA-256 hashes in `DATA_MANIFEST.tsv`.

## Layout

| Path | Contents |
| --- | --- |
| `code/` | One script per step, numbered as above |
| `data_raw/` | Raw inputs as distributed by their sources (see `DATA_LICENSES.md`) |
| `docs/` | Literature search and screening protocol (`search_protocol.md`), studies added from other sources, merged versions of studies, and the commits of the GitHub data sources |
| `output/intermediate/` | Activity coding (first pass and final), occupation file, OEWS panel |
| `output/tables/` | Weights for every outcome and specification, cross-validation, validation agreement, panel and CPS results |
| `output/figures/` | The six figures (PDF for the paper, PNG for viewing) |
| `output/validation/` | Blank coding workbooks, answer key, and the two coders' returned codes |
| `output/literature/` | Retrieved records, screening decisions with reasons, included studies, screening counts, and the blind screening check with its answer key |

## Where each result comes from

| Paper | File |
| --- | --- |
| Figure 1, search and screening flow | `output/figures/fig_prisma.pdf` (step 09) |
| Figure 2, resilience weights | `output/figures/fig_weights.pdf` (step 04, from `tables/weights_all_specs.csv`) |
| Figure 3, exposure by occupational group | `output/figures/fig_exposure_by_group.pdf` (step 04) |
| Figure 4, AI use by dimension | `output/figures/fig_activity_usage.pdf` (step 04) |
| Figure 5, employment event study | `output/figures/fig_event_study.pdf` (step 05) |
| Figure 6, workers aged 20 to 24 | `output/figures/fig_entry_level.pdf` (step 06) |
| Weights, equality tests, robustness | `output/tables/weights_all_specs.csv`, `cv_results.json`, `descriptor_model.csv` (step 03) |
| Coder agreement | `output/tables/validation_agreement.json` (step 08) |
| Employment and wage regressions | `output/tables/oews_results.json` (step 05) |
| Entry-level regressions | `output/tables/cps_entry_results.json` (step 06) |
| Literature screening counts and included studies | `output/literature/prisma_counts.json`, `included_studies.csv` (step 09) |
| Tables 3 and 4 | `output/tables/tab_robustness.tex`, `tab_employment.tex` (step 10) |

## Data sources

| Folder | Source | License |
| --- | --- | --- |
| `gpts/` | Eloundou, Manning, Mishkin, and Rock (2024), GPTs are GPTs, https://github.com/openai/GPTs-are-GPTs (commit 0471612) | MIT |
| `msft/` | Tomlinson et al., Working with AI, https://github.com/microsoft/working-with-ai (commit 550c00c) | CC BY 4.0 |
| `aei/` | Anthropic Economic Index, https://huggingface.co/datasets/Anthropic/EconomicIndex (revision 4e5f69f) | CC BY (data), per the dataset README |
| `onet/` | O\*NET 31.0 database (CSV), https://www.onetcenter.org/database.html | CC BY 4.0 |
| `bls/` | BLS OEWS national files 2019 to 2025, CPS Table 11b 2019 to 2025, 2010 to 2018 SOC crosswalk, OEWS 2019 hybrid structure | Public domain |
| `openalex/` | OpenAlex search snapshot, 4 November 2026 | CC0 |
| `aioe/` | Felten, Raj, and Seamans, AIOE and language-modeling AIOE, https://github.com/AIOE-Data/AIOE (commit adca5fc) | Not redistributed; fetched by step 00 |
| `dn/` | Dingel and Neiman (2020), teleworkability, https://github.com/jdingel/DingelNeiman-workathome (commit 3ebab4f) | GPL-3.0; fetched by step 00 |

Attribution notices and license texts are in `DATA_LICENSES.md` and in the source folders.

## Literature search

The search ran on 4 November 2026 through the OpenAlex API. The retrieved records are saved as a snapshot, so the reported counts reproduce exactly; `python -I code/09_literature_search.py . fetch` re-runs the query against the live database, which changes over time. Abstracts were read from OpenAlex for screening and are not redistributed here. Title and abstract screening were AI-assisted, and every decision is recorded with its reason code in `output/literature/`; `screening_check.xlsx` is a blind sample of 100 records for a human check, and mode `checkstats` computes agreement once it is returned. Studies identified outside the search are listed in `docs/other_sources.csv`.

## Use of AI

The activity coding, the screening of search records, and the code in this repository were produced with the assistance of an AI model (Claude, Anthropic). The coding was validated against two independent human coders (`output/validation/`). Sections 2.1 and 4.4 of the paper describe this use in full.

## License

Code: MIT (see `LICENSE`). Data: the licenses of the original sources (see `DATA_LICENSES.md`).
