# Literature search and screening protocol

This protocol documents how the studies summarized in Section 2 of the paper were identified. It was fixed before screening began. The search, the rules, and the counts are reproduced by `code/09_literature_search.py`; the screening decisions, with reasons, are in `output/literature/`.

## Question

Which original empirical studies, published 2023 to 2026, measure how generative AI relates to work: which occupations and tasks are exposed, how workers use it, how it changes productivity on work tasks, and how employment, hiring, and wages have responded?

## Source and search

- Database: OpenAlex (https://openalex.org), queried through its REST API on 4 November 2026. OpenAlex indexes journal articles, working papers and preprints (including arXiv, SSRN, NBER, and RePEc), conference papers, and reports, which matters in a field where most evidence first appears as working papers.
- Field searched: title.
- Years: 2023 to 2026 (publication year).
- Query (OpenAlex boolean syntax, stemmed matching):

```
("generative AI" OR "generative artificial intelligence" OR "large language model"
 OR "large language models" OR ChatGPT OR GPT OR GPTs OR "GPT-4" OR LLM OR LLMs)
AND
("labor market" OR "labour market" OR employment OR unemployment OR occupation
 OR occupations OR occupational OR workforce OR jobs OR wages OR workers OR worker
 OR work OR freelancers OR freelancing OR productivity)
```

- API call: `/works?filter=publication_year:2023-2026,title.search:<query>&per-page=200&page=k`, all pages, records unioned by OpenAlex ID. The full record list is saved as `data_raw/openalex/openalex_search_2026-11-04.json`.

## Deterministic rules (applied by script)

- R1. Document type. Keep article, preprint, report, conference paper, and book chapter. Exclude datasets, software, editorials, letters, errata, retractions, peer reviews, reference entries, books, dissertations, conference abstracts, supplementary materials, records typed as review, and records typed as other.
- R2. Language. Keep records OpenAlex identifies as English.
- R3. Exact duplicates. Records with the same normalized title are one record; the published version is kept, then the most cited.

## Eligibility criteria

A record is included when all of the following hold.

1. Technology: generative AI or large language models (for example ChatGPT, GPT-4, Claude, Gemini, Copilot, or LLM-based assistants).
2. Unit: workers, occupations, tasks, firms, or labor markets.
3. Outcome, at least one of:
   - C1 Exposure: task- or occupation-level exposure, applicability, or automation potential of generative AI.
   - C2 Use: adoption or use of generative AI in work (surveys, administrative or usage data, conversation logs).
   - C3 Productivity: effects on productivity, output quality, or performance in work tasks (field, laboratory, or natural experiments; quasi-experimental designs).
   - C4 Labor market: employment, hiring, job postings, wages, earnings, freelance demand, or skill demand.
4. Design: original quantitative empirical analysis of data.

Exclusion reasons (one per excluded record, the first that applies):

- E1 Not about generative AI or large language models (for example "GPT" meaning general-purpose technology without a generative AI focus).
- E2 No work or labor-market outcome (natural-language-processing methods, system design, model benchmarks, LLM agents that perform computational "work", annotation quality of models without a labor question).
- E3 Education or student setting.
- E4 Not original empirical research (review, commentary, editorial, conceptual framework, position paper, policy essay, purely theoretical model).
- E5 Human-resources or recruiting technology built with LLMs (job recommendation, matching, résumé parsing, job-title classification) with no worker outcome.
- E6 Attitudes, perceptions, intentions, or acceptance only, with no measured use, exposure, productivity, or labor-market outcome.
- E7 Clinical or domain accuracy of model outputs (for example medical exam or diagnosis performance) with no labor outcome.
- E8 Other (state why). In the released decision files, E8 carries no free-text reason; most E8 records are qualitative studies (interviews, diaries, case studies) that fail criterion 4.
- E9 No abstract available and the title alone does not establish eligibility (abstract stage only).

## Screening stages

- Title screening: every record that passes the rules. A record goes forward unless its title clearly fails a criterion; when in doubt, it goes forward.
- Abstract screening: every record that passes title screening, using the OpenAlex abstract and metadata. Records without an abstract are judged on title, venue, and type, and go forward only when the title alone establishes eligibility.
- Study-level merging: versions of the same study with different titles (for example a working paper and the published article) are merged into one study, keeping the published version.
- Full texts were not retrieved for screening; eligibility rests on titles, abstracts, and metadata.

## Who screened

Title and abstract screening were AI-assisted: an AI model (Claude, Anthropic) applied the criteria above to every record and recorded a decision and a reason code. The decisions are released in `output/literature/` so that any of them can be audited and changed, and `output/literature/screening_check.xlsx` holds a blind sample for a human check of the screening.
