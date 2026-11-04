"""Step 9. Documented literature search (OpenAlex) and screening counts.

Search (run 4 November 2026 through the OpenAlex REST API; see docs/search_protocol.md):
  works published 2023 to 2026 whose title matches
    ("generative AI" OR "generative artificial intelligence" OR "large language model"
     OR "large language models" OR ChatGPT OR GPT OR GPTs OR "GPT-4" OR LLM OR LLMs)
    AND ("labor market" OR "labour market" OR employment OR unemployment OR occupation
     OR occupations OR occupational OR workforce OR jobs OR wages OR workers OR worker
     OR work OR freelancers OR freelancing OR productivity)
  API filter: publication_year:2023-2026,title.search:<query>, 200 records per page.

Usage
  python -I code/09_literature_search.py <root> fetch       # re-run the search (needs network)
  python -I code/09_literature_search.py <root> rules       # deterministic screening rules
  python -I code/09_literature_search.py <root> studies     # merge versions, add other sources
  python -I code/09_literature_search.py <root> prisma      # counts and flow figure after screening
  python -I code/09_literature_search.py <root> checkbook   # blind sample for a human screening check
  python -I code/09_literature_search.py <root> checkstats  # agreement once the check is returned

The retrieved record list (data_raw/openalex/openalex_search_2026-11-04.json) is the
snapshot used in the paper. OpenAlex is updated continuously, so a new run returns a
somewhat different set; the snapshot keeps the reported counts reproducible.
"""
import sys
import json
import re
import time
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "rules"
RAW = ROOT / "data_raw/openalex"
OUT = ROOT / "output/literature"
SNAPSHOT = RAW / "openalex_search_2026-11-04.json"

GEN = ('("generative AI" OR "generative artificial intelligence" OR "large language model" OR '
       '"large language models" OR ChatGPT OR GPT OR GPTs OR "GPT-4" OR LLM OR LLMs)')
LAB = ('("labor market" OR "labour market" OR employment OR unemployment OR occupation OR '
       'occupations OR occupational OR workforce OR jobs OR wages OR workers OR worker OR work OR '
       'freelancers OR freelancing OR productivity)')
QUERY = GEN + " AND " + LAB

# Rule R1: document types that cannot report an original study
KEEP_TYPES = {"article", "preprint", "report", "conference-paper", "book-chapter"}
TYPE_PRIORITY = {"article": 0, "conference-paper": 1, "book-chapter": 2, "report": 3, "preprint": 4}


def normalize(title):
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def fetch():
    """Re-run the search with page-based paging (the browser run used the same calls)."""
    import requests
    sel = ("id,doi,display_name,publication_year,type,cited_by_count,primary_location,language,"
           "authorships,publication_date")
    flt = "publication_year:2023-2026,title.search:" + QUERY
    recs, page = {}, 1
    while True:
        r = requests.get("https://api.openalex.org/works",
                         params={"filter": flt, "per-page": 200, "page": page, "select": sel,
                                 "sort": "cited_by_count:desc"}, timeout=60).json()
        for w in r.get("results", []):
            src = (w.get("primary_location") or {}).get("source") or {}
            au = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
            wid = w["id"].replace("https://openalex.org/", "")
            recs[wid] = {"id": wid, "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
                         "title": w.get("display_name"), "year": w.get("publication_year"),
                         "date": w.get("publication_date"), "type": w.get("type"),
                         "cited_by": w.get("cited_by_count"), "venue": src.get("display_name"),
                         "lang": w.get("language"), "first_author": au[0] if au else None,
                         "n_authors": len(au)}
        if len(r.get("results", [])) < 200:
            break
        page += 1
        time.sleep(1.2)  # boolean queries are limited to one request per second
    out = RAW / f"openalex_search_{time.strftime('%Y-%m-%d')}_rerun.json"
    json.dump({"meta": {"query_title_search": QUERY, "count": len(recs)}, "records": list(recs.values())},
              open(out, "w"), indent=0, ensure_ascii=False)
    print("records:", len(recs), "->", out)


def rules():
    d = json.load(open(SNAPSHOT))
    df = pd.DataFrame(d["records"])
    df["norm_title"] = df["title"].map(normalize)
    df["rule_decision"], df["rule_reason"] = "screen", ""
    bad_type = ~df["type"].isin(KEEP_TYPES)
    df.loc[bad_type, ["rule_decision", "rule_reason"]] = ["exclude", "R1 document type"]
    non_en = (df["rule_decision"] == "screen") & (df["lang"] != "en")
    df.loc[non_en, ["rule_decision", "rule_reason"]] = ["exclude", "R2 not English"]
    # R3: exact duplicates by normalized title; keep the published version, then the most cited
    df["type_rank"] = df["type"].map(TYPE_PRIORITY).fillna(9)
    cand = df[df["rule_decision"] == "screen"].sort_values(["norm_title", "type_rank", "cited_by"],
                                                          ascending=[True, True, False])
    dup = cand.duplicated("norm_title", keep="first")
    df.loc[cand.index[dup], ["rule_decision", "rule_reason"]] = ["exclude", "R3 duplicate title"]
    keep_id = cand[~dup].set_index("norm_title")["id"]
    df["duplicate_of"] = df["norm_title"].map(keep_id).where(df["rule_reason"] == "R3 duplicate title")
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "doi", "title", "year", "type", "venue", "cited_by", "first_author", "lang",
            "rule_decision", "rule_reason", "duplicate_of"]
    df[cols].to_csv(OUT / "records_all.csv", index=False)
    scr = df[df["rule_decision"] == "screen"].sort_values("id")
    print("identified:", len(df), "| excluded by rules:", (df["rule_decision"] == "exclude").sum(),
          df.loc[df["rule_decision"] == "exclude", "rule_reason"].value_counts().to_dict(),
          "| to title screening:", len(scr))
    # batches for title screening (fixed order by OpenAlex ID)
    n_batches = 5
    for k in range(n_batches):
        part = scr.iloc[k::n_batches][["id", "title", "year", "type", "venue"]]
        part.to_csv(OUT / f"title_screen_batch_{k + 1}.csv", index=False)


def prisma():
    """Screening counts (PRISMA 2020 flow) and the flow figure."""
    allr = pd.read_csv(OUT / "records_all.csv")
    ts = pd.read_csv(OUT / "title_screen_decisions.csv")
    ab = pd.read_csv(OUT / "abstract_screen_decisions.csv")
    studies = pd.read_csv(OUT / "included_studies.csv")
    rules_out = allr.loc[allr["rule_decision"] == "exclude", "rule_reason"].value_counts()
    inc = ab[ab["decision"] == "include"]
    out = {
        "identified_openalex": int(len(allr)),
        "excluded_by_rules": {k: int(v) for k, v in rules_out.items()},
        "title_screened": int(len(ts)),
        "title_excluded": int((ts["decision"] == "exclude").sum()),
        "title_exclusion_reasons": {k: int(v) for k, v in
                                    ts.loc[ts["decision"] == "exclude", "reason"].value_counts().items()},
        "abstract_screened": int(len(ab)),
        "abstract_excluded": int((ab["decision"] == "exclude").sum()),
        "abstract_exclusion_reasons": {k: int(v) for k, v in
                                       ab.loc[ab["decision"] == "exclude", "reason"].value_counts().items()},
        "records_included": int(len(inc)),
        "studies_from_search": int((studies["source"] == "search").sum()),
        "studies_from_other_sources": int((studies["source"] == "other").sum()),
        "studies_included": int(len(studies)),
        "studies_by_category": {k: int(studies["category"].str.contains(k).sum()) for k in ["C1", "C2", "C3", "C4"]},
    }
    json.dump(out, open(OUT / "prisma_counts.json", "w"), indent=2)
    print(json.dumps(out, indent=1))
    flow_figure(out)


def flow_figure(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "font.size": 7.2, "pdf.fonttype": 42, "axes.unicode_minus": False})
    edge, fill, accent, accent_fill = "#52514e", "#f3f2ee", "#2a78d6", "#eaf2fc"
    fig, ax = plt.subplots(figsize=(372.0 / 72.27, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(1, 99)
    ax.axis("off")

    def box(x, y, w, h, text, color=edge, face=fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    linewidth=0.7, edgecolor=color, facecolor=face))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=edge, lw=0.7, shrinkA=0, shrinkB=0,
                                    mutation_scale=7))

    names = {"E1": "not generative AI", "E2": "no work outcome", "E3": "education setting",
             "E4": "not empirical", "E5": "recruiting tools", "E6": "attitudes only",
             "E7": "model accuracy", "E8": "other reason", "E9": "no abstract"}

    def reasons(d):
        items = sorted(d.items(), key=lambda kv: -kv[1])
        top = [f"{names[k]} {v:,}" for k, v in items[:2]]
        nxt = [f"{names[k]} {v:,}" for k, v in items[2:4]]
        rest = sum(v for _, v in items[4:])
        if rest:
            nxt.append(f"further reasons {rest:,}")
        return "; ".join(top) + "\n" + "; ".join(nxt)

    r = c["excluded_by_rules"]
    lx, lw, rx, rw, h = 2, 34, 43, 55, 16
    rows = [80, 55, 30, 5]
    box(lx, rows[0], lw, h, f"Records identified in OpenAlex\ntitle search, 2023 to 2026\n(n = {c['identified_openalex']:,})")
    box(rx, rows[0], rw, h, f"Removed before screening (n = {sum(r.values()):,})\n"
        f"document type {r.get('R1 document type', 0):,}; duplicate title {r.get('R3 duplicate title', 0):,}\n"
        f"not English {r.get('R2 not English', 0):,}")
    box(lx, rows[1], lw, h, f"Titles screened\n(n = {c['title_screened']:,})")
    box(rx, rows[1], rw, h, f"Excluded at title stage (n = {c['title_excluded']:,})\n"
        + reasons(c["title_exclusion_reasons"]))
    box(lx, rows[2], lw, h, f"Abstracts screened\n(n = {c['abstract_screened']:,})")
    box(rx, rows[2], rw, h, f"Excluded at abstract stage (n = {c['abstract_excluded']:,})\n"
        + reasons(c["abstract_exclusion_reasons"]))
    box(lx, rows[3], lw, h, f"Studies included (n = {c['studies_included']:,})\n"
        f"{c['studies_from_search']:,} studies from {c['records_included']:,} records\n"
        f"plus {c['studies_from_other_sources']:,} from other sources", color=accent, face=accent_fill)
    box(rx, rows[3], rw, h, f"Studies from other sources (n = {c['studies_from_other_sources']:,})\n"
        "data sources of this paper and\nreference lists of included studies")
    for y0, y1 in zip(rows[:-1], rows[1:]):
        arrow(lx + lw / 2, y0 - 0.6, lx + lw / 2, y1 + h + 0.6)
    for y in rows[:3]:
        arrow(lx + lw + 0.6, y + h / 2, rx - 0.6, y + h / 2)
    arrow(rx - 0.6, rows[3] + h / 2, lx + lw + 0.6, rows[3] + h / 2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(ROOT / "output/figures/fig_prisma.pdf")
    fig.savefig(ROOT / "output/figures/fig_prisma.png", dpi=200)
    plt.close(fig)


def studies():
    """Merge versions of one study among the included records and add the studies identified
    from other sources (docs/other_sources.csv)."""
    from rapidfuzz import fuzz
    rec = pd.read_csv(OUT / "records_all.csv")
    ab = pd.read_csv(OUT / "abstract_screen_decisions.csv")
    inc = ab[ab["decision"] == "include"].merge(
        rec[["id", "doi", "title", "year", "type", "venue", "cited_by", "first_author"]], on="id")
    inc["norm"] = inc["title"].map(normalize)
    inc["surname"] = inc["first_author"].fillna("").str.split().str[-1].str.lower()
    inc["type_rank"] = inc["type"].map(TYPE_PRIORITY).fillna(9)
    inc = inc.sort_values(["type_rank", "cited_by"], ascending=[True, False]).reset_index(drop=True)
    group = list(range(len(inc)))
    for i in range(len(inc)):
        for j in range(i):
            same_author = inc.at[i, "surname"] == inc.at[j, "surname"] and inc.at[i, "surname"] != ""
            if same_author and fuzz.token_sort_ratio(inc.at[i, "norm"], inc.at[j, "norm"]) >= 85:
                group[i] = group[j]
                break
    # versions with different titles, merged after manual review (docs/study_merges.csv)
    merges = pd.read_csv(ROOT / "docs/study_merges.csv")
    pos = {rid: k for k, rid in enumerate(inc["id"])}
    for _, m in merges.iterrows():
        if m["keep"] in pos and m["merge"] in pos:
            target = group[pos[m["keep"]]]
            src = group[pos[m["merge"]]]
            group = [target if g == src else g for g in group]
    inc["group"] = group
    rows = []
    for g, sub in inc.groupby("group", sort=False):
        lead = sub.iloc[0]
        rows.append({"study": f"S{len(rows) + 1:03d}", "source": "search", "id": lead["id"],
                     "records": ";".join(sub["id"]), "first_author": lead["first_author"],
                     "year": int(lead["year"]), "title": lead["title"], "venue": lead["venue"],
                     "doi": lead["doi"], "cited_by": int(sub["cited_by"].max()),
                     "category": ";".join(sorted(set(";".join(sub["category"].fillna("")).split(";")) - {""})),
                     "design": lead["design"], "finding": lead["finding"]})
    other = pd.read_csv(ROOT / "docs/other_sources.csv")
    for _, r in other.iterrows():
        rows.append({"study": f"S{len(rows) + 1:03d}", "source": "other", "id": "", "records": "",
                     "first_author": r["first_author"], "year": int(r["year"]), "title": r["title"],
                     "venue": r["venue"], "doi": r["doi"], "cited_by": None, "category": r["category"],
                     "design": r["design"], "finding": r["finding"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "included_studies.csv", index=False)
    print("included records:", len(inc), "studies from search:", (out["source"] == "search").sum(),
          "from other sources:", (out["source"] == "other").sum())


def checkbook():
    """Blind sample for a human check of the AI-assisted screening: 50 records included at the
    abstract stage, 25 excluded at the abstract stage, 25 excluded at the title stage."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    rec = pd.read_csv(OUT / "records_all.csv")
    ts = pd.read_csv(OUT / "title_screen_decisions.csv")
    ab = pd.read_csv(OUT / "abstract_screen_decisions.csv")
    a_inc = ab[ab["decision"] == "include"].sample(n=50, random_state=20261104)
    a_exc = ab[ab["decision"] == "exclude"].sample(n=25, random_state=20261104)
    t_exc = ts[ts["decision"] == "exclude"].sample(n=25, random_state=20261104)
    key = pd.concat([a_inc.assign(stage="abstract"), a_exc.assign(stage="abstract"),
                     t_exc.assign(stage="title")])[["id", "decision", "reason", "stage"]]
    key = key.sample(frac=1, random_state=7).reset_index(drop=True)
    key = key.merge(rec[["id", "title", "year", "venue", "doi"]], on="id", how="left")
    key.insert(0, "item", range(1, len(key) + 1))
    key.to_csv(OUT / "screening_check_answer_key.csv", index=False)
    wb = Workbook()
    ws = wb.active
    ws.title = "Screening"
    ws["A1"] = "Screening check: decide include or exclude for each record using docs/search_protocol.md"
    ws["A1"].font = Font(bold=True)
    head = ["#", "Title", "Year", "Venue", "DOI or OpenAlex ID", "Your decision", "Reason code (if exclude)"]
    for j, h in enumerate(head, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
    dv = DataValidation(type="list", formula1='"include,exclude"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, r in key.iterrows():
        row = 4 + i
        vals = [r["item"], r["title"], r["year"], r["venue"],
                r["doi"] if isinstance(r["doi"], str) else "https://openalex.org/" + r["id"]]
        for j, v in enumerate(vals, start=1):
            ws.cell(row=row, column=j, value=v).alignment = Alignment(wrap_text=(j == 2), vertical="top")
        dv.add(ws.cell(row=row, column=6))
    for col, w in zip("ABCDEFG", [5, 80, 7, 30, 34, 14, 22]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A4"
    wb.save(OUT / "screening_check.xlsx")
    print("screening check workbook:", len(key), "records")


def checkstats():
    """Agreement between the returned screening check and the AI-assisted decisions."""
    import openpyxl
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(OUT / "screening_check_answer_key.csv")
    ws = openpyxl.load_workbook(OUT / "screening_check_returned.xlsx", data_only=True)["Screening"]
    got = {r[0]: (r[5] or "").strip().lower() for r in ws.iter_rows(min_row=4, values_only=True) if r[0]}
    key["human"] = key["item"].map(got)
    k = key[key["human"].isin(["include", "exclude"])]
    out = {"n": int(len(k)), "agreement": float((k["human"] == k["decision"]).mean()),
           "kappa": float(cohen_kappa_score(k["human"], k["decision"]))}
    json.dump(out, open(OUT / "screening_check_agreement.json", "w"), indent=2)
    print(out)


if __name__ == "__main__":
    {"fetch": fetch, "rules": rules, "studies": studies, "prisma": prisma, "checkbook": checkbook,
     "checkstats": checkstats}[MODE]()
