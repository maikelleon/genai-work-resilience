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
  python -I code/09_literature_search.py <root> fetch    # re-run the search (needs network)
  python -I code/09_literature_search.py <root> rules    # deterministic screening rules
  python -I code/09_literature_search.py <root> prisma   # counts after title/abstract screening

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
    allr = pd.read_csv(OUT / "records_all.csv")
    ts = pd.read_csv(OUT / "title_screen_decisions.csv")
    ab = pd.read_csv(OUT / "abstract_screen_decisions.csv")
    other = pd.read_csv(OUT / "other_sources.csv") if (OUT / "other_sources.csv").exists() else None
    out = {
        "identified_openalex": int(len(allr)),
        "excluded_by_rules": allr.loc[allr["rule_decision"] == "exclude", "rule_reason"].value_counts().to_dict(),
        "title_screened": int(len(ts)),
        "title_excluded": int((ts["decision"] == "exclude").sum()),
        "abstract_screened": int(len(ab)),
        "abstract_excluded": int((ab["decision"] == "exclude").sum()),
        "abstract_exclusion_reasons": ab.loc[ab["decision"] == "exclude", "reason"].value_counts().to_dict(),
        "included_openalex": int((ab["decision"] == "include").sum()),
    }
    inc = ab[ab["decision"] == "include"]
    out["included_by_category"] = inc["category"].value_counts().to_dict()
    if other is not None:
        out["other_sources_included"] = int(len(other))
    json.dump(out, open(OUT / "prisma_counts.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "rules": rules, "prisma": prisma}[MODE]()
