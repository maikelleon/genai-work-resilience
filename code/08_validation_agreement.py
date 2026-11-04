"""Step 8. Inter-coder agreement on the blind validation sample (60 IWAs, 12 per
primary code). Cohen's kappa for each pair (primary coding, coder A, coder B) with
bootstrap 95 percent intervals (items resampled), Fleiss' kappa for all three,
agreement on borderline versus clear items, confusion matrices, and the list of
disagreements for adjudication.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
KEY = Path(sys.argv[2])
RET = ROOT / "output/validation/returned"
TAB = ROOT / "output/tables"
CATS = ["P", "J", "S", "C", "R"]


def read_codes(path):
    """Returned codes: a workbook (sheet Coding, rows from 5) or its CSV extract."""
    if path.suffix == ".csv":
        return pd.read_csv(path, keep_default_na=False)
    ws = openpyxl.load_workbook(path, data_only=True)["Coding"]
    rows = [r for r in ws.iter_rows(min_row=5, max_row=ws.max_row, values_only=True) if r[0] is not None]
    return pd.DataFrame(rows, columns=["item", "title", "code", "note"])


def boot_kappa(a, b, rng, reps=2000):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ks = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if len(set(a[i]) | set(b[i])) > 1:
            ks.append(cohen_kappa_score(a[i], b[i], labels=CATS))
    return np.percentile(ks, [2.5, 97.5])


def main():
    key = pd.read_csv(KEY / "iwa_validation_answer_key.csv")
    m = read_codes(RET / "coder_A_codes.csv")  # the author
    c = read_codes(RET / "coder_B_codes.csv")  # second coder
    assert (m["title"].values == key["title"].values).all() and (c["title"].values == key["title"].values).all()
    df = key.assign(coder_a=m["code"].str.strip().values, coder_b=c["code"].str.strip().values)
    rng = np.random.default_rng(20261103)

    pairs = {"Coder A vs primary": ("coder_a", "code"), "Coder B vs primary": ("coder_b", "code"),
             "Coder A vs coder B": ("coder_a", "coder_b")}
    out = {"n_items": int(len(df)), "pairs": {}}
    for name, (a, b) in pairs.items():
        k = cohen_kappa_score(df[a], df[b], labels=CATS)
        lo, hi = boot_kappa(df[a], df[b], rng)
        sub = {}
        for lab, mask in [("borderline", df["borderline"] == 1), ("clear", df["borderline"] == 0)]:
            sub[lab] = {"n": int(mask.sum()), "agreement": float((df.loc[mask, a] == df.loc[mask, b]).mean())}
        out["pairs"][name] = {"kappa": float(k), "lo": float(lo), "hi": float(hi),
                              "agreement": float((df[a] == df[b]).mean()), **sub}
    table = aggregate_raters(df[["code", "coder_a", "coder_b"]].to_numpy())[0]
    out["fleiss_three"] = float(fleiss_kappa(table, method="fleiss"))
    out["all_three_agree"] = float(((df["code"] == df["coder_a"]) & (df["code"] == df["coder_b"])).mean())
    # majority (two of three) code and where the humans jointly depart from the primary code
    def majority(r):
        vals = [r["code"], r["coder_a"], r["coder_b"]]
        best = max(set(vals), key=vals.count)
        return best if vals.count(best) >= 2 else "none"
    df["majority"] = df.apply(majority, axis=1)
    df["humans_agree_against_primary"] = (df["coder_a"] == df["coder_b"]) & (df["coder_a"] != df["code"])
    df["humans_match_alt"] = (df["borderline"] == 1) & (df["coder_a"] == df["alt_code"]) & (df["coder_b"] == df["alt_code"])
    out["humans_agree_against_primary"] = int(df["humans_agree_against_primary"].sum())
    out["per_category_primary_agreement"] = {
        k: {"coder_a": float((df.loc[df["code"] == k, "coder_a"] == k).mean()),
            "coder_b": float((df.loc[df["code"] == k, "coder_b"] == k).mean())} for k in CATS}
    for who in ["coder_a", "coder_b"]:
        cm = pd.DataFrame(confusion_matrix(df["code"], df[who], labels=CATS), index=[f"primary {k}" for k in CATS],
                          columns=[f"{who} {k}" for k in CATS])
        cm.to_csv(TAB / f"validation_confusion_{who}.csv")
    dis = df[(df["coder_a"] != df["code"]) | (df["coder_b"] != df["code"]) | (df["coder_a"] != df["coder_b"])]
    dis[["item", "IWA", "title", "code", "alt_code", "borderline", "coder_a", "coder_b", "majority",
         "humans_agree_against_primary"]].to_csv(TAB / "validation_disagreements.csv", index=False)
    adj = df.loc[df["majority"].isin(CATS) & (df["majority"] != df["code"]), ["IWA", "title", "code", "majority"]]
    adj.rename(columns={"code": "primary_code", "majority": "adjudicated_code"}) \
        .to_csv(ROOT / "output/intermediate/iwa_adjudications.csv", index=False)
    out["n_adjudicated_changes"] = int(len(adj))
    with open(TAB / "validation_agreement.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))
    pd.set_option("display.width", 220)
    print(dis[["item", "title", "code", "alt_code", "borderline", "coder_a", "coder_b", "majority"]].to_string(index=False))
    for who in ["coder_a", "coder_b"]:
        print(pd.read_csv(TAB / f"validation_confusion_{who}.csv", index_col=0).to_string())


if __name__ == "__main__":
    main()
