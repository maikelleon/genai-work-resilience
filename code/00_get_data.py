"""Step 0. Prepare data_raw/ for the pipeline.

1. Download the two inputs whose licenses do not allow redistribution here, at the
   exact commits used in the paper:
     AIOE and language-modeling AIOE (Felten, Raj, and Seamans; no license file):
       https://github.com/AIOE-Data/AIOE at commit adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1
     Teleworkability (Dingel and Neiman 2020; GPL-3.0):
       https://github.com/jdingel/DingelNeiman-workathome at commit 3ebab4f646ed45b01162ecd7794f00a518932c53
2. Unzip the bundled O*NET 31.0 database and the OEWS national files.
3. Check every input against the SHA-256 hashes in DATA_MANIFEST.tsv.

Usage: python -I code/00_get_data.py [<root>]
"""
import sys
import hashlib
import zipfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"

FETCH = {
    "aioe/AIOE_DataAppendix.xlsx":
        ("AIOE-Data/AIOE", "adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1", "AIOE_DataAppendix.xlsx"),
    "aioe/Language Modeling AIOE and AIIE.xlsx":
        ("AIOE-Data/AIOE", "adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1", "Language Modeling AIOE and AIIE.xlsx"),
    "dn/onet_to_BLS_crosswalk/output/onet_teleworkable_blscodes.csv":
        ("jdingel/DingelNeiman-workathome", "3ebab4f646ed45b01162ecd7794f00a518932c53",
         "onet_to_BLS_crosswalk/output/onet_teleworkable_blscodes.csv"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    for rel, (repo, commit, path) in FETCH.items():
        dest = RAW / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)

    onet = RAW / "onet/db_31_0_csv"
    if not (onet / "work_context.csv").exists():
        with zipfile.ZipFile(RAW / "onet/onet_db_31_0_csv.zip") as z:
            z.extractall(RAW / "onet")
    for yy in range(19, 26):
        target = RAW / f"bls/oesm{yy}"
        if not target.exists():
            with zipfile.ZipFile(RAW / f"bls/oesm{yy}nat.zip") as z:
                z.extractall(target)

    bad = []
    lines = (ROOT / "DATA_MANIFEST.tsv").read_text().splitlines()[1:]
    for line in lines:
        rel, size, digest = line.split("\t")[:3]
        p = RAW / rel
        if not p.exists():
            bad.append(f"missing: {rel}")
        elif sha256(p) != digest:
            bad.append(f"hash mismatch: {rel}")
    if bad:
        print("\n".join(bad))
        sys.exit(1)
    print(f"all {len(lines)} inputs present and verified")


if __name__ == "__main__":
    main()
