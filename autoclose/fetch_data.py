"""Download the public ULB credit card fraud dataset from OpenML (id 1597) and verify it.

Source: Dal Pozzolo, Caelen, Johnson, Bontempi (2015), via https://www.openml.org/d/1597.
The file is not committed to this repo. It is cached in data/.
"""
import hashlib
import io
import pathlib
import urllib.request

import pandas as pd

URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
MD5 = "178bcf9bb1f31a3dfe12d0e577884add"
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
ARFF = DATA / "creditcard.arff"
PARQ = DATA / "creditcard.parquet"


def fetch() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    if not ARFF.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "autoclose-bench/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r:
            ARFF.write_bytes(r.read())
    md5 = hashlib.md5(ARFF.read_bytes()).hexdigest()
    if md5 != MD5:
        raise SystemExit(f"md5 mismatch {md5} != {MD5}")
    if PARQ.exists():
        return pd.read_parquet(PARQ)
    text = ARFF.read_text()
    cols, body = [], None
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if s.lower().startswith("@attribute"):
            cols.append(s.split()[1].strip("'\""))
        if s.lower() == "@data":
            body = "\n".join(text.splitlines()[i + 1 :])
            break
    df = pd.read_csv(io.StringIO(body), header=None, names=cols)
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
    df.to_parquet(PARQ)
    return df


if __name__ == "__main__":
    df = fetch()
    print(df.shape, int(df["Class"].sum()), "fraud", round(df["Amount"].sum(), 2), "total amount")
