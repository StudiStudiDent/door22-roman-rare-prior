"""Download pinned meta parquet + verify sha256/size, then probe schema."""
import hashlib, json, os, sys
from pathlib import Path

WS = Path("/Users/julius/Documents/hobby/priorlabs-adventskalender/submission/door-22-roman-rare-prior")
REV = "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
FILE = "RMDC26_ML_Data_meta.parquet"
EXPECT_SHA = "aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba"
EXPECT_SIZE = 149194446
CACHE = WS / "cache" / "hf"

def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def verify(path):
    size = os.path.getsize(path)
    digest = sha256(path)
    ok = (size == EXPECT_SIZE) and (digest == EXPECT_SHA)
    print("verify:", path, "size=", size, "sha256=", digest, "OK" if ok else "MISMATCH")
    return ok

def resolve_url():
    return f"https://huggingface.co/datasets/RGES-PIT/MachineLearning/resolve/{REV}/{FILE}"

local = None
try:
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(
        repo_id="RGES-PIT/MachineLearning", repo_type="dataset",
        filename=FILE, revision=REV, cache_dir=str(CACHE),
    )
    print("hf_hub_download ->", local)
except Exception as e:
    print("hf_hub_download failed:", repr(e))

if local is None:
    # fallback: revision-pinned resolve download
    local = str(CACHE / "resolve" / FILE)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if not (os.path.exists(local) and sha256(local) == EXPECT_SHA):
        import urllib.request
        req = urllib.request.Request(resolve_url(), headers={"User-Agent": "door22-A"})
        with urllib.request.urlopen(req, timeout=120) as r, open(local + ".part", "wb") as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
        os.replace(local + ".part", local)
    print("resolve ->", local)

if not verify(local):
    sys.exit("HASH/SIZE CHECK FAILED")

import pyarrow.parquet as pq
pf = pq.ParquetFile(local)
print("rows:", pf.metadata.num_rows, "cols:", pf.metadata.num_columns)
sch = pf.schema_arrow
for f in sch:
    print(f.name, "|", f.type)
