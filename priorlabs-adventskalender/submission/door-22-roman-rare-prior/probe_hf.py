"""Probe HF dataset info for pinned revision & meta file."""
import json, urllib.request

REV = "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
API = f"https://huggingface.co/api/datasets/RGES-PIT/MachineLearning/tree/{REV}?recursive=true"
with urllib.request.urlopen(API, timeout=30) as r:
    entries = json.load(r)
for e in entries:
    name = e.get("path", "")
    if "meta" in name.lower() or name.endswith(".parquet"):
        print(json.dumps(e, indent=1)[:1200])
print("--- total parquet entries:", sum(1 for e in entries if e["path"].endswith(".parquet")))
# also fetch dataset ref info to confirm revision exists
API2 = "https://huggingface.co/api/datasets/RGES-PIT/MachineLearning/refs"
with urllib.request.urlopen(API2, timeout=30) as r:
    refs = json.load(r)
print(json.dumps(refs, indent=1)[:2000])
