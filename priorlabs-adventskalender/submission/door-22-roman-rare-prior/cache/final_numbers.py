import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for s in (2402, 2403, 2404):
    j = (ROOT / "reports" / "train" / f"rare3-seed-{s}.jsonl").read_text().strip().splitlines()
    rows = [json.loads(l) for l in j if '"event": "epoch"' in l]
    first, last = rows[0], rows[-1]
    ck = [json.loads(l) for l in j if '"event": "checkpoint"' in l]
    print(f"seed {s}: epochs {len(rows)} loss {first['epoch_loss']:.4f} -> {last['epoch_loss']:.4f} wall {last['elapsed_s']:.1f}s")
    for c in ck:
        print(f"  step {c['step']}: sha256 {c['sha256']}")