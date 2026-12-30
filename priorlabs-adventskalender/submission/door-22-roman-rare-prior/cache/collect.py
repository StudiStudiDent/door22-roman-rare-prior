"""Extract run metadata from rare3 manifests/logs; compute checkpoint SHA-256."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
man = sorted((ROOT / "reports" / "train").glob("rare3-seed-*.manifest.json"))
for m in man:
    d = json.loads(m.read_text())
    keys = ("tag", "mode", "seed", "epochs", "steps_per_epoch", "total_updates",
            "wall_time_s", "device", "device_detail", "config_hash", "checkpoints",
            "final_loss", "losses")
    slim = {k: d.get(k) for k in keys if k in d}
    print("==", m.name)
    print(json.dumps(slim, indent=1)[:1200])
    print()

print("--- checkpoint sha256 (recomputed) ---")
for p in sorted((ROOT / "checkpoints" / "rare3").glob("seed-*/step-*.pt")):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    side = p.with_suffix(p.suffix + ".sha256")
    recorded = side.read_text().strip() if side.exists() else "?"
    print(f"{p.relative_to(ROOT)}  recomputed={h[:16]}…  sidecar={'match' if recorded.startswith(h[:16]) else recorded[:16]}")

print("--- jsonl tails ---")
for j in sorted((ROOT / "reports" / "train").glob("rare3-seed-*.jsonl")):
    lines = j.read_text().strip().splitlines()
    print("==", j.name, f"({len(lines)} lines)")
    for ln in lines[-2:]:
        print(" ", ln[:300])