"""Repro verification: checkpoint sidecar hashes + weights.sha256 wiring (I3).

Contract (plan §5 Zeile F / voice §5):
- ``python -m src.verify --weights-check [--manifest ...]`` — verify every file
  listed in ``reports/weights.sha256`` against live bytes; fail on any mismatch.
- ``python -m src.verify --weights-update`` — rewrite ``reports/weights.sha256``
  from the training sidecars (``<pt>.sha256``), covering every ``checkpoints/**/*.pt``.
- ``weights.sha256`` lines: ``<path>:<sha256>`` (one per line, trailing newline),
  same layout as ``checkpoints/{mode}/seed-{seed}/step-{N}.pt``.
- ``--input-digests`` — sha256 of the input parquets (``data/*.parquet``), used
  by eval manifests (voice §5 item 5: eval manifest binds input digests).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
WEIGHTS_LIST = ROOT / "reports" / "weights.sha256"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sidecar_sha(pt: Path) -> str | None:
    side = pt.with_suffix(pt.suffix + ".sha256")
    if side.exists():
        return side.read_text().split()[0]
    return None


def iter_checkpoints() -> list[Path]:
    return sorted(CHECKPOINTS.glob("*/seed-*/step-*.pt"))


def update_weights_list() -> int:
    """Rewrite reports/weights.sha256 from sidecars for every checkpoint."""
    entries: list[tuple[str, str]] = []
    for pt in iter_checkpoints():
        sha = _sidecar_sha(pt) or sha256_file(pt)
        entries.append((str(pt.relative_to(ROOT)), sha))
    WEIGHTS_LIST.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS_LIST.write_text("\n".join(f"{p}:{s}" for p, s in entries) + "\n")
    print(f"wrote {WEIGHTS_LIST.relative_to(ROOT)} ({len(entries)} entries)")
    return len(entries)


def check_weights_list() -> bool:
    """Verify every weights.sha256 entry against live bytes. True if all match."""
    if not WEIGHTS_LIST.exists():
        print(f"FAIL {WEIGHTS_LIST.relative_to(ROOT)} missing")
        return False
    ok = True
    n = 0
    for line in WEIGHTS_LIST.read_text().splitlines():
        if not line.strip():
            continue
        rel, _, want = line.partition(":")
        pt = ROOT / rel
        if not pt.exists():
            print(f"FAIL {rel} (missing)")
            ok = False
            continue
        got = sha256_file(pt)
        n += 1
        if got == want:
            print(f"OK   {rel}")
        else:
            print(f"FAIL {rel} (want {want}, got {got})")
            ok = False
    # completeness: every checkpoint on disk must be listed (repo-relative)
    listed = {ln.partition(":")[0] for ln in WEIGHTS_LIST.read_text().splitlines() if ln.strip()}
    for pt in iter_checkpoints():
        rel = str(pt.relative_to(ROOT))
        if rel not in listed:
            print(f"FAIL {rel} (checkpoint not listed in weights.sha256)")
            ok = False
    print(f"weights.sha256: {'all entries match' if ok else 'mismatch'} ({n} entries)")
    return ok


def input_digests() -> dict[str, str]:
    """sha256 of the frozen input parquets (voice §5 item 5: eval binds inputs)."""
    out: dict[str, str] = {}
    for pq in sorted((ROOT / "data").glob("*.parquet")):
        out[pq.name] = sha256_file(pq)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-check", action="store_true", help="verify reports/weights.sha256")
    ap.add_argument("--weights-update", action="store_true", help="rewrite it from sidecars")
    ap.add_argument("--input-digests", action="store_true", help="sha256 of data/*.parquet as json")
    args = ap.parse_args(argv)
    if args.weights_update:
        update_weights_list()
        return 0
    if args.weights_check:
        return 0 if check_weights_list() else 1
    if args.input_digests:
        import json
        print(json.dumps(input_digests(), indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
