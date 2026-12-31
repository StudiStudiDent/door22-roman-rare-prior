"""Door 17 — Paket K: Repro-Skript (Probe-Run + Multi-Episode-Run).

Baut aus ``data/expert.parquet`` den kompletten Verifikations-Pfad in ein
eigenes ``reports/repro_<ts>/``-Verzeichnis:

1. **Probe-Run** — ``src/predict.py --probe`` (REST-Round-Trip, T1-Token):
   ``predict_probe.json`` (wall_s, classes, probas_shape, calls_ledger).
2. **Multi-Episode-Run** — ``src/run_live.py`` (6 Episoden × ControlLoop):
   ``live_all.gif`` (Kachel), ``live_frames/episode_<k>.gif``, ``loop_meta.json``.
3. **Closed-Loop-Eval** — ``src/eval.py --live``: Accuracy vs. Ground-Truth,
   Confidence-Durchschnitt → ``eval_live.json``.
4. **Manifest-Kopie** — ``data/manifest.json`` → ``manifest.json``.
5. **sha256-Liste** — ``sha256.txt`` über alle Dateien des Verzeichnisses
   (``hash_reports()``: sortierte ``"<sha256>  <relpath>"``-Zeilen;
   ``sha256.txt`` selbst bleibt außerhalb der Liste).

``--no-live``: nur Probe + Manifest + sha256 (Rate-Limit/Budget-schonend).

CLI: ``.venv/bin/python scripts/repro.py [--reports reports] [--no-live]``.
Exit non-zero bei Step-Failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

__all__ = ["hash_reports", "sha256_text", "run_repro", "main"]


def hash_reports(reports_dir: Path) -> list[str]:
    """sha256-Liste über ``reports_dir`` (sortiert, ``"<sha256>  <relpath>"``).

    Rekursiv; Verzeichnisse werden übersprungen. Reine Datei-Funktion —
    mit tmp-Files testbar (tests/test_verify.py).
    """
    reports_dir = Path(reports_dir)
    rows: list[str] = []
    for p in sorted(reports_dir.rglob("*")):
        if not p.is_file():
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(f"{digest}  {p.relative_to(reports_dir).as_posix()}")
    return rows


def sha256_text(reports_dir: Path) -> str:
    """sha256-Liste als Text (Zeilen + finaler Newline) — ``sha256.txt``-Inhalt."""
    return "\n".join(hash_reports(reports_dir)) + "\n"


def _run(cmd: list[str], cwd: Path, out_path: Path) -> None:
    """Subprocess mit stdout→out_path (auditierbarer Log) + Fehler-Check."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    tail = (proc.stdout or "")[-4000:] + (("\n" + (proc.stderr or "")[-2000:])
                                          if proc.stderr else "")
    out_path.write_text(tail + "\n")
    if proc.returncode != 0:
        raise SystemExit(f"repro: {' '.join(cmd)} exit {proc.returncode}\n{tail}")


def run_repro(reports_dir: Path, no_live: bool = False) -> Path:
    """Probe-Run + (optional) Live-Run + Manifest-Kopie + sha256.txt.

    Returns
    -------
    Path
        ``reports_dir/repro_<ts>/`` mit ``predict_probe.json``, (``live_all.gif``,
        ``eval_live.json``, ``live_frames/``), ``manifest.json``, ``sha256.txt``,
        ``repro_meta.json`` (Steps, Artefakt-Pfade).
    """
    reports_dir = Path(reports_dir)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = reports_dir / f"repro_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")

    steps: dict[str, str] = {}

    # 1) Probe-Run: src/predict.py --probe → predict_probe.json
    _run([py, "src/predict.py", "--probe", "--reports", str(out_dir)],
         cwd=ROOT, out_path=out_dir / "probe.log")
    steps["probe"] = "predict_probe.json"

    # 2) Multi-Episode-Run: src/run_live.py → live_all.gif + loop_meta.json
    if not no_live:
        _run([py, "src/run_live.py", "--reports", str(out_dir)],
             cwd=ROOT, out_path=out_dir / "live.log")
        steps["live"] = "live_all.gif"

        # 3) Closed-Loop-Eval: src/eval.py --live → eval_live.json
        _run([py, "src/eval.py", "--live", "--reports", str(out_dir)],
             cwd=ROOT, out_path=out_dir / "eval.log")
        steps["eval"] = "eval_live.json"
    else:
        steps["live"] = "(skipped: --no-live)"
        steps["eval"] = "(skipped: --no-live)"

    # 3) Manifest-Kopie
    shutil.copyfile(ROOT / "data" / "manifest.json", out_dir / "manifest.json")
    steps["manifest"] = "manifest.json"

    # … 4) sha256-Liste als Zwei-Pass-Schwanz: Scan vor sha256.txt-Write
    # (Liste ohne sha256.txt; repro_meta referenziert sie trotzdem)
    rows = hash_reports(out_dir)
    (out_dir / "sha256.txt").write_text(sha256_text(out_dir))
    steps["sha256"] = f"sha256.txt ({len(rows)} files + sha256.txt)"

    # … 5) repro_meta (Artefakt-Liste; sha256.txt wird hier referenziert,
    # landet aber erst als Schwanz-Write auf der Platte)
    repro_meta = {
        "ts": ts,
        "no_live": no_live,
        "steps": steps,
        "artifacts": sorted(
            p.relative_to(out_dir).as_posix()
            for p in out_dir.rglob("*")
            if p.is_file() and p.name != "sha256.txt"),
    }
    (out_dir / "repro_meta.json").write_text(json.dumps(repro_meta, indent=2) + "\n")

    print(json.dumps(repro_meta, indent=2))
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Door 17 — Repro (Probe + Live-Run + sha256)")
    ap.add_argument("--reports", type=Path, default=ROOT / "reports",
                    help="Reports-Verzeichnis (default: reports/)")
    ap.add_argument("--no-live", action="store_true",
                    help="Live-Run überspringen (nur Probe + Manifest + sha256)")
    args = ap.parse_args()
    out = run_repro(args.reports, no_live=args.no_live)
    print(f"repro dir: {out}")


if __name__ == "__main__":
    main()