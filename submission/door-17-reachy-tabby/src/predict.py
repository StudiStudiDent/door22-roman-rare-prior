"""Door 17 — REST-Round-Trip: predict auf Expert-Data (Paket E).

``run_predict(x_train, y_train, x_test, task=None)`` — dünne Umwicklung um
``TabPfnV4Client.predict`` (task "classification", x/y-Spalten f0..f9/y).

CLI ``--probe``: baut aus ``data/expert.parquet`` (x_train = rows[:300],
y_train = labels, x_test = letzte 3 Zeilen) → ``client.predict`` →
``reports/predict_probe.json`` mit wall_s, classes, probas_shape, n_calls,
calls_ledger, ts.

Token: ``TABPFN_TOKEN`` env, sonst Repo-Root ``.env`` (Review-P1:
``.env.example`` im Submission-Root dokumentiert das Format).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

# Ensure repo root is on sys.path so ``src.X`` imports work when running
# ``python src/predict.py`` from the submission dir.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.tabpfn4_rest import TabPfnV4Client

__all__ = ["run_predict", "main"]

#: Klassen-Skala (plan §2.2): Move-Klasse 0..K-1 als int.
K_CLASSES = 6


def run_predict(x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame,
                task: str | None = None, client: TabPfnV4Client | None = None) -> dict:
    """Round-Trip: train (f0..f9, y) + test (f0..f9) → probabilities.

    Dünne Umwicklung um ``TabPfnV4Client.predict`` (task "classification",
    classes = int-Skala). ``task`` überschreibt "classification" (Moment:
    nur classification). Returns: probabilities, classes, wall_s, calls,
    metadata (+ timings, rows, input_hash vom Client).
    """
    if task is None:
        task = "classification"
    if client is None:
        client = TabPfnV4Client(fallback_token=True)
    out = client.predict(x_train, y_train, x_test, task=task)
    return {
        "probabilities": out["probabilities"],
        "classes": out["classes"],
        "wall_s": out["wall_s"],
        "calls": out["calls"],
        "metadata": out["metadata"],
        "timings": out["timings"],
        "rows": out["rows"],
        "input_hash": out["input_hash"],
    }


def _probe(data_path: Path, reports_dir: Path,
           client: TabPfnV4Client | None = None) -> dict:
    """``--probe``: expert.parquet → REST-Predict → reports/predict_probe.json.

    ``client``: optional injizierter Client (Tests: MockTransport; Default:
    ``TabPfnV4Client()`` — Token via ``load_token`` (T1, sonst T2-Fallback).
    """
    df = pd.read_parquet(data_path)
    cols = [f"f{i}" for i in range(10)]
    x_train = df.iloc[:300][cols].reset_index(drop=True)
    y_train = df.iloc[:300]["y"].reset_index(drop=True)
    x_test = df.iloc[-3:][cols].reset_index(drop=True)

    if client is None:
        client = TabPfnV4Client(fallback_token=True)
    t0 = pd.Timestamp.now()
    out = client.predict(x_train, y_train, x_test, task="classification")
    ts = t0.isoformat()

    probas = out["probabilities"]
    # Shape-Verifikation: n_test × K, K = len(classes)
    shape = [len(probas), len(probas[0]) if probas else 0]
    k = len(out["classes"]) if out["classes"] else 0
    n_calls = len(out["calls"])

    report = {
        "wall_s": out["wall_s"],
        "classes": out["classes"],
        "probas_shape": shape,
        "n_calls": n_calls,
        "calls_ledger": out["calls"],
        "ts": ts,
        "rows": out["rows"],
        "input_hash": out["input_hash"],
        # Verifikation: wall_s < 10 s, Shape [n_test × K], classes int
        "checks": {
            "wall_s_under_10": out["wall_s"] < 10.0,
            "shape_matches": shape == [3, k],
            "classes_int": all(isinstance(c, (int,)) for c in out["classes"]),
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "predict_probe.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    """CLI: ``python src/predict.py --probe`` → reports/predict_probe.json."""
    import argparse

    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Door 17 — REST-Round-Trip (Paket E)")
    ap.add_argument("--probe", action="store_true",
                    help="x_train=rows[:300], x_test=letzte 3 aus data/expert.parquet")
    ap.add_argument("--data", type=Path, default=root / "data" / "expert.parquet",
                    help="Parquet-Pfad (default: data/expert.parquet)")
    ap.add_argument("--reports", type=Path, default=root / "reports",
                    help="Reports-Verzeichnis (default: reports/)")
    args = ap.parse_args()

    if not args.probe:
        ap.print_help()
        return

    report = _probe(args.data, args.reports)
    print(json.dumps(report, indent=2))
    if not all(report["checks"].values()):
        raise SystemExit(f"probe checks failed: {report['checks']}")


if __name__ == "__main__":
    main()