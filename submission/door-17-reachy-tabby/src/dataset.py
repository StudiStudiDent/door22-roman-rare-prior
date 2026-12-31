"""Door 17 — Dataset builder: parquet + manifest (Paket D).

Output: ``data/expert.parquet`` (Spalten f0..f9, y) + ``data/manifest.json``
{rows, classes, class_counts, seed, data_hash (sha256 der parquet-bytes)}.

API:
- ``build_dataset(expisodes, out_dir="data", seed=None)`` → dict mit Pfaden.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.expert import K_CLASSES, make_episode, EpisodeRecorder

__all__ = ["build_dataset", "DEFAULT_OUT_DIR"]

DEFAULT_OUT_DIR = Path("data")


def build_dataset(expisodes: Sequence[dict], out_dir: Path | str = DEFAULT_OUT_DIR,
                  seed: int | None = None) -> dict:
    """Baut den Expert-Datensatz: parquet + manifest.

    Parameters
    ----------
    expisodes : Sequence[dict]
        Liste von ``make_episode``-Dicts (states, actions, label, move, seed).
    out_dir : Path | str
        Output-Verzeichnis (Default ``"data"`` relativ zum CWD).
    seed : int | None
        Manifest-Seed (optional; wenn None → Seed aus erster Episode oder 42).

    Returns
    -------
    dict
        ``{"parquet": Path, "manifest": Path, "rows": int, "classes": int,
           "class_counts": dict[int,int], "seed": int, "data_hash": str}``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = EpisodeRecorder()
    for ep in expisodes:
        rec.add(ep)
    df = rec.to_df()

    # Schema: f0..f9 (float), y (int)
    cols = [f"f{i}" for i in range(10)]
    df = df[cols + ["y"]]  # moves für parquet weg? ja: nur f0..f9, y

    parquet_path = out_dir / "expert.parquet"
    df.to_parquet(parquet_path, index=False)

    # Manifest
    rows = int(len(df))
    classes = int(df["y"].nunique())
    class_counts = {int(k): int(v) for k, v in df["y"].value_counts().sort_index().items()}

    # Seed: aus Parameter, sonst aus erster Episode, sonst 42
    if seed is None:
        seed = expisodes[0].get("seed", 42) if expisodes else 42

    # Data hash: sha256 der parquet-bytes
    blob = parquet_path.read_bytes()
    data_hash = hashlib.sha256(blob).hexdigest()

    manifest = {
        "rows": rows,
        "classes": classes,
        "class_counts": class_counts,
        "seed": seed,
        "data_hash": data_hash,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    return {
        "parquet": parquet_path,
        "manifest": manifest_path,
        "rows": rows,
        "classes": classes,
        "class_counts": class_counts,
        "seed": seed,
        "data_hash": data_hash,
    }