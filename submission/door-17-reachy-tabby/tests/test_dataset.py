"""Tests for src/dataset.py — Dataset + Manifest (Paket D, Door 17).

Parquet-Artefakt (f0..f9, y), Manifest (rows, classes, class_counts, seed,
data_hash). Schema, Balancing, Reproduzierbarkeit (gleicher Hash).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset import build_dataset
from src.expert import make_episode


# --------------------------------------------------------------------------
# build_dataset: Parquet + Manifest
# --------------------------------------------------------------------------


def test_build_dataset_files(tmp_path: Path):
    """Parquet + Manifest entstehen."""
    eps = [make_episode(42, i, steps=20) for i in range(6)]
    out = build_dataset(eps, out_dir=tmp_path)
    assert out["parquet"].exists()
    assert out["manifest"].exists()


def test_build_dataset_schema(tmp_path: Path):
    """Parquet-Schema: f0..f9 (float), y (int)."""
    eps = [make_episode(42, 0, steps=10)]
    out = build_dataset(eps, out_dir=tmp_path)
    df = pd.read_parquet(out["parquet"])
    assert list(df.columns) == [f"f{i}" for i in range(10)] + ["y"]
    assert df.shape == (10, 11)
    assert df.dtypes.iloc[:10].unique() == [np.dtype("float64")]
    assert df["y"].dtype == np.int32


def test_build_dataset_manifest_fields(tmp_path: Path):
    """Manifest: rows, classes, class_counts, seed, data_hash."""
    eps = [make_episode(42, i, steps=10) for i in range(6)]
    out = build_dataset(eps, out_dir=tmp_path, seed=42)
    manifest = json.loads(out["manifest"].read_text())
    assert manifest["rows"] == 60
    assert manifest["classes"] == 6
    assert manifest["seed"] == 42
    assert "data_hash" in manifest
    assert len(manifest["data_hash"]) == 64  # sha256 hex


def test_build_dataset_class_counts(tmp_path: Path):
    """Klasse je Episode → Balancing."""
    eps = [make_episode(42, i, steps=10) for i in range(6)]
    out = build_dataset(eps, out_dir=tmp_path)
    manifest = json.loads(out["manifest"].read_text())
    counts = manifest["class_counts"]
    assert sorted(counts.keys()) == [str(k) for k in range(6)]
    assert all(counts[str(k)] == 10 for k in range(6))


def test_build_dataset_data_hash_reproducible(tmp_path: Path):
    """Zweimal bauen → gleicher Hash (parquet-bytes deterministisch)."""
    eps = [make_episode(42, i, steps=15) for i in range(6)]
    out1 = build_dataset(eps, out_dir=tmp_path / "run1", seed=42)
    out2 = build_dataset(eps, out_dir=tmp_path / "run2", seed=42)
    assert out1["data_hash"] == out2["data_hash"]


def test_build_dataset_seed_from_episode(tmp_path: Path):
    """Ohne seed-Parameter → Seed aus erster Episode."""
    eps = [make_episode(99, 0, steps=5)]
    out = build_dataset(eps, out_dir=tmp_path)
    manifest = json.loads(out["manifest"].read_text())
    assert manifest["seed"] == 99


def test_build_dataset_empty(tmp_path: Path):
    """0 Episoden → leeres DataFrame, Manifest rows=0."""
    out = build_dataset([], out_dir=tmp_path, seed=42)
    df = pd.read_parquet(out["parquet"])
    assert len(df) == 0
    manifest = json.loads(out["manifest"].read_text())
    assert manifest["rows"] == 0
    assert manifest["classes"] == 0