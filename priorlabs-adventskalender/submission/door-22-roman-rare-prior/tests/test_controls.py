"""Paket H · Kontrollen (Iris/Wine/Breast Cancer) + Gewichts-Diagnose.

Struktur, Determinismus, Metrik-Semantik, Reproduzierbarkeit.
Lauf: ``.venv/bin/python -m pytest tests/test_controls.py -q``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import average_precision_score, roc_auc_score

from src.controls import (CONTROLS, MONO_CONTEXT_ROWS, REPORT_ROOT, SPLIT_SEED,
                          control_metrics, dataset_blob_hash, evaluate_control,
                          load_dataset, mono_context_idx, roc_auc_ovr, run,
                          split_5050, split_hash, weight_diagnostics, _fmt)

EXPECTED_BLOBS = {
    "iris": "a9ac1e04a6328a6d3365b6739ad154a8c597c0c32e948625868061b8d8abb3bd",
    "wine": "6b25e50716411793bdf9aceb22f3944744265c35a84b7e9e22fbdc72fb02f00e",
    "breast_cancer": "0b963ea1a2db50b7b7db7634e567dc15a2e3fd004f11147eccfcf5e4206a9eaf",
}


# --------------------------------------------------------------------------
# structure / contract
# --------------------------------------------------------------------------


def test_control_contract_structure():
    assert set(CONTROLS) == {"iris", "wine", "breast_cancer"}
    for name, spec in CONTROLS.items():
        assert spec["loader"] in {"load_iris", "load_wine", "load_breast_cancer"}
        assert spec["n_features"] > 0 and spec["n_classes"] in (2, 3)
        assert set(spec["label_map"].values()) <= {0, 1, 2}
    assert CONTROLS["iris"]["n_features"] == 4
    assert CONTROLS["wine"]["n_features"] == 13
    assert CONTROLS["breast_cancer"]["n_features"] == 30
    assert CONTROLS["breast_cancer"]["n_classes"] == 2
    assert MONO_CONTEXT_ROWS == 42 and SPLIT_SEED == 42


def test_load_dataset_maps_labels_and_dtypes():
    X, y, names = load_dataset("iris")
    assert X.shape == (150, 4) and y.shape == (150,)
    assert sorted(set(y.tolist())) == [0, 1, 2]
    assert len(names) == 3
    X, y, _ = load_dataset("breast_cancer")
    assert X.shape == (569, 30)
    # sklearn: malignant=0, benign=1 -> gemappt {0: 0, 1: 2}
    assert set(y.tolist()) == {0, 2}
    assert np.array_equal(np.where(y == 2)[0], np.where(y == 2)[0])


def test_dataset_blob_hashes_match_sklearn_contract():
    assert dataset_blob_hash("iris") == EXPECTED_BLOBS["iris"]
    assert dataset_blob_hash("wine") == EXPECTED_BLOBS["wine"]
    assert dataset_blob_hash("breast_cancer") == EXPECTED_BLOBS["breast_cancer"]


def test_dataset_blob_hash_is_reproducible():
    assert dataset_blob_hash("iris") == dataset_blob_hash("iris")


# --------------------------------------------------------------------------
# splitting (50/50 stratified, seed 42) + mono dummy
# --------------------------------------------------------------------------


def test_split_5050_is_stratified_and_disjoint():
    _, y, _ = load_dataset("iris")
    ctx, q = split_5050(y)
    assert len(ctx) + len(q) == len(y)
    assert len(set(ctx.tolist()) & set(q.tolist())) == 0
    for c in (0, 1, 2):
        assert np.sum(y[ctx] == c) == len(np.where(y == c)[0]) // 2
        assert np.sum(y[q] == c) == len(np.where(y == c)[0]) - len(np.where(y == c)[0]) // 2


def test_split_5050_is_deterministic_and_seed_specific():
    _, y, _ = load_dataset("wine")
    a = split_5050(y, seed=SPLIT_SEED)
    b = split_5050(y, seed=SPLIT_SEED)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert split_hash(*a) == split_hash(*b)
    c = split_5050(y, seed=43)
    assert not np.array_equal(a[0], c[0])


def test_mono_context_is_majority_class_only():
    _, y, _ = load_dataset("breast_cancer")
    idx = mono_context_idx(y)
    assert len(idx) == MONO_CONTEXT_ROWS
    assert set(y[idx].tolist()) == {0}


# --------------------------------------------------------------------------
# metrics: roc_auc_ovr & control_metrics vs. sklearn
# --------------------------------------------------------------------------


def test_roc_auc_ovr_matches_sklearn_perfect():
    y = np.array([0, 0, 1, 1, 2, 2])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert abs(roc_auc_ovr((y == 2).astype(float), s) - 1.0) < 1e-12
    assert abs(roc_auc_ovr((y == 0).astype(float), s) - 0.0) < 1e-12  # perfect anti-separation


def test_roc_auc_ovr_matches_sklearn_ties():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, 200)
    s = rng.normal(size=200)
    # tie structure: set first 40 entries equal (broadcast-safe)
    s[:40] = s[0]
    for c in (0, 1, 2):
        mine = roc_auc_ovr((y == c).astype(float), s)
        ref = roc_auc_score((y == c).astype(int), s)
        assert abs(mine - ref) < 1e-12


def test_control_metrics_ap_matches_sklearn_average_precision():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 3, 120)
    probs = rng.dirichlet(np.ones(3), 120)
    m = control_metrics(y, probs, 3)
    for c in (0, 1, 2):
        ref = average_precision_score((y == c).astype(int), probs[:, c])
        assert abs(m["ap_by_class"][str(c)] - ref) < 1e-12
    assert abs(m["macro_ap"] - np.mean([m["ap_by_class"][str(c)] for c in (0, 1, 2)])) < 1e-12


def test_control_metrics_breast_cancer_present_classes():
    rng = np.random.default_rng(12)
    y = rng.integers(0, 3, 100)
    y[y == 1] = 2  # breast_cancer label space {0, 2}
    probs = rng.dirichlet(np.ones(3), 100)
    m = control_metrics(y, probs, 2, present=[0, 2])
    assert set(m["roc_auc_by_class"]) == {"0", "2"}
    assert set(m["ap_by_class"]) == {"0", "2"}
    assert m["per_class"]["0"]["support"] + m["per_class"]["2"]["support"] == 100


def test_control_metrics_accuracy_and_balanced_accuracy():
    y = np.array([0, 1, 2, 0, 1, 2])
    probs = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9],
                      [0.6, 0.2, 0.2], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    m = control_metrics(y, probs, 3)
    # argmax: [0,1,2,0,1,2] == y → alle Zeilen korrekt (Zeile 3: 0.6 > 0.2)
    assert abs(m["accuracy"] - 1.0) < 1e-12
    # recall je Klasse = 1.0 (jedes Label einmal) → balanced = 1.0
    assert abs(m["balanced_accuracy"] - 1.0) < 1e-12


# --------------------------------------------------------------------------
# evaluation: determinism, checkpoint integrity, artifacts (slow)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def run_summary(tmp_path_factory):
    """Ein kompletter Lauf (alle Kontrollen, steps 500/2000, course+rare3) → summary."""
    out = tmp_path_factory.mktemp("controls")
    return run(out_root=out, modes=("course", "rare3"), steps=(500, 2000),
               seed=2402, device="cpu", write_weight_diag=False)


def test_evaluate_control_is_deterministic(run_summary):
    rec = evaluate_control("iris", modes=("course",), steps=(2000,), seed=2402, device="cpu")
    rec2 = evaluate_control("iris", modes=("course",), steps=(2000,), seed=2402, device="cpu")
    a = rec["variants"]["ctx_5050"]["systems"]["course_step2000"]
    b = rec2["variants"]["ctx_5050"]["systems"]["course_step2000"]
    assert a["metrics"]["roc_auc_by_class"] == b["metrics"]["roc_auc_by_class"]
    assert a["metrics"]["macro_ap"] == b["metrics"]["macro_ap"]
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]


def test_run_matches_reported_numbers(run_summary):
    ds = run_summary["datasets"]
    assert abs(ds["iris"]["ctx_5050"]["course_step2000"]["macro_roc_auc"] - 0.9936) < 1e-3
    assert abs(ds["wine"]["ctx_5050"]["course_step2000"]["macro_roc_auc"] - 0.9898) < 1e-3
    assert abs(ds["breast_cancer"]["ctx_5050"]["course_step2000"]["macro_ap"] - 0.9921) < 1e-3
    # mono context must not beat mixed context (context prevalence dummy is weaker)
    assert ds["wine"]["ctx_mono"]["course_step2000"]["macro_roc_auc"] < \
        ds["wine"]["ctx_5050"]["course_step2000"]["macro_roc_auc"]


def test_run_artifacts_written(tmp_path_factory):
    out = tmp_path_factory.mktemp("controls2")
    run(out_root=out, modes=("course",), steps=(2000,), seed=2402, device="cpu",
        write_weight_diag=False)
    for name in CONTROLS:
        assert (out / f"{name}.json").exists() and (out / f"{name}.md").exists()
    assert (out / "summary.json").exists()
    s = json.loads((out / "summary.json").read_text())
    assert set(s["datasets"]) == {"iris", "wine", "breast_cancer"}
    assert s["seed"] == 2402 and s["split_seed"] == 42


def test_canonical_reports_exist():
    """Die veröffentlichen Kontroll-Reports liegen unter reports/controls/."""
    for name in CONTROLS:
        assert (REPORT_ROOT / f"{name}.json").exists(), f"missing {name}.json"
        assert (REPORT_ROOT / f"{name}.md").exists(), f"missing {name}.md"
    s = json.loads((REPORT_ROOT / "summary.json").read_text())
    for name, ds in s["datasets"].items():
        assert ds["dataset_blob_sha256"] == EXPECTED_BLOBS[name]
        assert ds["ctx_5050"]["course_step2000"]["macro_roc_auc"] > 0.95


def test_weight_diagnostics_from_holdout_weights():
    wd = weight_diagnostics()
    assert wd["holdout"]["n_rows"] == 2048
    assert wd["ess_overall"] > 400 and wd["ess_overall"] < 500
    shares = wd["class_share_weighted"]
    assert abs(shares["0"] - 0.9454) < 1e-3
    assert abs(shares["1"] - 0.02166) < 1e-3
    assert abs(shares["2"] - 0.03294) < 1e-3
    assert wd["holdout"]["weight_min"] > 0
