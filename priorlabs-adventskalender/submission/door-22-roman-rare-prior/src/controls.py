"""Paket H · Pflichtkontrollen (Iris/Wine/Breast Cancer) + Gewichts-Diagnose.

Drei reale Kontroll-Datensätze (sklearn: ``load_iris``, ``load_wine``,
``load_breast_cancer``) werden mit den *vorhandenen* Kurs-Gewichten
(seed 2402, steps 500/2000, course- und rare3-Modus) ausgewertet — kein
neues Training. Setup gemäß Plan §4 (Ablation 2) + Review §6/§4:

- **Original-Features, alle Klassen im Kontext.** Der Kurs-Checkpoints
  ist cell-wise (``FeatureEncoder`` = ``Linear(1, 192)``), also
  feature-agnostisch: Iris (4), Wine (13) und Breast Cancer (30) Spalten
  gehen direkt durch, ohne Projektion. Die Modell-Standardisierung
  (mean/std über die Kontext-Zeilen, Clip ±100) übernimmt
  ``FeatureEncoder.forward`` — kein zusätzliches Scaling.
- **Labels konsistent, alle 3 Logits.** Breast Cancer hat 2 Klassen;
  ``load_breast_cancer`` kodiert ``malignant=0``/``benign=1``. Mapping:
  ``{0: 0, 1: 2}`` (Konsistenz mit RMDC26 ``{1S1L:0, 1S2L:1, 2S2L:2}`` —
  die Minoritäts-/Zweiklassigkeit landet auf Logit 2, Nicht-Kontext-Klasse
  bleibt leer) — ``softmax`` über die vollen 3 Logits (3. Logit =
  Nicht-Kontext-Klasse). Metriken: ROC-AUC OvR + Average Precision je
  Klasse (eigene ``_ap``-Implementierung, ``average_precision_score``-
  Semantik) + Macro über die belegten Klassen, separately.
- **Kontext: 50/50 stratifiziert, Seed 42** (Plan §4). Pro Klasse die
  Hälfte der Reihenfolge nach ``default_rng(42)`` in Kontext/Holdout;
  Holdout = Rest. Zusätzlich **Kontext-Mono-Kontext** (nur Klasse 0, bis
  zu ``mono_context_rows``=42 Zeilen) als Diagnose, ob die Vorhersage
  ohne echten Kontext-Einfluss auskommt (Voice §4: Kontext-Prävalenz-
  Dummy). Kontext-Mono-Kontext bleibt reine Diagnose (Query bleibt der
  50/50-Holdout) und mischt den Scoreboard-Score nicht um.
- **Reproduzierbarkeit:** Split-Seed 42 (Plan), Kurs-Seed 2402,
  Inferenz deterministisch (CPU, FP32, Query-Blöcke à 128 über
  ``_nano_predict``). Konfig-/Split-Hashes: ``config_hash`` der
  Trainings-Configs + sklearn-Dataset-Blobs + Split-Indizes.

Output (``reports/controls/``): ``{iris,wine,breast_cancer}.{json,md}``
plus ``summary.json``; H3-Diagnose (``final_weight``-Shärpen/ESS aus
``data/roman_test.parquet`` + ``data_audit.json``) nach
``reports/weight_diagnostics.json``.

CLI: ``python -m src.controls [--steps 500 2000] [--modes course rare3]``.

Besitz (Paket H): ``reports/controls/*``, ``reports/weight_diagnostics.json``,
``tests/test_controls.py``. Nicht H: ``src/evaluate.py`` (G), README/docs
(E), Makefile/repro (F), ``src/data.py``, ``src/prior_*.py``, ``configs/*``,
``data/*``, ``reports/scoreboard.*`` (G).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.evaluate import (ROOT, _ap, _load_nano_system, _metrics_block, _nano_predict,
                          _paired_delta, _weighted_view, N_BOOTSTRAP, BOOTSTRAP_SEED)
from src.model import CourseConfig, NanoTabPFNModel
from src.train import config_hash

# --------------------------------------------------------------------------
# dataset contract (Plan §4 · " originale Features, alle Klassen im Kontext")
# --------------------------------------------------------------------------

CONTROLS: dict[str, dict] = {
    "iris": {
        "loader": "load_iris", "n_features": 4, "n_classes": 3,
        "label_map": {0: 0, 1: 1, 2: 2},  # identity; 3-Klasse-Kurs-Dataset
        "target_names": ["setosa", "versicolor", "virginica"],
    },
    "wine": {
        "loader": "load_wine", "n_features": 13, "n_classes": 3,
        "label_map": {0: 0, 1: 1, 2: 2},
        "target_names": ["class_0", "class_1", "class_2"],
    },
    "breast_cancer": {
        "loader": "load_breast_cancer", "n_features": 30, "n_classes": 2,
        # sklearn kodiert malignant=0 / benign=1; RMDC26-Konsistenz:
        # Minorität/Kandidat auf Logit 2, Leer-Klasse (1) bleibt frei.
        "label_map": {0: 0, 1: 2},
        "target_names": ["malignant", "benign"],
    },
}

CONTEXT_ROWS_5050 = None  # halbe Reihenfolge je Klasse (Seed 42)
MONO_CONTEXT_ROWS = 42    # Voice-§4-Kontext-Prävalenz-Dummy (bis 42 Zeilen Klasse 0)
SPLIT_SEED = 42           # Plan §4: stratifiziert 50/50, Seed 42
COURSE_SEED = 2402        # Seed-Ensemble-Basis (Plan §3)
STEPS = (500, 2000)
MODES = ("course", "rare3")

REPORT_ROOT = ROOT / "reports" / "controls"
WEIGHT_DIAGNOSTICS = ROOT / "reports" / "weight_diagnostics.json"


# --------------------------------------------------------------------------
# dataset loading / splitting / hashing
# --------------------------------------------------------------------------


def load_dataset(name: str):
    """``(X, y, target_names)`` floats, gemappte Labels (Konsistenz, Plan §4)."""
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine

    spec = CONTROLS[name]
    loader = {"load_iris": load_iris, "load_wine": load_wine,
              "load_breast_cancer": load_breast_cancer}[spec["loader"]]
    ds = loader(as_frame=True)
    X = ds.data.to_numpy(dtype=np.float64)
    y_raw = ds.target.to_numpy(dtype=int)
    y = np.array([spec["label_map"][v] for v in y_raw], dtype=int)
    target_names = [str(t) for t in ds.target_names]
    return X, y, target_names


def dataset_blob_hash(name: str) -> str:
    """SHA-256 über ``{data, target, target_names, feature_names}`` (sklearn-Kontrakt)."""
    X, y_raw, _ = load_dataset(name)
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine

    spec = CONTROLS[name]
    loader = {"load_iris": load_iris, "load_wine": load_wine,
              "load_breast_cancer": load_breast_cancer}[spec["loader"]]
    ds = loader(as_frame=True)
    blob = json.dumps({"data": ds.data.values.tolist(), "target": ds.target.tolist(),
                       "target_names": [str(t) for t in ds.target_names],
                       "feature_names": list(ds.data.columns)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def split_5050(y: np.ndarray, seed: int = SPLIT_SEED):
    """50/50 stratifiziert: pro Klasse die Hälfte der Reihenfolge (``seed``) in
    Kontext, Rest Holdout. Deterministisch, keine Zurücklegen."""
    rng = np.random.default_rng(seed)
    ctx_idx, q_idx = [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        idx = idx[rng.permutation(len(idx))]
        half = len(idx) // 2
        ctx_idx.append(idx[:half])
        q_idx.append(idx[half:])
    return np.concatenate(ctx_idx), np.concatenate(q_idx)


def mono_context_idx(y: np.ndarray, rows: int = MONO_CONTEXT_ROWS) -> np.ndarray:
    """Kontext-Mono-Kontext: bis zu ``rows`` Zeilen derMajoritäts-Klasse 0."""
    idx = np.where(y == 0)[0]
    return idx[:rows]


def split_hash(ctx_idx: np.ndarray, q_idx: np.ndarray) -> str:
    blob = json.dumps({"context": [int(i) for i in ctx_idx],
                       "holdout": [int(i) for i in q_idx]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------
# metrics (eigene Implementierung; sklearn-konform, G-Tie-Semantik unabhängig)
# --------------------------------------------------------------------------


def control_metrics(y: np.ndarray, probs: np.ndarray, n_classes: int,
                    present: list[int] | None = None) -> dict:
    """ROC-AUC (OvR, eigene Implementation) + AP je Klasse + Macro-AP.

    - ``roc_auc_ovr``: Mann-Whitney-U-Formel (``(sum ranks - n_pos(n_pos+1)/2)
      / (n_pos * n_neg)``, Ties = mittlere Ränge) — identisch zu
      ``roc_auc_score``.
    - ``ap``: ``(yb == c)`` OvR über ``_ap`` (``average_precision_score``-
      Semantik, step-interpolated, stable descending sort).
    - ``macro_ap`` / ``macro_roc_auc``: Mittel über ``present`` (belegte
      Klassen; Breast Cancer = [0, 2], Leer-Klasse 1 excluded).
    """
    present = present if present is not None else sorted(set(y.tolist()))
    pred = probs.argmax(1)
    per_class = {}
    for c in present:
        yb = (y == c).astype(float)
        key = str(c)
        per_class[key] = {
            "name": key,
            "roc_auc": roc_auc_ovr(yb, probs[:, c]),
            "ap": _ap(yb, probs[:, c]),
            "support": int(np.sum(y == c)),
        }
    return {
        "roc_auc_by_class": {str(c): per_class[str(c)]["roc_auc"] for c in present},
        "ap_by_class": {str(c): per_class[str(c)]["ap"] for c in present},
        "per_class": per_class,
        "macro_roc_auc": float(np.mean([per_class[str(c)]["roc_auc"] for c in present])),
        "macro_ap": float(np.mean([per_class[str(c)]["ap"] for c in present])),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean([np.mean(pred[y == c] == c) for c in present])),
        "pred_argmax": [int(v) for v in pred],
        "present_classes": [int(c) for c in present],
        "n": int(len(y)),
    }


def roc_auc_ovr(y_binary: np.ndarray, score: np.ndarray) -> float:
    """OvR ROC-AUC = Mann-Whitney-U (ties = midrank), sklearn-konform."""
    y = y_binary.astype(int)
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    # tie handling: midrank je Score-Dopplung
    s, inv = np.unique(score, return_inverse=True)
    sums = np.zeros(len(s))
    np.add.at(sums, inv, ranks)
    counts = np.bincount(inv, minlength=len(s)).astype(float)
    mid = sums / counts
    ranks = mid[inv]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------
# per-dataset evaluation (Kontext-Varianten × Steps × Modi)
# --------------------------------------------------------------------------


def evaluate_control(name: str, modes=MODES, steps=STEPS, seed: int = COURSE_SEED,
                     device: str = "cpu", include_ci: bool = True) -> dict:
    """Ein Datensatz: Kontext 50/50 + Mono-Kontext, je Mode/Step; JSON-fähig."""
    spec = CONTROLS[name]
    n_classes = spec["n_classes"]
    X, y, target_names = load_dataset(name)
    ctx50, q50 = split_5050(y)
    mono = mono_context_idx(y)
    variants = {
        "ctx_5050": {"context_idx": ctx50, "query_idx": q50,
                     "context_labels": "mixed", "note": "50/50 stratifiziert, Seed 42"},
        "ctx_mono": {"context_idx": mono, "query_idx": q50,
                     "context_labels": "mono class 0",
                     "note": f"Kontext-Prävalenz-Dummy: bis {MONO_CONTEXT_ROWS} Zeilen Klasse 0"},
    }
    out = {
        "dataset": name, "loader": spec["loader"], "n_features": spec["n_features"],
        "n_classes": n_classes, "label_map": {str(k): v for k, v in spec["label_map"].items()},
        "target_names": target_names, "n_rows": int(len(y)),
        "dataset_blob_sha256": dataset_blob_hash(name),
        "split_seed": SPLIT_SEED, "course_seed": seed, "device": device,
        "features": "original (cell-wise FeatureEncoder, kein Scaling/Projektion)",
        "variants": {},
    }
    for vname, v in variants.items():
        vrec = {"context_rows": int(len(v["context_idx"])), "query_rows": int(len(v["query_idx"])),
                "context_labels": v["context_labels"], "note": v["note"],
                "split_hash": split_hash(v["context_idx"], v["query_idx"]),
                "context_counts": {str(c): int(np.sum(y[v["context_idx"]] == c))
                                   for c in sorted(set(y.tolist()))},
                "query_counts": {str(c): int(np.sum(y[v["query_idx"]] == c))
                                 for c in sorted(set(y.tolist()))},
                "systems": {}}
        probs_cache = {}
        for mode in modes:
            for step in steps:
                loaded = _load_nano_system(mode, seed, step, device=device)
                if loaded["status"] != "loaded":
                    vrec["systems"][f"{mode}_step{step}"] = {
                        "status": "missing", "reason": loaded["reason"]}
                    continue
                t0 = time.time()
                probs = _nano_predict(loaded["model"], X[v["context_idx"]],
                                      y[v["context_idx"]], X[v["query_idx"]])
                wall = round(time.time() - t0, 3)
                present = sorted(set(y[v["query_idx"]].tolist()))
                m = control_metrics(y[v["query_idx"]], probs, n_classes, present=present)
                rec = {
                    "status": "ok", "mode": mode, "step": step, "wall_s": wall,
                    "checkpoint_sha256": loaded["sha256"], "path": loaded["path"],
                    "provenance": loaded["meta"],
                    "metrics": {k: m[k] for k in ("roc_auc_by_class", "ap_by_class",
                                                  "macro_roc_auc", "macro_ap", "accuracy",
                                                  "balanced_accuracy", "per_class")},
                    "support": {c: int(np.sum(y[v["query_idx"]] == c)) for c in present},
                }
                if include_ci:
                    rec["ci"] = _control_ci(y[v["query_idx"]], probs, present)
                probs_cache[(mode, step)] = (probs, wall)
                vrec["systems"][f"{mode}_step{step}"] = rec
        # step ablation innerhalb eines Modes (gleiche Daten, gleiche Inferenz);
        # braucht >= 2 Steps, sonst Index-Error auf steps[0]
        if len(steps) >= 2:
            for mode in modes:
                a = vrec["systems"].get(f"{mode}_step{steps[0]}")
                b = vrec["systems"].get(f"{mode}_step{steps[1]}")
                if a and b and a.get("status") == "ok" and b.get("status") == "ok":
                    vrec["systems"][f"{mode}_ablation_step{steps[0]}_vs_step{steps[1]}"] = {
                        "macro_roc_auc_delta": b["metrics"]["macro_roc_auc"] - a["metrics"]["macro_roc_auc"],
                        "macro_ap_delta": b["metrics"]["macro_ap"] - a["metrics"]["macro_ap"],
                        "roc_auc_by_class_delta": {c: b["metrics"]["roc_auc_by_class"][c] - a["metrics"]["roc_auc_by_class"][c]
                                                   for c in b["metrics"]["roc_auc_by_class"]},
                    }
        # paired delta course vs rare3 beim finalen Step (Kontext-Variante, falls beide da)
        pa, pb = probs_cache.get(("course", steps[-1])), probs_cache.get(("rare3", steps[-1]))
        if pa and pb:
            yq = y[v["query_idx"]]
            present = sorted(set(yq.tolist()))
            vrec["systems"][f"{mode}_paired_delta_course_minus_rare3"] = None  # filled below
            vrec["systems"]["paired_delta_rare3_minus_course_step" + str(steps[-1])] = _paired_delta(
                yq, pa[0], pb[0], n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)
            vrec["systems"].pop(f"{mode}_paired_delta_course_minus_rare3", None)
        out["variants"][vname] = vrec
    return out


def _control_ci(y: np.ndarray, probs: np.ndarray, present: list[int],
                n_bootstrap: int = 300, seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile-CIs für ROC-AUC/AP/Macro-AP (Kontrollen; eigene Bootstrap-Implementierung)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    roc, aps, macros = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], probs[idx]
        if np.unique(yb).size < 2:
            continue
        roc.append([roc_auc_ovr((yb == c).astype(float), pb[:, c]) for c in present])
        ap = [_ap((yb == c).astype(float), pb[:, c]) for c in present]
        aps.append(ap)
        macros.append(float(np.mean(ap)))
    def _ci(vals):
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return {"ci_lo": float(lo), "ci_hi": float(hi)}
    per = {str(c): {"roc_auc": _ci([r[i] for r in roc]), "ap": _ci([a[i] for a in aps])}
           for i, c in enumerate(present)}
    return {"per_class": per, "macro_ap": _ci(macros), "n_resamples": len(roc), "seed": seed}


# --------------------------------------------------------------------------
# H3 · weight diagnostics (final_weight; Diagnose, keine Implementierung)
# --------------------------------------------------------------------------


def weight_diagnostics(audit: dict | None = None) -> dict:
    """``final_weight``-Diagnose: ESS, Gewichtsmasse, Klassen-Support unter Gewichtung.

    Quelle: ``data/roman_test.parquet`` (Holdout-Weights) + ``data_audit.json``
    (Volks-Abgrund, Sidecar-Audit). Kein ``data/final_weight.parquet``-Sidecar
    im Repo — Holdout-Weights stehen direkt in ``roman_test.parquet``.
    """
    import pandas as pd

    hold = pd.read_parquet(ROOT / "data" / "roman_test.parquet")
    w = hold["final_weight"].to_numpy(dtype=float)
    y = hold["label"].to_numpy(dtype=int)
    ok = np.isfinite(w) & (w >= 0)
    wv, yv = w[ok], y[ok]
    wtot = float(wv.sum())
    classes = sorted(set(yv.tolist()))
    shares = {str(c): float(np.sum(wv[yv == c]) / wtot) for c in classes}
    row_shares = {str(c): float(np.mean(yv == c)) for c in classes}
    ess = float(wtot ** 2 / float(np.sum(wv ** 2))) if np.sum(wv ** 2) else float("nan")
    ess_per_class = {str(c): (float(np.sum(wv[yv == c]) ** 2 / float(np.sum(wv[yv == c] ** 2)))
                              if np.sum(yv == c) else float("nan")) for c in classes}
    audit = audit if audit is not None else json.loads((ROOT / "reports" / "data_audit.json").read_text())
    side = audit.get("sidecar", {})
    return {
        "source": {"holdout": "data/roman_test.parquet", "final_weight": "column final_weight",
                   "note": "kein data/final_weight.parquet-Sidecar; Weight-Shares aus Holdout-Parquet + data_audit.json"},
        "holdout": {"n_rows": int(len(hold)), "n_excluded_nonfinite_or_negative": int((~ok).sum()),
                    "weight_sum": wtot, "weight_min": float(w.min()), "weight_max": float(w.max())},
        "ess_overall": ess,
        "ess_per_class": ess_per_class,
        "class_share_weighted": shares,
        "class_share_rows": row_shares,
        "minority_weight_share_pct": {str(c): round(shares[str(c)] * 100, 4) for c in classes},
        "na_rules": {"ess_below_20": [str(c) for c in classes if ess_per_class[str(c)] < 20]},
        "audit_weighted_shares_total": audit.get("weighted_shares_total"),
        "audit_sidecar": side,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------
# artifacts: JSON + MD + summary
# --------------------------------------------------------------------------


def _fmt(v, nd=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def write_control_md(name: str, rec: dict, seed: int, steps, device: str) -> str:
    lines = [
        f"# Kontroll-Datensatz: {name}",
        "",
        f"*Door 22 · Paket H (Pflichtkontrollen). Seed {seed} · steps "
        f"{'/'.join(str(s) for s in steps)} · device {device}. Kein neues Training.*",
        "",
        f"- **Features:** original ({rec['n_features']} Spalten, cell-wise "
        f"FeatureEncoder, keine Projektion/kein Scaling).",
        f"- **Labels:** konsistent, alle 3 Logits. Mapping "
        f"{rec['label_map']} ({'3 Klassen' if rec['n_classes'] == 3 else '2 Klassen + Leer-Klasse 1'}).",
        f"- **Kontext:** 50/50 stratifiziert (Seed {SPLIT_SEED}, je Klasse Hälfte; "
        f"Kontext {rec['variants']['ctx_5050']['context_rows']} / Holdout "
        f"{rec['variants']['ctx_5050']['query_rows']} Zeilen) + **Mono-Kontext** "
        f"(Kontext-Prävalenz-Dummy, Klasse 0, {rec['variants']['ctx_mono']['context_rows']} Zeilen).",
        f"- **Metriken:** ROC-AUC OvR (eigene Implementation) + Average Precision je "
        f"Klasse (separat, `_ap`-Semantik) + Macro über belegte Klassen.",
        f"- **Dataset-Hash (sklearn-Blob):** `{rec['dataset_blob_sha256']}`.",
        "",
        "## Ergebnisse (Kontext 50/50, Holdout = 50%-Rest)",
        "",
        "| System | ROC-AUC (Macro) | Macro-AP | AP je Klasse | Roc-AUC je Klasse |",
        "|---|---|---|---|---|",
    ]
    for key, s in rec["variants"]["ctx_5050"]["systems"].items():
        if s.get("status") != "ok" or key.startswith(("paired", f"course_abl", "rare3_abl")):
            continue
        m = s["metrics"]
        roc = " / ".join(_fmt(m["roc_auc_by_class"][str(c)]) for c in m["roc_auc_by_class"])
        ap = " / ".join(_fmt(m["ap_by_class"][str(c)]) for c in m["ap_by_class"])
        lines.append(f"| `{key}` | {_fmt(m['macro_roc_auc'])} | {_fmt(m['macro_ap'])} | {ap} | {roc} |")
    lines += [
        "",
        "## Kontext-Mono-Kontext (Kontext-Prävalenz-Dummy, Klasse 0)",
        "",
        "| System | ROC-AUC (Macro) | Macro-AP |",
        "|---|---|---|",
    ]
    for key, s in rec["variants"]["ctx_mono"]["systems"].items():
        if s.get("status") != "ok" or key.startswith(("paired", "course_abl", "rare3_abl")):
            continue
        m = s["metrics"]
        lines.append(f"| `{key}` | {_fmt(m['macro_roc_auc'])} | {_fmt(m['macro_ap'])} |")
    lines += ["", "## Step-Ablation (500 → 2000, je Mode)", ""]
    for key, s in rec["variants"]["ctx_5050"]["systems"].items():
        if "ablation" in key and s:
            lines.append(f"- `{key}`: ΔMacro-ROC-AUC {_fmt(s['macro_roc_auc_delta'])}, "
                         f"ΔMacro-AP {_fmt(s['macro_ap_delta'])}")
    lines += ["",
              f"*CI (Bootstrap, Seed {BOOTSTRAP_SEED}) je Klasse/Kontext-Variante in "
              f"`{name}.json`. Konfidenz: ein Run (Seed {seed}), device `{device}`.*",
              ""]
    return "\n".join(lines)


def run(out_root: Path | None = None, modes=MODES, steps=STEPS, seed: int = COURSE_SEED,
        device: str = "cpu", write_weight_diag: bool = True) -> dict:
    """Alle Kontrollen + summary + (optional) Gewichts-Diagnose schreiben."""
    out_root = Path(out_root) if out_root else REPORT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "seed": seed, "steps": list(steps), "modes": list(modes), "device": device,
               "split_seed": SPLIT_SEED, "datasets": {}}
    for name in CONTROLS:
        rec = evaluate_control(name, modes=modes, steps=steps, seed=seed, device=device)
        (out_root / f"{name}.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
        (out_root / f"{name}.md").write_text(write_control_md(name, rec, seed, steps, device))
        ctx = rec["variants"]["ctx_5050"]["systems"]
        primary = ctx.get(f"course_step{steps[-1]}")
        summary["datasets"][name] = {
            "n_rows": rec["n_rows"], "n_features": rec["n_features"], "n_classes": rec["n_classes"],
            "label_map": rec["label_map"],
            "dataset_blob_sha256": rec["dataset_blob_sha256"],
            "ctx_5050": {
                "context_rows": rec["variants"]["ctx_5050"]["context_rows"],
                "query_rows": rec["variants"]["ctx_5050"]["query_rows"],
                "course_step" + str(steps[-1]): {
                    "roc_auc_by_class": primary["metrics"]["roc_auc_by_class"],
                    "macro_roc_auc": primary["metrics"]["macro_roc_auc"],
                    "macro_ap": primary["metrics"]["macro_ap"]} if primary and primary.get("status") == "ok" else None,
            },
            "ctx_mono": {
                "course_step" + str(steps[-1]): (
                    lambda s: {"roc_auc_by_class": s["metrics"]["roc_auc_by_class"],
                               "macro_roc_auc": s["metrics"]["macro_roc_auc"],
                               "macro_ap": s["metrics"]["macro_ap"]} if s.get("status") == "ok" else None)(
                    rec["variants"]["ctx_mono"]["systems"].get(f"course_step{steps[-1]}")),
            },
        }
        sm = summary["datasets"][name]["ctx_5050"]["course_step" + str(steps[-1])]
        print(f"[controls] {name}: macro_roc_auc={sm['macro_roc_auc']:.4f} macro_ap={sm['macro_ap']:.4f}")
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    if write_weight_diag:
        wd = weight_diagnostics()
        WEIGHT_DIAGNOSTICS.write_text(json.dumps(wd, indent=2, default=str) + "\n")
        summary["weight_diagnostics"] = {"ess_overall": wd["ess_overall"],
                                         "class_share_weighted": wd["class_share_weighted"],
                                         "path": str(WEIGHT_DIAGNOSTICS)}
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paket H · Iris/Wine/Breast-Cancer-Kontrollen.")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--steps", default=",".join(str(s) for s in STEPS))
    ap.add_argument("--seed", type=int, default=COURSE_SEED)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(REPORT_ROOT))
    ap.add_argument("--no-weight-diag", action="store_true")
    args = ap.parse_args(argv)
    run(out_root=Path(args.out), modes=tuple(args.modes.split(",")),
        steps=tuple(int(s) for s in args.steps.split(",")), seed=args.seed,
        device=args.device, write_weight_diag=not args.no_weight_diag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
