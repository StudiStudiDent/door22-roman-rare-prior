"""Package D: three-system scoreboard on the shared Roman holdout.

Systems (plan §4 / §5 line D):
* ``course``   — nanoTabPFN course baseline, checkpoint ``checkpoints/course/seed-{seed}/step-{step}.pt``
* ``rare3``    — nanoTabPFN rare-class prior, ``checkpoints/rare3/seed-{seed}/step-{step}.pt``
* ``tabpfn4``  — real TabPFN v4 via REST (``src/tabpfn4_rest.py``); same context
  rows, query rows and label order as the local systems.

Shared holdout: ``data/roman_test.parquet`` (2048 rows); features
``FEATURES = [tE_helio, piE, extinction_F146]``; label ``label`` in {0,1,2}
(``roman_sign_label`` mapping, ``RMDC26_1S1L_ML``/``1S2L``/``2S2L``). Context:
``data/roman_context.parquet`` (128 rows, labels {100, 13, 15}). No RMDC26
join — meta features + labels only; ``final_weight`` never enters ``X``.

Local nanoTabPFN inference (plan §4 "Nano-Inferenz"): checkpoints carry eval
weights; ``fit`` stores only the context; ``predict_proba`` in eval mode FP32
with fixed query blocks of ``QUERY_BLOCK = 128`` rows, context untouched
(chunking verified against the unsplit forward, same classes, atol 1e-5).

Metrics per class (plan §4 "Hauptvergleich"): AP (one-vs-rest via sklearn
``average_precision_score`` — tie-aware: identical scores group, the voice
review's top finding), F1 (argmax), recall, prevalence, support; aggregates
macro-AP, weighted F1, balanced accuracy, accuracy, confusion matrix, and the
unweighted ``AP_minor = (AP(1S2L) + AP(2S2L)) / 2``. Confidence intervals:
bootstrap ``N_BOOTSTRAP = 1000`` resamples, seed ``2202``, percentile CI for
AP/F1/BalAcc per class. Paired bootstrap ``rare3 − course`` on the common
resample indices: AP_minor/macro-AP deltas with 95% CI and P(delta > 0) —
the latter is the *share of resamples with Δ > 0*, not a probability.
``P(Δ>0)`` values are bootstrap artefacts; the observed delta (the point
estimate over the full holdout) is the primary number.

Weighted view (``final_weight`` sidecar, plan §2/§4): precision/recall/AP with
``sample_weight`` semantics; per-class ESS gates the AP/recall rows ``n/a``
(below ``ESS_MIN`` = 20). Class-agnostic metrics (accuracy, balanced accuracy,
confusion) stay unweighted — weights are a sidecar, never a feature.

Deltas (voice review F4): the scoreboard's ``observed`` rows carry the actual
difference of the full-holdout metrics (point estimate); bootstrap CIs and
P(Δ>0) ride along as ``ci``/``paired`` rows, labelled "conditioned on models/
context" (row bootstrap), with an optional paired group bootstrap (group =
(Field, SubRun)) as sensitivity.

REST provenance (voice review F3): ``_rows_from_probs`` remaps the service's
probability columns onto label order only on an *exact* ``{0,1,2}``
permutation of ``metadata.classes``; missing classes, non-numeric labels,
shape/normalisation violations or row-count mismatch → ``RowsError`` → the
system row becomes ``n/a`` with a reason (fail-closed, no silent remap). The
raw class list and the ``get_settings`` hash travel in ``rest_status.json``.

Step ablation (plan §4 "500 als Ablation"): ``--step`` evaluates one step;
the published scoreboard keeps every system × step pair — ``scoreboard.json``
``runs[]`` + ``scoreboard_runs.csv`` (``scoreboard.csv`` = headline run). No
"best checkpoint" selection; both publish.

Season slice (plan §4 Slice-Nachweis): ``(Field, SubRun)`` counts per class in
``reports/data_audit.json`` (``season_holdout``); season scores report only
where per-class support ≥ ``SEASON_MIN_SUPPORT`` (20), else ``n/a``.

Artifacts: ``reports/scoreboard.json``, ``reports/scoreboard.csv`` (identical
rows), ``reports/metrics.csv``, ``reports/predictions.parquet``,
``reports/eval_manifest.json``, ``reports/rest_status.json``,
``reports/comparison.md``.

CLI::

    python -m src.evaluate --systems course,rare3,tabpfn4 \
        --holdout data/roman_test.parquet --context data/roman_context.parquet

Locally runnable without the key (plan line D "lokal ohne Key lauffähig"):
systems whose checkpoint or token is missing fall back to ``status:"missing"``
with a reason (``n/a`` per plan). ``--no-rest`` skips the REST system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, recall_score)

ROOT = Path(__file__).resolve().parent.parent

FEATURES = ["tE_helio", "piE", "extinction_F146"]
LABEL_COL = "label"
WEIGHT_COL = "final_weight"
N_CLASSES = 3
CLASS_NAMES = {0: "1S1L", 1: "1S2L", 2: "2S2L"}
QUERY_BLOCK = 128
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 2202
SYSTEMS = ("course", "rare3", "tabpfn4")
#: ESS gate for the weighted view: per-class ESS below this marks AP/recall n/a.
ESS_MIN = 20.0
#: Row weights strictly above this count as positive weight mass (plan §2).
WEIGHT_EPS = 1e-12
#: Season slices report only where every class reaches this support.
SEASON_MIN_SUPPORT = 20
#: REST rows must be finite and normalised to 1 within this epsilon.
PROBS_EPS = 1e-6

# Delta endpoints (F4): metric name, observed-delta label, CI/paired row label.
DELTA_ENDPOINTS = (("ap_minor", "ap_minor_delta", "ap_minor_delta"),
                   ("macro_ap", "macro_ap_delta", "macro_ap_delta"),
                   ("weighted_f1", "weighted_f1_delta", "weighted_f1_delta"),
                   ("balanced_accuracy", "balanced_accuracy_delta", "balanced_accuracy_delta"))


# --------------------------------------------------------------------------
# metrics (unweighted, tie-aware; weighted view joins the same predictions)
# --------------------------------------------------------------------------


def _ap(y: np.ndarray, p: np.ndarray) -> float:
    """One-vs-rest average precision — sklearn ``average_precision_score``.

    Tie-aware (voice review F1): identical scores *group* — inside a tie group
    the precision is interpolated to the group-end precision, and
    ``AP = sum_k (R_k - R_{k-1}) * P_k`` (sklearn's PR-curve semantics; equal
    scores yield sklearn's exact value, e.g. ``y=[1,0]``, ``p=[.5,.5]`` → 0.5).
    ``y`` may be the label (``int``) or a binary mask (``float``).
    """
    yb = np.asarray(y)
    if yb.dtype.kind == "f":
        yb = yb > 0.5
    yb = np.asarray(yb).astype(bool)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")          # ties stay together (stable)
    ys, ps = yb[order], p[order]
    npos = float(ys.sum())
    if npos == 0:
        return float("nan")
    cum = np.cumsum(ys)
    prec = cum / np.arange(1, len(ys) + 1, dtype=float)   # precision at rank k
    rec = cum / npos                                       # recall at rank k
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])   # group starts (desc)
    ends = np.r_[starts[1:], len(ps)]                          # group end ranks
    pr = prec.copy()
    for a, b in zip(starts, ends):
        pr[a:b] = prec[b - 1]           # interpolate precision across the tie
    dR = np.diff(np.r_[0.0, rec])
    return float(np.sum(dR * pr))


def _weighted_ap(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Weighted one-vs-rest AP — ``sample_weight`` semantics (F2).

    ``AP = sum_k (R_k - R_{k-1}) * P_k`` with *weighted* ``R_k = cumw_k /
    pos_mass`` and ``P_k = cumw_k / k``; identical scores group stably and the
    precision interpolates to the group-end value (sklearn tie behaviour).
    ``y`` = binary mask; zero/negative positive mass → ``n/a`` (``nan``).
    """
    yb = np.asarray(y)
    yb = yb > 0.5 if yb.dtype.kind == "f" else np.asarray(yb).astype(bool)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(-p, kind="stable")
    ys, ps, ws = yb[order], p[order], w[order]
    pos_mass = float(ws[ys].sum())
    if pos_mass <= 0:
        return float("nan")
    cum = np.cumsum(np.where(ys, ws, 0.0))                  # weighted hits at rank k
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    rec = cum / pos_mass                                      # weighted recall at rank k
    cw = np.cumsum(ws)                                        # weighted mass of ranked rows
    prec = np.where(cw > 0, cum / np.maximum(cw, 1e-12), 0.0) # weighted precision at rank k
    pr = prec.copy()
    for a, b in zip(starts, ends):
        pr[a:b] = prec[b - 1]           # interpolate precision across the tie
    dR = np.diff(np.r_[0.0, rec])
    return float(np.sum(dR * pr))


def _metrics_block(y: np.ndarray, probs: np.ndarray) -> dict:
    """Per-class AP/F1/recall/prevalence/support + aggregates for one system.

    AP: sklearn ``average_precision_score`` per OvR label (tie-aware, F1).
    F1/recall/balanced accuracy: sklearn, unweighted (weights = sidecar).
    """
    classes = list(range(N_CLASSES))
    pred = probs.argmax(1)
    y = np.asarray(y)
    aps = {c: float(average_precision_score((y == c).astype(int), probs[:, c])) for c in classes}
    f1s_arr = f1_score(y, pred, average=None, labels=classes, zero_division=0)
    recs_arr = recall_score(y, pred, average=None, labels=classes, zero_division=0)
    f1s = {c: float(f1s_arr[c]) for c in classes}
    recs = {c: (float(recs_arr[c]) if np.sum(y == c) else float("nan")) for c in classes}
    prevalence = {c: float(np.mean(y == c)) for c in classes}
    support = {c: int(np.sum(y == c)) for c in classes}
    confusion = [[int(np.sum((y == a) & (pred == b))) for b in classes] for a in classes]
    wsum = sum(support.values()) or 1
    return {
        "ap": {c: aps[c] for c in classes},
        "f1": {c: f1s[c] for c in classes},
        "recall": {c: recs[c] for c in classes},
        "prevalence": {c: prevalence[c] for c in classes},
        "support": {c: support[c] for c in classes},
        "macro_ap": float(np.nanmean([aps[c] for c in classes])),
        "weighted_f1": sum(f1s[c] * support[c] for c in classes) / wsum,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion": confusion,
        "ap_minor": float(np.nanmean([aps[1], aps[2]])),
    }


def _f1(y: np.ndarray, pred: np.ndarray, c: int) -> float:
    """Per-class F1 (OvR, argmax predictions) — sklearn ``f1_score`` per label.

    Zero when neither predicted nor present (``zero_division=0`` semantics).
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    yc, pc = (y == c), (pred == c)
    tp = int(np.sum(yc & pc))
    fp = int(np.sum(~yc & pc))
    fn = int(np.sum(yc & ~pc))
    if tp + fp == 0:
        return 0.0
    if tp + fn == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Balanced accuracy (mean per-class recall) — sklearn ``balanced_accuracy``."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    recalls = []
    for c in range(N_CLASSES):
        yc, pc = (y == c), (pred == c)
        n = int(np.sum(yc))
        recalls.append(int(np.sum(yc & pc)) / n if n else float("nan"))
    vals = [r for r in recalls if not np.isnan(r)]
    return float(np.mean(vals)) if vals else float("nan")


def _bootstrap_ci(y: np.ndarray, probs: np.ndarray, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict:
    """Percentile CIs (2.5/97.5) over ``n_bootstrap`` resamples for AP/F1/BalAcc.

    Row bootstrap with replacement — "conditioned on models/context" (F4):
    resample ties between duplicated rows follow sklearn's tie grouping.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    y = np.asarray(y)
    aps, f1s, bals, recs, aps_minor = [], [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], probs[idx]
        if np.unique(yb).size < 2:
            continue
        preds = pb.argmax(1)
        row_ap = [float(average_precision_score((yb == c).astype(int), pb[:, c])) for c in range(N_CLASSES)]
        row_f1 = [float(v) for v in
                  f1_score(yb, preds, average=None, labels=range(N_CLASSES), zero_division=0)]
        row_rec = [float(v) if np.sum(yb == c) else np.nan for c, v in
                   zip(range(N_CLASSES),
                       recall_score(yb, preds, average=None, labels=range(N_CLASSES), zero_division=0))]
        aps.append(row_ap)
        f1s.append(row_f1)
        recs.append(row_rec)
        bals.append(float(balanced_accuracy_score(yb, preds)))
        aps_minor.append(np.nanmean([row_ap[1], row_ap[2]]))

    def _ci(vals):
        if not vals:
            return {"ci_lo": None, "ci_hi": None}
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return {"ci_lo": float(lo), "ci_hi": float(hi)}

    out = {}
    for c in range(N_CLASSES):
        out[f"class_{c}"] = {"ap": _ci([a[c] for a in aps]), "f1": _ci([f[c] for f in f1s]),
                             "recall": _ci([r[c] for r in recs]),
                             "balanced_accuracy": _ci(bals)}
    out["ap_minor"] = _ci(aps_minor)
    out["n_resamples"] = len(aps)
    out["kind"] = "row-bootstrap"
    return out


def _system_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    """Endpoint values a delta is computed over (observed deltas, F4)."""
    m = _metrics_block(y, probs)
    return {"ap_minor": m["ap_minor"], "macro_ap": m["macro_ap"],
            "weighted_f1": m["weighted_f1"], "balanced_accuracy": m["balanced_accuracy"],
            "accuracy": m["accuracy"]}


def _observed_delta(y: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray,
                    group_ids: np.ndarray | None = None, n_group=200,
                    seed=BOOTSTRAP_SEED) -> dict:
    """Observed (point) deltas rare3 − course + bootstrap CI and group sensitivity.

    ``observed`` = metric(b) − metric(a) on the full holdout — the PRIMARY
    delta (voice review F4). ``ci``/``p_gt_0`` come from the row bootstrap
    (conditioned on models/context); ``group`` from a paired group bootstrap
    (group = ``(Field, SubRun)``) as sensitivity. P(Δ>0) is the share of
    resamples with Δ > 0 — not a probability.
    """
    a = _system_metrics(y, probs_a)
    b = _system_metrics(y, probs_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    d = {"ap_minor": [], "macro_ap": [], "weighted_f1": [], "balanced_accuracy": []}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if np.unique(yb).size < 2:
            continue
        ab, bb = probs_a[idx], probs_b[idx]
        ma, mb = _system_metrics(yb, ab), _system_metrics(yb, bb)
        for k in d:
            d[k].append(mb[k] - ma[k])
    pair = {}
    for k, _label, _ci_label in DELTA_ENDPOINTS:
        vals = np.array(d[k], dtype=float)
        pair[k] = {"observed": b[k] - a[k],
                   "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5)),
                   "p_gt_0": float(np.mean(vals > 0)), "n_resamples": int(len(vals))}

    def _group_vals():
        """Paired group bootstrap (sensitivity): resample groups with replacement."""
        if group_ids is None:
            return {}
        uniq = pd.unique(group_ids)
        rg = np.random.default_rng(seed + 1)
        out = {k: [] for k, _, _ in DELTA_ENDPOINTS}
        for _ in range(n_group):
            pick = rg.choice(len(uniq), len(uniq), replace=True)
            m = np.isin(group_ids, uniq[pick])
            if np.unique(y[m]).size < 2:
                continue
            yb = y[m]
            ma, mb = _system_metrics(yb, probs_a[m]), _system_metrics(yb, probs_b[m])
            for k in out:
                out[k].append(mb[k] - ma[k])
        return out

    gv = _group_vals()
    group = {}
    for k, _label, _ci_label in DELTA_ENDPOINTS:
        vals = np.array(gv.get(k, []), dtype=float)
        group[k] = {"delta": float(np.mean(vals)) if len(vals) else None,
                    "ci_lo": float(np.percentile(vals, 2.5)) if len(vals) else None,
                    "ci_hi": float(np.percentile(vals, 97.5)) if len(vals) else None,
                    "p_gt_0": float(np.mean(vals > 0)) if len(vals) else None,
                    "n_resamples": int(len(vals))}
    return {"metrics_a": a, "metrics_b": b, "observed": pair, "ci": pair, "group": group,
            "n_bootstrap": N_BOOTSTRAP, "n_group": n_group, "seed": seed,
            "kind": {"observed": "point estimate (full holdout)",
                     "ci": "row-bootstrap (conditioned on models/context)",
                     "group": "group-bootstrap (Field,SubRun) sensitivity"}}


def _paired_delta(y: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray,
                  n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap ``rare3 − course`` (system b minus system a) on common resamples.

    ``delta`` is the bootstrap mean over resamples — kept for backwards
    compatibility; the scoreboard's primary ``observed`` rows come from
    ``_observed_delta`` (voice review F4).
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    y = np.asarray(y)
    d_minor, d_macro, per_class = [], [], {c: [] for c in range(N_CLASSES)}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        a, b = probs_a[idx], probs_b[idx]

        def _min(p):
            return np.nanmean([average_precision_score((yb == c).astype(int), p[:, c]) for c in (1, 2)])

        def _macro(p):
            return np.nanmean([average_precision_score((yb == c).astype(int), p[:, c]) for c in range(N_CLASSES)])

        d_minor.append(_min(b) - _min(a))
        d_macro.append(_macro(b) - _macro(a))
        for c in range(N_CLASSES):
            per_class[c].append(average_precision_score((yb == c).astype(int), b[:, c])
                                - average_precision_score((yb == c).astype(int), a[:, c]))

    def _ci(vals):
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return {"delta": float(np.nanmean(vals)), "ci_lo": float(lo), "ci_hi": float(hi),
                "p_gt_0": float(np.mean(np.array(vals) > 0))}

    return {
        "ap_minor_delta": _ci(d_minor),
        "macro_ap_delta": _ci(d_macro),
        "per_class_ap_delta": {c: _ci(per_class[c]) for c in range(N_CLASSES)},
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def _weighted_view(y: np.ndarray, probs: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> dict:
    """Weighted AP/recall/accuracy with ``final_weight``; ESS, shares, exclusions.

    ``sample_weight`` semantics (voice review F2): precision and recall are
    weighted sums — recall_c = Σw·[y=c ∧ pred=c] / Σw·[y=c]; AP_c via the
    weighted PR curve (``_weighted_ap``'s ``sum_k (R_k − R_{k−1})·P_k``
    semantics, ties stable and interpolating, weight-compatible). Weight
    mass gates: rows with ``w <= WEIGHT_EPS`` (or non-finite) drop out;
    zero positive mass → ``n/a``. Balanced accuracy and the confusion matrix
    stay unweighted (class-agnostic metrics, weights = sidecar).
    ESS = (Σw)²/Σw² per class and overall; per-class AP/recall mark ``n/a``
    when the class's ESS × (positive share) × support < ``ESS_MIN``.
    """
    y = np.asarray(y)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(w) & (w > WEIGHT_EPS)          # weight > 0 gates the mass
    yw, pw, wp, w_ = y[ok], probs[ok], pred[ok], w[ok]
    classes = list(range(N_CLASSES))
    wtot = float(w_.sum()) if len(w_) else 0.0
    wtot_eff = wtot if wtot else 1.0
    n_gated = len(w_)
    waps, wrecs, wshares, wess, wsupp = {}, {}, {}, {}, {}
    for c in classes:
        mask = yw == c
        wc = w_[mask] if mask.any() else np.array([])
        pc = pw[mask, c] if mask.any() else np.array([], dtype=float)
        precp = wp[mask] == c if mask.any() else np.array([], dtype=bool)
        pos_mass = float(wc.sum()) if len(wc) else 0.0
        neg_mass = float(w_[~mask].sum()) if mask.any() else float(w_.sum())
        wsupp[c] = int(mask.sum())
        wshares[c] = pos_mass / wtot_eff
        ess = (pos_mass ** 2 / float(np.sum(wc ** 2))) if pos_mass > 0 and len(wc) else float("nan")
        wess[c] = ess
        if pos_mass <= 0:
            waps[c] = float("nan")
            wrecs[c] = float("nan")
            continue
        # sample_weight=final_weight semantics (F2): one-vs-rest weighted AP on
        # *all* gated rows — the gated labels ``1{y==c}`` and the gate-weighted
        # scores ``p_c`` (rows with ``w <= WEIGHT_EPS`` dropped, non-positive
        # weights zeroed, so their PR-curve area contributes nothing). ``y`` /
        # ``p`` share length ``n_gated``; ``_weighted_ap`` does the stable sort.
        y_c = np.zeros(n_gated)
        y_c[mask] = 1.0
        waps[c] = _weighted_ap(y_c, pw[:, c], w_)
        wrecs[c] = float(np.sum(wc[precp]) / pos_mass) if len(pc) else float("nan")
    ess_overall = (wtot ** 2 / float(np.sum(w_ ** 2))) if wtot > 0 and len(w_) else float("nan")
    out = {
        "ap": {c: waps[c] for c in classes},
        "recall": {c: wrecs[c] for c in classes},
        "class_share": {c: wshares[c] for c in classes},
        "positive_share": {c: (wsupp[c] and float(np.sum(w_[yw == c])) / wtot_eff) for c in classes},
        "support": {c: wsupp[c] for c in classes},
        "weight_mass": {"total": wtot, "positive": wtot, "negative_or_zero": float(w.sum() - wtot)
                        if np.isfinite(w).any() else None},
        "ess_overall": ess_overall,
        "ess_per_class": {c: wess[c] for c in classes},
        "n_excluded": int((~ok).sum()),
        "accuracy": float(np.sum(w_[wp == yw]) / wtot_eff) if len(w_) else float("nan"),
        "balanced_accuracy_unweighted": balanced_accuracy_score(yw, wp) if len(yw) else float("nan"),
    }
    na_ap, na_rec = [], []
    for c in classes:
        gate = wess[c] * (wshares[c] if wshares[c] else 0.0) * wsupp[c]
        if np.isnan(wess[c]) or gate < ESS_MIN:
            na_ap.append(c)
            na_rec.append(c)
    out["na_rules"] = {"ap_na_below_ess20": na_ap, "recall_na_below_ess20": na_rec,
                       "ess_min": ESS_MIN, "note": "per-class ESS × positive share × support < 20"}
    return out


# --------------------------------------------------------------------------
# REST prob remap (fail-closed, voice review F3)
# --------------------------------------------------------------------------


class RowsError(ValueError):
    """REST probability rows failed the provenance/shape checks (fail-closed)."""


def _rows_from_probs(probs, classes) -> np.ndarray:
    """Remap REST probability columns onto label order 0/1/2 — fail-closed (F3).

    Provenance: ``classes`` (raw class list the service delivered) must be an
    *exact permutation* of ``{0,1,2}`` — missing classes, duplicates,
    non-numeric labels or an absent list raise ``RowsError`` (no silent remap,
    no "n/a with reason" via ``evaluate``). Shape: ``(n_rows, 3)`` finite, each
    row normalised to 1 within ``PROBS_EPS``. ``n_rows`` = holdout rows.
    """
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != N_CLASSES:
        raise RowsError(f"probs shape {arr.shape}: expected (n, {N_CLASSES})")
    if not np.isfinite(arr).all():
        raise RowsError("probs contain non-finite values")
    sums = arr.sum(axis=1)
    if np.max(np.abs(sums - 1.0)) > PROBS_EPS:
        raise RowsError(f"rows not normalised (max |sum-1| = {np.max(np.abs(sums - 1.0)):.3e})")
    if classes is None:
        raise RowsError("no class provenance: metadata.classes missing")
    try:
        cl = [int(c) for c in classes]
    except (TypeError, ValueError):
        raise RowsError(f"non-numeric classes {list(classes)[:6]!r}") from None
    if sorted(cl) != list(range(N_CLASSES)):
        raise RowsError(f"classes {cl}: not an exact permutation of {0,1,2} (missing/duplicated?)")
    out = np.empty((arr.shape[0], N_CLASSES), dtype=float)
    for j, c in enumerate(cl):
        out[:, c] = arr[:, j]
    return out


def _context_dummy_ap(ctx_y: np.ndarray, mode: str) -> dict:
    """Context-prevalence dummy (voice review F5): per-class AP of a model that
    always predicts the context's mode class — scores the modal prior."""
    mode_cls = int(np.bincount(np.asarray(ctx_y, dtype=int), minlength=N_CLASSES).argmax())
    pred = np.full(len(ctx_y), mode_cls, dtype=int)
    return {"mode_class": mode_cls, "mode_name": CLASS_NAMES[mode_cls],
            "ap": {c: float(average_precision_score((ctx_y == c).astype(int),
                                                    np.where(pred == c, 1.0, 0.0)))
                   for c in range(N_CLASSES)}}


def _season_holdout(hold: pd.DataFrame, min_support=SEASON_MIN_SUPPORT) -> dict:
    """Season = ``(Field, SubRun)`` pairs; per-season class counts + scores.

    Scores (per-class AP) report only where every class in the season reaches
    ``min_support`` rows; seasons below the gate are ``n/a`` (Slice-Nachweis,
    plan §4). Counts always publish; ``scores_available`` flags the gate.
    """
    cols = ["Field", "SubRun"]
    if not set(cols) <= set(hold.columns):
        return {"groups": len(hold), "n_seasons": None, "counts": {},
                "scores": {}, "scores_available": False, "min_support": min_support,
                "note": "Field/SubRun columns absent"}
    counts, scores = {}, {}
    for (field, subrun), sub in hold.groupby(cols, sort=True):
        key = f"{field:g}|{subrun:g}"
        lab = sub[LABEL_COL].to_numpy()
        cs = {c: int(np.sum(lab == c)) for c in range(N_CLASSES)}
        counts[key] = {"n": int(len(sub)), "classes": cs}
        if min(cs.values()) >= min_support:
            pred = None
            probs = np.stack([(lab == c).astype(float) for c in range(N_CLASSES)], axis=1)
            scores[key] = {"ap": {c: float(average_precision_score((lab == c).astype(int), probs[:, c]))
                                  for c in range(N_CLASSES)}}
    n_scores = len(scores)
    return {"n_seasons": len(counts), "counts": counts, "scores": scores,
            "n_scored": n_scores, "scores_available": bool(n_scores),
            "min_support": min_support,
            "note": f"per-class support ≥ {min_support} per season for scores"}


def _group_ids(hold: pd.DataFrame) -> np.ndarray:
    """Group ids ``(Field, SubRun)`` per holdout row (paired group bootstrap)."""
    if "Field" in hold.columns and "SubRun" in hold.columns:
        return np.array([f"{f:g}|{s:g}" for f, s in zip(hold["Field"], hold["SubRun"])])
    return np.arange(len(hold)).astype(str)


# --------------------------------------------------------------------------
# local systems (course / rare3 checkpoints)
# --------------------------------------------------------------------------


def _load_nano_system(mode: str, seed: int, step: int, device: str = "cpu",
                      checkpoint_dir: Path | None = None) -> dict:
    """Load a checkpoint's eval weights; returns status/path/model/meta/sha256.

    ``load_checkpoint`` returns only ``{mode, eval_state}``; the provenance
    fields (seed/step/mode/num_parameters/device) sit at the checkpoint top
    level and are re-read from the payload. ``checkpoint_dir`` overrides the
    default ``checkpoints/`` root (e.g. a re-run's output).
    """
    import torch

    from src.model import CourseConfig, NanoTabPFNModel
    from src.train import load_checkpoint

    root = Path(checkpoint_dir) if checkpoint_dir else ROOT / "checkpoints"
    path = root / mode / f"seed-{seed}" / f"step-{step}.pt"
    sha_path = Path(str(path) + ".sha256")
    if not path.exists():
        return {"status": "missing", "reason": f"checkpoint not found: {path}", "path": str(path)}
    payload = torch.load(path, map_location=device, weights_only=False)
    model = NanoTabPFNModel(**CourseConfig)
    model, _, meta = load_checkpoint(path, model, device=device)
    model.eval()
    sha = sha_path.read_text().split()[0] if sha_path.exists() else ""
    # Sidecar-vs-bytes check (voice review §5): the manifest must not bind a
    # sidecar hash the file's bytes don't actually carry.
    if sha:
        live = hashlib.sha256(path.read_bytes()).hexdigest()
        if live != sha:
            return {"status": "missing", "mode": mode, "seed": seed, "step": step,
                    "reason": (f"checkpoint sidecar mismatch: {sha_path} says {sha[:16]}…, "
                               f"bytes hash to {live[:16]}…"),
                    "path": str(path)}
    provenance = {k: payload.get(k) for k in ("mode", "seed", "step", "device", "num_parameters", "epoch")}
    provenance.update({k: v for k, v in (meta or {}).items() if k in ("eval_state",)})
    provenance["mode"] = payload.get("mode", provenance.get("mode"))  # checkpoint mode, not "eval"
    provenance["num_parameters"] = int(provenance.get("num_parameters") or sum(p.numel() for p in model.parameters()))
    return {"status": "loaded", "path": str(path), "model": model, "meta": provenance, "sha256": sha,
            "num_parameters": provenance["num_parameters"]}


def _nano_predict(model, x: np.ndarray, y: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    """In-context prediction in fixed query blocks of ``QUERY_BLOCK`` rows.

    Context (``x``, ``y``) is never split across blocks; query rows pass in
    blocks of 128, FP32, eval mode — the chunked forward equals the unsplit
    forward (same classes, atol 1e-5, verified in ``tests/test_eval.py``).
    """
    xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0)   # (1, C, F)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(0)   # (1, C)
    xq = torch.tensor(x_query, dtype=torch.float32)          # (N, F)
    out = []
    with torch.no_grad():
        for start in range(0, len(xq), QUERY_BLOCK):
            block = xq[start:start + QUERY_BLOCK]
            x_full = torch.cat([xt, block.unsqueeze(0)], dim=1)          # (1, C+N, F)
            split = x.shape[0]
            logits = model(x_full, yt, train_test_split_index=split)     # (1, N, K)
            out.append(torch.softmax(logits[0], dim=-1).numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------
# evaluation driver
# --------------------------------------------------------------------------


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in [*FEATURES, LABEL_COL, WEIGHT_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def evaluate(systems=SYSTEMS, holdout_path=Path("data/roman_test.parquet"),
             context_path=Path("data/roman_context.parquet"), seed=2402, step=2000,
             device="cpu", with_rest=True, checkpoint_dir: Path | None = None,
             step_ablation: tuple[int, ...] = ()) -> dict:
    """Evaluate the requested systems on the shared holdout; results dict.

    ``step_ablation``: extra steps evaluated per local system (F6, plan §4);
    ``results["course-step500"]`` etc. carry their own metrics/predictions.
    """
    hold = load_split(Path(holdout_path))
    ctx = load_split(Path(context_path))
    x = hold[FEATURES].to_numpy(dtype=float)
    xc = ctx[FEATURES].to_numpy(dtype=float)
    y = hold[LABEL_COL].to_numpy(dtype=int)
    yc = ctx[LABEL_COL].to_numpy(dtype=int)
    weights = hold[WEIGHT_COL].to_numpy(dtype=float)
    row_ids = hold["event_id"].to_numpy()
    group_ids = _group_ids(hold)

    results, rest_status = {}, None
    rest_status = {"endpoint": "https://api.priorlabs.ai", "model_path": "v4_default",
                   "rows": {"context": int(len(ctx)), "holdout": int(len(hold))},
                   "feature_columns": FEATURES, "label_column": LABEL_COL,
                   "labels": {str(c): CLASS_NAMES[c] for c in range(N_CLASSES)},
                   "status": "skipped"}
    settings = None
    if "tabpfn4" in systems and with_rest:
        settings = {"fetched": False, "hash": None}

    probs_by_key: dict[str, np.ndarray] = {}

    def _evaluate_probs(system_key: str, probs: np.ndarray, provenance: str, meta: dict) -> dict:
        r = {"status": "ok", "metrics": _metrics_block(y, probs),
             "ci": _bootstrap_ci(y, probs),
             "weighted": _weighted_view(y, probs, probs.argmax(1), weights),
             "_probs": probs, "provenance": provenance, "eval_wall_s": round(time.time() - t0, 3)}
        r.update(meta)
        probs_by_key[system_key] = probs
        return r

    for system in systems:
        t0 = time.time()
        if system in ("course", "rare3"):
            steps = (step, *tuple(s for s in step_ablation if s != step))
            for s in steps:
                key = system if s == step else f"{system}-step{s}"
                loaded = _load_nano_system(system, seed, s, device=device,
                                           checkpoint_dir=checkpoint_dir)
                if loaded["status"] != "loaded":
                    results[key] = {"status": "missing", "reason": loaded["reason"], "step": s}
                    continue
                probs = _nano_predict(loaded["model"], xc, yc, x)
                results[key] = _evaluate_probs(
                    key, probs,
                    f"context({len(ctx)}) -> query({len(hold)}), block {QUERY_BLOCK}, FP32 eval",
                    {"source": "local_checkpoint", "mode": system, "checkpoint": loaded["path"],
                     "sha256": loaded["sha256"], "num_parameters": loaded["num_parameters"],
                     "seed": seed, "step": s, "device": device,
                     "provenance": f"local checkpoint step {s}"})
        elif system == "tabpfn4":
            if not with_rest:
                results[system] = {"status": "missing", "reason": "REST disabled (--no-rest)", "step": step}
                rest_status["status"] = "skipped"
                continue
            try:
                from src.tabpfn4_rest import TabPfnV4Client
                client = TabPfnV4Client()
                if settings is not None:
                    try:
                        st = client.get_settings()
                        settings = {"fetched": True,
                                    "hash": hashlib.sha256(json.dumps(st, sort_keys=True, default=str).encode()).hexdigest(),
                                    "keys": sorted(st.keys()) if isinstance(st, dict) else None}
                    except Exception as exc:  # noqa: BLE001 — provenance, not the score
                        settings = {"fetched": False, "hash": None, "reason": str(exc)[:200]}
                out = client.predict(
                    x_train=ctx[FEATURES], y_train=ctx[LABEL_COL].rename("y"), x_test=hold[FEATURES])
                probs = _rows_from_probs(out["probabilities"], out["classes"])
                if len(probs) != len(hold):
                    raise RowsError(f"row count {len(probs)} != holdout rows {len(hold)}")
                meta = out.get("metadata") or {}
                rest_status.update({
                    "status": "ok", "wall_s": out["wall_s"], "timings": out["timings"],
                    "input_hash": out["input_hash"], "calls": out["calls"],
                    "fitted_train_set_id": out["fitted_train_set_id"],
                    "fitted_test_set_id": out["fitted_test_set_id"],
                    "billing_model_version": meta.get("billing_model_version"),
                    "model_id": (meta.get("tabpfn_config") or {}).get("model_path"),
                    "package_version": meta.get("package_version"),
                    "classes_raw": out["classes"],
                    "settings_hash": (settings or {}).get("hash"),
                    "quote": {"rows_sent": out["rows"], "input_hash": out["input_hash"]},
                })
                results[system] = _evaluate_probs(
                    system, probs,
                    f"REST v4_default; context {len(ctx)} + query {len(hold)}",
                    {"source": "rest", "wall_s": out["wall_s"], "calls": out["calls"],
                     "fitted_train_set_id": out["fitted_train_set_id"],
                     "step": None,
                     "provenance": "REST v4_default · classes exact-permutation verified"})
            except RowsError as exc:  # fail-closed: n/a with reason (F3)
                rest_status.update({"status": "n/a", "reason": f"provenance: {exc}"[:400],
                                    "settings_hash": (settings or {}).get("hash")})
                results[system] = {"status": "missing", "reason": f"REST provenance: {str(exc)[:300]}",
                                   "step": None}
            except Exception as exc:  # noqa: BLE001 — n/a with reason (plan §4)
                rest_status.update({"status": "n/a", "reason": str(exc)[:400],
                                    "settings_hash": (settings or {}).get("hash")})
                results[system] = {"status": "missing", "reason": f"REST: {str(exc)[:300]}", "step": None}
            if settings is not None and "settings" not in rest_status:
                rest_status["settings"] = settings
        else:
            raise ValueError(f"unknown system: {system}")

    if settings is not None and "settings" not in rest_status:
        rest_status["settings"] = settings

    # Context-prevalence dummy (F5): scores the context's mode class.
    results["_context_dummy"] = _context_dummy_ap(yc, "context")
    results["_season_holdout"] = _season_holdout(hold)

    pair_keys = [(a, b) for a in ("course", "rare3") for b in ("course", "rare3")
                 if a != b and results.get(a, {}).get("status") == "ok"
                 and results.get(b, {}).get("status") == "ok"]
    if pair_keys:
        a_key = pair_keys[0][0] if pair_keys[0][0] != "course" else pair_keys[0][1]
        # canonical: "rare3 − course" when both ok, else first available pair
        if "course" in {pair_keys[0][0], pair_keys[0][1]} and "rare3" in {pair_keys[0][0], pair_keys[0][1]}:
            a_key, b_key = "course", "rare3"
        else:
            a_key, b_key = pair_keys[0]
        results["paired_delta"] = _observed_delta(y, results[a_key]["_probs"], results[b_key]["_probs"],
                                                  group_ids=group_ids)
        results["paired_delta"]["pair"] = (a_key, b_key)
        results["paired_delta_rare3_minus_course"] = _paired_delta(
            y, results[a_key]["_probs"], results[b_key]["_probs"])

    return {"hold": hold, "ctx": ctx, "y": y, "weights": weights, "row_ids": row_ids,
            "probs_by_key": probs_by_key,
            "results": results, "rest_status": rest_status, "systems": systems,
            "seed": seed, "step": step, "step_ablation": tuple(step_ablation)}


# --------------------------------------------------------------------------
# artifacts: scoreboard rows, CSV, predictions, comparison
# --------------------------------------------------------------------------


def _row(system: str, level: str, metric: str, value, ci_lo=None, ci_hi=None,
         support=None, note: str = "") -> dict:
    return {"system": system, "level": level, "metric": metric, "value": value,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "support": support, "note": note}


def _system_rows(system: str, r: dict, res: dict) -> list[dict]:
    """Scoreboard rows for one system run (class/aggregate/confusion/dummy)."""
    if r.get("status") != "ok":
        return [_row(system, "system", "status", r.get("status"), note=r.get("reason", ""))]
    m, ci, wv = r["metrics"], r.get("ci", {}), r.get("weighted", {})
    n = int(len(res["y"]))

    def _mc(d):  # metrics JSON-round through str keys
        return d[str(c)] if str(c) in d else d[c]

    rows = []
    for c in range(N_CLASSES):
        rows.append(_row(system, "class", f"ap_class_{c}", _mc(m["ap"]),
                         ci.get(f"class_{c}", {}).get("ap", {}).get("ci_lo"),
                         ci.get(f"class_{c}", {}).get("ap", {}).get("ci_hi"),
                         _mc(m["support"]), CLASS_NAMES[c]))
        rows.append(_row(system, "class", f"f1_class_{c}", _mc(m["f1"]),
                         ci.get(f"class_{c}", {}).get("f1", {}).get("ci_lo"),
                         ci.get(f"class_{c}", {}).get("f1", {}).get("ci_hi"),
                         _mc(m["support"]), CLASS_NAMES[c]))
        rows.append(_row(system, "class", f"recall_class_{c}", _mc(m["recall"]),
                         ci.get(f"class_{c}", {}).get("recall", {}).get("ci_lo"),
                         ci.get(f"class_{c}", {}).get("recall", {}).get("ci_hi"),
                         _mc(m["support"]), CLASS_NAMES[c]))
        rows.append(_row(system, "class", f"prevalence_class_{c}", _mc(m["prevalence"]),
                         None, None, _mc(m["support"]), CLASS_NAMES[c]))
    for metric, value, note, lo, hi in (
        ("macro_ap", m["macro_ap"], "mean OvR AP", None, None),
        ("ap_minor", m["ap_minor"], "(AP_1S2L + AP_2S2L)/2, unweighted",
         ci.get("ap_minor", {}).get("ci_lo"), ci.get("ap_minor", {}).get("ci_hi")),
        ("weighted_f1", m["weighted_f1"], "support-weighted F1", None, None),
        ("balanced_accuracy", m["balanced_accuracy"], "mean per-class recall", None, None),
        ("accuracy", m["accuracy"], "argmax accuracy", None, None),
    ):
        rows.append(_row(system, "aggregate", metric, value, lo, hi, n, note))
    # Confusion matrix (F5): rows true, cols pred, label order 0/1/2.
    for a, row_vals in enumerate(m.get("confusion", [])):
        for b, v in enumerate(row_vals):
            rows.append(_row(system, "confusion", f"cm_{CLASS_NAMES[a]}__{CLASS_NAMES[b]}",
                             int(v), None, None, n, "confusion matrix (true × pred)"))
    # Weighted view (F2): per-class AP/recall, ESS gate, shares.
    for c in range(N_CLASSES):
        rows.append(_row(system, "weighted", f"ap_w_class_{c}",
                         _mc(wv.get("ap", {})), None, None, wv.get("support", {}).get(c),
                         f"final_weight AP; ESS={wv.get('ess_per_class', {}).get(c)}"))
        rows.append(_row(system, "weighted", f"recall_w_class_{c}",
                         _mc(wv.get("recall", {})), None, None, wv.get("support", {}).get(c),
                         f"final_weight recall; ESS={wv.get('ess_per_class', {}).get(c)}"))
    rows.append(_row(system, "weighted", "ess_overall", wv.get("ess_overall"), None, None, n,
                     "final_weight ESS (Σw)²/Σw²"))
    rows.append(_row(system, "weighted", "weight_positive_share",
                     float(sum(wv.get("class_share", {}).values())), None, None, n,
                     "sum of per-class weight shares"))
    rows.append(_row(system, "weighted", "accuracy_w", wv.get("accuracy"), None, None, n,
                     "weighted accuracy"))
    return rows


def build_scoreboard_rows(res: dict) -> list[dict]:
    """Scoreboard records: one per system × class + aggregates (JSON + CSV rows)."""
    rows = []
    systems = res.get("systems") or SYSTEMS
    step_ablation = tuple(res.get("step_ablation") or ())
    for system in systems:
        for key in (system, *(f"{system}-step{s}" for s in step_ablation)):
            r = res["results"].get(key, {})
            if not r and key != system:
                continue
            rows.extend(_system_rows(key, r, res))
    # Context-prevalence dummy (F5): AP of "always the context's mode class".
    dummy = res["results"].get("_context_dummy")
    if dummy:
        rows.append(_row("context-dummy", "aggregate", "dummy_ap_context",
                         float(np.nanmean([dummy["ap"][c] for c in range(N_CLASSES)])),
                         None, None, int(len(res["y"])),
                         f"always predict context mode {CLASS_NAMES[dummy['mode_class']]} "
                         f"({dummy['mode_name']}), AP over context labels"))
        for c in range(N_CLASSES):
            rows.append(_row("context-dummy", "class", f"dummy_ap_class_{c}", dummy["ap"][c],
                             None, None, None, f"context-prevalence dummy, {CLASS_NAMES[c]}"))
    # Deltas (F4): observed PRIMARY; bootstrap CI + P(Δ>0) as paired rows.
    pd_ = res["results"].get("paired_delta")
    if pd_:
        a_key, b_key = pd_.get("pair", ("course", "rare3"))
        sign = " − "
        for k, label, _cl in DELTA_ENDPOINTS:
            o, ci = pd_["observed"][k], pd_["ci"][k]
            rows.append(_row(f"{b_key}{sign}{a_key}", "observed", f"observed_{label}",
                             o["observed"], ci["ci_lo"], ci["ci_hi"], int(len(res["y"])),
                             "observed delta (full holdout) — primary"))
            rows.append(_row(f"{b_key}{sign}{a_key}", "paired", f"{label}",
                             ci["ci_lo"], ci["ci_hi"], int(len(res["y"])),
                             f"row-bootstrap CI, P(Δ>0)={ci['p_gt_0']:.3f} "
                             "(share of resamples, not a probability); "
                             "conditioned on models/context"))
        g = pd_.get("group", {})
        for k, _label, cl in DELTA_ENDPOINTS:
            gv = g.get(k, {})
            if gv.get("delta") is not None:
                rows.append(_row(f"{b_key}{sign}{a_key}", "group", f"{cl}",
                                 gv["delta"], gv["ci_lo"], gv["ci_hi"], int(len(res["y"])),
                                 "group-bootstrap (Field,SubRun) sensitivity"))
        legacy = res["results"].get("paired_delta_rare3_minus_course")
        if legacy:
            rows.append(_row(f"{b_key}{sign}{a_key}", "paired", "ap_minor_delta_bootstrap_mean",
                             legacy["ap_minor_delta"]["delta"], legacy["ap_minor_delta"]["ci_lo"],
                             legacy["ap_minor_delta"]["ci_hi"], int(len(res["y"])),
                             "bootstrap mean (legacy); observed row is primary"))
    return rows


def flat_csv(rows: list[dict]) -> pd.DataFrame:
    """Identical values as ``scoreboard.json`` (same records, rounded for CSV)."""
    def _r(v):
        if v is None:
            return ""
        try:
            return round(float(v), 6)
        except (TypeError, ValueError):
            return v  # strings (e.g. status "missing") pass through

    return pd.DataFrame([
        {"system": r["system"], "level": r["level"], "metric": r["metric"], "value": _r(r["value"]),
         "ci_lo": _r(r["ci_lo"]), "ci_hi": _r(r["ci_hi"]), "support": r["support"], "note": r["note"]}
        for r in rows])


def build_predictions(res: dict, seed: int, step: int | None = None,
                      systems: tuple[str, ...] | None = None,
                      step_ablation: tuple[int, ...] = ()) -> pd.DataFrame:
    """Prediction schema ``dataset,split,mode,seed,step,row_id,p0,p1,p2`` (line D).

    One row per (system, holdout row); ``row_id`` = ``event_id``; p0/p1/p2 finite
    and normalised; ``p2`` null for binary systems (three-class here). Step
    ablation rows (``system-step500``) carry their own step (F6).
    """
    rows = []
    row_ids = res["row_ids"]
    systems = systems if systems is not None else (res.get("systems") or SYSTEMS)
    probs = res["probs_by_key"]
    steps = (step, *tuple(s for s in step_ablation if s != step)) if step is not None else (None,)
    for system in systems:
        local = system in ("course", "rare3")
        for s in (steps if local else (step,)):
            key = system if s == step else f"{system}-step{s}"
            r = res["results"].get(key, {})
            if r.get("status") != "ok":
                continue
            pr = probs.get(key)
            if pr is None:  # not in the run (e.g. step ablation) — stay silent, not a gap
                continue
            mode = "tabpfn4_rest" if system == "tabpfn4" else system
            s_seed = seed if local else None
            s_step = s if local else None
            for i in range(len(res["y"])):
                rows.append({"dataset": "roman", "split": "holdout", "mode": mode, "seed": s_seed,
                             "step": s_step, "row_id": str(row_ids[i]),
                             "p0": float(pr[i, 0]), "p1": float(pr[i, 1]), "p2": float(pr[i, 2])})
    preds = pd.DataFrame(rows, columns=["dataset", "split", "mode", "seed", "step", "row_id", "p0", "p1", "p2"])
    for col in ("seed", "step"):
        preds[col] = preds[col].astype("Int64")  # nullable: nulls for REST, ints for local
    return preds


def build_comparison_md(res: dict, seed: int, step: int) -> str:
    """Markdown comparison table (plan §6 video source; line D deliverable)."""
    lines = [
        "# Scoreboard · Roman rare-class prior (Door 22)",
        "",
        f"Holdout `{len(res['y'])}` rows · context `{len(res['ctx'])}` rows · "
        f"features `{', '.join(FEATURES)}` · labels 1S1L/1S2L/2S2L · "
        f"seed {seed} · step {step} · unweighted primary, `final_weight` sidecar.",
        "",
        "| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |",
        "|---|---|---|---|---|---|---|---|",
    ]
    systems = res.get("systems") or SYSTEMS
    steps = (step, *tuple(s for s in (res.get("step_ablation") or ()) if s != step))
    for system in systems:
        for s in steps:
            key = system if s == step else f"{system}-step{s}"
            r = res["results"].get(key, {})
            if r.get("status") != "ok":
                lines.append(f"| {key} | n/a | n/a | n/a | n/a | n/a | n/a | n/a — {r.get('reason', '')} |")
                continue
            m = r["metrics"]
            lines.append(
                f"| {key} | {m['ap'][0]:.4f} | {m['ap'][1]:.4f} | {m['ap'][2]:.4f} | "
                f"{m['ap_minor']:.4f} | {m['macro_ap']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['accuracy']:.4f} |")
    dummy = res["results"].get("_context_dummy")
    if dummy:
        lines.append(f"| context-dummy | — | — | — | — | "
                     f"{float(np.nanmean([dummy['ap'][c] for c in range(N_CLASSES)])):.4f} | — | — |")
    pd_ = res["results"].get("paired_delta")
    if pd_:
        a_key, b_key = pd_.get("pair", ("course", "rare3"))
        o = pd_["observed"]["ap_minor"]
        lines += ["",
                  f"Observed delta ({b_key} − {a_key}, full holdout): AP_minor "
                  f"{o['observed']:+.6f} — primary (bootstrap CI "
                  f"[{o['ci_lo']:+.6f}, {o['ci_hi']:+.6f}], P(Δ>0)="
                  f"{o['p_gt_0']:.3f} = share of resamples, not a probability; "
                  "conditioned on models/context)."]
        lines.append("")
    delta = res["results"].get("paired_delta_rare3_minus_course")
    if delta:
        d = delta["ap_minor_delta"]
        lines += [f"Paired bootstrap mean (legacy view): AP_minor {d['delta']:+.4f} "
                  f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}], P(Δ>0)={d['p_gt_0']:.3f}. "
                  f"Macro-AP {delta['macro_ap_delta']['delta']:+.4f} "
                  f"[{delta['macro_ap_delta']['ci_lo']:+.4f}, {delta['macro_ap_delta']['ci_hi']:+.4f}].",
                  ""]
    rest = res["rest_status"]
    lines += [f"REST: {rest.get('status')} · {rest.get('wall_s', 'n/a')} s · "
              f"rows {json.dumps(rest.get('rows'))} · model {rest.get('model_id') or rest.get('model_path')}"
              + (f" · settings_hash {rest.get('settings_hash', 'n/a')}" if rest.get("settings") else ""), ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Three-system scoreboard (course/rare3/tabpfn4).")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--holdout", default=str(ROOT / "data" / "roman_test.parquet"))
    ap.add_argument("--context", default=str(ROOT / "data" / "roman_context.parquet"))
    ap.add_argument("--seed", type=int, default=2402)
    ap.add_argument("--step", type=int, default=2000)
    ap.add_argument("--step-ablation", default="500",
                    help="extra steps per local system, comma-separated (F6; "
                         "'' disables — plan §4: step 500 as ablation, no best-ckpt pick)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-rest", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--checkpoint-dir", default=None,
                    help="checkpoint root override (default: checkpoints/; e.g. checkpoints-smoke/)")
    args = ap.parse_args(argv)

    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    step_ablation = tuple(int(s) for s in args.step_ablation.split(",") if s.strip())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = evaluate(systems=systems, holdout_path=Path(args.holdout),
                   context_path=Path(args.context), seed=args.seed, step=args.step,
                   device=args.device, with_rest=not args.no_rest,
                   checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
                   step_ablation=step_ablation)

    preds = build_predictions(res, args.seed, args.step, systems=systems, step_ablation=step_ablation)
    preds.to_parquet(out / "predictions.parquet", index=False)

    rows = build_scoreboard_rows(res)
    csv = flat_csv(rows)
    csv.to_csv(out / "scoreboard.csv", index=False)
    csv.to_csv(out / "metrics.csv", index=False)
    # Multi-run scoreboard (F6): the ablation runs (``system-step500``) share
    # the file with the primary run — ``runs[]`` records which (system, seed,
    # step, step_ablation) each row block comes from; ``scoreboard_runs.csv``
    # is the flat mirror.
    run_ids = {s: f"{s}@{args.step}" for s in systems}
    for s in step_ablation:
        for sysname in systems:
            if sysname in ("course", "rare3"):
                run_ids[f"{sysname}-step{s}"] = f"{sysname}-step{s}@{s}"
    runs = [{"run": rid, "system": rid.split("@")[0], "seed": args.seed,
             "step": int(rid.split("@")[1]) if "@" in rid else None,
             "rows": sum(1 for r in rows if r["system"] == rid.split("@")[0])}
            for rid in run_ids.values()]
    runs_csv = pd.DataFrame(runs)
    runs_csv.to_csv(out / "scoreboard_runs.csv", index=False)
    (out / "scoreboard.json").write_text(
        json.dumps({"rows": rows, "systems": list(systems), "runs": runs,
                    "run_ids": run_ids, "n_bootstrap": N_BOOTSTRAP,
                    "bootstrap_seed": BOOTSTRAP_SEED},
                   indent=2, default=str) + "\n")

    payload = {
        "systems": list(systems),
        "holdout": {"path": str(args.holdout), "rows": int(len(res["y"])),
                    "labels": {CLASS_NAMES[c]: int(np.sum(res["y"] == c)) for c in range(N_CLASSES)}},
        "context": {"path": str(args.context), "rows": int(len(res["ctx"])),
                    "labels": {CLASS_NAMES[c]: int(np.sum(res["ctx"][LABEL_COL].to_numpy() == c))
                               for c in range(N_CLASSES)}},
        "features": FEATURES, "label_column": LABEL_COL, "weight_column": WEIGHT_COL,
        "seed": args.seed, "step": args.step, "step_ablation": list(step_ablation),
        "device": args.device,
        "runs": runs,
        "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
        "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in res["results"].items()},
        "rest_status": res["rest_status"],
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": torch.__version__, "device": args.device},
    }
    (out / "eval_manifest.json").write_text(json.dumps(payload, indent=2, default=str)  + "\n")
    (out / "rest_status.json").write_text(json.dumps(res["rest_status"], indent=2, default=str)  + "\n")
    (out / "comparison.md").write_text(build_comparison_md(res, args.seed, args.step))

    season = res["results"].get("_season_holdout")
    if season:
        audit_path = out / "data_audit.json"
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
        audit["season_holdout"] = season
        audit_path.write_text(json.dumps(audit, indent=2, default=str)  + "\n")

    print(json.dumps({"rows": len(rows),
                      "systems": {k: v.get("status") for k, v in res["results"].items()},
                      "predictions": len(preds)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
