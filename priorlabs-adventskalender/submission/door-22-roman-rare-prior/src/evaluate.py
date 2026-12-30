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

Metrics per class (plan §4 "Hauptvergleich"): AP (one-vs-rest, ``average
_precision`` semantics), F1 (argmax), recall, prevalence, support; aggregates
macro-AP, weighted F1, balanced accuracy, accuracy, confusion matrix, and the
unweighted ``AP_minor = (AP(1S2L) + AP(2S2L)) / 2``. Confidence intervals:
bootstrap ``N_BOOTSTRAP = 1000`` resamples, seed ``2202``, percentile CI for
AP/F1/BalAcc per class. Paired bootstrap ``rare3 − course`` on the common
resample indices: AP_minor/macro-AP deltas with 95% CI and P(delta > 0).

Prediction schema (plan line D): ``dataset,split,mode,seed,step,row_id,
p0,p1,p2`` — one row per (system, holdout row); ``p2`` null for binary;
``row_id`` = ``event_id``. ``final_weight`` sidecar joins by ID for the
weighted view; no test labels in any REST payload.

Artifacts: ``reports/scoreboard.json``, ``reports/scoreboard.csv`` (identical
rows), ``reports/metrics.csv``, ``reports/predictions.parquet``,
``reports/eval_manifest.json``, ``reports/rest_status.json``,
``reports/comparison.md``.

CLI::

    python -m src.evaluate --systems course,rare3,tabpfn4 \\
        --holdout data/roman_test.parquet --context data/roman_context.parquet

Locally runnable without the key (plan line D "lokal ohne Key lauffähig"):
systems whose checkpoint or token is missing fall back to ``status:"missing"``
with a reason (``n/a`` per plan). ``--no-rest`` skips the REST system.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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


# --------------------------------------------------------------------------
# metrics (unweighted; weighted view joins the same predictions by row_id)
# --------------------------------------------------------------------------


def _ap(y: np.ndarray, p: np.ndarray) -> float:
    """One-vs-rest average precision (``average_precision_score`` semantics).

    Step interpolation: precision at each positive's rank, divided by the
    number of positives; ties resolved by stable descending sort.
    """
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(p) + 1, dtype=float)
    precision_at_k = tp / k
    n_pos = ys.sum()
    if n_pos == 0:
        return float("nan")
    return float(precision_at_k[ys == 1].sum() / n_pos)


def _f1(y: np.ndarray, pred: np.ndarray, c: int) -> float:
    tp = float(np.sum((pred == c) & (y == c)))
    fp = float(np.sum((pred == c) & (y != c)))
    fn = float(np.sum((pred != c) & (y == c)))
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    recalls = [float(np.mean(pred[y == c] == c)) for c in np.unique(y)]
    return float(np.mean(recalls))


def _metrics_block(y: np.ndarray, probs: np.ndarray) -> dict:
    """Per-class AP/F1/recall/prevalence/support + aggregates for one system."""
    classes = list(range(N_CLASSES))
    pred = probs.argmax(1)
    aps = {c: _ap((y == c).astype(float), probs[:, c]) for c in classes}
    f1s = {c: _f1(y, pred, c) for c in classes}
    recs = {c: (float(np.mean(pred[y == c] == c)) if np.sum(y == c) else float("nan")) for c in classes}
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
        "balanced_accuracy": _balanced_accuracy(y, pred),
        "accuracy": float(np.mean(pred == y)),
        "confusion": confusion,
        "ap_minor": float(np.nanmean([aps[1], aps[2]])),
    }


def _bootstrap_ci(y: np.ndarray, probs: np.ndarray, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict:
    """Percentile CIs (2.5/97.5) over ``n_bootstrap`` resamples for AP/F1/BalAcc."""
    rng = np.random.default_rng(seed)
    n = len(y)
    aps, f1s, bals, recs, aps_minor = [], [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], probs[idx]
        if np.unique(yb).size < 2:
            continue
        preds = pb.argmax(1)
        row_ap = [_ap((yb == c).astype(float), pb[:, c]) for c in range(N_CLASSES)]
        row_f1 = [_f1(yb, preds, c) for c in range(N_CLASSES)]
        row_rec = [float(np.mean(preds[yb == c] == c)) if np.sum(yb == c) else np.nan
                   for c in range(N_CLASSES)]
        aps.append(row_ap)
        f1s.append(row_f1)
        recs.append(row_rec)
        bals.append(_balanced_accuracy(yb, preds))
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
    return out


def _paired_delta(y: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray,
                  n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap ``rare3 − course`` (system b minus system a) on common resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d_minor, d_macro, per_class = [], [], {c: [] for c in range(N_CLASSES)}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        a, b = probs_a[idx], probs_b[idx]
        def _min(p):
            return np.nanmean([_ap((yb == c).astype(float), p[:, c]) for c in (1, 2)])
        def _macro(p):
            return np.nanmean([_ap((yb == c).astype(float), p[:, c]) for c in range(N_CLASSES)])
        d_minor.append(_min(b) - _min(a))
        d_macro.append(_macro(b) - _macro(a))
        for c in range(N_CLASSES):
            per_class[c].append(_ap((yb == c).astype(float), b[:, c]) - _ap((yb == c).astype(float), a[:, c]))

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
    """Weighted AP/recall with ``final_weight``; ESS, shares, exclusions."""
    ok = np.isfinite(weights) & (weights >= 0)
    w = weights[ok]
    yw, pw, wp = y[ok], probs[ok], pred[ok]
    classes = list(range(N_CLASSES))
    wtot = float(w.sum()) or 1.0
    waps, wrecs, wshares = {}, {}, {}
    for c in classes:
        yc = (yw == c).astype(float)
        order = np.argsort(-pw[:, c], kind="stable")
        ys, ws = yc[order], w[order]
        cum = np.cumsum(ys * ws)
        tot = cum[-1] if len(cum) else 0.0
        waps[c] = float(np.sum(cum[ys == 1]) / tot) if tot else float("nan")
        mask = yw == c
        wrecs[c] = float(np.sum(ws[mask & (wp == c)]) / np.sum(ws[mask])) if mask.sum() else float("nan")
        wshares[c] = float(np.sum(w[mask]) / wtot)
    ess = float(wtot ** 2 / float(np.sum(w ** 2))) if np.sum(w ** 2) else float("nan")
    ess_per_class = {c: (float(np.sum(w[yw == c]) ** 2 / float(np.sum(w[yw == c] ** 2)))
                         if np.sum(yw == c) else float("nan")) for c in classes}
    out = {
        "ap": {c: waps[c] for c in classes},
        "recall": {c: wrecs[c] for c in classes},
        "class_share": wshares,
        "ess_overall": ess,
        "ess_per_class": ess_per_class,
        "n_excluded": int((~ok).sum()),
        "accuracy": float(np.sum(w[wp == yw]) / wtot),
    }
    out["na_rules"] = {
        "ap_na_below_ess20": [c for c in classes if (np.isnan(ess_per_class[c]) or ess_per_class[c] < 20)],
        "recall_na_below_ess20": [c for c in classes
                                  if (np.isnan(ess_per_class[c]) or ess_per_class[c] < 20
                                      or wshares[c] == 0)],
    }
    return out


# --------------------------------------------------------------------------
# local systems (course / rare3 checkpoints)
# --------------------------------------------------------------------------


def _load_nano_system(mode: str, seed: int, step: int, device: str = "cpu") -> dict:
    """Load a checkpoint's eval weights; returns status/path/model/meta/sha256.

    ``load_checkpoint`` returns only ``{mode, eval_state}``; the provenance
    fields (seed/step/mode/num_parameters/device) sit at the checkpoint top
    level and are re-read from the payload.
    """
    import torch

    from src.model import CourseConfig, NanoTabPFNModel
    from src.train import load_checkpoint

    path = ROOT / "checkpoints" / mode / f"seed-{seed}" / f"step-{step}.pt"
    sha_path = Path(str(path) + ".sha256")
    if not path.exists():
        return {"status": "missing", "reason": f"checkpoint not found: {path}", "path": str(path)}
    payload = torch.load(path, map_location=device, weights_only=False)
    model = NanoTabPFNModel(**CourseConfig)
    model, _, meta = load_checkpoint(path, model, device=device)
    model.eval()
    sha = sha_path.read_text().split()[0] if sha_path.exists() else ""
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
# REST system
# --------------------------------------------------------------------------


def _rows_from_probs(probs, classes) -> np.ndarray:
    """Remap REST probability columns onto label order 0/1/2 (plan §4)."""
    arr = np.asarray(probs, dtype=float)
    if classes is None:
        return arr
    out = np.zeros((arr.shape[0], N_CLASSES), dtype=float)
    for j, c in enumerate(classes):
        out[:, int(c)] = arr[:, j]
    return out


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
             device="cpu", with_rest=True) -> dict:
    """Evaluate the requested systems on the shared holdout; results dict."""
    hold = load_split(Path(holdout_path))
    ctx = load_split(Path(context_path))
    x = hold[FEATURES].to_numpy(dtype=float)
    xc = ctx[FEATURES].to_numpy(dtype=float)
    y = hold[LABEL_COL].to_numpy(dtype=int)
    yc = ctx[LABEL_COL].to_numpy(dtype=int)
    weights = hold[WEIGHT_COL].to_numpy(dtype=float)
    row_ids = hold["event_id"].to_numpy()

    results, rest_status = {}, None
    rest_status = {"endpoint": "https://api.priorlabs.ai", "model_path": "v4_default",
                   "rows": {"context": int(len(ctx)), "holdout": int(len(hold))},
                   "feature_columns": FEATURES, "label_column": LABEL_COL,
                   "labels": {str(c): CLASS_NAMES[c] for c in range(N_CLASSES)},
                   "status": "skipped"}

    for system in systems:
        t0 = time.time()
        probs = None
        if system in ("course", "rare3"):
            loaded = _load_nano_system(system, seed, step, device=device)
            if loaded["status"] != "loaded":
                results[system] = {"status": "missing", "reason": loaded["reason"]}
                continue
            probs = _nano_predict(loaded["model"], xc, yc, x)
            results[system] = {"status": "ok", "source": "local_checkpoint", "mode": system,
                               "checkpoint": loaded["path"], "sha256": loaded["sha256"],
                               "num_parameters": loaded["num_parameters"], "seed": seed, "step": step,
                               "device": device,
                               "provenance": "context(128) -> query(2048), block 128, FP32 eval"}
        elif system == "tabpfn4":
            if not with_rest:
                results[system] = {"status": "missing", "reason": "REST disabled (--no-rest)"}
                rest_status["status"] = "skipped"
                continue
            try:
                from src.tabpfn4_rest import TabPfnV4Client
                out = TabPfnV4Client().predict(
                    x_train=ctx[FEATURES], y_train=ctx[LABEL_COL].rename("y"), x_test=hold[FEATURES])
                probs = _rows_from_probs(out["probabilities"], out["classes"])
                meta = out.get("metadata") or {}
                rest_status.update({
                    "status": "ok", "wall_s": out["wall_s"], "timings": out["timings"],
                    "input_hash": out["input_hash"], "calls": out["calls"],
                    "fitted_train_set_id": out["fitted_train_set_id"],
                    "fitted_test_set_id": out["fitted_test_set_id"],
                    "billing_model_version": meta.get("billing_model_version"),
                    "model_id": (meta.get("tabpfn_config") or {}).get("model_path"),
                    "package_version": meta.get("package_version"),
                    "quote": {"rows_sent": out["rows"], "input_hash": out["input_hash"]},
                })
                results[system] = {"status": "ok", "source": "rest", "wall_s": out["wall_s"],
                                   "calls": out["calls"], "fitted_train_set_id": out["fitted_train_set_id"],
                                   "provenance": f"REST v4_default; context {len(ctx)} + query {len(hold)}"}
            except Exception as exc:  # noqa: BLE001 — n/a with reason (plan §4)
                rest_status.update({"status": "n/a", "reason": str(exc)[:400]})
                results[system] = {"status": "missing", "reason": f"REST: {str(exc)[:300]}"}
        else:
            raise ValueError(f"unknown system: {system}")

        m = _metrics_block(y, probs) if probs is not None else None
        if m is not None:
            results[system]["metrics"] = m
            results[system]["ci"] = _bootstrap_ci(y, probs)
            results[system]["weighted"] = _weighted_view(y, probs, probs.argmax(1), weights)
            results[system]["_probs"] = probs
            results[system]["eval_wall_s"] = round(time.time() - t0, 3)

    if all(results.get(s, {}).get("status") == "ok" for s in ("course", "rare3")):
        results["paired_delta_rare3_minus_course"] = _paired_delta(
            y, results["course"]["_probs"], results["rare3"]["_probs"])

    return {"hold": hold, "ctx": ctx, "y": y, "weights": weights, "row_ids": row_ids,
            "results": results, "rest_status": rest_status, "systems": systems,
            "seed": seed, "step": step}


# --------------------------------------------------------------------------
# artifacts: scoreboard rows, CSV, predictions, comparison
# --------------------------------------------------------------------------


def build_scoreboard_rows(res: dict) -> list[dict]:
    """Scoreboard records: one per system × class + aggregates (JSON + CSV rows)."""
    rows = []
    systems = res.get("systems") or SYSTEMS
    for system in systems:
        r = res["results"].get(system, {})
        if r.get("status") != "ok":
            rows.append({"system": system, "level": "system", "metric": "status",
                         "value": r.get("status"), "ci_lo": None, "ci_hi": None,
                         "support": None, "note": r.get("reason", "")})
            continue
        m, ci = r["metrics"], r.get("ci", {})
        def _mc(d):  # metrics JSON-round through str keys
            return d[str(c)] if str(c) in d else d[c]
        for c in range(N_CLASSES):
            rows.append({"system": system, "level": "class", "metric": f"ap_class_{c}",
                         "value": _mc(m["ap"]), "ci_lo": ci[f"class_{c}"]["ap"]["ci_lo"],
                         "ci_hi": ci[f"class_{c}"]["ap"]["ci_hi"], "support": _mc(m["support"]),
                         "note": CLASS_NAMES[c]})
            rows.append({"system": system, "level": "class", "metric": f"f1_class_{c}",
                         "value": _mc(m["f1"]), "ci_lo": ci[f"class_{c}"]["f1"]["ci_lo"],
                         "ci_hi": ci[f"class_{c}"]["f1"]["ci_hi"], "support": _mc(m["support"]),
                         "note": CLASS_NAMES[c]})
            rows.append({"system": system, "level": "class", "metric": f"recall_class_{c}",
                         "value": _mc(m["recall"]), "ci_lo": ci[f"class_{c}"]["recall"]["ci_lo"],
                         "ci_hi": ci[f"class_{c}"]["recall"]["ci_hi"],
                         "support": _mc(m["support"]), "note": CLASS_NAMES[c]})
            rows.append({"system": system, "level": "class", "metric": f"prevalence_class_{c}",
                         "value": _mc(m["prevalence"]), "ci_lo": None, "ci_hi": None,
                         "support": _mc(m["support"]), "note": CLASS_NAMES[c]})
        n = int(len(res["y"]))
        for metric, value, note, lo, hi in (
            ("macro_ap", m["macro_ap"], "mean OvR AP", None, None),
            ("ap_minor", m["ap_minor"], "(AP_1S2L + AP_2S2L)/2, unweighted",
             ci["ap_minor"]["ci_lo"], ci["ap_minor"]["ci_hi"]),
            ("weighted_f1", m["weighted_f1"], "support-weighted F1", None, None),
            ("balanced_accuracy", m["balanced_accuracy"], "mean per-class recall", None, None),
            ("accuracy", m["accuracy"], "argmax accuracy", None, None),
        ):
            rows.append({"system": system, "level": "aggregate", "metric": metric, "value": value,
                         "ci_lo": lo, "ci_hi": hi, "support": n, "note": note})
    pd_delta = res["results"].get("paired_delta_rare3_minus_course")
    if pd_delta:
        rows.append({"system": "rare3-course", "level": "paired", "metric": "ap_minor_delta",
                     "value": pd_delta["ap_minor_delta"]["delta"],
                     "ci_lo": pd_delta["ap_minor_delta"]["ci_lo"], "ci_hi": pd_delta["ap_minor_delta"]["ci_hi"],
                     "support": int(len(res["y"])),
                     "note": f"paired bootstrap, P(delta>0)={pd_delta['ap_minor_delta']['p_gt_0']:.3f}"})
        rows.append({"system": "rare3-course", "level": "paired", "metric": "macro_ap_delta",
                     "value": pd_delta["macro_ap_delta"]["delta"],
                     "ci_lo": pd_delta["macro_ap_delta"]["ci_lo"], "ci_hi": pd_delta["macro_ap_delta"]["ci_hi"],
                     "support": int(len(res["y"])),
                     "note": f"paired bootstrap, P(delta>0)={pd_delta['macro_ap_delta']['p_gt_0']:.3f}"})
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


def build_predictions(res: dict, seed: int, step: int) -> pd.DataFrame:
    """Prediction schema ``dataset,split,mode,seed,step,row_id,p0,p1,p2`` (line D).

    One row per (system, holdout row); ``row_id`` = ``event_id``; p0/p1/p2 finite
    and normalised; ``p2`` null for binary systems (three-class here).
    """
    rows = []
    row_ids = res["row_ids"]
    systems = res.get("systems") or SYSTEMS
    for system in systems:
        r = res["results"].get(system, {})
        if r.get("status") != "ok":
            continue
        probs = r["_probs"]
        mode = "tabpfn4_rest" if system == "tabpfn4" else system
        s_seed = seed if system in ("course", "rare3") else None
        s_step = step if system in ("course", "rare3") else None
        for i in range(len(res["y"])):
            rows.append({"dataset": "roman", "split": "holdout", "mode": mode, "seed": s_seed,
                         "step": s_step, "row_id": str(row_ids[i]),
                         "p0": float(probs[i, 0]), "p1": float(probs[i, 1]), "p2": float(probs[i, 2])})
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
    for system in systems:
        r = res["results"].get(system, {})
        if r.get("status") != "ok":
            lines.append(f"| {system} | n/a | n/a | n/a | n/a | n/a | n/a | n/a — {r.get('reason', '')} |")
            continue
        m = r["metrics"]
        lines.append(
            f"| {system} | {m['ap'][0]:.4f} | {m['ap'][1]:.4f} | {m['ap'][2]:.4f} | "
            f"{m['ap_minor']:.4f} | {m['macro_ap']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['accuracy']:.4f} |")
    delta = res["results"].get("paired_delta_rare3_minus_course")
    if delta:
        d = delta["ap_minor_delta"]
        lines += ["",
                  f"Paired delta (rare3 − course, bootstrap {delta['n_bootstrap']}, seed {delta['seed']}): "
                  f"AP_minor {d['delta']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}], "
                  f"P(Δ>0)={d['p_gt_0']:.3f}. Macro-AP {delta['macro_ap_delta']['delta']:+.4f} "
                  f"[{delta['macro_ap_delta']['ci_lo']:+.4f}, {delta['macro_ap_delta']['ci_hi']:+.4f}].",
                  ""]
    rest = res["rest_status"]
    lines += [f"REST: {rest.get('status')} · {rest.get('wall_s', 'n/a')} s · "
              f"rows {json.dumps(rest.get('rows'))} · model {rest.get('model_id') or rest.get('model_path')}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Three-system scoreboard (course/rare3/tabpfn4).")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--holdout", default=str(ROOT / "data" / "roman_test.parquet"))
    ap.add_argument("--context", default=str(ROOT / "data" / "roman_context.parquet"))
    ap.add_argument("--seed", type=int, default=2402)
    ap.add_argument("--step", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-rest", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    args = ap.parse_args(argv)

    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = evaluate(systems=systems, holdout_path=Path(args.holdout),
                   context_path=Path(args.context), seed=args.seed, step=args.step,
                   device=args.device, with_rest=not args.no_rest)

    preds = build_predictions(res, args.seed, args.step)
    preds.to_parquet(out / "predictions.parquet", index=False)

    rows = build_scoreboard_rows(res)
    csv = flat_csv(rows)
    csv.to_csv(out / "scoreboard.csv", index=False)
    csv.to_csv(out / "metrics.csv", index=False)
    (out / "scoreboard.json").write_text(
        json.dumps({"rows": rows, "systems": list(systems),
                    "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED},
                   indent=2, default=str) + "\n")

    payload = {
        "systems": list(systems),
        "holdout": {"path": str(args.holdout), "rows": int(len(res["y"])),
                    "labels": {CLASS_NAMES[c]: int(np.sum(res["y"] == c)) for c in range(N_CLASSES)}},
        "context": {"path": str(args.context), "rows": int(len(res["ctx"])),
                    "labels": {CLASS_NAMES[c]: int(np.sum(res["ctx"][LABEL_COL].to_numpy() == c))
                               for c in range(N_CLASSES)}},
        "features": FEATURES, "label_column": LABEL_COL, "weight_column": WEIGHT_COL,
        "seed": args.seed, "step": args.step, "device": args.device,
        "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
        "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in res["results"].items()},
        "rest_status": res["rest_status"],
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": torch.__version__, "device": args.device},
    }
    (out / "eval_manifest.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    (out / "rest_status.json").write_text(json.dumps(res["rest_status"], indent=2, default=str) + "\n")
    (out / "comparison.md").write_text(build_comparison_md(res, args.seed, args.step))

    print(json.dumps({"rows": len(rows),
                      "systems": {k: v.get("status") for k, v in res["results"].items()},
                      "predictions": len(preds)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
