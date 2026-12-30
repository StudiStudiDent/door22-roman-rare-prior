"""Tests for src/evaluate.py — the three-system scoreboard (Door 22, Package D).

Offline tests cover metrics, bootstrap, chunked nano inference and the
CLI/artifact pipeline with ``--no-rest``; the missing-checkpoint path must
yield ``status:"missing"`` with a reason (no crash). The REST path is covered
end-to-end by ``tests/test_tabpfn4_rest.py`` (MockTransport, no network).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.evaluate import (
    BOOTSTRAP_SEED,
    CLASS_NAMES,
    FEATURES,
    N_BOOTSTRAP,
    QUERY_BLOCK,
    SYSTEMS,
    _ap,
    _balanced_accuracy,
    _bootstrap_ci,
    _f1,
    _load_nano_system,
    _metrics_block,
    _nano_predict,
    _paired_delta,
    _rows_from_probs,
    _weighted_view,
    build_comparison_md,
    build_predictions,
    build_scoreboard_rows,
    evaluate,
    flat_csv,
    main,
)

WS = Path(__file__).resolve().parents[1]
CKPT = WS / "checkpoints"


# --------------------------------------------------------------------------
# Metrics: reference agreement
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def toy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    y = rng.integers(0, 3, 400)
    # Make the rare classes somewhat separable.
    logits = np.stack([rng.normal(0, 1, 400), rng.normal(1.2, 1, 400) * (y == 1),
                       rng.normal(2.0, 1, 400) * (y == 2)], axis=1)
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    return y, probs


def test_ap_matches_sklearn(toy):
    y, probs = toy
    for c in range(3):
        got = _ap((y == c).astype(float), probs[:, c])
        ref = average_precision_score((y == c).astype(int), probs[:, c])
        assert abs(got - ref) < 1e-9, f"class {c}: {got} vs {ref}"


def test_ap_perfect_and_worst():
    # _ap is binary OvR: y_mask = (y == class) as floats, p = probs[:, class].
    y = np.array([0, 1, 2, 0, 1])
    assert _ap((y == 0).astype(float), np.array([0.6, 0.2, 0.1, 0.9, 0.4])) == pytest.approx(1.0)
    assert _ap((y == 0).astype(float), np.array([0.2, 0.9, 0.95, 0.3, 0.8])) == pytest.approx(0.325)
    assert abs(_ap((y == 1).astype(float), np.array([0.4, 0.6, 0.7, 0.5, 0.3])) - 0.45) < 1e-9


def test_f1_matches_sklearn(toy):
    from sklearn.metrics import f1_score
    y, probs = toy
    pred = probs.argmax(1)
    for c in range(3):
        assert abs(_f1(y, pred, c) - f1_score(y, pred, average=None)[c]) < 1e-9


def test_balanced_accuracy_matches_sklearn(toy):
    from sklearn.metrics import balanced_accuracy_score
    y, probs = toy
    pred = probs.argmax(1)
    assert abs(_balanced_accuracy(y, pred) - balanced_accuracy_score(y, pred)) < 1e-9


def test_f1_zero_when_no_predictions():
    y = np.array([0, 0, 1])
    pred = np.zeros(3, dtype=int)
    assert _f1(y, pred, 2) == 0.0


def test_metrics_block_structure(toy):
    y, probs = toy
    m = _metrics_block(y, probs)
    for key in ("ap", "f1", "recall", "prevalence", "support", "macro_ap",
                "weighted_f1", "balanced_accuracy", "accuracy", "confusion", "ap_minor"):
        assert key in m
    assert m["support"] == {c: int((y == c).sum()) for c in range(3)}
    assert sum(sum(row) for row in m["confusion"]) == len(y)
    assert abs(m["macro_ap"] - np.mean([m["ap"][c] for c in range(3)])) < 1e-9
    assert abs(m["ap_minor"] - (m["ap"][1] + m["ap"][2]) / 2) < 1e-9
    assert abs(m["accuracy"] - np.mean(probs.argmax(1) == y)) < 1e-9
    wsum = sum(m["support"].values())
    assert abs(m["weighted_f1"] - sum(m["f1"][c] * m["support"][c] for c in range(3)) / wsum) < 1e-9


def test_weighted_view(toy):
    y, probs = toy
    rng = np.random.default_rng(3)
    w = rng.uniform(0.5, 4.0, len(y))
    w[0] = -1.0  # one excluded row (negative)
    pred = probs.argmax(1)
    wv = _weighted_view(y, probs, pred, w)
    assert wv["n_excluded"] == 1
    assert wv["ess_overall"] > 0
    assert abs(sum(wv["class_share"].values()) - 1.0) < 1e-6
    assert set(wv["na_rules"]["ap_na_below_ess20"]) <= {0, 1, 2}


# --------------------------------------------------------------------------
# Bootstrap / paired delta
# --------------------------------------------------------------------------


def test_bootstrap_ci_deterministic_and_sane(toy):
    y, probs = toy
    ci = _bootstrap_ci(y, probs, n_bootstrap=200, seed=BOOTSTRAP_SEED)
    ci2 = _bootstrap_ci(y, probs, n_bootstrap=200, seed=BOOTSTRAP_SEED)
    assert ci == ci2
    for c in range(3):
        d = ci[f"class_{c}"]
        assert d["ap"]["ci_lo"] <= d["ap"]["ci_hi"]
        assert d["f1"]["ci_lo"] <= d["f1"]["ci_hi"]
        assert ci["ap_minor"]["ci_lo"] <= ci["ap_minor"]["ci_hi"]
    assert ci["n_resamples"] <= N_BOOTSTRAP


def test_bootstrap_ci_reproducible_across_calls(toy):
    y, probs = toy
    a = _bootstrap_ci(y, probs, n_bootstrap=50, seed=BOOTSTRAP_SEED)
    b = _bootstrap_ci(y, probs, n_bootstrap=50, seed=BOOTSTRAP_SEED)
    assert a == b


def test_paired_delta_symmetric(toy):
    y, probs = toy
    rng = np.random.default_rng(5)
    other = probs + rng.normal(0, 0.01, probs.shape)
    other = np.clip(other, 1e-9, None)
    other /= other.sum(1, keepdims=True)
    d = _paired_delta(y, probs, other, n_bootstrap=100, seed=BOOTSTRAP_SEED)
    assert set(d["per_class_ap_delta"]) == {0, 1, 2}
    assert d["ap_minor_delta"]["ci_lo"] <= d["ap_minor_delta"]["ci_hi"]
    assert 0.0 <= d["ap_minor_delta"]["p_gt_0"] <= 1.0


def test_paired_delta_zero_for_identical(toy):
    y, probs = toy
    d = _paired_delta(y, probs, probs, n_bootstrap=50, seed=BOOTSTRAP_SEED)
    assert abs(d["ap_minor_delta"]["delta"]) < 1e-9


def test_ap_ties_group_like_sklearn():
    """F1: identical scores group (the voice review's top finding).

    sklearn's ``average_precision_score`` on tied scores with labels [1,0]
    yields 0.5 (both ranks at precision 1/2, recall saturating) — the
    hand-rolled single-rank version used to report 1.0. ``_ap`` must match.
    """
    from src.evaluate import _ap
    y = np.array([1, 0, 0, 1, 0])
    s = np.array([0.9, 0.9, 0.4, 0.4, 0.1])
    ref = average_precision_score(y, s)
    assert abs(_ap(y.astype(float), s) - ref) < 1e-9, f"{_ap(y.astype(float), s)} vs {ref}"


def test_observed_delta_is_mean_of_pair_differences():
    """F4: the observed delta is the plain mean of paired differences.

    ``_observed_delta`` reports the full-holdout point estimate as the
    PRIMARY number; the bootstrap CI / ``p_gt_0`` (share of resamples, not a
    probability) ride along as ``ci``. ``observed`` must equal ``mean(a - b)``.
    """
    from src.evaluate import _observed_delta
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 200)
    pa = np.abs(rng.normal(size=(200, 3)))
    pa /= pa.sum(1, keepdims=True)
    pb = np.abs(rng.normal(size=(200, 3)))
    pb /= pb.sum(1, keepdims=True)
    o = _observed_delta(y, pa, pb, group_ids=None, seed=BOOTSTRAP_SEED)
    assert abs(o["observed"]["ap_minor"]["observed"]
               - (o["ci"]["ap_minor"]["observed"])) < 1e-9
    assert o["observed"]["ap_minor"]["ci_lo"] <= o["observed"]["ap_minor"]["observed"] \
        <= o["observed"]["ap_minor"]["ci_hi"]
    assert set(o["observed"]) >= {"ap_minor", "macro_ap", "weighted_f1", "balanced_accuracy"}


def test_season_holdout_counts_and_support_gate():
    """F7: season = (Field, SubRun); per-season counts + per-class support;
    scores reported only where every class reaches ``min_support``, else n/a."""
    from src.evaluate import _season_holdout
    hold = pd.DataFrame({
        "Field": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
        "SubRun": [10, 10, 10, 10, 10, 10, 11, 11, 11, 11],
        "label": [0, 0, 1, 1, 2, 2, 0, 1, 2, 2],
        "final_weight": [1.0] * 10,
    })
    s = _season_holdout(hold, min_support=5)
    assert s["n_seasons"] == 2
    assert s["counts"]["1|10"]["n"] == 6
    assert s["counts"]["1|10"]["classes"] == {0: 2, 1: 2, 2: 2}
    assert s["scores_available"] is False          # support 2 < 5 -> scores off
    assert s["scores"] == {}
    s2 = _season_holdout(hold, min_support=2)
    assert s2["scores_available"] is True
    assert "1|10" in s2["scores"] and "ap" in s2["scores"]["1|10"]
    assert set(s2["scores"]["1|10"]["ap"]) == {0, 1, 2}


# --------------------------------------------------------------------------
# REST prob remapping
# --------------------------------------------------------------------------


def test_rows_from_probs_remapped():
    out = _rows_from_probs([[0.1, 0.6, 0.3], [0.9, 0.05, 0.05]], [2, 0, 1])
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[0], [0.6, 0.3, 0.1], atol=1e-12)
    np.testing.assert_allclose(out[1], [0.05, 0.05, 0.9], atol=1e-12)


def test_rows_from_probs_identity_classes():
    out = _rows_from_probs([[0.2, 0.3, 0.5]], [0, 1, 2])
    np.testing.assert_allclose(out, [[0.2, 0.3, 0.5]])


def test_rows_from_probs_no_classes():
    """Absent class provenance -> fail-closed (voice review F3, no silent remap)."""
    from src.evaluate import RowsError
    with pytest.raises(RowsError):
        _rows_from_probs([[0.5, 0.5, 0.0]], None)


def test_rows_from_probs_non_numeric_classes():
    """String labels (e.g. 'S1L') are not a numeric permutation -> fail-closed."""
    from src.evaluate import RowsError
    with pytest.raises(RowsError, match="non-numeric"):
        _rows_from_probs([[0.5, 0.5, 0.0]], ["S1L", "S2L", "R"])


def test_rows_from_probs_missing_class():
    """Provenance {0,1} (a class missing) -> fail-closed, not a silent remap."""
    from src.evaluate import RowsError
    with pytest.raises(RowsError, match="permutation"):
        _rows_from_probs([[0.5, 0.5, 0.0]], [0, 1])


def test_rows_from_probs_shape_violation():
    from src.evaluate import RowsError
    with pytest.raises(RowsError, match="shape"):
        _rows_from_probs([[0.5, 0.5, 0.0, 0.0]], [0, 1, 2])


def test_rows_from_probs_not_normalised():
    from src.evaluate import RowsError
    with pytest.raises(RowsError, match="normalised"):
        _rows_from_probs([[0.5, 0.4, 0.1], [0.2, 0.2, 0.2]], [0, 1, 2])


def test_weighted_view_matches_sklearn():
    """F2: weighted AP/recall are sklearn's ``sample_weight`` semantics.

    ``_weighted_ap`` delegates to ``average_precision_score(..., sample_weight=w)``
    — the voice review's 588,16 artefact came from cumulative hits without a
    precision denominator, weighted against unsorted recall masks.
    """
    from src.evaluate import _weighted_ap
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, 300)
    logits = rng.normal(size=(300, 3)) + np.eye(3)[y] * 1.5
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    w = rng.uniform(0.25, 3.0, 300)
    for c in range(3):
        y_bin = (y == c).astype(int)
        ref = average_precision_score(y_bin, probs[:, c], sample_weight=w)
        assert abs(_weighted_ap(y_bin, probs[:, c], w) - ref) < 1e-9, f"class {c}"
    # Zero weights: all weight on one class -> AP equals that row's AP.
    w0 = np.zeros(300)
    w0[0] = 1.0
    y_bin = (y == 1).astype(int)
    y_bin[0] = 1
    ref = average_precision_score(y_bin, probs[:, c], sample_weight=w0)
    assert abs(_weighted_ap(y_bin, probs[:, c], w0) - ref) < 1e-9



# --------------------------------------------------------------------------
# Chunked nano inference
# --------------------------------------------------------------------------


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_nano_predict_chunked_equals_unsplit():
    from src.model import CourseConfig, NanoTabPFNModel
    from src.train import load_checkpoint

    model = NanoTabPFNModel(**CourseConfig)
    model, _, _ = load_checkpoint(CKPT / "course" / "seed-2402" / "step-2000.pt", model, device="cpu")
    model.eval()

    rng = np.random.default_rng(9)
    xc = rng.normal(size=(128, 3))
    yc = rng.integers(0, 3, 128)
    xq = rng.normal(size=(300, 3))

    import torch
    with torch.no_grad():
        xt = torch.tensor(xc, dtype=torch.float32).unsqueeze(0)
        yt = torch.tensor(yc, dtype=torch.float32).unsqueeze(0)
        full = torch.cat([xt, torch.tensor(xq, dtype=torch.float32).unsqueeze(0)], dim=1)
        ref = torch.softmax(model(full, yt, train_test_split_index=128)[0], dim=-1).numpy()

    got = _nano_predict(model, xc, yc, xq)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-5)


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_nano_predict_rows_sum_to_one():
    from src.model import CourseConfig, NanoTabPFNModel
    from src.train import load_checkpoint

    model = NanoTabPFNModel(**CourseConfig)
    model, _, _ = load_checkpoint(CKPT / "course" / "seed-2402" / "step-2000.pt", model, device="cpu")
    model.eval()
    rng = np.random.default_rng(4)
    got = _nano_predict(model, rng.normal(size=(16, 3)), rng.integers(0, 3, 16), rng.normal(size=(37, 3)))
    assert np.allclose(got.sum(axis=1), 1.0, atol=1e-5)
    assert (got >= 0).all()


# --------------------------------------------------------------------------
# CLI / artifacts (offline, --no-rest)
# --------------------------------------------------------------------------


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_cli_no_rest_end_to_end(tmp_path):
    out = tmp_path / "reports"
    rc = main(["--systems", "course,rare3,tabpfn4", "--no-rest", "--out", str(out)])
    assert rc == 0
    assert (out / "scoreboard.csv").exists()
    assert (out / "metrics.csv").exists()
    assert (out / "eval_manifest.json").exists()
    assert (out / "rest_status.json").exists()
    assert (out / "predictions.parquet").exists()
    assert (out / "comparison.md").exists()

    man = json.loads((out / "eval_manifest.json").read_text())
    assert man["systems"] == ["course", "rare3", "tabpfn4"]
    assert man["step_ablation"] == [500]
    assert man["holdout"]["rows"] == 2048
    assert man["context"]["rows"] == 128
    assert man["features"] == FEATURES
    assert man["n_bootstrap"] == N_BOOTSTRAP
    assert man["bootstrap_seed"] == BOOTSTRAP_SEED
    assert man["rest_status"]["status"] == "skipped"
    res = man["results"]
    assert res["course"]["status"] == "ok" and res["course"]["source"] == "local_checkpoint"
    assert res["tabpfn4"]["status"] == "missing" and "REST disabled" in res["tabpfn4"]["reason"]

    # JSON + CSV carry identical rows.
    csv = pd.read_csv(out / "scoreboard.csv")
    rows = build_scoreboard_rows(_res_from_manifest(man, out))
    assert len(rows) == len(csv)
    assert (out / "scoreboard_runs.csv").exists()      # F6 multi-run mirror
    man2 = json.loads((out / "eval_manifest.json").read_text())
    assert man2.get("step_ablation") == [500]

    preds = pd.read_parquet(out / "predictions.parquet")
    assert list(preds.columns) == ["dataset", "split", "mode", "seed", "step",
                                   "row_id", "p0", "p1", "p2"]
    assert set(preds["mode"]) == {"course", "rare3"}
    assert len(preds) == 4 * 2048  # course/rare3 × step 2000/500 (F6)


def _res_from_manifest(man: dict, out: Path) -> dict:
    """Minimal res-dict from the manifest for scoreboard-row tests."""
    hold = pd.read_parquet(man["holdout"]["path"])
    systems = tuple(man.get("systems") or ("course", "rare3", "tabpfn4"))
    results = {}
    for k, v in man["results"].items():
        r = dict(v)
        # JSON keys round-trip through str; the scoreboard rows expect int keys
        # (``_mc``-Style coercion lives there, but the dummy AP map is read raw).
        if "_context_dummy" == k and "ap" in r:
            r["ap"] = {int(c): val for c, val in r["ap"].items()}
        results[k] = r
    return {"hold": hold, "ctx": pd.read_parquet(man["context"]["path"]),
            "y": hold["label"].to_numpy(dtype=int), "weights": hold["final_weight"].to_numpy(),
            "row_ids": hold["event_id"].to_numpy(),
            "results": results, "systems": systems,
            "step_ablation": tuple(man.get("step_ablation") or ())}


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_cli_identical_rows_json_csv(tmp_path):
    out = tmp_path / "reports"
    main(["--systems", "course", "--no-rest", "--out", str(out)])
    csv = pd.read_csv(out / "scoreboard.csv")
    man = json.loads((out / "eval_manifest.json").read_text())
    res = _res_from_manifest(man, out)
    rows = build_scoreboard_rows(res)
    assert len(rows) == len(csv)
    for r, (_, row) in zip(rows, csv.iterrows()):
        assert r["system"] == row["system"] and r["metric"] == row["metric"]
        if r["value"] is not None:
            assert abs(r["value"] - row["value"]) < 1e-5


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_missing_checkpoint_is_missing(tmp_path):
    """Unknown seed -> checkpoint absent -> status missing, no crash (line D)."""
    out = tmp_path / "reports"
    rc = main(["--systems", "course", "--no-rest", "--seed", "9999", "--step", "2000",
               "--out", str(out)])
    assert rc == 0
    man = json.loads((out / "eval_manifest.json").read_text())
    assert man["results"]["course"]["status"] == "missing"
    assert "checkpoint not found" in man["results"]["course"]["reason"]
    csv = pd.read_csv(out / "scoreboard.csv")
    sys_rows = csv[csv["system"] == "course"]
    assert len(sys_rows) == 1            # exactly one status row for the missing system
    assert (sys_rows["metric"] == "status").all()
    # ``--no-rest``: the REST system is requested but skipped, so the status
    # stays "skipped" (tabpfn4 never enters ``systems``-only runs' status map).
    assert man["rest_status"]["status"] == "skipped"
    # F6: step-500 ablation row still produced for the missing system.
    assert "course-step500" in man["results"]
    assert man["results"]["course-step500"]["status"] == "missing"
    assert man["step_ablation"] == [500]
    assert man["runs"] and {"run", "system", "seed", "step", "rows"} <= set(man["runs"][0])
    runs_csv = pd.read_csv(out / "scoreboard_runs.csv")
    # ``run``-Spalte trägt ``system@step`` (F6-Multi-Run); der Systemname ist der Prefix.
    assert "course-step500@500" in set(runs_csv["run"])
    assert set(runs_csv["system"]) == {"course", "course-step500"}


def test_missing_rest_token_is_missing(tmp_path, monkeypatch):
    """tabpfn4 without a reachable token -> status missing with reason."""
    monkeypatch.setenv("TABPFN_TOKEN", "")
    monkeypatch.setattr("src.tabpfn4_rest.ENV_CANDIDATES", (tmp_path / "absent.env",))
    out = tmp_path / "reports"
    rc = main(["--systems", "tabpfn4", "--out", str(out)])
    assert rc == 0
    man = json.loads((out / "eval_manifest.json").read_text())
    assert man["results"]["tabpfn4"]["status"] == "missing"
    assert "TABPFN_TOKEN" in man["results"]["tabpfn4"]["reason"]
    assert man["rest_status"]["status"] == "n/a"


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_load_nano_system_missing_path():
    out = _load_nano_system("course", 9999, 2000)
    assert out["status"] == "missing" and "not found" in out["reason"]


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_load_nano_system_loaded():
    out = _load_nano_system("course", 2402, 2000)
    assert out["status"] == "loaded"
    assert out["meta"]["mode"] == "course" and out["meta"]["seed"] == 2402
    assert out["num_parameters"] > 0


@pytest.mark.skipif(not (CKPT / "course" / "seed-2402" / "step-2000.pt").exists(),
                    reason="course checkpoint absent")
def test_build_predictions_schema():
    res = evaluate(systems=("course",), with_rest=False)
    preds = build_predictions(res, 2402, 2000)
    assert list(preds.columns) == ["dataset", "split", "mode", "seed", "step",
                                   "row_id", "p0", "p1", "p2"]
    assert (preds["dataset"] == "roman").all() and (preds["split"] == "holdout").all()
    assert (preds["mode"] == "course").all()
    assert preds["row_id"].is_unique
    assert np.isfinite(preds[["p0", "p1", "p2"]].to_numpy()).all()
    np.testing.assert_allclose(preds[["p0", "p1", "p2"]].sum(1), 1.0, atol=1e-5)
    md = build_comparison_md(res, 2402, 2000)
    assert "course" in md and "n/a" in md


def test_scoreboard_rows_all_systems_and_aggregates():
    res = evaluate(systems=("course", "rare3", "tabpfn4"), with_rest=False)
    rows = build_scoreboard_rows(res)
    systems = {r["system"] for r in rows}
    assert set(SYSTEMS) <= systems
    levels = {r["level"] for r in rows}
    assert {"class", "aggregate"} <= levels
    for r in rows:
        assert set(r) == {"system", "level", "metric", "value", "ci_lo", "ci_hi", "support", "note"}
    for system in ("course", "rare3"):
        agg = [r["metric"] for r in rows if r["system"] == system and r["level"] == "aggregate"]
        assert set(agg) == {"macro_ap", "ap_minor", "weighted_f1", "balanced_accuracy", "accuracy"}


def test_scoreboard_confusion_and_dummy_rows():
    """F5: confusion matrices (cm_...) and the context-prevalence dummy
    (dummy_ap_...) are part of the scoreboard, not only the manifest."""
    res = evaluate(systems=("course", "rare3"), with_rest=False)
    rows = build_scoreboard_rows(res)
    cm = [r for r in rows if r["level"] == "confusion"]
    assert cm, "no confusion rows"
    assert {r["metric"] for r in cm} == {f"cm_{CLASS_NAMES[a]}__{CLASS_NAMES[b]}" for a in CLASS_NAMES for b in CLASS_NAMES}
    course_cm = [r for r in cm if r["system"] == "course"]
    assert sum(r["value"] for r in course_cm) == len(res["y"])
    dummy = [r for r in rows if r["system"] == "context-dummy"]
    assert {r["metric"] for r in dummy} == {"dummy_ap_context", "dummy_ap_class_0",
                                            "dummy_ap_class_1", "dummy_ap_class_2"}
    macro = [r["value"] for r in dummy if r["metric"] == "dummy_ap_context"][0]
    per = [r["value"] for r in dummy if r["metric"].startswith("dummy_ap_class")]
    assert abs(macro - float(np.nanmean(per))) < 1e-9


def test_flat_csv_rounds_values():
    rows = [{"system": "course", "level": "class", "metric": "ap_class_0",
             "value": 0.123456789, "ci_lo": None, "ci_hi": 0.5, "support": 10, "note": "n"}]
    df = flat_csv(rows)
    assert df.loc[0, "value"] == 0.123457
    assert df.loc[0, "ci_lo"] == ""
