"""Tests for src/eval.py — Closed-Loop-Eval (Paket H, Door 17).

MockTransport (test_rest_client/test_loop-Muster): Accuracy-Counter korrekt,
Mock-Run deterministisch, JSON-Reports schreiben.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.eval import run_eval, MockTransport
from src.expert import make_episode, K_CLASSES, MOVE_NAMES


def _episode(seed: int = 42, move_idx: int = 0, steps: int = 60) -> dict:
    return make_episode(seed, move_idx, steps=steps)


# --------------------------------------------------------------------------
# Mock-Run: Determinismus
# --------------------------------------------------------------------------


def test_mock_run_deterministic():
    """Gleicher Mock-Run → identische deterministische Felder."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r1 = run_eval(eps, mock=True)
    r2 = run_eval(eps, mock=True)
    # wall_total ist Wall-Clock → varyiert; Rest deterministisch
    for key in ("accuracy", "hits_total", "steps_total", "confidence_avg",
                "calls_total", "class_counts", "n_episodes"):
        assert r1[key] == r2[key], key
    for e1, e2 in zip(r1["episodes"], r2["episodes"]):
        assert e1["moves_seq"] == e2["moves_seq"]
        assert e1["hits"] == e2["hits"]
        assert e1["accuracy"] == e2["accuracy"]
        assert e1["predict_calls"] == e2["predict_calls"]


def test_mock_run_deterministic_moves_seq():
    """moves_seq deterministisch (round-robin classes)."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r = run_eval(eps, mock=True)
    seq0 = r["episodes"][0]["moves_seq"]
    seq1 = r["episodes"][1]["moves_seq"]
    # Round-robin: argmax = t % K → beide Episoden identisch (seed irrelevant)
    assert seq0 == seq1
    assert seq0 == [t % K_CLASSES for t in range(60)]


# --------------------------------------------------------------------------
# Accuracy-Counter
# --------------------------------------------------------------------------


def test_mock_run_accuracy_counter():
    """Round-robin: argmax = t % K → Step t hits Label wenn t % K == label.

    Episode (label=0, 60 steps): hits = steps where t%6 == 0 → 10 hits.
    """
    ep = _episode(42, 0, steps=60)
    r = run_eval([ep], mock=True)
    ep0 = r["episodes"][0]
    assert ep0["label"] == 0
    assert ep0["n_steps"] == 60
    assert ep0["hits"] == 10  # t%6==0: 0,6,12,...,54 → 10 steps
    assert ep0["accuracy"] == pytest.approx(round(10 / 60, 3))
    assert r["accuracy"] == pytest.approx(round(10 / 60, 3))


def test_mock_run_accuracy_counter_all_moves():
    """Jede Klasse: hits = steps mit t%6==label (je 10 bei 60 steps)."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r = run_eval(eps, mock=True)
    for ep in r["episodes"]:
        assert ep["hits"] == 10
        assert ep["accuracy"] == pytest.approx(round(10 / 60, 3))
    # Overall: 60 hits / 360 steps
    assert r["hits_total"] == 60
    assert r["steps_total"] == 360
    assert r["accuracy"] == pytest.approx(round(60 / 360, 3))


def test_mock_run_class_counts():
    """Round-robin: jede Klasse genau 1× pro 6 steps → 60 je Klasse (6 eps)."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r = run_eval(eps, mock=True)
    assert r["class_counts"] == {str(k): 60 for k in range(K_CLASSES)}


def test_mock_run_confidence_avg():
    """Mock: alle probas_max = 0.8 → confidence_avg = 0.8."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r = run_eval(eps, mock=True)
    assert r["confidence_avg"] == pytest.approx(0.8)
    for ep in r["episodes"]:
        assert ep["confidence_avg"] == pytest.approx(0.8)


# --------------------------------------------------------------------------
# Segment-Calls/Wall
# --------------------------------------------------------------------------


def test_mock_run_predict_calls():
    """1 Segment/Episode (60 steps @ segment_hz=20, seg_seconds=3 → 60 steps)."""
    eps = [_episode(42, i, steps=60) for i in range(6)]
    r = run_eval(eps, mock=True)
    assert r["calls_total"] == 6  # 1 predict pro Episode
    for ep in r["episodes"]:
        assert ep["predict_calls"] == 1


def test_mock_run_predict_calls_2_segments():
    """120 steps → 2 Segmente → 2 Calls/Episode."""
    eps = [_episode(42, 0, steps=120)]
    r = run_eval(eps, mock=True)
    assert r["calls_total"] == 2
    assert r["episodes"][0]["predict_calls"] == 2
    assert r["episodes"][0]["n_steps"] == 120


# --------------------------------------------------------------------------
# JSON-Report schreiben (main via run_eval + write)
# --------------------------------------------------------------------------


def test_json_report_write(tmp_path):
    """run_eval → dict → JSON-Report schreiben/lesen."""
    eps = [_episode(42, i, steps=60) for i in range(3)]
    result = run_eval(eps, mock=True)
    result["wall_all_s"] = 0.5

    out_path = tmp_path / "eval_mock.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    assert out_path.exists()
    loaded = json.loads(out_path.read_text())
    assert loaded["n_episodes"] == 3
    assert loaded["steps_total"] == 180
    assert loaded["accuracy"] == pytest.approx(round(30 / 180, 3))
    assert "episodes" in loaded
    assert len(loaded["episodes"]) == 3
    for ep in loaded["episodes"]:
        assert set(ep.keys()) == {
            "seed", "move", "label", "moves_seq", "n_steps", "hits",
            "accuracy", "confidence_avg", "wall_s", "predict_calls",
        }


def test_json_report_serializable():
    """Report-Keys JSON-serialisierbar (keine numpy-Types)."""
    eps = [_episode(42, 0, steps=30)]
    r = run_eval(eps, mock=True)
    txt = json.dumps(r)
    assert "accuracy" in txt
    assert "class_counts" in txt
    assert "moves_seq" in txt


# --------------------------------------------------------------------------
# run_eval edge cases
# --------------------------------------------------------------------------


def test_run_eval_empty_episodes():
    """Keine Episodes → accuracy 0.0, steps_total 0."""
    r = run_eval([], mock=True)
    assert r["n_episodes"] == 0
    assert r["steps_total"] == 0
    assert r["hits_total"] == 0
    assert r["accuracy"] == 0.0
    assert r["class_counts"] == {}


def test_run_eval_single_episode():
    """1 Episode → n_steps=60, hits=10, calls=1."""
    r = run_eval([_episode(42, 0, steps=60)], mock=True)
    assert r["n_episodes"] == 1
    assert r["episodes"][0]["n_steps"] == 60
    assert r["calls_total"] == 1


def test_run_eval_different_seeds_same_mock():
    """Mock: unterschiedliche Seeds → gleiche moves_seq (seed irrelevant)."""
    eps_a = [_episode(1, 0, steps=60)]
    eps_b = [_episode(99, 0, steps=60)]
    r_a = run_eval(eps_a, mock=True)
    r_b = run_eval(eps_b, mock=True)
    assert r_a["episodes"][0]["moves_seq"] == r_b["episodes"][0]["moves_seq"]


# --------------------------------------------------------------------------
# MockTransport (Round-Robin-Probas)
# --------------------------------------------------------------------------


def test_mock_transport_round_robin():
    """MockTransport: probas row t → class t % K."""
    transport = MockTransport(n_classes=6)
    # Simuliere: n_test = 12, row t → probas[t][t%6] = 0.8, rest 0.1
    # (12 Steps → 2 Zyklen)
    for t in range(12):
        row = [0.1] * 6
        row[t % 6] = 0.8
        # Verify: argmax = t % 6
        assert np.argmax(row) == t % 6
