"""Tests for src/expert.py — Expert-Policy (Paket C, Door 17).

Live headless sim (kein Netz): K=6 Moves, make_episode Determinismus,
EpisodeRecorder DataFrame-Schema.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.expert import (
    make_episode,
    EpisodeRecorder,
    move_targets,
    MOVES,
    K_CLASSES,
    MOVE_NAMES,
)


# --------------------------------------------------------------------------
# Move-Definitionen
# --------------------------------------------------------------------------


def test_k_classes_is_six():
    assert K_CLASSES == 6


def test_move_names_six():
    assert len(MOVE_NAMES) == 6


def test_moves_six_defs():
    assert len(MOVES) == 6


def test_move_targets_range():
    for i in range(6):
        m = move_targets(i)
        assert m.start_pose.shape == (6,)
        assert m.ziel_pose.shape == (6,)
        assert m.ant2.shape == (2,)
        assert isinstance(m.body_yaw, float)


def test_move_targets_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        move_targets(6)
    with pytest.raises(ValueError, match="out of range"):
        move_targets(-1)


def test_move_interpolation_endpoints():
    """s=0 → start, s=1 → ziel."""
    m = move_targets(0)
    head0, ant0, yaw0 = m.interpolate(0.0)
    head1, ant1, yaw1 = m.interpolate(1.0)
    assert np.allclose(head0, m.start_pose)
    assert np.allclose(head1, m.ziel_pose)
    assert np.allclose(ant0, m.ant2 * 0.0)  # ant_start=0, ant_end=m.ant2 → s=0 → 0
    assert np.allclose(ant1, m.ant2)
    assert yaw0 == pytest.approx(0.0)
    assert yaw1 == pytest.approx(m.body_yaw)


def test_move_interpolation_minjerk_monotone():
    """Minjerk: head-Pose-Rampe monoton (s5 ∈ [0,1] monoton wachsend)."""
    m = move_targets(0)
    prev = None
    for s in np.linspace(0, 1, 101):
        head, _, _ = m.interpolate(s)
        # pitch (head[4]) monoton von -20° zu +20°
        if prev is not None:
            assert head[4] >= prev[4] - 1e-6  # pitch steigt (oder flach)
        prev = head


# --------------------------------------------------------------------------
# make_episode: Schema, Determinismus
# --------------------------------------------------------------------------


def test_make_episode_shape():
    ep = make_episode(42, 0, steps=60)
    assert ep["states"].shape == (60, 10)
    assert ep["actions"].shape == (60, 10)
    assert ep["label"] == 0
    assert ep["move"] == "Nick"
    assert ep["seed"] == 42


def test_make_episode_all_moves():
    """Jede der 6 Klassen läuft durch."""
    for i in range(6):
        ep = make_episode(42, i, steps=30)
        assert ep["label"] == i
        assert ep["move"] == MOVE_NAMES[i]
        assert ep["states"].shape == (30, 10)


def test_make_episode_seed_determinism():
    """Gleicher Seed → identische states/actions."""
    ep_a = make_episode(42, 0, steps=60)
    ep_b = make_episode(42, 0, steps=60)
    assert np.array_equal(ep_a["states"], ep_b["states"])
    assert np.array_equal(ep_a["actions"], ep_b["actions"])


def test_make_episode_different_seeds_differ():
    """Andere Seeds → andere states."""
    ep_a = make_episode(1, 2, steps=40)
    ep_b = make_episode(2, 2, steps=40)
    assert not np.array_equal(ep_a["states"], ep_b["states"])


def test_make_episode_actions_shape_dtype():
    ep = make_episode(99, 5, steps=20)
    assert ep["actions"].shape == (20, 10)
    assert ep["actions"].dtype == np.float64


# --------------------------------------------------------------------------
# EpisodeRecorder: DataFrame-Schema
# --------------------------------------------------------------------------


def test_episodeRecorder_add_len():
    rec = EpisodeRecorder()
    assert len(rec) == 0
    rec.add(make_episode(42, 0, steps=10))
    assert len(rec) == 1
    rec.add(make_episode(43, 1, steps=10))
    assert len(rec) == 2


def test_episodeRecorder_to_df_schema():
    """Spalten f0..f9, y (int), moves (str)."""
    rec = EpisodeRecorder()
    for i in range(3):
        rec.add(make_episode(100 + i, i, steps=5))
    df = rec.to_df()
    assert list(df.columns) == [f"f{i}" for i in range(10)] + ["y", "moves"]
    assert len(df) == 15  # 3 × 5 Steps
    assert df["y"].dtype == np.int32
    assert sorted(df["y"].unique()) == [0, 1, 2]
    assert df["moves"].dtype == "string"  # str-Spalte (pandas string dtype)


def test_episodeRecorder_to_df_class_counts():
    """Klasse je Episode → Balancing."""
    rec = EpisodeRecorder()
    for i in range(6):
        rec.add(make_episode(42, i, steps=10))
    df = rec.to_df()
    counts = df["y"].value_counts().sort_index()
    assert list(counts.index) == [0, 1, 2, 3, 4, 5]
    assert all(counts == 10)  # je Klasse 1 Episode, 10 Steps