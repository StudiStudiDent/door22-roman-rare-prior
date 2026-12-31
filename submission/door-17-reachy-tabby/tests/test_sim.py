"""Tests for src/sim.py — the headless Reachy-Mini-MuJoCo wrapper (Door 17, Paket B).

Live headless sim (no network): init, stepping, observation shape, rendering,
antenna-sign semantics, and determinism of a seeded episode.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.sim import SimEnv

TIMESTEP = 0.002
DECIMATION = 10


# --------------------------------------------------------------------------
# Init & stepping budget
# --------------------------------------------------------------------------


def test_init_under_one_second():
    t0 = time.perf_counter()
    env = SimEnv(scene="empty", headless=True)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"init took {dt:.2f}s (budget 1s)"
    assert env.model.nu == 9 and env.model.nq == 37
    assert env.timestep == TIMESTEP
    assert env.decimation == DECIMATION


def test_100_steps_under_half_second():
    env = SimEnv(scene="empty", headless=True)
    head = env.target_head7.copy()
    ant = np.array([0.2, -0.2])
    t0 = time.perf_counter()
    for _ in range(100):
        env.step(head, ant)
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"100 steps took {dt:.2f}s (budget 0.5s)"
    assert env.steps == 100


def test_step_advances_phase_and_sim_time():
    env = SimEnv(scene="empty", headless=True)
    obs0 = env.observe()
    obs1 = env.step(env.target_head7, np.array([0.3, -0.3]))
    assert obs1[-1] == pytest.approx(obs0[-1] + DECIMATION * TIMESTEP)
    # sim time also advanced on the model side
    assert env.data.time == pytest.approx(obs1[-1])


# --------------------------------------------------------------------------
# Observation & pose contract
# --------------------------------------------------------------------------


def test_observe_shape_and_dtype():
    env = SimEnv(scene="empty", headless=True)
    obs = env.observe()
    assert obs.shape == (10,)
    assert obs.dtype == np.float64


def test_head_pose_six_features_and_units():
    env = SimEnv(scene="empty", headless=True)
    head = env.head_pose()
    assert head.shape == (6,)
    # head site translation in mm (idle: z ~ -27 mm after the -0.177 site offset)
    assert abs(head[2]) < 400.0
    # rpy in degrees; identity start -> ~zeros
    assert np.allclose(head[3:6], 0.0, atol=1e-3)
    # observe() embeds the same head features
    obs = env.observe()
    assert np.allclose(obs[:6], head)


def test_observe_contains_antennas_body_yaw():
    env = SimEnv(scene="empty", headless=True)
    ant = np.array([0.3, -0.2])
    obs = env.step(env.target_head7, ant)
    assert np.allclose(obs[6:8], env.antennas())
    assert obs[8] == pytest.approx(env.body_yaw)


def test_antenna_sign_convention():
    """ctrl[7:9] = -target; qpos[35:37] tracks the ctrl values (backend convention)."""
    env = SimEnv(scene="empty", headless=True)
    target = np.array([0.3, -0.3])
    # settle: antenna actuators have a gear ratio (qpos reaches ~half of ctrl in 10 ticks)
    for _ in range(100):
        env.step(env.target_head7, target)
    assert np.allclose(env.data.ctrl[7:9], -target, atol=1e-9)
    # joints converge toward ctrl = -target; the backend's own reader negates them
    # again: get_present_antenna_joint_positions() = -qpos = target
    ant_qpos = env.observe()[6:8]
    assert np.allclose(ant_qpos, -target, atol=0.05), f"ant qpos {ant_qpos} vs {-target}"
    ant_from_helper = np.asarray(env.backend.get_present_antenna_joint_positions())
    assert np.allclose(ant_from_helper, target, atol=0.05)


def test_body_yaw_actuated():
    env = SimEnv(scene="empty", headless=True)
    yaw = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(200):
        env.step(yaw, np.zeros(2))
    assert abs(env.body_yaw) > 1e-3


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def test_render_shape_dtype():
    env = SimEnv(scene="empty", headless=True)
    img = env.render(cam="studio_close", size=(360, 480))
    assert img.shape == (360, 480, 3)
    assert img.dtype == np.uint8


def test_render_after_motion():
    env = SimEnv(scene="empty", headless=True)
    for _ in range(50):
        env.step(env.target_head7, np.array([0.4, -0.4]))
    img = env.render(cam="studio_close", size=(360, 480))
    assert img.shape == (360, 480, 3) and img.dtype == np.uint8


# --------------------------------------------------------------------------
# Determinism (seeded episode replay)
# --------------------------------------------------------------------------


def _episode(seed: int, n: int = 60) -> np.ndarray:
    env = SimEnv(scene="empty", headless=True)
    env.seed(seed)
    env.reset()
    rng = env._rng
    seq = []
    for _ in range(n):
        head = env.target_head7 + rng.normal(0.0, 0.02, size=7)
        ant = rng.normal(0.0, 0.3, size=2)
        seq.append(env.step(head, ant))
    return np.array(seq)


def test_seed_determinism():
    a = _episode(seed=17, n=40)
    b = _episode(seed=17, n=40)
    assert a.shape == (40, 10) and b.shape == (40, 10)
    assert np.array_equal(a, b)


def test_different_seeds_differ():
    a = _episode(seed=1, n=30)
    b = _episode(seed=2, n=30)
    assert not np.allclose(a, b)


def test_reset_restores_observation():
    env = SimEnv(scene="empty", headless=True)
    obs0 = env.observe()
    for _ in range(30):
        env.step(env.target_head7 + 0.1, np.array([0.5, -0.5]))
    obs1 = env.reset()
    assert np.allclose(obs1, obs0)
    assert env.steps == 0


# --------------------------------------------------------------------------
# Context manager
# --------------------------------------------------------------------------


def test_context_manager():
    with SimEnv(scene="empty", headless=True) as env:
        assert env.observe().shape == (10,)
    assert not env._renderer