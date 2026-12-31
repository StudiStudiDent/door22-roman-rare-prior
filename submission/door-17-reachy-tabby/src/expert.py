"""Door 17 — Expert policy: parametrisierte Moves + Episode-Recorder (Paket C).

K=6 Moves (plan §2.2): Nick, Nick-flach, Wink, Neigen-l, Neigen-r, Pause.
Jede Klasse = (start_pose, ziel_pose, tempowinkel) — minjerk-Interpolation
auf Head-Pose-Ziele (xyz mm + rpy °) + Antennen-Ziele + body_yaw.

API:
- ``make_episode(seed, move_idx, steps=60)`` → dict mit states (steps,10),
  actions (steps,10), label (int), move (str), seed (int).
- ``EpisodeRecorder`` → ``to_df()`` → pd.DataFrame mit f0..f9, y, moves.

State (10): head xyz (mm, 3) + rpy (°, 3) + antennas (rad, 2) + body_yaw (rad) + phase.
Action (10): head_joints[7] (rad), antennas[2] (rad), body_yaw (rad).
Label: move-Klasse 0..5.

Determinismus: Seed → identische Zustands-/Zielfolge.
"""

from __future__ import annotations

import numpy as np
from typing import Sequence

from src.sim import SimEnv, QPOS_ANT_R, QPOS_ANT_L, QPOS_YAW_BODY

__all__ = [
    "move_targets", "make_episode", "EpisodeRecorder",
    "K_CLASSES", "MOVE_NAMES",
]

#: K = 6 Move-Klassen (plan §2.2)
K_CLASSES = 6

#: Move-Namen (Reihenfolge = Klassen-Label 0..5)
MOVE_NAMES = ("Nick", "Nick-flach", "Wink", "Neigen-l", "Neigen-r", "Pause")

#: Parameter einer Move-Klasse:
#: start_pose = (x, y, z, roll, pitch, yaw) — Head-Pose (mm + °)
#: ziel_pose = (x, y, z, roll, pitch, yaw) — Head-Pose (mm + °)
#: ant2 = (right_ant, left_ant) — Antennen-Ziele (rad)
#: body_yaw = float — Body-Yaw-Ziel (rad)
#: tempowinkel → in ``make_episode`` interpretiert als steps/segment duration
class MoveDef:
    """Definition eines Moves: Start-Ziel + End-Ziel + Antennen + Body-Yaw."""

    def __init__(self, start_pose: tuple[float, ...], ziel_pose: tuple[float, ...],
                 ant2: tuple[float, float], body_yaw: float) -> None:
        self.start_pose = np.array(start_pose, dtype=float)
        self.ziel_pose = np.array(ziel_pose, dtype=float)
        self.ant2 = np.array(ant2, dtype=float)
        self.body_yaw = body_yaw

    def interpolate(self, s: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Minjerk-Rampe (5. Ordnung): P(s) = P0 + (P1-P0)·(10s³ - 15s⁴ + 6s⁵).

        s ∈ [0,1] → (head_xyz_rpy_6, ant2_2, body_yaw).
        """
        s = float(np.clip(s, 0.0, 1.0))
        s5 = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        head = self.start_pose + (self.ziel_pose - self.start_pose) * s5
        ant = self.ant2 * s5
        yaw = self.body_yaw * s5
        return head, ant, yaw


#: Die sechsMoves (Parametrisierung):
#: Head-Pose = (x mm, y mm, z mm, roll °, pitch °, yaw °).
#: Idle-Referenz (gemessen, test_sim.py): head_site_z ≈ -27 mm (site_offset -0.177 baked in),
#: x/y ≈ 0, rpy ≈ 0. Relative Bewegung = Delta auf Idle.
#: Antennen: idle = (0, 0). Body-Yaw: idle = 0.
MOVES: tuple[MoveDef, ...] = (
    # 0 — Nick: Kopf nickt (pitch +/- 20°, y ≈ 0)
    MoveDef(start_pose=(0.0, 0.0, -27.0, 0.0, -20.0, 0.0),
            ziel_pose=(0.0, 0.0, -27.0, 0.0, 20.0, 0.0),
            ant2=(0.0, 0.0), body_yaw=0.0),
    # 1 — Nick-flach: langsames, flaches Nicken (pitch ±10°, z +5 mm)
    MoveDef(start_pose=(0.0, 0.0, -27.0, 0.0, -10.0, 0.0),
            ziel_pose=(0.0, 0.0, -22.0, 0.0, 10.0, 0.0),
            ant2=(0.0, 0.0), body_yaw=0.0),
    # 2 — Wink: roll (roll ±25°, z +10 mm), Antennen leicht animiert
    MoveDef(start_pose=(0.0, 0.0, -27.0, -25.0, 0.0, 0.0),
            ziel_pose=(0.0, 0.0, -17.0, 25.0, 0.0, 0.0),
            ant2=(0.3, -0.3), body_yaw=0.0),
    # 3 — Neigen-l: yaw -20° (links, x -15 mm)
    MoveDef(start_pose=(0.0, 0.0, -27.0, 0.0, 0.0, -20.0),
            ziel_pose=(-15.0, 0.0, -27.0, 0.0, 0.0, 20.0),
            ant2=(0.0, 0.0), body_yaw=0.0),
    # 4 — Neigen-r: yaw +20° (rechts, x +15 mm)
    MoveDef(start_pose=(0.0, 0.0, -27.0, 0.0, 0.0, 20.0),
            ziel_pose=(15.0, 0.0, -27.0, 0.0, 0.0, -20.0),
            ant2=(0.0, 0.0), body_yaw=0.0),
    # 5 — Pause: Stillstand (start == ziel)
    MoveDef(start_pose=(0.0, 0.0, -27.0, 0.0, 0.0, 0.0),
            ziel_pose=(0.0, 0.0, -27.0, 0.0, 0.0, 0.0),
            ant2=(0.0, 0.0), body_yaw=0.0),
)


def move_targets(move_idx: int) -> MoveDef:
    """Zugehörige Move-Definition (Index 0..5)."""
    if move_idx < 0 or move_idx >= len(MOVES):
        raise ValueError(f"move_idx {move_idx} out of range [0, {len(MOVES)})")
    return MOVES[move_idx]


def pose_to_head_joints(pose: np.ndarray) -> np.ndarray:
    """Approx. Head-Pose (xyz mm, rpy °) → Head-Joint-Ziele (7 rad).

    Vereinfachte Kinematik: yaw_body = rpy[2] (deg→rad),
    stewart_1..3 = Roll/Pitch/Yaw (deg→rad), stewart_4..6 = 0.
    (Nur Zielgenerierung für ``step()``; Genauigkeit ≠ exakte FK — reicht.)
    """
    xyz_mm = pose[:3]
    rpy_deg = pose[3:6]
    yaw = np.radians(rpy_deg[2])
    roll = np.radians(rpy_deg[0])
    pitch = np.radians(rpy_deg[1])
    # Head-Yaw in qpos[0] (body_yaw), aber Head-Yaw = rpy[2] → wir setzen body_yaw
    # separate; head_joints[0] ist auch yaw_body (sim.py: QPOS_YAW_BODY=0).
    # Für die Approximation: head_joints = [yaw, roll, pitch, 0, 0, 0, 0]
    # X/Y-Kopplung: x/y (mm) werden als Head-Yaw-Anteil gemappt (±15 mm → ±0.3 rad)
    # — body_yaw-Proxy-Muster aus dem Backend (ctrl[:7][0] = yaw_target);
    # x/y steuern so die sichtbare seitliche Neigung (Neigen-l/r).
    x_mm = xyz_mm[0]
    y_mm = xyz_mm[1]
    yaw_x = (x_mm / 15.0) * np.radians(20.0) + (y_mm / 15.0) * np.radians(10.0)
    return np.array([yaw + yaw_x, roll, pitch, 0.0, 0.0, 0.0, 0.0], dtype=float)


def make_episode(seed: int, move_idx: int, steps: int = 60) -> dict:
    """Eine Episode: deterministische Zustands-/Zielfolge für ``move_idx``.

    Parameters
    ----------
    seed : int
        Determinismus-Seed (→ identische Zustands-/Zielfolge bei identischem Seed).
    move_idx : int
        Move-Klasse (0..5).
    steps : int
        Anzahl Control-Ticks (Default 60 ≈ 1,2 s bei 50 Hz).

    Returns
    -------
    dict
        ``{"states": np.ndarray(steps,10), "actions": np.ndarray(steps,10),
           "label": int, "move": str, "seed": int}``.

    Determinismus
    -------------
    Seed steuert: init (reset), Antennen-RNG (leichte Jitter, σ=0.01), phase.
    Gleiches (seed, move_idx, steps) → identische states/actions-Arrays.
    """
    env = SimEnv(scene="empty", headless=True)
    env.seed(seed)
    env.reset()
    move = move_targets(move_idx)

    states = np.empty((steps, 10), dtype=np.float64)
    actions = np.empty((steps, 10), dtype=np.float64)

    for t in range(steps):
        # s ∈ [0,1] über die Episode (minjerk-Rampe)
        s = (t + 1) / steps
        head_pose_6, ant2_2, body_yaw_target = move.interpolate(s)

        # Ziel-Targets aus der interpolierten Pose
        head_joints = pose_to_head_joints(head_pose_6)
        # Antennen-Ziel + leichter Jitter (deterministisch via env._rng)
        ant_target = ant2_2 + env._rng.normal(0.0, 0.01, size=2)
        # Head-Yaw-Ziel: rpy[2]-Yaw + x/y-Kopplung (Pose) — body_yaw_target ist
        # KEIN Head-Yaw-Ersatz (vorher: head_joints[0]=body_yaw_target → Head-Yaw
        # verloren, Neigen-l/r/Pause identisch; yaw_x s. pose_to_head_joints).
        head_joints[0] = head_pose_6[5] * np.pi / 180.0 + (head_pose_6[0] / 15.0) * np.radians(20.0) + (head_pose_6[1] / 15.0) * np.radians(10.0)

        # Step: set_targets + mj_step (decimation×), return observe()
        obs = env.step(head_joints, ant_target)

        states[t] = obs
        actions[t] = np.concatenate([head_joints, ant_target, [body_yaw_target]])

    return {
        "states": states,
        "actions": actions,
        "label": move_idx,
        "move": MOVE_NAMES[move_idx],
        "seed": seed,
    }


class EpisodeRecorder:
    """Sammelt Episoden in einem DataFrame (f0..f9, y, moves).

    Usage::

        rec = EpisodeRecorder()
        rec.add(make_episode(42, 0, steps=60))
        df = rec.to_df()  # pd.DataFrame mit Spalten f0..f9, y, moves
    """

    def __init__(self) -> None:
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._labels: list[int] = []
        self._moves: list[str] = []

    def add(self, episode: dict) -> None:
        """Füge eine Episode aus ``make_episode`` hinzu."""
        self._states.append(episode["states"])
        self._actions.append(episode["actions"])
        self._labels.append(episode["label"])
        self._moves.append(episode["move"])

    def to_df(self):
        """Kumulierter DataFrame: Spalten f0..f9 (features), y (int label), moves (str).

        Reihenfolge: Episode 0 Step 0, Episode 0 Step 1, …, Episode 1 Step 0, …
        """
        import pandas as pd

        rows = []
        y_vals = []
        moves_vals = []
        for states, actions, label, move in zip(self._states, self._actions,
                                                self._labels, self._moves):
            n_steps = states.shape[0]
            # Features (10) aus states; Action aus actions (10, aber wir nehmen states als "features")
            for t in range(n_steps):
                rows.append(states[t])
                y_vals.append(label)
                moves_vals.append(move)
        X = np.array(rows, dtype=np.float64).reshape(-1, 10)
        y = np.array(y_vals, dtype=np.int32)
        moves = pd.Series(moves_vals, dtype="string")
        cols = [f"f{i}" for i in range(10)]
        return pd.DataFrame(X, columns=cols).assign(y=y, moves=moves)

    def __len__(self) -> int:
        """Anzahl Episoden (nicht Steps)."""
        return len(self._moves)