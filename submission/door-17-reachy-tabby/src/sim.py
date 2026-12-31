"""Door 17 — Sim-Wrapper over the Reachy-Mini-MuJoCo backend (Paket B).

Facts (plan §0.1, verified against ``reachy_mini 1.16.0`` / ``mujoco 3.3.0``):
- ``scene.xml``: ``nu=9``, ``nq=37``, ``timestep=0.002 s``, ``decimation=10``.
- Actuators (order): ``yaw_body(0)``, ``stewart_1..6(1..6)``, ``right_antenna(7)``,
  ``left_antenna(8)`` — ``ctrl[:7]`` = head targets, ``ctrl[7:9]`` = antenna targets.
- ``MujocoBackend.run()`` is an **endless** loop (``while not should_stop``) fed by a
  daemon thread — never call it. This wrapper drives ``mujoco.mj_step`` itself, one
  control tick per ``step()`` (``decimation`` sim steps per control tick), matching
  the backend's own pattern (backend.py: ``ctrl[:7]=target_head``, ``ctrl[-2:]=-target_ant``).
- Antenna sign: the backend flips target antennas ``ctrl[-2:] = -target``; the joint
  ``qpos`` for ``right/left_antenna`` sits at ``joint_qpos_addr[-2:]`` (= 35, 36) and
  tracks ``ctrl`` there — so ``qpos[35:37]`` converges to ``-target`` (the backend's
  reader negates it again: ``get_present_antenna_joint_positions() = -qpos = target``).
- Head pose: ``get_mj_present_head_pose()`` returns the ``head`` site as a 4x4 matrix
  (translation in **m**, z offset −0.177 baked in). ``get_current_head_pose()`` is only
  refreshed inside ``run()`` — stale here, so this module reads the MuJoCo state
  directly via ``get_mj_present_head_pose()``.

``SimEnv`` API:
- ``SimEnv(scene="empty", headless=True)``
- ``step(ziel_head7, ziel_ant2=None)`` — one control tick (decimation × ``mj_step``).
- ``observe()`` — ``np.ndarray(10,)``: head xyz (mm) + rpy (°) + antennas (qpos[35:37])
  + body_yaw (qpos[0]) + phase.
- ``render(cam="studio_close", size=(360, 480))`` — ``(H, W, 3) uint8``.
- ``head_pose()`` — 6 features: xyz (mm), rpy (°).
- ``targets``/``ctrl`` helpers: ``set_targets``, ``reset``, ``qpos``, ``body_yaw``.
"""

from __future__ import annotations

import numpy as np
from typing import Sequence

import mujoco

from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend

__all__ = ["SimEnv", "DEVICES_CAMS", "HEAD_RPY"]

#: Control-loop facts (plan §0.1)
DECIMATION = 10          # sim steps per control tick -> 100 Hz control (0.002 s × 10 = 0.02 s? no: 0.002s timestep, 10 steps = 20 ms -> 50 Hz; backend comment: 50hz; plan §0.1 says "decimation=10" — kept literal)
TIMESTEP = 0.002         # s (500 Hz sim)

#: qpos indices (verified: qpos names yaw_body, stewart_1..6, passive_*, right_antenna, left_antenna)
QPOS_YAW_BODY = 0        # body yaw (single-DOF yaw joint, rad)
QPOS_ANT_R = 35          # right_antenna (rad) — equals ctrl[7] at convergence
QPOS_ANT_L = 36          # left_antenna (rad) — equals ctrl[8] at convergence

#: The two virtual cameras in ``empty.xml`` (``mujoco`` names: studio_close, eye_camera)
DEVICES_CAMS = ("studio_close", "eye_camera")

HEAD_RPY: tuple[tuple[str, str, str], ...] = (
    ("roll", "pitch", "yaw"),
)


def rpy_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """Extract ZYX Euler angles (degrees) from a rotation matrix."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-9
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


class SimEnv:
    """Headless Reachy-Mini-MuJoCo environment with direct control.

    Parameters
    ----------
    scene:
        Scene name inside ``reachy_mini/descriptions/reachy_mini/mjcf/scenes/``.
        Default ``"empty"``.
    headless:
        Passed through to ``MujocoBackend`` (no viewer). Default ``True``.
    """

    def __init__(self, scene: str = "empty", headless: bool = True) -> None:
        self.backend = MujocoBackend(headless=headless, scene=scene)
        self.model = self.backend.model
        self.data = self.backend.data
        self.decimation = int(self.backend.decimation)      # = 10
        self.timestep = float(self.model.opt.timestep)       # = 0.002
        self._phase = 0.0                                   # sim-time seconds, own counter
        self._steps = 0                                     # control ticks elapsed
        self._rng = np.random.default_rng()
        self._renderer: dict[tuple[int, int], mujoco.Renderer] = {}

        # Initial targets = the model's own init state (qpos0: head joints 0, antennas 0;
        # the backend's INIT_ANTENNAS (-0.1745, 0.1745) is an anti-shake offset applied
        # later by the daemon). ctrl[7:9] = -target per the backend convention.
        self.target_head7 = self.backend.get_present_head_joint_positions().copy()
        self.target_ant2 = np.zeros(2, dtype=float)
        self.data.ctrl[:7] = self.target_head7
        self.data.ctrl[7:9] = -self.target_ant2
        mujoco.mj_forward(self.model, self.data)  # consistent init state (site_xpos etc.)

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @property
    def qpos(self) -> np.ndarray:
        """Full ``qpos`` clone (nq,)."""
        return self.data.qpos.copy()

    @property
    def body_yaw(self) -> float:
        """Body yaw joint (rad) — ``qpos[0]``."""
        return float(self.data.qpos[QPOS_YAW_BODY])

    def head_pose(self) -> np.ndarray:
        """Head pose as 6 features: ``[x, y, z] (mm)`` + ``[roll, pitch, yaw] (°)``.

        Translation comes from the ``head`` site (``get_mj_present_head_pose``, m → mm),
        angles from its rotation matrix (ZYX, degrees).
        """
        pose = np.asarray(self.backend.get_mj_present_head_pose())
        xyz_mm = pose[:3, 3] * 1000.0
        roll, pitch, yaw = rpy_from_matrix(pose[:3, :3])
        return np.array([xyz_mm[0], xyz_mm[1], xyz_mm[2], roll, pitch, yaw], dtype=float)

    def antennas(self) -> np.ndarray:
        """Antenna joint positions ``(2,)`` — ``qpos[35], qpos[36]`` (rad)."""
        return self.data.qpos[QPOS_ANT_R:QPOS_ANT_L + 1].copy()

    def observe(self) -> np.ndarray:
        """10-dim observation: ``head xyz (mm, 3) + rpy (°, 3) + antennas (2) + body_yaw + phase``.

        ``phase`` is sim time in seconds (float, monotonic across the episode).
        """
        head = self.head_pose()
        ant = self.antennas()
        return np.array([
            head[0], head[1], head[2],      # x, y, z (mm)
            head[3], head[4], head[5],      # roll, pitch, yaw (°)
            ant[0], ant[1],                 # right_ant, left_ant (rad)
            self.body_yaw,                  # qpos[0] (rad)
            self._phase,                    # sim seconds
        ], dtype=float)

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def set_targets(self, ziel_head7: Sequence[float] | np.ndarray,
                    ziel_ant2: Sequence[float] | np.ndarray | None = None) -> None:
        """Write control targets (no stepping).

        ``ziel_head7`` — head joint targets, length 7 (yaw + stewart_1..6), rad.
        ``ziel_ant2`` — antenna targets ``(right, left)``, rad; flipped to
        ``ctrl[7:9] = -target`` per the backend's ``ctrl[-2:] = -target_ant``.
        """
        self.target_head7 = np.asarray(ziel_head7, dtype=float)
        self.data.ctrl[:7] = self.target_head7
        if ziel_ant2 is not None:
            self.target_ant2 = np.asarray(ziel_ant2, dtype=float)
            self.data.ctrl[7:9] = -self.target_ant2

    def step(self, ziel_head7: Sequence[float] | np.ndarray,
             ziel_ant2: Sequence[float] | np.ndarray | None = None) -> np.ndarray:
        """One control tick: set targets, then ``decimation`` × ``mj_step``.

        Own loop — **not** ``backend.run()`` (endless, ``while not should_stop``).
        Returns ``observe()`` after the tick.
        """
        self.set_targets(ziel_head7, ziel_ant2)
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        self._phase += self.decimation * self.timestep
        self._steps += 1
        return self.observe()

    # ------------------------------------------------------------------
    # Episode helpers
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset MuJoCo state to initial config; return ``observe()``.

        ``mj_resetData`` + ``mj_forward``; targets rewritten from the fresh ctrl.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:7] = self.target_head7
        self.data.ctrl[7:9] = -self.target_ant2
        mujoco.mj_forward(self.model, self.data)
        self._phase = 0.0
        self._steps = 0
        return self.observe()

    def seed(self, seed: int) -> None:
        """Re-seed the internal RNG (deterministic episodes downstream)."""
        self._rng = np.random.default_rng(seed)

    @property
    def steps(self) -> int:
        """Control ticks elapsed since the last ``reset()``."""
        return self._steps

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, cam: str = "studio_close", size: tuple[int, int] = (360, 480)) -> np.ndarray:
        """Render the virtual ``cam`` at ``(height, width)`` — ``(H, W, 3) uint8``.

        Cached per ``size``; ``cam`` name must exist in the scene (``studio_close``
        or ``eye_camera`` in ``empty.xml``).
        """
        key = (int(size[0]), int(size[1]))
        renderer = self._renderer.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=key[0], width=key[1])
            self._renderer[key] = renderer
        renderer.update_scene(self.data, camera=cam)
        return renderer.render()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Drop the cached renderers (backend needs no explicit shutdown)."""
        self._renderer.clear()

    def __enter__(self) -> "SimEnv":
        return self

    def __exit__(self, *exc) -> None:
        self.close()