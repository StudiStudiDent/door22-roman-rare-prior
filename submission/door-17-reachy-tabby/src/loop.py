"""Door 17 — Control-Loop: Segment-Predict + Mixer (Paket F).

``ControlLoop.run(episode_states, segment_hz=20, seg_seconds=3)`` — pro
Segment: state → ``TabPfnV4Client.predict`` (batch) → ``argmax(probas)`` =
Move-Klasse → Mixer: Ziel-Pose aus ``MOVES[klasse]`` (via ``expert.py``
``pose_to_head_joints``) → ctrl-Ziele → ``SimEnv.step`` (100-Hz-Interpolation
über decimation=10 Steps pro Frame).

Counter: ``predict_calls``, Wall-Total. Live-Modus:
``python src/loop.py --demo --episode <move_idx>`` → Episode durchspielen,
Frames sammeln (für G), ``reports/loop_demo.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Sequence

# Ensure repo root is on sys.path so ``src.X`` imports work when running
# ``python src/loop.py`` from the submission dir.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.expert import MOVES, MOVE_NAMES, pose_to_head_joints, move_targets
from src.sim import SimEnv
from src.tabpfn4_rest import TabPfnV4Client

__all__ = ["ControlLoop", "main"]

#: Segment-Parameter (plan §2.2, Review-P0-G3): 20 Hz, 3-s-Fenster.
DEFAULT_SEGMENT_HZ = 20
DEFAULT_SEG_SECONDS = 3
#: Steps pro Frame (100-Hz-Interpolation): segment_hz × seg_seconds = 60 Steps.
STEPS_PER_SEGMENT = DEFAULT_SEGMENT_HZ * DEFAULT_SEG_SECONDS  # = 60


class ControlLoop:
    """Predict-pro-Segment + Mixer: REST → argmax → Move-Ziel → SimEnv.step.

    ``run(episode_states)`` — pro Segment (``step_hz × seg_seconds`` Steps):
    1. state aus ``episode_states[t]`` (Zeile)
    2. ``TabPfnV4Client.predict(x_train, y_train, x_test=[state])`` → probas
    3. ``argmax(probas[0])`` = Move-Klasse
    4. Mixer: Ziel-Pose = ``MOVES[klasse].ziel_pose`` → ``pose_to_head_joints``
    5. ``SimEnv.step(head_joints, ant2)`` über ``decimation=10`` Steps
    6. Counter: ``predict_calls``, Wall-Total.

    Parameters
    ----------
    client : TabPfnV4Client | None
        REST-Client (Default: neu mit Token).
    x_train : pd.DataFrame | None
        Trainingsdaten (f0..f9). Default: None → aus data/expert.parquet.
    y_train : pd.Series | None
        Labels (y). Default: None → aus data/expert.parquet.
    seed : int
        Determinismus-Seed für SimEnv.
    """

    def __init__(self, client: TabPfnV4Client | None = None,
                 x_train: pd.DataFrame | None = None,
                 y_train: pd.Series | None = None,
                 seed: int = 42) -> None:
        self.client = client or TabPfnV4Client(fallback_token=True)
        self.seed = seed
        self._x_train = x_train
        self._y_train = y_train
        self.predict_calls = 0
        self.wall_total = 0.0
        self.classes_seen: list[int] = []

    def _load_train_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Default x_train/y_train aus data/expert.parquet (rows[:300])."""
        if self._x_train is not None and self._y_train is not None:
            return self._x_train, self._y_train
        root = Path(__file__).resolve().parent.parent
        df = pd.read_parquet(root / "data" / "expert.parquet")
        cols = [f"f{i}" for i in range(10)]
        x = df.iloc[:300][cols].reset_index(drop=True)
        y = df.iloc[:300]["y"].reset_index(drop=True)
        self._x_train, self._y_train = x, y
        return x, y

    def run(self, episode_states: np.ndarray,
            segment_hz: int = DEFAULT_SEGMENT_HZ,
            seg_seconds: int = DEFAULT_SEG_SECONDS) -> dict:
        """Segment-Predict + Mixer über ``episode_states`` (T, 10).

        Pro Segment: state → REST → argmax(probas) → Move-Klasse → Mixer →
       (ctrl-Ziele, SimEnv.step). Returns: moves_seq (List[int]),
        probas_max (List[float]), steps (int), wall_s (float), predict_calls.
        """
        env = SimEnv(scene="empty", headless=True)
        env.seed(self.seed)
        env.reset()

        x_train, y_train = self._load_train_data()
        steps_per_seg = segment_hz * seg_seconds
        n_segments = int(np.ceil(len(episode_states) / steps_per_seg))
        moves_seq: list[int] = []
        probas_max: list[float] = []

        t0 = time.time()
        for seg_idx in range(n_segments):
            seg_start = seg_idx * steps_per_seg
            seg_end = min(seg_start + steps_per_seg, len(episode_states))
            seg_states = episode_states[seg_start:seg_end]

            # Segment-Predict: batch aller states in diesem Segment
            x_test = pd.DataFrame(seg_states, columns=[f"f{i}" for i in range(10)])
            out = self.client.predict(x_train, y_train, x_test, task="classification")
            probas = out["probabilities"]
            wall_s = out["wall_s"]
            self.predict_calls += 1
            self.wall_total += wall_s

            # Mixer: pro Step in diesem Segment → argmax(probas[t]) = Move-Klasse
            for t in range(len(seg_states)):
                if t >= len(probas):
                    break
                row_probas = probas[t]
                k = int(np.argmax(row_probas))
                moves_seq.append(k)
                probas_max.append(float(np.max(row_probas)))
                self.classes_seen.append(k)

                # Mixer: Ziel-Pose aus MOVES[k] → pose_to_head_joints → ctrl
                move = move_targets(k)
                ziel_pose = move.ziel_pose
                head_joints = pose_to_head_joints(ziel_pose)
                ant2 = move.ant2
                body_yaw = move.body_yaw
                head_joints[0] = body_yaw  # head_joints[0] = yaw_body (sim.py)

                # Step: SimEnv.step (100-Hz-Interpolation über decimation=10)
                env.step(head_joints, ant2)

        wall_s_total = time.time() - t0
        return {
            "moves_seq": moves_seq,
            "probas_max": probas_max,
            "steps": len(moves_seq),
            "wall_s": wall_s_total,
            "predict_calls": self.predict_calls,
            "classes_seen": self.classes_seen,
        }


def _demo(move_idx: int, reports_dir: Path) -> dict:
    """``--demo``: Episode durchspielen (make_episode) → Loop.run → frames.

    Baut eine Episode via ``make_episode(seed, move_idx, steps=60)``,
    extrahiert states, läuft ``ControlLoop.run(states)`` → moves_seq,
    wall_s, calls → ``reports/loop_demo.json``.
    """
    from src.expert import make_episode

    seed = 42
    steps = 60
    ep = make_episode(seed, move_idx, steps=steps)
    states = ep["states"]

    loop = ControlLoop(seed=seed)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    report = {
        "episode": {
            "seed": seed,
            "move_idx": move_idx,
            "move_name": MOVE_NAMES[move_idx],
            "steps": steps,
        },
        "moves_seq": out["moves_seq"],
        "probas_max": out["probas_max"],
        "steps": out["steps"],
        "wall_s": out["wall_s"],
        "predict_calls": out["predict_calls"],
        "classes_seen": out["classes_seen"],
        "loop_stats": {
            "predict_calls": loop.predict_calls,
            "wall_total": loop.wall_total,
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "loop_demo.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    """CLI: ``python src/loop.py --demo --episode <move_idx>``."""
    import argparse

    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Door 17 — Control-Loop (Paket F)")
    ap.add_argument("--demo", action="store_true",
                    help="Episode durchspielen (make_episode → Loop.run)")
    ap.add_argument("--episode", type=int, default=0,
                    help="Move-Index (0..5) für --demo")
    ap.add_argument("--reports", type=Path, default=root / "reports",
                    help="Reports-Verzeichnis (default: reports/)")
    args = ap.parse_args()

    if not args.demo:
        ap.print_help()
        return

    report = _demo(args.episode, args.reports)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()