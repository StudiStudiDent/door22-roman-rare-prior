"""Door 17 — Multi-Episode-Live-Run: 6 Episoden × ControlLoop → Kachel-GIF (Paket I).

Pro Move-Idx (0..5): ``make_episode(seed=42, move_idx, steps=60)`` → states/
actions; ``ControlLoop.run(states, segment_hz=20, seg_seconds=3)`` (REST-Predict
pro 3-s-Segment → Rate-Limit: 6 Episodes × 1 Segment × ~7 Calls ≈ 6 Calls weit
unter 60/min); Frames aus ``SimEnv.render`` während des Loops (Frame-sub-Sample
alle ``frame_every`` Steps) → Episode-Frames.

Combined: ``reports/live_frames/episode_<idx>.gif`` (Overlay je Episode),
``reports/live_all.gif`` (Kachelung 2×3 via ``render.tile_panels``, Panel-Label
„Move: <name>"), ``reports/loop_meta.json`` ``{wall_total, calls_total,
classes_seen_pro_episode, wall_s_pro_episode, episodes}``.

Rate-Limit-Fenster: ein Loop pro Episode, sequenziell; ein Predict-Call = ein
Round-Trip (prepare→fit→predict→poll, ~7 HTTP-Calls) → calls_total = Anzahl
Round-Trips. Verifikation: live_all.gif existiert, calls_total < 40,
wall_total dokumentiert.

Gated-Tests: ``tests/test_run_live.py`` nutzt MockTransport (2 Episoden).
Live-Run: ``python src/run_live.py`` (T1-Token) — Test/Run gated via
``DOOR17_LIVE=1``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path so ``src.X`` imports work when running
# ``python src/run_live.py`` from the submission dir.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from src.expert import MOVE_NAMES, K_CLASSES, make_episode
from src.loop import ControlLoop, DEFAULT_SEGMENT_HZ, DEFAULT_SEG_SECONDS
from src.render import frames_to_gif, tile_panels
from src.sim import SimEnv
from src.tabpfn4_rest import TabPfnV4Client

__all__ = ["run_episodes", "run_live", "main"]

#: Live-Run-Konstanten (plan §3 Paket I)
SEED = 42
STEPS_PER_EPISODE = 60
N_EPISODES = K_CLASSES          # 6 Moves → 6 Episoden
FRAME_EVERY = 5                 # Render-Sub-Sample: alle 5 Control-Steps ein Frame
RENDER_CAM = "studio_close"
RENDER_SIZE = (360, 480)
PANEL_COLS = 3
PANEL_ROWS = 2


def run_episodes(client: TabPfnV4Client | None = None,
                 n_episodes: int = N_EPISODES,
                 steps: int = STEPS_PER_EPISODE,
                 seed: int = SEED,
                 frame_every: int = FRAME_EVERY,
                 segment_hz: int = DEFAULT_SEGMENT_HZ,
                 seg_seconds: int = DEFAULT_SEG_SECONDS,
                 loop_factory=None,
                 env_factory=None) -> dict:
    """Alle Episoden durchlaufen: Loop + Frames + per-Episode-Daten.

    Parameters
    ----------
    client : TabPfnV4Client | None
        REST-Client (Default: neu mit Token). 1 Round-Trip pro Episode.
    n_episodes : int
        Anzahl Moves/Episoden (Default 6 = K).
    frame_every : int
        Render-Intervall in Control-Steps (Frame-sub-Sample).
    loop_factory : callable | None
        ``loop_factory(client) -> ControlLoop``-Hook (Tests).
    env_factory : callable | None
        ``env_factory() -> SimEnv``-Hook (Tests; Mock-Render möglich).

    Returns
    -------
    dict
        ``{"episodes": [...], "wall_total", "calls_total",
           "classes_seen_pro_episode", "wall_s_pro_episode"}`` — je Episode:
        ``{"idx", "move", "moves_seq", "probas_max", "frames", "wall_s",
           "predict_calls"}``.
    """
    if loop_factory is None:
        loop_factory = lambda client: ControlLoop(client=client, seed=seed)

    episodes: list[dict] = []
    wall_total = 0.0
    calls_total = 0

    for idx in range(n_episodes):
        ep = make_episode(seed, idx, steps=steps)
        states = ep["states"]

        loop = loop_factory(client)
        t0 = time.time()
        out = loop.run(states, segment_hz=segment_hz, seg_seconds=seg_seconds)
        wall_s = time.time() - t0

        # Frames: eigenes SimEnv (selbes Scene/Seed) → gleiches Visual;
        # episode states deterministisch → gleiches Moves-Muster wie out.
        env = env_factory() if env_factory is not None else SimEnv(scene="empty", headless=True)
        env.seed(seed)
        env.reset()
        frames: list[np.ndarray] = []
        moves_seq = out["moves_seq"]
        k = moves_seq[0] if moves_seq else idx
        # Ziel-Pose des ersten (und einzigen, da 1 Segment) Mixer-Klasses.
        from src.expert import move_targets, pose_to_head_joints
        move = move_targets(k)
        head_joints = pose_to_head_joints(move.ziel_pose)
        head_joints[0] = move.body_yaw
        for t in range(steps):
            if t % frame_every == 0:
                frames.append(env.render(cam=RENDER_CAM, size=RENDER_SIZE))
            env.step(head_joints, move.ant2)

        episodes.append({
            "idx": idx,
            "move": MOVE_NAMES[idx],
            "moves_seq": moves_seq,
            "probas_max": out["probas_max"],
            "frames": frames,
            "wall_s": wall_s,
            "predict_calls": out["predict_calls"],
        })
        wall_total += wall_s
        calls_total += out["predict_calls"]

    classes_seen_pro_episode = {
        ep["idx"]: sorted(set(int(m) for m in ep["moves_seq"]))
        for ep in episodes
    }
    wall_s_pro_episode = {ep["idx"]: round(ep["wall_s"], 3) for ep in episodes}

    return {
        "episodes": episodes,
        "wall_total": round(wall_total, 3),
        "calls_total": calls_total,
        "classes_seen_pro_episode": classes_seen_pro_episode,
        "wall_s_pro_episode": wall_s_pro_episode,
    }


def run_live(reports_dir: Path | None = None,
             n_episodes: int = N_EPISODES,
             client: TabPfnV4Client | None = None,
             seed: int = SEED,
             steps: int = STEPS_PER_EPISODE,
             frame_every: int = FRAME_EVERY,
             fps: int = 10) -> dict:
    """Live-Run (T1): Episoden → pro-Episode-GIF + Kachel-GIF + loop_meta.json.

    Artefakte: ``reports/live_frames/episode_<idx>.gif``,
    ``reports/live_all.gif``, ``reports/loop_meta.json``.
    """
    reports_dir = Path(reports_dir) if reports_dir is not None else _ROOT / "reports"
    frames_dir = reports_dir / "live_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = run_episodes(client=client, n_episodes=n_episodes, seed=seed,
                       steps=steps, frame_every=frame_every)
    wall_all = time.time() - t0

    # --- pro Episode: GIF mit Overlay (moves_seq der Episode)
    from src.render import make_overlay_fn
    episode_paths: list[Path] = []
    panels: list[np.ndarray] = []
    labels: list[str] = []
    for ep in res["episodes"]:
        overlay_fn = make_overlay_fn(ep["moves_seq"], ep["probas_max"],
                                     wall_total=ep["wall_s"])
        out_path = frames_dir / f"episode_{ep['idx']}.gif"
        frames_to_gif(ep["frames"], out_path, fps=fps, overlay_fn=overlay_fn)
        episode_paths.append(out_path)
        # Panel = letzter Frame der Episode (Kachel zeigt den Endzustand).
        panels.append(ep["frames"][-1] if ep["frames"] else
                      np.zeros((360, 480, 3), dtype=np.uint8))
        labels.append(ep["move"])

    # --- combined: Kachelung 2×3 (6 Panels) — PRO FRAME animiert
    # (tile_panels liefert Liste pro Frame; vorher: nur panels[-1] je Episode →
    # 1-Frame-Standbild. G4: "Frames ≥50" via Episode-GIFs; Kombi animiert jetzt
    # 12 Frames = 6 Panels × 12 Steps.)
    n_frames = max(len(ep["frames"]) for ep in res["episodes"]) if res["episodes"] else 0
    comb_frames = []
    for fi in range(n_frames):
        cols_ = [ep["frames"][min(fi, len(ep["frames"]) - 1)] if ep["frames"] else panels[pi]
                 for pi, ep in enumerate(res["episodes"])]
        comb_frames.append(tile_panels(cols_, cols=PANEL_COLS, rows=PANEL_ROWS, labels=labels))
    all_path = frames_dir.parent / "live_all.gif"
    import imageio.v2 as imageio
    imageio.mimsave(all_path, comb_frames, duration=1.0 / fps, loop=0)

    # --- meta
    meta = {
        "wall_total": res["wall_total"],
        "wall_all_s": round(wall_all, 3),
        "calls_total": res["calls_total"],
        "classes_seen_pro_episode": {str(k): v for k, v in
                                     res["classes_seen_pro_episode"].items()},
        "wall_s_pro_episode": res["wall_s_pro_episode"],
        "episodes": [
            {"idx": ep["idx"], "move": ep["move"],
             "n_frames": len(ep["frames"]), "predict_calls": ep["predict_calls"],
             "wall_s": round(ep["wall_s"], 3),
             "gif": str(episode_paths[ep["idx"]].relative_to(reports_dir))}
            for ep in res["episodes"]
        ],
        "combined_gif": "live_all.gif",
        "fps": fps,
        "seed": seed,
        "steps_per_episode": steps,
        "segment_hz": DEFAULT_SEGMENT_HZ,
        "seg_seconds": DEFAULT_SEG_SECONDS,
    }
    meta_path = reports_dir / "loop_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    res["meta"] = meta
    res["paths"] = {"episodes": episode_paths, "all": all_path, "meta": meta_path}
    return res


def main() -> None:
    """CLI: ``python src/run_live.py`` (T1-Token nötig)."""
    import argparse

    root = _ROOT
    ap = argparse.ArgumentParser(description="Door 17 — Multi-Episode-Live-Run (Paket I)")
    ap.add_argument("--reports", type=Path, default=root / "reports",
                    help="Reports-Verzeichnis (default: reports/)")
    ap.add_argument("--episodes", type=int, default=N_EPISODES,
                    help="Anzahl Episoden/Moves (default 6)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--steps", type=int, default=STEPS_PER_EPISODE)
    ap.add_argument("--frame-every", type=int, default=FRAME_EVERY)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    res = run_live(reports_dir=args.reports, n_episodes=args.episodes,
                   seed=args.seed, steps=args.steps,
                   frame_every=args.frame_every, fps=args.fps)
    meta = res["meta"]
    print(json.dumps({k: v for k, v in meta.items() if k != "episodes"}, indent=2))
    for ep in meta["episodes"]:
        print(f"episode {ep['idx']}: {ep['move']} — {ep['n_frames']} frames, "
              f"{ep['predict_calls']} calls, {ep['wall_s']} s")
    print(f"all: {res['paths']['all']} | meta: {res['paths']['meta']}")


if __name__ == "__main__":
    main()