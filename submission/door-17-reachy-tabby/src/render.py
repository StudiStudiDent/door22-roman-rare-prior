"""Door 17 — Render-Toolkit: Frames → GIF/MP4 + Overlay (Paket G).

``frames_to_gif(frames, out_path, fps=10, overlay_fn=None)`` — imageio-Mime.save
mit optionaler Overlay-Funktion pro Frame. Overlay (PIL ImageDraw, EN,
Default-Fallback-Schrift ``ImageFont.load_default()``): Frame-Number ``#k/T``,
Segment-Banner „TabPFN move: <NAME> (p<PROB>)" (fett, oben), Confidence-Balken
(Probas-Max), optional Wall-Zeit.

Overlay-Vertrag: ``overlay_fn(frame_idx, segment) -> dict`` mit Keys
``text`` (str, Segment-/Move-Name), ``prob`` (float, Probas-Max, optional),
``wall`` (float, Wall-Zeit in s, optional), ``segment`` (int, optional).

CLI ``--frames frames/*.png --out reports/x.gif`` (optional:
``reports/loop_demo.json`` als Overlay-Quelle — Keys ``moves_seq`` /
``probas_max`` / ``episode.move_name``).

PIL-Fonts: ``ImageFont.load_default(size=…)`` (PIL ≥10.1); die Default-Schrift
hat ein festes pixelbasiertes Bold-/Normal-Rendering, bold ist daher visuell
an Größe + Position erkannt, nicht an einem Font-Metric.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Sequence

# Ensure repo root is on sys.path so ``src.X`` imports work when running
# ``python src/render.py`` from the submission dir.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.expert import MOVE_NAMES

__all__ = [
    "frames_to_gif",
    "overlay_text",
    "make_overlay_fn",
    "tile_panels",
    "OVERLAY_BANNER", "OVERLAY_BAR_W", "OVERLAY_PAD",
]

#: Banner-/Overlay-Geometrie (360x480-Frame-Referenz, skaliert mit H).
OVERLAY_PAD = 10          # Pixel-Abstand Rand
OVERLAY_BAR_W = 120       # Confidence-Balken (Breite, skaliert mit H)
OVERLAY_BANNER_H = 30     # Banner-Höhe (skaliert mit H)

#: Font-Kandidaten (macOS zuerst; Fallback: load_default, keine Datei nötig).
_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Arial.ttf",
)


def _load_font(size: int, bold: bool = False):
    """PIL-Font: ``ImageFont.load_default(size)`` (PIL ≥10.1) mit Datei-Fallback."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        pass
    for cand in _FONT_CANDIDATES:
        p = Path(cand)
        if not bold or p.exists():
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except OSError:
                    continue
    return ImageFont.load_default()


def overlay_text(img: np.ndarray, lines: Sequence[dict],
                 banner: dict | None = None) -> np.ndarray:
    """Overlay auf ein (H, W, 3) uint8-Frame malen — gibt (H, W, 3) uint8 zurück.

    Parameters
    ----------
    img : np.ndarray
        Frame (H, W, 3) uint8.
    lines : list of dict
        Textzeilen, Keys: ``text`` (str), optional ``y`` (float, 0..1 relativ),
        ``size`` (int, Pixel; default = H/22), ``bold`` (bool), ``anchor``
        (``"lt"|"lm"|"lb"``), ``color`` (tuple, default weiß).
    banner : dict | None
        Optionales Segment-Banner (Zeile 1, fett, oben): Keys ``text`` (str,
        Move-Name), ``prob`` (float, Probas-Max), optional ``wall`` (float, s).
        Wird als „TabPFN move: <NAME> (p<PROB>)" gezeichnet, Confidence-Balken
        darunter, Wall-Zeit rechtsbündig unter dem Balken.
    """
    from PIL import Image, ImageDraw

    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) frame, got shape {arr.shape}")
    h, w = arr.shape[:2]

    pil = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(pil)

    def _put(text: str, y: float, size: int, bold: bool = False,
             anchor: str = "lt", color=(255, 255, 255)) -> None:
        font = _load_font(size, bold=bold)
        draw.text((OVERLAY_PAD, int(h * y)), text, font=font, fill=color,
                  anchor=anchor)

    base = max(11, int(h / 22))

    if banner is not None:
        name = str(banner.get("text", "?"))
        prob = banner.get("prob")
        prob_s = f" (p{float(prob):.2f})" if prob is not None else ""
        _put(f"TabPFN move: {name}{prob_s}", 0.02, base + 2, bold=True)

        bar_h = max(6, int(h / 40))
        bar_x = OVERLAY_PAD
        bar_y = int(h * 0.02) + base + 6
        frac = 0.0 if prob is None else float(np.clip(float(prob), 0.0, 1.0))
        bar_w = max(1, int(OVERLAY_BAR_W * (h / 480.0)))
        draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                       outline=(230, 230, 230), width=1)
        fill_w = int(bar_w * frac)
        if fill_w > 0:
            draw.rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h],
                           fill=(80, 220, 120))

        wall = banner.get("wall")
        if wall is not None:
            wall_s = f"predict wall {float(wall):.2f} s"
            _put(wall_s, (bar_y + bar_h + 4) / h, base, anchor="lt",
                 color=(220, 220, 220))

    for line in lines:
        _put(str(line.get("text", "")),
             float(line.get("y", 0.94)),
             int(line.get("size", base)),
             bold=bool(line.get("bold", False)),
             anchor=str(line.get("anchor", "lb")),
             color=tuple(line.get("color", (255, 255, 255))))

    return np.asarray(pil, dtype=np.uint8)


# ----------------------------------------------------------------------
# Overlay-Fabrik aus Loop-Output (moves_seq / probas_max)
# ----------------------------------------------------------------------

def make_overlay_fn(moves_seq: Sequence[int],
                    probas_max: Sequence[float] | None = None,
                    wall_total: float | None = None,
                    total: int | None = None) -> Callable[[int, dict], dict]:
    """Overlay-Funktion aus Segment-Daten (loop.py-Output / loop_demo.json).

    Returned ``overlay_fn(frame_idx, segment)`` liefert ``{text, prob, wall,
    segment}``: text = Move-Name der Segment-Klasse, prob = Probas-Max,
    wall = Wall-Zeit (optional). ``segment`` = Segment-Index aus ``segment``-Dict.
    """
    n = len(moves_seq)
    if total is None:
        total = n

    def overlay_fn(frame_idx: int, segment: dict) -> dict:
        seg_idx = int(segment.get("segment", frame_idx))
        k = moves_seq[seg_idx] if seg_idx < len(moves_seq) else 0
        prob = None
        if probas_max is not None and seg_idx < len(probas_max):
            prob = float(probas_max[seg_idx])
        out: dict = {"text": MOVE_NAMES[k] if 0 <= k < len(MOVE_NAMES) else str(k),
                     "segment": seg_idx}
        if prob is not None:
            out["prob"] = prob
        if wall_total is not None:
            out["wall"] = float(wall_total)
        return out

    return overlay_fn


# ----------------------------------------------------------------------
# GIF/MP4-Schreiben
# ----------------------------------------------------------------------

def frames_to_gif(frames: list[np.ndarray], out_path: str | Path,
                  fps: int = 10,
                  overlay_fn: Callable[[int, dict], dict] | None = None,
                  overlay_lines: Sequence[dict] | None = None) -> Path:
    """Frames (List (H, W, 3) uint8) → animiertes GIF (oder MP4 via Extension).

    Parameters
    ----------
    frames : list of np.ndarray
        Frames (H, W, 3) uint8.
    out_path : str | Path
        Ziel (``.gif`` oder ``.mp4``; mp4 via imageio-ffmpeg, optional).
    fps : int
        Abspielrate (Default 10; GIF duration = 1/fps s pro Frame).
    overlay_fn : callable | None
        ``overlay_fn(frame_idx, segment) -> dict`` (Keys text/prob/wall/segment).
        ``segment`` = ``{"segment": k, "total": T, "n_segments": n}`` — Segment
        = ceil((k+1) * n_segments / T)?? nein: Segment-index = round(k * n_seg / T);
        Default: 1 Segment.
    overlay_lines : list of dict | None
        Zusätzliche Textzeilen (siehe ``overlay_text``).

    Returns
    -------
    Path
        Geschriebener Pfad.

    Notes
    -----
    Frame-Zahl: len(frames); fps-Rate: ``duration = 1.0 / fps`` (imageio).
    Overlay je Frame via ``overlay_fn(frame_idx, segment)`` — ``segment["segment"]``
    = Segment-Index (0-basiert), segmentiert über die Frame-Zahl.
    """
    import imageio.v2 as imageio

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(f) for f in frames]
    if not frames:
        raise ValueError("frames_to_gif: empty frame list")
    n_frames = len(frames)

    out_frames: list[np.ndarray] = []
    for k, frame in enumerate(frames):
        seg = {"total": n_frames, "n_segments": max(1, n_frames), "segment": k}
        if overlay_fn is not None:
            info = overlay_fn(k, seg) or {}
            banner = None
            if "text" in info:
                banner = {"text": info["text"]}
                if "prob" in info:
                    banner["prob"] = info["prob"]
                if "wall" in info:
                    banner["wall"] = info["wall"]
            lines = list(overlay_lines or [])
            lines.append({"text": f"#{k + 1}/{n_frames}", "y": 0.97, "anchor": "lb",
                          "size": max(10, int(frame.shape[0] / 26))})
            out_frames.append(overlay_text(frame, lines, banner=banner))
        else:
            lines = list(overlay_lines or [])
            lines.append({"text": f"#{k + 1}/{n_frames}", "y": 0.97, "anchor": "lb",
                          "size": max(10, int(frame.shape[0] / 26))})
            out_frames.append(overlay_text(frame, lines))

    duration_ms = 1000.0 / float(fps)
    suffix = out_path.suffix.lower()
    if suffix == ".mp4":
        imageio.mimsave(out_path, out_frames, fps=fps, codec="libx264",
                        quality=8, macro_block_size=None)
    else:
        # imageio-GIF: ``duration`` = Millisekunden/Frames (imageio-Pillow >=2.9);
        # ``fps``-kwarg ist dort deprecated und wird ignoriert → delay = ms/10.
        imageio.mimsave(out_path, out_frames, duration=duration_ms, loop=0)
    return out_path


def tile_panels(panels: list[np.ndarray], cols: int = 3, rows: int = 2,
                labels: Sequence[str] | None = None,
                header_h: int = 44, pad: int = 8,
                bg=(18, 18, 22)) -> np.ndarray:
    """Panels (je H×W×3) → Kachel-GIF-Gewerbe: ``rows``×``cols`` Raster.

    Je Panel: Label-Banner oben („Move: <name>") + Panel-Frame. Returns:
    (rows*(header+H) + (rows-1)*pad, cols*(W + pad) + pad, 3) uint8.
    """
    from PIL import Image, ImageDraw

    panels = [np.asarray(p) for p in panels]
    if not panels:
        raise ValueError("tile_panels: empty panel list")
    ph, pw = panels[0].shape[:2]
    if labels is None:
        labels = [f"Panel {i}" for i in range(len(panels))]

    grid_w = cols * pw + (cols + 1) * pad
    grid_h = rows * (header_h + ph) + (rows + 1) * pad
    canvas = Image.new("RGB", (grid_w, grid_h), bg)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(max(13, header_h // 2), bold=True)

    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (pw + pad)
        y = pad + r * (header_h + ph + pad)
        draw.text((x, y), f"Move: {labels[i]}", font=font, fill=(255, 255, 255))
        canvas.paste(Image.fromarray(panel), (x, y + header_h))

    return np.asarray(canvas, dtype=np.uint8)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _load_overlay_source(json_path: Path) -> tuple[list[int], list[float], float, str]:
    """loop_demo.json als Overlay-Quelle: (moves_seq, probas_max, wall_total, name)."""
    data = json.loads(json_path.read_text())
    moves = [int(m) for m in data.get("moves_seq", [])]
    probs = [float(p) for p in data.get("probas_max", [])]
    wall = float(data.get("loop_stats", {}).get("wall_total",
                                               data.get("wall_s", 0.0)))
    name = str(data.get("episode", {}).get("move_name", "?"))
    return moves, probs, wall, name


def main() -> None:
    """CLI: ``python src/render.py --frames frames/*.png --out reports/x.gif``."""
    import argparse

    root = _ROOT
    ap = argparse.ArgumentParser(description="Door 17 — Render-Toolkit (Paket G)")
    ap.add_argument("--frames", nargs="+", type=Path, default=None,
                    help="Frame-PNGs (Globs erlaubt)")
    ap.add_argument("--out", type=Path, default=root / "reports" / "reachy_tabby.gif",
                    help="Ziel-GIF (oder .mp4)")
    ap.add_argument("--fps", type=int, default=10, help="GIF-Fps (default 10)")
    ap.add_argument("--overlay-json", type=Path, default=None,
                    help="reports/loop_demo.json als Overlay-Quelle (moves_seq)")
    ap.add_argument("--demo", action="store_true",
                    help="Synth-Frames (20x 360x480) → GIF (Pipeline-Smoke)")
    args = ap.parse_args()

    if args.demo:
        rng = np.random.default_rng(0)
        frames = [(rng.uniform(0, 255, size=(360, 480, 3))).astype(np.uint8)
                  for _ in range(20)]
        moves, probs, wall, name = ([0] * 20, [0.99] * 20, 1.5, "Nick")
        out = frames_to_gif(frames, args.out, fps=args.fps,
                            overlay_fn=make_overlay_fn(moves, probs, wall))
        print(f"wrote {out} ({out.stat().st_size} bytes)")
        return

    if not args.frames:
        ap.print_help()
        return

    frame_paths = sorted(set(p for pattern in args.frames for p in
                             (sorted(pattern.parent.glob(pattern.name))
                              if any(ch in pattern.name for ch in "*?[") else [pattern])))
    frames = []
    for p in frame_paths:
        import imageio.v2 as imageio
        frames.append(imageio.imread(p))

    overlay_fn = None
    overlay_lines = []
    if args.overlay_json is not None:
        moves, probs, wall, name = _load_overlay_source(args.overlay_json)
        overlay_fn = make_overlay_fn(moves, probs, wall)

    out = frames_to_gif(frames, args.out, fps=args.fps,
                        overlay_fn=overlay_fn, overlay_lines=overlay_lines)
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(frames)} frames)")


if __name__ == "__main__":
    main()