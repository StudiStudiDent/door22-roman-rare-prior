"""Tests for src/render.py — Render-Toolkit (Paket G).

Synth-Frames (20× (360,480,3)) → GIF existiert, Größe >1 KB, fps-Rate
(imageio-Planes/Duration), Overlay-Funktion liefert (H,W,3) zurück;
Kachel-Shape (2×3); Overlay-Text-Pfade (PIL).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.render import (
    frames_to_gif,
    make_overlay_fn,
    overlay_text,
    tile_panels,
)


def _synth_frames(n: int = 20, h: int = 360, w: int = 480,
                  seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            for _ in range(n)]


# ----------------------------------------------------------------------
# frames_to_gif: Existenz, Größe, fps, frames
# ----------------------------------------------------------------------


def test_frames_to_gif_exists_and_size(tmp_path):
    """20 Synth-Frames → GIF existiert, Größe >1 KB."""
    frames = _synth_frames(20)
    out = frames_to_gif(frames, tmp_path / "synth.gif", fps=10)

    assert out.exists()
    assert out.stat().st_size > 1024, f"GIF too small: {out.stat().st_size} bytes"
    assert out.suffix == ".gif"


def test_frames_to_gif_fps_rate(tmp_path):
    """fps-Rate: meta duration = 1000/fps ms und raw GCE delay = ms/10."""
    import imageio.v2 as imageio
    import struct

    frames = _synth_frames(10)
    out = frames_to_gif(frames, tmp_path / "fps.gif", fps=5)

    with imageio.get_reader(out) as reader:
        meta = reader.get_meta_data()
        dur = meta.get("duration")
        assert dur is not None, f"no duration in meta: {meta.keys()}"
        assert float(dur) == pytest.approx(1000.0 / 5, rel=0.05), f"fps rate: {dur}"

    # raw GCE delay (cs = ms/10) — unabhängig vom imageio-Reader.
    # Nur die *echten* Frame-Blöcke zählen: GIF-Frame = Graphic Control
    # Extension (0x21F9) + Image Descriptor (0x2C) + Image Data (0x003B).
    # Zufallsbytes in den Frame-Daten können ein scheinbares 0x21F9-Pärchen
    # enthalten → Filter: delay-Byte ∈ {0..100} (ms/10 = 1..20 bei fps≥1).
    raw = out.read_bytes()
    delays = []
    i = 0
    while i < len(raw):
        if raw[i] == 0x21 and raw[i + 1] == 0xF9:
            delay = struct.unpack("<H", raw[i + 4:i + 6])[0]
            if delay <= 100:
                delays.append(delay)
            i += 8
        else:
            i += 1
    assert delays == [20] * 10, f"raw GCE delays: {delays}"

    # Frames zählen: reader-Zähler
    with imageio.get_reader(out) as reader:
        n = sum(1 for _ in reader)
    assert n == 10


def test_frames_to_gif_default_fps(tmp_path):
    """Default fps=10 → duration = 100 ms."""
    frames = _synth_frames(5)
    out = frames_to_gif(frames, tmp_path / "default.gif")

    import imageio.v2 as imageio
    with imageio.get_reader(out) as reader:
        meta = reader.get_meta_data()
        dur = meta.get("duration")
        assert dur is not None
        assert float(dur) == pytest.approx(100.0, rel=0.05)


def test_frames_to_gif_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        frames_to_gif([], tmp_path / "empty.gif")


# ----------------------------------------------------------------------
# Overlay-Funktion: liefert (H, W, 3) zurück
# ----------------------------------------------------------------------


def test_overlay_fn_returns_hw3(tmp_path):
    """Overlay-Funktion liefert (H, W, 3) zurück."""
    frames = _synth_frames(6, h=120, w=160)
    moves = [0, 1, 2, 3, 4, 5]
    probs = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    overlay_fn = make_overlay_fn(moves, probs, wall_total=1.2)

    out = frames_to_gif(frames, tmp_path / "ov.gif", fps=10, overlay_fn=overlay_fn)
    assert out.exists()

    import imageio.v2 as imageio
    with imageio.get_reader(out) as reader:
        first = np.asarray(reader.get_data(0))
    assert first.shape == (120, 160, 3)
    assert first.dtype == np.uint8


def test_overlay_fn_contract():
    """overlay_fn(frame_idx, segment) → dict(text, prob, wall, segment)."""
    overlay_fn = make_overlay_fn([0, 2, 4], [0.9, 0.7, 0.5], wall_total=3.0)
    seg = {"segment": 1, "total": 3, "n_segments": 1}
    info = overlay_fn(1, seg)
    assert info["text"] == "Wink"          # moves[1] = 2
    assert info["prob"] == pytest.approx(0.7)
    assert info["wall"] == pytest.approx(3.0)
    assert info["segment"] == 1


def test_overlay_fn_missing_probabs_ok():
    """probas_max=None → kein prob-Key, Text trotzdem."""
    overlay_fn = make_overlay_fn([5, 5], None)
    info = overlay_fn(0, {"segment": 0})
    assert info["text"] == "Pause"
    assert "prob" not in info


# ----------------------------------------------------------------------
# overlay_text: Shape + Keys
# ----------------------------------------------------------------------


def test_overlay_text_shape_uint8():
    """overlay_text(img, lines) → (H, W, 3) uint8."""
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    out = overlay_text(img, [{"text": "hello"}])
    assert out.shape == (100, 120, 3)
    assert out.dtype == np.uint8
    assert out.ndim == 3


def test_overlay_text_banner_and_lines():
    """Banner + Lines: gezeichnet (nicht identisch zum Leer-Frame)."""
    img = np.full((100, 120, 3), 40, dtype=np.uint8)
    banner = {"text": "Nick", "prob": 0.87, "wall": 1.5}
    lines = [{"text": "#1/20"}]
    out = overlay_text(img, lines, banner=banner)
    assert not np.array_equal(out, img)
    assert out.shape == (100, 120, 3)


def test_overlay_text_bad_shape_raises():
    with pytest.raises(ValueError):
        overlay_text(np.zeros((10, 10), dtype=np.uint8), [])


# ----------------------------------------------------------------------
# tile_panels: 2×3-Kachel-Shape
# ----------------------------------------------------------------------


def test_tile_panels_shape():
    """6 Panels (H×W×3) → Kachel: rows×(header+H)+pad, cols×(W+pad)+pad."""
    panels = [np.full((60, 80, 3), v, dtype=np.uint8) for v in (10, 40, 80,
                                                                 110, 140, 170)]
    out = tile_panels(panels, cols=3, rows=2, labels=list("ABCDEF"))
    # 2 rows: 2*(44+60) + 3*pad(8) = 208+24 = 232; 3 cols: 3*(80+8)+8 = 272
    assert out.shape == (232, 272, 3)
    assert out.dtype == np.uint8


def test_tile_panels_empty_raises():
    with pytest.raises(ValueError):
        tile_panels([])