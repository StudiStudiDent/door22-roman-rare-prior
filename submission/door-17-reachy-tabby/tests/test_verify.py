"""Tests for Paket K — Verifikation (verify.sh, repro.py, .gitignore).

1. ``scripts/verify.sh``: existiert, ``bash -n`` syntax-ok, mit ``.venv/bin/python``.
2. ``scripts/repro.py``: ``hash_reports`` (sha256-Liste) mit tmp-Files testbar —
   deterministisch, sortiert, rekursiv, ``<sha256>  <relpath>``-Format.
3. ``.gitignore``: Negation hebt ``reports/*.gif`` / ``reports/*.mp4`` vom
   Root-``*.gif``/``*.mp4`` wieder frei — ``git check-ignore`` exit 1 = nicht
   ignoriert (Review-P0: das Asset muss nach draußen in git).
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


# ----------------------------------------------------------------------
# verify.sh: existiert + Syntax
# ----------------------------------------------------------------------


def test_verify_sh_exists_and_executable_syntax():
    """verify.sh existiert; ``bash -n`` = syntax-ok."""
    sh = SCRIPTS / "verify.sh"
    assert sh.exists(), f"{sh} fehlt"
    proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "pytest" in sh.read_text()
    assert ".venv/bin/python" in sh.read_text()


def test_repro_py_exists():
    assert (SCRIPTS / "repro.py").exists()


# ----------------------------------------------------------------------
# repro.hash_reports: sha256-Liste (tmp-Files)
# ----------------------------------------------------------------------


def test_hash_reports_list_format_and_determinism(tmp_path):
    """Zwei Dateien → sortierte ``<sha256>  <relpath>``-Zeilen, deterministisch.

    Sortierung: Path-Objekt (Dateiname) → a.json vor b.json.
    """
    (tmp_path / "b.json").write_text('{"b": 2}')
    (tmp_path / "a.json").write_text('{"a": 1}')

    mod = __import__("importlib").import_module("scripts.repro")
    rows = mod.hash_reports(tmp_path)
    assert len(rows) == 2
    ha = hashlib.sha256((tmp_path / "a.json").read_bytes()).hexdigest()
    hb = hashlib.sha256((tmp_path / "b.json").read_bytes()).hexdigest()
    expected = [f"{ha}  a.json", f"{hb}  b.json"]
    assert rows == expected
    # Determinismus: gleicher Input → identische Liste
    assert mod.hash_reports(tmp_path) == rows


def test_hash_reports_recurse_and_format(tmp_path):
    """Rekursiv (Unterordner) + Format ``hexdigest + 2 Spaces + relpath``."""
    sub = tmp_path / "live_frames"
    sub.mkdir()
    (sub / "episode_0.gif").write_bytes(b"\x00\x01gif")
    (tmp_path / "top.txt").write_bytes(b"top")

    mod = __import__("importlib").import_module("scripts.repro")
    rows = mod.hash_reports(tmp_path)
    assert len(rows) == 2
    rels = [r.split("  ", 1)[1] for r in rows]
    assert rels == sorted(rels)
    assert "live_frames/episode_0.gif" in rels
    for r in rows:
        digest, _, rel = r.partition("  ")
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def test_hash_reports_empty(tmp_path):
    """Leeres Verzeichnis → leere Liste (kein Crash)."""
    mod = __import__("importlib").import_module("scripts.repro")
    assert mod.hash_reports(tmp_path) == []


# ----------------------------------------------------------------------
# .gitignore: Review-P0 — reports/*.gif nicht ignoriert
# ----------------------------------------------------------------------


@pytest.mark.parametrize("rel", ["reports/live_all.gif", "reports/x.mp4",
                                 "reports/live_frames/episode_0.gif"])
def test_gitignore_asset_not_ignored(rel):
    """``git check-ignore reports/*.gif`` → exit 1 (nicht ignoriert).

    Root-``.gitignore`` frisst ``*.gif``/``*.mp4``; die Negation im
    Submission-Root-``.gitignore`` hebt sie für ``reports/`` wieder auf.
    """
    probe = ROOT / rel
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", rel],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1, (
        f"{rel} wird ignoriert (check-ignore exit {proc.returncode}) — "
        f"Negation fehlt? stderr: {proc.stderr}"
    )