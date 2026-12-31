"""Tests for Paket N — Repro-End-to-End (requirements.txt, repro.py, README).

1. ``requirements.txt``: existiert, Pins vollständig (reachy-mini, mujoco,
   tabpfn, httpx2, pyarrow, pandas, torch, pytest — je ``==``-Pin), keine
   leeren Zeilen-Kommentare-Chaos.
2. ``scripts/repro.py``: ``ast.parse`` syntax-ok, ``--help``/``--dry-run``
   über ``main(argv)`` mit Exit 0, steps-Plan (probe/live/eval/manifest/
   sha256) in ``run_repro``-Doku verankert.
3. ``scripts/``-Liste vollständig: evidence.py, repro.py, verify.sh.
4. README: Repro-Sektion (``--dry-run``, Kommando-Sequenz) dokumentiert.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

# Pins, die der Judge-Repro brauchen (Package → Version-Pin erwartet)
REQUIRED_PINS = ("reachy-mini", "mujoco", "tabpfn", "httpx2", "pyarrow",
                 "pandas", "torch", "pytest", "imageio", "pillow", "numpy")

REQUIRED_SCRIPTS = ("evidence.py", "repro.py", "verify.sh")


def _req_pins() -> dict[str, str]:
    """requirements.txt → ``{name: version}`` (Pin ``==``)."""
    pins: dict[str, str] = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, ver = line.partition("==")
        pins[name.strip().lower()] = ver.strip()
    return pins


# ----------------------------------------------------------------------
# requirements.txt: existiert + Pins vollständig
# ----------------------------------------------------------------------


def test_requirements_exists():
    req = ROOT / "requirements.txt"
    assert req.exists(), "requirements.txt fehlt"
    assert req.stat().st_size > 0, "requirements.txt leer"


def test_requirements_pins_complete():
    """Pflicht-Pins mit ``==``: reachy-mini, mujoco, tabpfn, httpx2, pyarrow, …"""
    pins = _req_pins()
    missing = [p for p in REQUIRED_PINS if p not in pins]
    assert not missing, f"Fehlende Pins in requirements.txt: {missing}"


def test_requirements_all_pinned():
    """Jede Zeile (ohne Kommentar) trägt einen ``==``-Pin."""
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        assert "==" in line, f"Ohne Pin: {line!r}"


def test_requirements_no_unpinned_markers():
    """Keine ``>=``/``~=``-Weichzeichen in requirements.txt (harte Pins)."""
    body = "\n".join(l for l in (ROOT / "requirements.txt").read_text().splitlines()
                     if l.strip() and not l.strip().startswith("#"))
    for marker in (">=", "~=", "<", "!=", ">"):
        assert marker not in body, f"Weich-Pin {marker!r} in requirements.txt"


# ----------------------------------------------------------------------
# scripts/repro.py: Syntax + --dry-run + Plan
# ----------------------------------------------------------------------


def test_repro_py_ast_ok():
    """``ast.parse`` über scripts/repro.py (syntax-ok)."""
    src = (SCRIPTS / "repro.py").read_text()
    tree = ast.parse(src)  # SyntaxError bei Bruch
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {"run_repro", "main", "hash_reports", "sha256_text"} <= funcs


def test_repro_py_dry_run_exit_zero():
    """``main(['--dry-run'])`` → Exit 0, druckt alle fünf Schritte."""
    mod = __import__("importlib").import_module("scripts.repro")
    assert mod.main(["--dry-run"]) == 0


def test_repro_py_help():
    """``--help`` über ``main(argv)`` → SystemExit 0 (argparse-Help)."""
    mod = __import__("importlib").import_module("scripts.repro")
    import pytest
    with pytest.raises(SystemExit) as exc:
        mod.main(["--help"])
    assert exc.value.code == 0


def test_repro_py_plan_covers_all_steps():
    """Dry-Run-Text: probe, live, eval, manifest, sha256 + venv-Check."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "repro.py"), "--dry-run"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for step in ("venv", "probe", "live", "eval", "manifest", "sha256"):
        assert f"[dry-run] {step}:" in out, f"Schritt {step} fehlt im Dry-Run"
    assert "src/predict.py --probe" in out
    assert "src/run_live.py" in out
    assert "src/eval.py --live" in out


def test_repro_py_no_live_skips_live_eval():
    """``--dry-run --no-live``: kein live/eval-Schritt im Plan."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "repro.py"), "--dry-run", "--no-live"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert "[dry-run] live:" not in proc.stdout
    assert "[dry-run] eval:" not in proc.stdout
    assert "[dry-run] probe:" in proc.stdout


# ----------------------------------------------------------------------
# scripts/-Liste vollständig
# ----------------------------------------------------------------------


def test_scripts_complete():
    """evidence.py, repro.py, verify.sh vorhanden (Paket N-Liste)."""
    for name in REQUIRED_SCRIPTS:
        assert (SCRIPTS / name).exists(), f"scripts/{name} fehlt"


def test_evidence_py_ast_ok():
    ast.parse((SCRIPTS / "evidence.py").read_text())


# ----------------------------------------------------------------------
# README: Repro-Sektion
# ----------------------------------------------------------------------


def test_readme_repro_section():
    """README nennt die Repro-Sequenz (requirements.txt + repro.py + --dry-run)."""
    text = (ROOT / "README.md").read_text()
    assert "repro.py" in text
    assert "requirements.txt" in text
    assert "--dry-run" in text, "README dokumentiert --dry-run nicht"
    assert "pip install -r requirements.txt" in text, "Clone-Workflow fehlt"