"""Repro-Verdrahtung: ``src/verify.py`` (Paket I, I3) — Checkpoint-Hash-Authority.

Vertrag (Plan §5 Zeile F / Voice-Review §5 items 4–5):
- ``--weights-check`` — jeder Eintrag in ``reports/weights.sha256`` wird gegen
  die Live-Bytes geprüft; ein Checkpoint auf der Platte ohne Eintrag = FAIL;
  Exit-Code 1 bei Mismatch/fehlendem Eintrag, 0 wenn alles matcht.
- ``--weights-update`` — schreibt ``reports/weights.sha256`` aus den Training-
  Sidecars (``<pt>.sha256``), repo-relative Pfade, ein Eintrag je ``.pt``,
  trailing newline; deckt jedes ``checkpoints/**/*.pt`` ab.
- ``--input-digests`` — sha256 je ``data/*.parquet`` als JSON (die Digests,
  die das Eval-Manifest an die Inputs bindet).
- ``input_digests()`` liefert stabile keys (Dateinamen) und hexdigests.

Alles offline. Run-Modus-Tests (make -n/-s) liegen in tests/test_repro.py;
hier wird die Logik unit-getestet (tmp-Checkpoints, gematched/verbogen).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from src import verify  # noqa: E402


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _mk_ckpt(root: Path, mode: str, seed: int, step: int, payload: bytes,
             sidecar: bytes | None = None) -> Path:
    d = root / "checkpoints" / mode / f"seed-{seed}"
    d.mkdir(parents=True, exist_ok=True)
    pt = d / f"step-{step}.pt"
    pt.write_bytes(payload)
    sha = sidecar if sidecar is not None else _sha256(payload)
    pt.with_suffix(pt.suffix + ".sha256").write_text(sha + "\n")
    return pt


@pytest.fixture()
def ws_tree(tmp_path, monkeypatch):
    """Patch verify.py's ROOT/paths onto a tmp tree."""
    root = tmp_path
    monkeypatch.setattr(verify, "ROOT", root)
    monkeypatch.setattr(verify, "CHECKPOINTS", root / "checkpoints")
    monkeypatch.setattr(verify, "WEIGHTS_LIST", root / "reports" / "weights.sha256")
    return root


# ---------------------------------------------------------------- sha256_file

def test_sha256_file_matches_stdlib(ws_tree):
    p = ws_tree / "blob.bin"
    blob = os.urandom(5000)
    p.write_bytes(blob)
    assert verify.sha256_file(p) == hashlib.sha256(blob).hexdigest()


def test_sha256_file_streaming_chunks(ws_tree):
    """Chunk size must not matter (streamed read)."""
    p = ws_tree / "blob2.bin"
    blob = os.urandom(9000)
    p.write_bytes(blob)
    assert verify.sha256_file(p, chunk=1024) == _sha256(blob)


# ------------------------------------------------------------ update/check

def test_weights_update_covers_every_checkpoint_and_uses_sidecars(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"course500")
    _mk_ckpt(ws_tree, "rare3", 2402, 2000, b"rare32000")
    n = verify.update_weights_list()
    assert n == 2
    lines = (ws_tree / "reports" / "weights.sha256").read_text().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("checkpoints/course/seed-2402/step-500.pt:")
    assert lines[0].partition(":")[2] == _sha256(b"course500")
    assert lines[1].partition(":")[2] == _sha256(b"rare32000")
    # trailing newline, repo-relative, sorted
    assert (ws_tree / "reports" / "weights.sha256").read_text().endswith("\n")
    assert lines == sorted(lines)


def test_weights_update_falls_back_to_compute_without_sidecar(ws_tree):
    _mk_ckpt(ws_tree, "course", 2403, 2000, b"no-sidecar", sidecar=None)
    pt = ws_tree / "checkpoints" / "course" / "seed-2403" / "step-2000.pt"
    pt.with_suffix(pt.suffix + ".sha256").unlink()
    verify.update_weights_list()
    line = (ws_tree / "reports" / "weights.sha256").read_text().splitlines()[0]
    assert line.partition(":")[2] == _sha256(b"no-sidecar")


def test_weights_check_passes(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    _mk_ckpt(ws_tree, "rare3", 2402, 500, b"b")
    verify.update_weights_list()
    assert verify.check_weights_list() is True


def test_weights_check_fails_on_torn_bytes(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    verify.update_weights_list()
    pt = ws_tree / "checkpoints" / "course" / "seed-2402" / "step-500.pt"
    pt.write_bytes(b"torn")
    assert verify.check_weights_list() is False


def test_weights_check_fails_on_unlisted_checkpoint(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    verify.update_weights_list()
    _mk_ckpt(ws_tree, "rare3", 2404, 2000, b"new")
    assert verify.check_weights_list() is False


def test_weights_check_fails_on_missing_list(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "WEIGHTS_LIST", tmp_path / "nope.sha256")
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    monkeypatch.setattr(verify, "CHECKPOINTS", tmp_path / "checkpoints")
    assert verify.check_weights_list() is False


def test_weights_check_fails_on_missing_file(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    verify.update_weights_list()
    (ws_tree / "checkpoints" / "course" / "seed-2402" / "step-500.pt").unlink()
    assert verify.check_weights_list() is False


# -------------------------------------------------------------- CLI / digests

def test_input_digests_stable_and_keyed(ws_tree):
    (ws_tree / "data").mkdir()
    (ws_tree / "data" / "roman_test.parquet").write_bytes(b"rt")
    (ws_tree / "data" / "roman_context.parquet").write_bytes(b"rc")
    d = verify.input_digests()
    assert d == {"roman_test.parquet": _sha256(b"rt"),
                 "roman_context.parquet": _sha256(b"rc")}


def test_cli_weights_check_exit_code(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    verify.update_weights_list()
    rc = verify.main(["--weights-check"])
    assert rc == 0
    (ws_tree / "checkpoints" / "course" / "seed-2402" / "step-500.pt").write_bytes(b"x")
    rc = verify.main(["--weights-check"])
    assert rc == 1


def test_cli_weights_update_writes_file(ws_tree):
    _mk_ckpt(ws_tree, "course", 2402, 500, b"a")
    rc = verify.main(["--weights-update"])
    assert rc == 0
    assert (ws_tree / "reports" / "weights.sha256").exists()


def test_cli_input_digests_json(ws_tree, capsys):
    (ws_tree / "data").mkdir()
    (ws_tree / "data" / "roman_test.parquet").write_bytes(b"rt")
    rc = verify.main(["--input-digests"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"roman_test.parquet": _sha256(b"rt")}


# ------------------------------------------------ live-workspace consistency

def test_live_weights_list_matches_verify_check():
    """Das live geschriebene reports/weights.sha256 muss verify-check bestehen."""
    res = subprocess.run([sys.executable, "-m", "src.verify", "--weights-check"],
                         cwd=WS, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stdout[-800:]
    assert "all entries match" in res.stdout


def test_live_weights_list_relative_paths():
    """Alle Einträge repo-relativ (keine Nutzerpfade)."""
    lines = (WS / "reports" / "weights.sha256").read_text().splitlines()
    assert lines, "weights.sha256 leer"
    for ln in lines:
        rel, _, sha = ln.partition(":")
        assert not rel.startswith("/"), rel
        assert (WS / rel).exists(), rel
        assert len(sha) == 64 and sha == sha.lower()


def test_live_weights_list_covers_checkpoints():
    lines = (WS / "reports" / "weights.sha256").read_text().splitlines()
    listed = {ln.partition(":")[0] for ln in lines}
    on_disk = {str(p.relative_to(WS)) for p in sorted((WS / "checkpoints").glob("*/seed-*/step-*.pt"))}
    assert listed == on_disk


def test_live_input_digests_match_data_parquets():
    d = verify.input_digests()
    assert set(d) == {"roman_context.parquet", "roman_test.parquet", "splits.parquet"}
    for name, digest in d.items():
        assert _sha256((WS / "data" / name).read_bytes()) == digest
