"""Repro-Checks für Paket F (Door 22, Roman Rare-Class Prior).

Vertrag aus Plan §5 Zeile F (Repro & Abgabepuffer):
- Makefile-Targets: ``smoke``, ``data``, ``train``, ``eval``, ``eval-rest``,
  ``weights``, ``weights-check``, ``weights-update`` — Definition (make -n) und
  ein Aufruf der Cheap-Targets (``weights-check``).
- ``.env.example``: nur ein Platzhalter-Value (TABPFN_TOKEN), keine echten
  Secrets; jede ``src``-Env-Variable kommt mindestens einmal vor.
- ``reports/weights.sha256``: ``<pfad>:<sha256>``-Zeilen, ein trailing newline,
  jede ``checkpoints/**/*.pt`` listed (Sidecar-Struktur — der Hash selbst ist
  Paket I / ``src/verify.py``-Thema), die Live-Bytes matchen die Sidecars.
- ``reports/repro.md``: Sektionen Spec/Quickstart/Matrix/Measured/Open-Items,
  Pins cookbook ``e1af3bef`` + nanotabpfn ``6071eec``, measured Times.
- Checkpoint-Dir-Override-Konsistenz: ``src/train.py`` strippt
  ``checkpoint_dir`` aus dem recipe-Config (config_hash bleibt stabil) und
  schreibt Checkpoints + ``.pt.sha256``-Sidecars relativ zu diesem Dir;
  ``src/evaluate.py`` exposes ``--checkpoint-dir``/``--out``;
  ``Makefile smoke`` setzt ``--checkpoint-dir checkpoints-smoke``.

Alles offline (kein Netz/REST); Laufzeit ~5 s. Der Re-Eval der Checkpoints
(0 Value-Diffs gegen das publizierte Scoreboard) ist in ``repro.md`` §3b
dokumentiert; hier wird die Struktur abgenommen, nicht das Ergebnis neu
gerechnet.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
CKPT = WS / "checkpoints"
SMOKE_CKPT = WS / "checkpoints-smoke"

MAKE_TARGETS = ("smoke", "data", "train", "eval", "eval-rest",
                "weights", "weights-check", "weights-update")
REPRO_SECTIONS = ("Spec", "Quickstart", "Environment", "Re-run",
                  "Open Items", "Matrix")
COOKBOOK_PIN = "e1af3bef"
NANOTABPFN_PIN = "6071eec"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _make(args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["make", "-s", args], cwd=WS, capture_output=True,
                          text=True, timeout=300)


def _make_n(args: str) -> subprocess.CompletedProcess:
    """Dry-run: ``make -n <target>`` druckt die Kommandos, führt sie nicht aus.
    (Ohne ``-n`` würde `make smoke` ein echtes Training starten.)"""
    return subprocess.run(["make", "-n", "-s", args], cwd=WS,
                          capture_output=True, text=True, timeout=120)


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoints() -> list[Path]:
    return sorted(CKPT.glob("*/seed-*/step-*.pt")) if CKPT.exists() else []


# --------------------------------------------------------------------------
# Makefile targets (Definition + Dry-Run)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("target", MAKE_TARGETS)
def test_makefile_target_defined(target):
    makefile = (WS / "Makefile").read_text()
    assert re.search(rf"^{re.escape(target)}:", makefile, re.M), (
        f"Target '{target}' fehlt im Makefile")


@pytest.mark.parametrize("target", ("smoke", "data", "train", "eval",
                                    "eval-rest", "weights", "weights-check",
                                    "weights-update"))
def test_makefile_target_dry_run(target):
    res = _make_n(target)
    assert res.returncode == 0, (
        f"make -n {target}: {res.stderr[-400:]}")
    assert res.stdout.strip(), f"make -n {target}: leer"


def test_makefile_weights_check_runs():
    """Der einzige Cheap-Target mit Seiten-Effekt (read-only) läuft wirklich."""
    res = _make("weights-check")
    assert res.returncode == 0, res.stdout[-600:] + res.stderr[-400:]
    assert "all entries match" in res.stdout


def test_makefile_eval_no_rest_default():
    """``make eval`` = course,rare3[,tabpfn4] --no-rest (plan §5 Zeile F)."""
    mk = (WS / "Makefile").read_text()
    m = re.search(r"^eval:.*?\n(?:\t.*\n)+", mk, re.M)
    body = m.group(0) if m else ""
    assert "--no-rest" in body, "eval-Target ohne --no-rest"
    assert "--systems course,rare3" in body


def test_makefile_smoke_uses_smoke_config_and_dir():
    mk = (WS / "Makefile").read_text()
    assert "--config configs/smoke.json" in mk
    assert "--checkpoint-dir $(SMOKE)" in mk, (
        "make smoke schreibt nicht nach checkpoints-smoke/ (re-run ohne "
        "Verrückung der canonicals)")
    assert "SMOKE ?= checkpoints-smoke" in mk, "SMOKE-Override-Variable fehlt"


# --------------------------------------------------------------------------
# .env.example
# --------------------------------------------------------------------------


def test_env_example_present():
    env_example = (WS / ".env.example").read_text()
    assert "TABPFN_TOKEN" in env_example


def test_env_example_no_real_value():
    """Nur Platzhalter/leere Values — kein echter Token. ``t…-placeholder`` ist
    das Platzhalter-Muster aus der src/tabpfn4_rest.py-Hilfe; ``D22_WORKSPACE=``
    ( leer) und ``DEVICE=cpu`` sind dokumentierte Nicht-Secrets."""
    secrets = {}
    for line in (WS / ".env.example").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        secrets[key.strip()] = value.strip()
    assert set(secrets) == {"TABPFN_TOKEN", "D22_WORKSPACE", "DEVICE"}
    tok = secrets["TABPFN_TOKEN"]
    assert tok.startswith("t…") or tok.startswith("…"), (
        f"TABPFN_TOKEN = {tok}: kein Platzhalter (echter Token?)")
    assert secrets["D22_WORKSPACE"] == ""
    assert secrets["DEVICE"] in {"cpu", "mps"}


def test_env_example_covers_src_env_vars():
    """Jede src-variable, die aus Env gelesen wird, steht in .env.example."""
    text = "\n".join(p.read_text() for p in (WS / "src").glob("*.py"))
    src_tokens = set(re.findall(r"os\.(?:environ\.get|environ|getenv)\(\s*"
                                r"\"([A-Z_][A-Z0-9_]*)\"", text))
    env_example = (WS / ".env.example").read_text()
    missing = sorted(t for t in src_tokens if t not in env_example)
    assert not missing, f".env.example deckt nicht ab: {missing}"


# --------------------------------------------------------------------------
# reports/weights.sha256 (Sidecar-Struktur, Vollständigkeit, live Bytes)
# --------------------------------------------------------------------------


def test_weights_sha256_line_format():
    lines = (WS / "reports" / "weights.sha256").read_text().splitlines()
    assert lines, "weights.sha256 leer"
    assert lines[-1] == lines[-1].strip(), "kein trailing newline"
    for line in lines:
        path, _, sha = line.partition(":")
        assert path.endswith(".pt"), f"kein Checkpoint-Pfad: {line}"
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"kein sha256: {line}"


def test_weights_sha256_covers_every_checkpoint():
    listed = {l.split(":")[0] for l in (WS / "reports" / "weights.sha256")
              .read_text().splitlines()}
    on_disk = {str(p.relative_to(WS)) for p in _checkpoints()}
    missing = sorted(on_disk - listed)
    assert not missing, f"Checkpoints ohne Eintrag: {missing}"


def test_weights_sha256_sidecars_match():
    """Jede ``.pt`` hat ein ``.pt.sha256``-Sidecar; der listed Hash ist der
    Sidecar-Hash (re-hasht die Bytes, damit stale Checkpoints auffallen)."""
    for line in (WS / "reports" / "weights.sha256").read_text().splitlines():
        rel, _, sha = line.partition(":")
        pt = WS / rel
        assert pt.exists(), f"{rel} fehlt"
        side = pt.with_suffix(pt.suffix + ".sha256")
        assert side.exists(), f"{pt.name} ohne Sidecar"
        sidecar = side.read_text().split()[0]
        assert sidecar == sha, f"{rel}: listed {sha[:12]} != sidecar {sidecar[:12]}"
        assert _sha256(pt) == sidecar, f"{rel}: bytes != sidecar"


def test_weights_sha256_weights_check_passes():
    """make weights-check: jede gelistete Datei hashet live auf den Eintrag."""
    res = _make("weights-check")
    assert res.returncode == 0, res.stdout[-800:] + res.stderr[-400:]
    assert "all entries match" in res.stdout


def test_weights_sha256_smoke_covers_smoke_checkpoints():
    """Die Smoke-Re-Run-Checkpoints (checkpoints-smoke) werden vom manifesten
    weights.sha256 *nicht* verlangt (anderes Root), aber von src/train.py
    gesidecar'd — Struktur-Check."""
    pts = sorted(SMOKE_CKPT.glob("*/seed-*/step-*.pt")) if SMOKE_CKPT.exists() else []
    if not pts:
        pytest.skip("checkpoints-smoke/ leer (make smoke gelaufen?)")
    for pt in pts:
        side = pt.with_suffix(pt.suffix + ".sha256")
        assert side.exists(), f"{pt} ohne Sidecar"
        assert _sha256(pt) == side.read_text().split()[0]


# --------------------------------------------------------------------------
# reports/repro.md
# --------------------------------------------------------------------------


def test_repro_md_sections():
    text = (WS / "reports" / "repro.md").read_text()
    for section in REPRO_SECTIONS:
        assert section in text, f"repro.md ohne Sektion '{section}'"


def test_repro_md_pins():
    text = (WS / "reports" / "repro.md").read_text()
    assert COOKBOOK_PIN in text, "cookbook-Pin (e1af3bef) fehlt"
    assert NANOTABPFN_PIN in text, "nanotabpfn-Pin (6071eec) fehlt"


def test_repro_md_measured_times():
    text = (WS / "reports" / "repro.md").read_text()
    times = json.loads((WS / "reports" / "_repro_times.json").read_text())
    assert "smoke_s" in times and "eval_s" in times
    assert str(times["smoke_s"]) in text, "gemessene smoke_s-Zeit fehlt im Text"
    assert str(times["eval_s"]) in text, "gemessene eval_s-Zeit fehlt im Text"


def test_repro_md_open_items_include_browser():
    """Öffentliche Links (Repo/Gewichte/Video) fehlen noch — Owner-Aufgabe;
    repro.md muss das als offenes Item führen (Browser-Check)."""
    text = (WS / "reports" / "repro.md").read_text()
    lower = text.lower()
    assert "browser" in lower, "Browser-Check-Item fehlt in repro.md"


# --------------------------------------------------------------------------
# Checkpoint-Dir-Override-Konsistenz (train <-> evaluate <-> Makefile)
# --------------------------------------------------------------------------


def _mini_checkpoint(root: Path, seed: int) -> Path:
    """``--checkpoint-dir``-Override: Mini-Train (cpu, 1 step) in ``root``.

    ``src/train.py`` kennt kein ``--limit-steps`` — der Smoke-Contract läuft
    über ``--epochs/--steps-per-epoch/--checkpoint-step`` (Makefile-smoke:
    ``configs/smoke.json`` + ``--checkpoint-step 25``). Hier: 1 epoch × 1
    step, Checkpointstep 1 → ``<root>/course/seed-<seed>/step-1.pt``.
    """
    cmd = [".venv/bin/python", "-m", "src.train", "--config", "configs/smoke.json",
           "--mode", "course", "--device", "cpu", "--seed", str(seed),
           "--epochs", "1", "--steps-per-epoch", "1", "--checkpoint-step", "1",
           "--log-suffix", "reprotest", "--checkpoint-dir", str(root)]
    res = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-500:] + res.stdout[-300:]
    return root / "course" / f"seed-{seed}" / "step-1.pt"


def test_train_strips_checkpoint_dir_from_recipe():
    src = (WS / "src" / "train.py").read_text()
    assert 'recipe_cfg.pop("checkpoint_dir", None)' in src, (
        "config_hash würde bei --checkpoint-dir wandern")


def test_train_writes_sidecar():
    src = (WS / "src" / "train.py").read_text()
    assert '.sha256' in src, "train.py schreibt keine Checkpoint-Sidecars"


def test_evaluate_has_checkpoint_dir_and_out():
    src = (WS / "src" / "evaluate.py").read_text()
    assert "--checkpoint-dir" in src
    assert '"--out"' in src, "evaluate.py ohne --out (re-runs neben reports/)"


def test_train_checkpoint_roundtrip_in_dir(tmp_path):
    """``--checkpoint-dir`` wird respektiert: checkpoint + sidecar landen im
    Ziel-Dir (Mini-Lauf, device cpu)."""
    pt = _mini_checkpoint(tmp_path, 2402)
    assert pt.exists(), f"kein Checkpoint unter {tmp_path}"
    side = pt.with_suffix(pt.suffix + ".sha256")
    assert side.exists()
    assert _sha256(pt) == side.read_text().split()[0]


def test_evaluate_uses_given_checkpoint_dir(tmp_path):
    """Der Override wird von src/evaluate.py respektiert (Checkpoints in
    ``tmp_path`` statt ``checkpoints/``): ein ``--checkpoint-dir``-Lauf mit
    ``--no-rest`` läuft ohne Fehler und evaluiert den Mini-Checkpoint."""
    pt = _mini_checkpoint(tmp_path, 2402)
    out = tmp_path / "eval"
    cmd = [".venv/bin/python", "-m", "src.evaluate", "--systems", "course",
           "--no-rest", "--device", "cpu", "--step", "1",
           "--checkpoint-dir", str(tmp_path), "--out", str(out)]
    res = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-500:]
    manifest = json.loads((out / "eval_manifest.json").read_text())
    row = manifest["results"]["course"]
    assert row["status"] == "ok", row
    assert row["checkpoint"] == str(pt)
    assert row["sha256"] == _sha256(pt)


# --------------------------------------------------------------------------
# Sanity: Makefile .PHONY / targets consistency
# --------------------------------------------------------------------------


def test_makefile_phony_declares_targets():
    mk = (WS / "Makefile").read_text()
    m = re.search(r"^\.PHONY:(.*)$", mk, re.M)
    assert m, ".PHONY fehlt"
    declared = set(m.group(1).split())
    for target in MAKE_TARGETS:
        assert target in declared, f"'{target}' nicht in .PHONY"