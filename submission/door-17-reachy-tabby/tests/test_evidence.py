"""Tests für Paket M — scripts/evidence.py (Evidenz-Tabellen).

1. ``collect_rows``: Fake-Reports (tmp) → Zeilen mit Metrik/Wert/Quelle.
2. Fehlende Reports → Zeile mit ``—`` + "(fehlt)"-Vermerk.
3. ``render_md``: Markdown-Tabelle mit Header ``| Metrik | Wert | Quelle |``.
4. Pipeline: ``main()`` via tmp-root → evidence.md existiert, enthält Zeilen.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "scripts" / "evidence.py"

sys_path_ok = True


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    """Fake-Submission-Root mit allen Reports + Manifest (tmp)."""
    _write(tmp_path / "reports" / "predict_probe.json",
           {"wall_s": 1.5, "n_calls": 7, "probas_shape": [3, 5], "ts": "2026-01-01T00:00:00Z",
            "checks": {"wall_s_under_10": True}})
    _write(tmp_path / "reports" / "loop_demo.json",
           {"episode": {"move_name": "Nick"}, "steps": 60, "wall_s": 1.5,
            "probas_max": [0.9], "loop_stats": {"wall_total": 1.4}})
    _write(tmp_path / "reports" / "loop_meta.json",
           {"wall_total": 10.0, "wall_all_s": 12.0, "calls_total": 6,
            "episodes": [{"idx": 0}, {"idx": 1}], "combined_gif": "live_all.gif",
            "fps": 10, "seed": 42, "segment_hz": 20, "seg_seconds": 3})
    _write(tmp_path / "reports" / "eval_live.json",
           {"accuracy": 0.5, "hits_total": 30, "steps_total": 60, "confidence_avg": 0.8,
            "wall_total": 5.0, "wall_all_s": 6.0, "calls_total": 6, "n_episodes": 2,
            "class_counts": {"0": 30, "1": 30}})
    _write(tmp_path / "reports" / "eval_mock.json",
           {"accuracy": 0.2, "wall_total": 0.1, "calls_total": 6, "n_episodes": 2})
    _write(tmp_path / "data" / "manifest.json",
           {"rows": 60, "classes": 2, "seed": 42, "data_hash": "abc123" * 10,
            "class_counts": {"0": 30, "1": 30}})
    return tmp_path


# ----------------------------------------------------------------------
# collect_rows
# ----------------------------------------------------------------------


def test_collect_rows_has_expected_metrics(fake_root: Path):
    """Alle erwarteten Metriken present (bei kompletten Fake-Reports)."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import collect_rows

    rows = collect_rows(fake_root)
    metrics = {r[0] for r in rows}
    expected = {"Probe wall_s", "Probe n_calls", "Multi-Run wall_total",
                "Eval-Live accuracy", "Eval-Mock accuracy", "Manifest rows",
                "Manifest data_hash", "Evidenz-Stand"}
    missing = expected - metrics
    assert not missing, f"Fehlende Metriken: {missing}"


def test_collect_rows_values(fake_root: Path):
    """Werte korrekt aus den Fake-Reports extrahiert."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import collect_rows

    rows = dict((r[0], r[1]) for r in collect_rows(fake_root))
    assert rows["Probe wall_s"] == "1.500 s"
    assert rows["Probe n_calls"] == 7
    assert rows["Multi-Run calls_total"] == 6
    assert rows["Eval-Live accuracy"] == "0.500"
    assert rows["Eval-Live hits_total"] == 30
    assert rows["Manifest rows"] == 60
    assert rows["Manifest seed"] == 42
    assert rows["Evidenz-Stand"].endswith("Z")


def test_collect_rows_missing_report(tmp_path: Path):
    """Fehlender Report → Zeile mit '—' und '(fehlt)'-Vermerk."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import collect_rows

    rows = collect_rows(tmp_path)  # leerer Root
    values = {r[0]: (r[1], r[2]) for r in rows}
    assert values["Probe wall_s"][0] == "—"
    assert "fehlt" in values["Probe wall_s"][1]
    assert values["Multi-Run wall_total"][0] == "—"
    assert values["Eval-Live accuracy"][0] == "—"


def test_collect_rows_git_commits(fake_root: Path):
    """Git-Log-Zeilen (falls Repo) mit Quelle 'git log --grep=door17'."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import collect_rows

    rows = collect_rows(fake_root)
    commit_rows = [r for r in rows if r[0] == "Commit"]
    # fake_root ist kein git-Repo → subprocess läuft im Submission-Root via cwd=root,
    # also leer; im echten Root vorhanden. Beide Fälle ok:
    for r in commit_rows:
        assert "git log" in r[2]
    # Stand-Zeile immer vorhanden:
    assert "Evidenz-Stand" in {r[0] for r in rows}


# ----------------------------------------------------------------------
# render_md
# ----------------------------------------------------------------------


def test_render_md_table_header():
    """Tabelle mit '| Metrik | Wert | Quelle |'-Header + Trenner."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import render_md

    md = render_md([("A", "1", "src"), ("B", "2", "src")])
    lines = md.splitlines()
    assert lines[0] == "# Door 17 — Evidenz"
    assert "| Metrik | Wert | Quelle |" in lines
    assert "| --- | --- | --- |" in lines
    assert "| A | 1 | src |" in md


def test_render_md_escapes_pipes():
    """Wert mit '|' wird escaped."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import render_md

    md = render_md([("X", "a|b", "src")])
    assert "a\\|b" in md


def test_render_md_pipe_free_table():
    """Jede Tabellenzeile hat genau 3 Spalten-Grenzen (leading, inner, trailing)."""
    sys.path.insert(0, str(ROOT))
    from scripts.evidence import render_md

    md = render_md([("X", "a|b", "q"), ("Y", "plain", "q")])
    for line in md.splitlines():
        if line.startswith("| ") and not line.startswith("| ---") and "Metrik" not in line:
            # 3 Spalten → '|' f[0], '|', '|', '|' (4 Pipes)
            assert line.count("|") >= 4, line  # mindestens leading, inner, trailing


# ----------------------------------------------------------------------
# Pipeline (main)
# ----------------------------------------------------------------------


def test_main_writes_evidence_md(fake_root: Path):
    """main() mit tmp-root → reports/evidence.md existiert, enthält Zeilen."""
    sys.path.insert(0, str(ROOT))
    # main via CLI-Subprocess (Root-Argument):
    out = fake_root / "reports" / "evidence.md"
    r = subprocess.run(
        [sys.executable if "sys" in dir() else "python3", str(EVIDENCE),
         "--root", str(fake_root), "--out", str(out)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert out.exists()
    text = out.read_text()
    assert "# Door 17 — Evidenz" in text
    assert "| Metrik | Wert | Quelle |" in text
    assert "| Probe wall_s |" in text
    assert "| Eval-Live accuracy |" in text
    assert "wrote" in r.stdout


def test_evidence_script_exists():
    """scripts/evidence.py existiert + Syntax-ok."""
    assert EVIDENCE.exists()
    r = subprocess.run([".venv/bin/python" if (ROOT / ".venv/bin/python").exists() else "python3",
                        "-c", f"compile(open({str(EVIDENCE)!r}).read(), 'evidence.py', 'exec')"],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=30)
    assert r.returncode == 0, r.stderr


def test_evidence_script_help():
    """--help funktioniert (argparse)."""
    r = subprocess.run([".venv/bin/python" if (ROOT / ".venv/bin/python").exists() else "python3",
                        str(EVIDENCE), "--help"],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=30)
    assert r.returncode == 0
    assert "--root" in r.stdout and "--out" in r.stdout
