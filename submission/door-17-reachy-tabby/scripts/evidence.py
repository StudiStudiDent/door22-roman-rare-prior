#!/usr/bin/env python3
"""Door 17 — Evidenz-Tabellen: reports/*.json + git log → reports/evidence.md (Paket M).

Liest die JSON-Reports (predict_probe, loop_demo, loop_meta, eval_live, eval_mock,
data/manifest) plus die letzten ≤10 door17-Commits und schreibt eine Markdown-
Tabelle ``Metrik | Wert | Quelle`` nach ``reports/evidence.md``.

Fehlende Reports: Zeile mit Wert ``—`` + Quellen-Vermerk (kein Crash).

CLI: ``.venv/bin/python scripts/evidence.py [--root ROOT] [--out PATH]``
     Default: root = Submission-Root, out = ``<root>/reports/evidence.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path) -> dict | None:
    """JSON laden; None wenn fehlt/ungültig."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def fmt(v, suffix: str = "") -> str:
    """Wert formatieren: float → 3 Nachkommastellen; dict/list → JSON-kompakt."""
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return f"{v}{suffix}"


def collect_rows(root: Path) -> list[tuple[str, str, str]]:
    """Alle Metrik-Zeilen (Metrik, Wert, Quelle) aus reports/*.json + git log.

    Fehlende Quellen → Zeile mit ``—`` und Quellen-Vermerk.
    """
    reports = root / "reports"
    rows: list[tuple[str, str, str]] = []

    # --- predict_probe.json -------------------------------------------------
    probe = load_json(reports / "predict_probe.json")
    if probe:
        rows.append(("Probe wall_s", fmt(probe.get("wall_s"), " s"), "reports/predict_probe.json"))
        rows.append(("Probe n_calls", probe.get("n_calls"), "reports/predict_probe.json"))
        rows.append(("Probe probas_shape", fmt(probe.get("probas_shape")), "reports/predict_probe.json"))
        rows.append(("Probe ts", probe.get("ts", "—"), "reports/predict_probe.json"))
        checks = probe.get("checks", {})
        rows.append(("Probe checks", fmt(checks), "reports/predict_probe.json"))
    else:
        rows.append(("Probe wall_s", "—", "reports/predict_probe.json (fehlt)"))

    # --- loop_demo.json -----------------------------------------------------
    demo = load_json(reports / "loop_demo.json")
    if demo:
        ep = demo.get("episode", {})
        ls = demo.get("loop_stats", {})
        rows.append(("Loop-Demo episode.move_name", ep.get("move_name", "—"), "reports/loop_demo.json"))
        rows.append(("Loop-Demo steps", demo.get("steps"), "reports/loop_demo.json"))
        rows.append(("Loop-Demo wall_s", fmt(ls.get("wall_total", demo.get("wall_s")), " s"), "reports/loop_demo.json"))
        rows.append(("Loop-Demo probas_max (max)", fmt(max(demo.get("probas_max", [0.0]))), "reports/loop_demo.json"))
    else:
        rows.append(("Loop-Demo steps", "—", "reports/loop_demo.json (fehlt)"))

    # --- loop_meta.json -----------------------------------------------------
    meta = load_json(reports / "loop_meta.json")
    if meta:
        rows.append(("Multi-Run wall_total", fmt(meta.get("wall_total"), " s"), "reports/loop_meta.json"))
        rows.append(("Multi-Run wall_all_s", fmt(meta.get("wall_all_s"), " s"), "reports/loop_meta.json"))
        rows.append(("Multi-Run calls_total", meta.get("calls_total"), "reports/loop_meta.json"))
        rows.append(("Multi-Run episodes", len(meta.get("episodes", [])), "reports/loop_meta.json"))
        rows.append(("Multi-Run combined_gif", meta.get("combined_gif", "—"), "reports/loop_meta.json"))
        rows.append(("Multi-Run fps", meta.get("fps"), "reports/loop_meta.json"))
        rows.append(("Multi-Run seed", meta.get("seed"), "reports/loop_meta.json"))
        rows.append(("Multi-Run segment_hz", meta.get("segment_hz"), "reports/loop_meta.json"))
        rows.append(("Multi-Run seg_seconds", meta.get("seg_seconds"), "reports/loop_meta.json"))
    else:
        rows.append(("Multi-Run wall_total", "—", "reports/loop_meta.json (fehlt)"))

    # --- eval_live.json -----------------------------------------------------
    ev = load_json(reports / "eval_live.json")
    if ev:
        rows.append(("Eval-Live accuracy", fmt(ev.get("accuracy")), "reports/eval_live.json"))
        rows.append(("Eval-Live hits_total", ev.get("hits_total"), "reports/eval_live.json"))
        rows.append(("Eval-Live steps_total", ev.get("steps_total"), "reports/eval_live.json"))
        rows.append(("Eval-Live confidence_avg", fmt(ev.get("confidence_avg")), "reports/eval_live.json"))
        rows.append(("Eval-Live wall_total", fmt(ev.get("wall_total"), " s"), "reports/eval_live.json"))
        rows.append(("Eval-Live wall_all_s", fmt(ev.get("wall_all_s"), " s"), "reports/eval_live.json"))
        rows.append(("Eval-Live calls_total", ev.get("calls_total"), "reports/eval_live.json"))
        rows.append(("Eval-Live n_episodes", ev.get("n_episodes"), "reports/eval_live.json"))
        rows.append(("Eval-Live class_counts", fmt(ev.get("class_counts")), "reports/eval_live.json"))
    else:
        rows.append(("Eval-Live accuracy", "—", "reports/eval_live.json (fehlt)"))

    # --- eval_mock.json -----------------------------------------------------
    em = load_json(reports / "eval_mock.json")
    if em:
        rows.append(("Eval-Mock accuracy", fmt(em.get("accuracy")), "reports/eval_mock.json"))
        rows.append(("Eval-Mock wall_total", fmt(em.get("wall_total"), " s"), "reports/eval_mock.json"))
        rows.append(("Eval-Mock calls_total", em.get("calls_total"), "reports/eval_mock.json"))
        rows.append(("Eval-Mock n_episodes", em.get("n_episodes"), "reports/eval_mock.json"))
    else:
        rows.append(("Eval-Mock accuracy", "—", "reports/eval_mock.json (fehlt)"))

    # --- data/manifest.json -------------------------------------------------
    man = load_json(root / "data" / "manifest.json")
    if man:
        rows.append(("Manifest rows", man.get("rows"), "data/manifest.json"))
        rows.append(("Manifest classes", man.get("classes"), "data/manifest.json"))
        rows.append(("Manifest seed", man.get("seed"), "data/manifest.json"))
        rows.append(("Manifest data_hash", man.get("data_hash", "—")[:16] + "…", "data/manifest.json"))
        rows.append(("Manifest class_counts", fmt(man.get("class_counts")), "data/manifest.json"))
    else:
        rows.append(("Manifest rows", "—", "data/manifest.json (fehlt)"))

    # --- git log (letzte ≤10 door17-Commits) --------------------------------
    try:
        log = subprocess.run(
            ["git", "log", "--oneline", "--grep=door17", "-10"],
            capture_output=True, text=True, cwd=root, timeout=30,
        )
        commits = [l for l in log.stdout.strip().splitlines() if l.strip()] if log.returncode == 0 else []
    except (subprocess.TimeoutExpired, OSError):
        commits = []
    for c in commits:
        parts = c.split(" ", 1)
        sha, msg = parts[0], parts[1] if len(parts) > 1 else ""
        rows.append(("Commit", f"{sha} — {msg}", "git log --grep=door17"))

    rows.append(("Evidenz-Stand", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "scripts/evidence.py"))
    return rows


def render_md(rows: list[tuple[str, str, str]], title: str = "Door 17 — Evidenz") -> str:
    """Markdown-Dokument: Überschrift, Kurzbeschreibung, Tabelle Metrik|Wert|Quelle."""
    lines = [
        f"# {title}",
        "",
        f"Aus ``reports/*.json``, ``data/manifest.json`` und dem door17-Commit-Log "
        f"generiert (``scripts/evidence.py``, Stand {rows[-1][1]}). "
        "Fehlende Reports erscheinen als ``—`` mit Quellen-Vermerk.",
        "",
        "| Metrik | Wert | Quelle |",
        "| --- | --- | --- |",
    ]
    for metric, value, source in rows:
        value_s = str(value).replace("|", "\\|")
        lines.append(f"| {metric} | {value_s} | {source} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI: ``python scripts/evidence.py [--root ROOT] [--out PATH]``."""
    ap = argparse.ArgumentParser(description="Door 17 — Evidenz-Tabellen (Paket M)")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="Submission-Root (default: Skript-Elternverzeichnis)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output-Pfad (default: <root>/reports/evidence.md)")
    args = ap.parse_args()

    root: Path = args.root
    out: Path = args.out or (root / "reports" / "evidence.md")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(root)
    md = render_md(rows)
    out.write_text(md)
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(rows)} Zeilen)")


if __name__ == "__main__":
    main()
