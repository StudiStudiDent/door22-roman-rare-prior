"""Door 17 — Tests für README.md (Paket L).

1. ``README.md``: existiert, Titel, Pflicht-Sektionen (Struktur, Wie läuft,
   Ergebnisse, Rate-Limits, Offene Punkte, Gates, Referenzen).
2. Code-Fences: geschlossen (```` ``` ```` am Anfang + Ende).
3. Keine TODO-Platzhalter in Pflicht-Tabellen (Ergebnisse, Rate-Limits, …).
"""

from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent


def test_readme_exists():
    """README.md existiert im Submission-Root."""
    readme = ROOT / "README.md"
    assert readme.exists(), "README.md fehlt"
    assert readme.stat().st_size > 0, "README.md leer"


def test_readme_title():
    """Titel „Door 17 — Reachy Mini × TabPFN (MuJoCo)" (mit Em-Dash)."""
    text = (ROOT / "README.md").read_text()
    assert "# Door 17 — Reachy Mini × TabPFN (MuJoCo)" in text, \
        "Titel falsch (erwartet: '# Door 17 — Reachy Mini × TabPFN (MuJoCo)')"


def test_readme_sections():
    """Pflicht-Sektionen vorhanden (## Überschriften)."""
    text = (ROOT / "README.md").read_text()
    sections = [
        "## Struktur",
        "## Wie läuft?",
        "## Ergebnisse",
        "## Rate-Limits",
        "## Offene Punkte",
        "## Gates (§5)",
        "## Referenzen",
    ]
    missing = [s for s in sections if s not in text]
    assert not missing, f"Fehlende Sektionen: {missing}"


def test_readme_code_fences():
    """Code-Fences geschlossen: jedes ```` ``` ````-Paar vollständig."""
    text = (ROOT / "README.md").read_text()
    lines = text.splitlines()
    fence_count = sum(1 for line in lines if line.strip().startswith("```"))
    assert fence_count % 2 == 0, \
        f"Code-Fences ungerade ({fence_count}); jedes ``` öffnet oder schließt"


def test_readme_no_todo_in_tables():
    """Keine ``TODO``-Platzhalter in Pflicht-Tabellen (Ergebnisse, Rate-Limits)."""
    text = (ROOT / "README.md").read_text()
    # Tabelle beginnt mit ``|`` nach leerer Zeile oder Überschrift
    table_pattern = r"^\|.*\|"
    tables = re.findall(table_pattern, text, re.MULTILINE)
    for table in tables:
        assert "TODO" not in table, f"TODO in Tabelle: {table[:100]}"


def test_readme_dataset_numbers():
    """Dataset-Zahlen aus manifest.json korrekt (360 rows, 6 classes, seed 42)."""
    text = (ROOT / "README.md").read_text()
    assert "rows: **360**" in text, "rows != 360"
    assert "classes: **6**" in text, "classes != 6"
    assert "seed: **42**" in text, "seed != 42"


def test_readme_rate_limits():
    """Rate-Limits-Tabelle: Predict 60/min, Fit 60/min."""
    text = (ROOT / "README.md").read_text()
    assert "Predict: **60/min, 1500/h**" in text, "Predict-Rate falsch"
    assert "Fit: **60/min, 1000/h**" in text, "Fit-Rate falsch"
    assert "**3 s**" in text, "Segment-Fenster nicht 3 s"


def test_readme_live_metrics():
    """Live-Metriken: eval_live accuracy 0.833, calls_total 6; wall_total in README-Range."""
    text = (ROOT / "README.md").read_text()
    assert "Accuracy: **0.833**" in text, "Accuracy != 0.833"
    assert "calls_total: **6**" in text, "calls_total != 6"
    assert "wall_total: **9.19 s**" in text, "wall_total != 9.19"


def test_readme_probe_metrics():
    """Probe-Metriken: wall_s in README-Range (letzter Lauf 2.541 s, T1), n_calls 7."""
    text = (ROOT / "README.md").read_text()
    assert "wall_s: **2.541 s**" in text, "wall_s != 2.541"
    assert "n_calls = 7" in text, "n_calls != 7"


def test_readme_multi_episode():
    """Multi-Episode-Run: wall_total in README-Range, Kachel-GIF existiert."""
    text = (ROOT / "README.md").read_text()
    assert "wall_total: **13.1 s**" in text, "wall_total != 13.1"
    assert "live_all.gif" in text, "live_all.gif nicht erwähnt"
    assert "Kachel 2×3" in text, "Kachel nicht 2×3"
