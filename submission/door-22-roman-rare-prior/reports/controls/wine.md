# Kontroll-Datensatz: wine

*Door 22 · Paket H (Pflichtkontrollen). Seed 2402 · steps 500/2000 · device cpu. Kein neues Training.*

- **Features:** original (13 Spalten, cell-wise FeatureEncoder, keine Projektion/kein Scaling).
- **Labels:** konsistent, alle 3 Logits. Mapping {'0': 0, '1': 1, '2': 2} (3 Klassen).
- **Kontext:** 50/50 stratifiziert (Seed 42, je Klasse Hälfte; Kontext 88 / Holdout 90 Zeilen) + **Mono-Kontext** (Kontext-Prävalenz-Dummy, Klasse 0, 42 Zeilen).
- **Metriken:** ROC-AUC OvR (eigene Implementation) + Average Precision je Klasse (separat, `_ap`-Semantik) + Macro über belegte Klassen.
- **Dataset-Hash (sklearn-Blob):** `6b25e50716411793bdf9aceb22f3944744265c35a84b7e9e22fbdc72fb02f00e`.

## Ergebnisse (Kontext 50/50, Holdout = 50%-Rest)

| System | ROC-AUC (Macro) | Macro-AP | AP je Klasse | Roc-AUC je Klasse |
|---|---|---|---|---|
| `course_step500` | 0.9497 | 0.9329 | 0.9708 / 0.8404 / 0.9874 | 0.9828 / 0.8714 / 0.9949 |
| `course_step2000` | 0.9898 | 0.9883 | 0.9946 / 0.9701 / 1.0000 | 0.9972 / 0.9722 / 1.0000 |
| `rare3_step500` | 0.9098 | 0.8643 | 0.9485 / 0.7162 / 0.9281 | 0.9750 / 0.8050 / 0.9495 |
| `rare3_step2000` | 0.9845 | 0.9799 | 0.9776 / 0.9620 / 1.0000 | 0.9906 / 0.9630 / 1.0000 |

## Kontext-Mono-Kontext (Kontext-Prävalenz-Dummy, Klasse 0)

| System | ROC-AUC (Macro) | Macro-AP |
|---|---|---|
| `course_step500` | 0.8356 | 0.7563 |
| `course_step2000` | 0.8526 | 0.7489 |
| `rare3_step500` | 0.8286 | 0.7478 |
| `rare3_step2000` | 0.8191 | 0.6853 |

## Step-Ablation (500 → 2000, je Mode)

- `course_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.0401, ΔMacro-AP 0.0554
- `rare3_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.0747, ΔMacro-AP 0.1156

*CI (Bootstrap, Seed 2202) je Klasse/Kontext-Variante in `wine.json`. Konfidenz: ein Run (Seed 2402), device `cpu`.*
