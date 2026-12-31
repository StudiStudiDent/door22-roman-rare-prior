# Kontroll-Datensatz: iris

*Door 22 · Paket H (Pflichtkontrollen). Seed 2402 · steps 500/2000 · device cpu. Kein neues Training.*

- **Features:** original (4 Spalten, cell-wise FeatureEncoder, keine Projektion/kein Scaling).
- **Labels:** konsistent, alle 3 Logits. Mapping {'0': 0, '1': 1, '2': 2} (3 Klassen).
- **Kontext:** 50/50 stratifiziert (Seed 42, je Klasse Hälfte; Kontext 75 / Holdout 75 Zeilen) + **Mono-Kontext** (Kontext-Prävalenz-Dummy, Klasse 0, 42 Zeilen).
- **Metriken:** ROC-AUC OvR (eigene Implementation) + Average Precision je Klasse (separat, `_ap`-Semantik) + Macro über belegte Klassen.
- **Dataset-Hash (sklearn-Blob):** `a9ac1e04a6328a6d3365b6739ad154a8c597c0c32e948625868061b8d8abb3bd`.

## Ergebnisse (Kontext 50/50, Holdout = 50%-Rest)

| System | ROC-AUC (Macro) | Macro-AP | AP je Klasse | Roc-AUC je Klasse |
|---|---|---|---|---|
| `course_step500` | 0.9720 | 0.9459 | 1.0000 / 0.9312 / 0.9065 | 1.0000 / 0.9584 / 0.9576 |
| `course_step2000` | 0.9936 | 0.9876 | 1.0000 / 0.9835 / 0.9794 | 1.0000 / 0.9904 / 0.9904 |
| `rare3_step500` | 0.8587 | 0.7660 | 0.8085 / 0.5758 / 0.9137 | 0.8936 / 0.7272 / 0.9552 |
| `rare3_step2000` | 0.9949 | 0.9907 | 1.0000 / 0.9870 / 0.9850 | 1.0000 / 0.9920 / 0.9928 |

## Kontext-Mono-Kontext (Kontext-Prävalenz-Dummy, Klasse 0)

| System | ROC-AUC (Macro) | Macro-AP |
|---|---|---|
| `course_step500` | 0.9715 | 0.9463 |
| `course_step2000` | 0.9707 | 0.9492 |
| `rare3_step500` | 0.8581 | 0.7724 |
| `rare3_step2000` | 0.8571 | 0.7665 |

## Step-Ablation (500 → 2000, je Mode)

- `course_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.0216, ΔMacro-AP 0.0417
- `rare3_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.1363, ΔMacro-AP 0.2247

*CI (Bootstrap, Seed 2202) je Klasse/Kontext-Variante in `iris.json`. Konfidenz: ein Run (Seed 2402), device `cpu`.*
