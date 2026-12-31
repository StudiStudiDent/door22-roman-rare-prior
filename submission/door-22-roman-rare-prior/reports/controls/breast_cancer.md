# Kontroll-Datensatz: breast_cancer

*Door 22 · Paket H (Pflichtkontrollen). Seed 2402 · steps 500/2000 · device cpu. Kein neues Training.*

- **Features:** original (30 Spalten, cell-wise FeatureEncoder, keine Projektion/kein Scaling).
- **Labels:** konsistent, alle 3 Logits. Mapping {'0': 0, '1': 2} (2 Klassen + Leer-Klasse 1).
- **Kontext:** 50/50 stratifiziert (Seed 42, je Klasse Hälfte; Kontext 284 / Holdout 285 Zeilen) + **Mono-Kontext** (Kontext-Prävalenz-Dummy, Klasse 0, 42 Zeilen).
- **Metriken:** ROC-AUC OvR (eigene Implementation) + Average Precision je Klasse (separat, `_ap`-Semantik) + Macro über belegte Klassen.
- **Dataset-Hash (sklearn-Blob):** `0b963ea1a2db50b7b7db7634e567dc15a2e3fd004f11147eccfcf5e4206a9eaf`.

## Ergebnisse (Kontext 50/50, Holdout = 50%-Rest)

| System | ROC-AUC (Macro) | Macro-AP | AP je Klasse | Roc-AUC je Klasse |
|---|---|---|---|---|
| `course_step500` | 0.9836 | 0.9834 | 0.9767 / 0.9902 | 0.9839 / 0.9834 |
| `course_step2000` | 0.9924 | 0.9921 | 0.9886 / 0.9956 | 0.9923 / 0.9925 |
| `rare3_step500` | 0.9554 | 0.9567 | 0.9431 / 0.9702 | 0.9567 / 0.9542 |
| `rare3_step2000` | 0.9922 | 0.9921 | 0.9889 / 0.9952 | 0.9924 / 0.9920 |

## Kontext-Mono-Kontext (Kontext-Prävalenz-Dummy, Klasse 0)

| System | ROC-AUC (Macro) | Macro-AP |
|---|---|---|
| `course_step500` | 0.8800 | 0.8604 |
| `course_step2000` | 0.9098 | 0.8938 |
| `rare3_step500` | 0.7769 | 0.7657 |
| `rare3_step2000` | 0.8911 | 0.8800 |

## Step-Ablation (500 → 2000, je Mode)

- `course_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.0087, ΔMacro-AP 0.0087
- `rare3_ablation_step500_vs_step2000`: ΔMacro-ROC-AUC 0.0368, ΔMacro-AP 0.0354

*CI (Bootstrap, Seed 2202) je Klasse/Kontext-Variante in `breast_cancer.json`. Konfidenz: ein Run (Seed 2402), device `cpu`.*
