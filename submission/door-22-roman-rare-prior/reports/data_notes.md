# Paket A · RMDC26-Datenlieferung — Notizen (Door 22)

**Stand:** 30.12.2026. Plan: `research/plan-d22-gpt-sol.md` §2 + Zeile A in §5.
**Ergebnis:** Datenvertrag umgesetzt, Artefakte gebaut, Tests grün, zweiter Export identisch. **Kein Gate gekippt.**

## Quellen / Pins

- `RGES-PIT/MachineLearning` (CC0-1.0), Revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`, nur `RMDC26_ML_Data_meta.parquet`.
- Cache: `cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5b…/RMDC26_ML_Data_meta.parquet`
- SHA-256 `aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba`, Größe 149.194.446 Bytes — beide geprüft beim Build (`verify_meta`, Fehler ⇒ `DataContractError`).
- Kein `snapshot_download`, kein `_obs`-Scan, kein Epoch-Join. DuckDB-Spaltenprojektion (`read_parquet`), pandas/sklearn für Splits.

## Label-Mapping & Bestandszahlen (verbindlich: COUNT der gepinnten Revision)

| sim_label | Label | Zeilen | Row-Share | Σ final_weight | Gewichtete Share | ESS |
|---|---|---:|---:|---:|---:|---:|
| RMDC26_1S1L_ML | 0 | 299.466 | 79,22 % | 60.411,87 | 94,19 % | 56.035 |
| RMDC26_1S2L_ML | 1 | 35.647 | 9,43 % | 1.569,62 | 2,45 % | 5.278 |
| RMDC26_2S2L_ML | 2 | 42.886 | 11,35 % | 2.156,80 | 3,36 % | 6.366 |
| **Σ** | | **377.999** | 100 % | 64.138,30 | | |

Dataset-Karte nennt 299.466/31.633/41.556 — Klassen 1/2 weichen ab; wie in §2 beschlossen sind die obigen `COUNT(*)`/`Σw` maßgeblich. Unbekannte `sim_label`-Werte: keine (Build stoppt sonst).

## Feature-Audit (Allowlist `tE_helio, piE, extinction_F146`)

- Alle drei Spalten: 0 Nulls, 0 non-finite (Float32-konform), **0 Zeilen ausgeschlossen** (Gate „>5 % Ausschluss je Klasse“ weit unterschritten; kein Stopp nötig).
- `tE_helio`/`piE`: keine Sentinel-Verdächtigen (>1000-fache Wiederholung).
- **`extinction_F146`: 112 Werte mit >1000 Wiederholungen**, Top `0.3116577763446894` × 5888. Deutung: gerasterte/kandidatenartige Extinktionsdaten, kein einzelner Sentinel — im Audit unter `features_audit.*.sentinel_suspects` dokumentiert, **kein Filter** (Vertragsentscheid: nur reporten).
- Exakte Feature-Duplikate (Float32-Tripel): 377.999 distinkte, **0 Duplikatzeilen** im Gesamtbestand.
- Pro-Klasse-Quantile (p01…p99) je Feature in `reports/data_audit.json`.

## IDs, Duplikate, Gruppierung

- `event_id`: 377.999 Zeilen, unique, keine Nulls (Gate erfüllt).
- `name`: `printf('RMDC26_%06d', event_id)`, 0 Mismatches, 377.999 distinkte.
- `EventID`: 10.000 distinkte (0–9999), je ~37 (Field,SubRun)-Gruppen; alle EventIDs spannen >1 Gruppe und mischen Labels. **Lesart:** wiederholter Index über Himmelspositionen, nicht geteilte Simulations-Identität ⇒ kein Gruppierungsschlüssel. Nachweis in `cross_group_identity.note`.
- Gruppenschlüssel `(Field, SubRun)`: **`Field` hat 129 distinkte Werte (0–920), `SubRun` 10 (0–9, ganzzahlig)** ⇒ vollständig gecreuzt: 129×10 = **1.290 distinkte Paare** (min 12, max 1932 Zeilen). 234 Paare führen alle 3 Klassen; Paare mit Klasse 0/1/2: 252/1189/1153. **Kein Group-Overlap** Kontext↔Holdout (geprüft in Tests + Build).
- Sidecar: `final_weight` keine Nulls/Negativen/Non-finite (min 3,87e-07, max 25,04); `ObsGroup_0_chi2` vollständig endlich; `is_out_of_season` 120.792 true / 257.207 false, keine Nulls.

## Split & Seed-Selection

- Reihenfolge: unique `(Field, SubRun)` sortiert; `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)`.
- **Seed-Wahl nach Daten-/Support-Gates (keine Scores):** Gate je Seed 22–31 — ≥3 Gruppen je Pool (Seed 22: Kontext-Pool 967, Holdout-Pool 323), Kontext-Pool ≥128 mit ≥5/Klasse, Holdout-Pool ≥2048 mit ≥50/Klasse. Seed 22 besteht → gewählt. (Probes: auch 23–31 bestanden; im Audit unter `seed_selection.gates` der gewählte Gate-Trace.)
- Kontext: Kontext-Pool 270.964 Zeilen → 128 ohne Zurücklegen, `StratifiedShuffleSplit(train_size=128, random_state=2201)`: **1S1L 100 / 1S2L 13 / 2S2L 15** (≥5 je Klasse ✓; natürliche Anteile des Pools, Pool selbst ≈78/11/11).
- Holdout: Holdout-Pool 107.035 Zeilen → 2048 gleichverteilt ohne Zurücklegen, `default_rng(2202)`: **1S1L 1656 / 1S2L 162 / 2S2L 230** (≥50 je Klasse ✓).
- Dedupe Feature-Tupel Kontext↔Holdout (Float32): **0 verloren** (Pool duplikatfrei).
- Gewichtete Shares der ausgewählten Zeilen: Kontext Σw = 22,01 (20,48/0,93/0,59), Holdout Σw = 314,80 (297,61/6,82/10,37) — im Audit.
- `splits.parquet`: `event_id, group_id, split, position`; `group_id` = `F{field}_S{subrun}`, Reihenfolge via `position` fixiert.

## Artefakte

- `data/roman_context.parquet` (128 Zeilen), `data/roman_test.parquet` (2048), `data/splits.parquet` (2176).
- `reports/data_audit.json`: Revision/Pins, ID-/Duplikat-Checks, Filter-Report vor/nach, Feature-Quantile+Sentinels, Gruppen-/Gewichts-/Sidecar-Statistik, Seed-Gates, Split-Counts+gewichtete Shares, Manifest mit **ids_sha256/features_sha256 je Split**, Dateihashes.
- Spalten der Parquets: Allowlist (X) + Sidecar + `label`; `final_weight` nur Sidecar, nie in X.

## Reproduktion / Tests

- `python -m src.data [--workspace .] [--meta PATH] [--fixture] [--seed S] [--no-verify]` — CLI-Vertrag (§2 Ausgabe).
- Smoke ohne Netz: `python -m src.data --fixture` (synthetisches Schema, 8600 Zeilen, 3 non-finite Zellen, Sentinel-Wiederholung eingebaut).
- `python -m pytest tests/test_data.py -q` → **38 passed** (Contract-Konstanten, Label-Stopp, F146-Finite, I2d-Gate `gate_exclusion`/`MAX_EXCLUDED_SHARE_PCT`, I2c-Sort/Dedupe-Checks, Filter-Report, Group-Shuffle-Determinismus, Seed-Gate, Support-Gates, Disjunktheit, Dedupe, Roundtrip, **zweiter Export ⇒ identisches Manifest**).
- **Zweiter Export (real, /tmp): Manifest + Hashes identisch zum Erstlauf** (praktisch geprüft; Test `test_cli_second_export_identical_manifest` für Fixture).

## Offene Punkte / Eskalationen

1. **Sentinel-Verdacht `extinction_F146` (dehnen, kein Stopp):** 112 Werte >1000×, Top 0.3117×5888. **Auflösung (I2b, `reports/sentinel_analysis.json`):** Wert `0.3116577763446894` = Gruppencode — geteilt von 20 (Field,SubRun)-Paaren (Fields 838/919; SubRun 0/1/5 dominant), Labels 1S1L (1,73 %) + 1S2L (1,98 %), 2S2L = 0. Klassenasymmetrie folgt aus Gruppenmitgliedschaft, nicht aus Klassen-Kodierung. Top-1 = 1,56 % Zeilen (< 5 %-Gate). Sensitivität: Median-Ersatz (0,848105) move't nur 1,56 % der Zeilen, ändert die frozen Splits nicht. Ohne Filterung gebaut.
2. **`Field`-Streuung (Auflösung):** Earlier probes read `Field ≡ 0`; a fresh full-File count shows **129 distinct Field values (0–920)** × 10 SubRun = 1.290 groups — consistent with the pinned audit. No owner escalation needed; contract key is fully granular.
3. **EventID ≠ Event-Identität:** 10.000 EventIDs spannen je ~37 Gruppen und mischen Labels; als Gruppierungsschlüssel untauglich (Nachweis im Audit: `cross_group_identity`, computed — eventid_spanning_gt1_group=10000, span_max=91, max_span_names=141). I2c: Sort-Order + Cross-Pool-Dedupe (whole-pool, Float32) 0 Kollisionen — `probe_i2.json`; I2d: >5 %-Gate in `gate_exclusion` verdrahtet (0 % Ausschluss → passt).
4. **Kontext-Prävalenz:** 1S2L 13/128 (10,2 %), 2S2L 15/128 (11,7 %) — nahe natürlichem Anteil (9,4/11,3 %), Gate ≥5 je Klasse erfüllt. Holdout-Slices in/out of season mit ≥20/Klasse: im Audit prüfbar, kein Slice-Test gebaut (optionaler Probe-Task §2 „Anomalien/Saison“ — nicht Paket-A-Kern). **Holdout-Feature-Overlap:** 0 context-identische Feature-Tripel (Dedupe 0); Rest-Leckage nur auf Kontext-Ebene möglich, nicht auf Feature-Tupel-Ebene.
5. **Pandas 3.1.2-Trick:** Gruppierungen nutzen `groupby([df[c] for c in GROUP_COLS])` statt Spaltennamen-Liste (pandas 3 matcher List-Groupby nicht nach Name).
6. Scratch-Dateien (`explore1–6.py`, `fetch_meta.py`, `probe_hf.py`, `check_env.py`, `scratch_probe.py`) dürfen bleiben (Kontext-Übergabe); echte Artefakte sind `src/data.py` + `tests/test_data.py`.
7. `scratch_probe.py` (torch/prior_course-Probe) stammt aus B/C-Umgebung — nicht Paket A.

**Eskalationsstatus: keine.** Kein Gate gekippt (0 % Ausschluss, Seeds bestanden, Supports erfüllt).

## I2 — Daten-Audit-Gates (Paket I, 2026-12-30)

- **I2a EventID-Identität:** `cross_group_identity` computed (10000/10000 IDs spannen >1 (Field,SubRun)-Gruppe, max span 91, mean 32.31; name unique; Koordinaten-Probe: ra_deg/dec_deg pro EventID spread 0, 100 % identisch). Verdikt: wiederverwendeter Index, kein Leak; (Field,SubRun) bleibt Gruppenschlüssel. HF-README: `event_id` PK, many-to-one observations→metadata.
- **I2b `extinction_F146`:** 5888 Zeilen (1.5577 %) = `0.3116577763446894` (Gruppencode, 20 (Field,SubRun)-Paare; Fields 838/919, SubRuns 0/1/5); klassenspezifisch aus Gruppenmitgliedschaft (1S1L 1.73 %, 1S2L 1.98 %, 2S2L 0.0 %); Top-1 1.56 % < 5 %-Gate. Doku: HF-README `extinction_F146` = 'Extinction in F146' (float64, companions F087/F213); keine Sentinel-Semantik dokumentiert → Unsicherheit offengelegt. Sensitivität: Median-Ersatz (0.848105) bewegt 1.56 % der Zeilen, frozen Splits unverändert (`reports/sentinel_analysis.json`).
- **I2c Dedupe/Sort:** `dedupe_cross_pool` whole-pool (377.999 Zeilen, Kontext 128 ⊂ Pool, Holdout 2048): Kontext-Tripel ⊂ Pool (128/128), whole-pool↔holdout-Tripel-Overlap 0, shared (Field,SubRun)-Gruppen 0; `eventid_sort_check` (event_id-sorted by construction; frozen Split nicht re-sortiert); cross-mode: `extinction_F146` shared_values 51 (Gruppencode-Sentinel), `tE_helio`/`piE` 0.
- **I2d >5 %-Gate:** `gate_exclusion` implementiert (src/data.py, `MAX_EXCLUDED_SHARE_PCT = 5.0`); Audit: worst 0.0 % (dedupe), fired [], pass; reported shares ≤0.553 % je Klasse. Tests: `tests/test_audit.py` (I2a–I2d) + `tests/test_data.py` 38 passed.
- **Belege:** `reports/data_audit.json` (identity_check/dedupe_cross_pool/eventid_sort_check/exclusion_gate computed), `reports/probe_i2.json`, `reports/sentinel_analysis.json`.
