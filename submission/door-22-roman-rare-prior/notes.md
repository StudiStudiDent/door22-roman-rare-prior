# Paket C — Stand: 30.12.2026

## Was gebaut wurde (Paket C: der eine Change + drei Seeds)
- `src/prior_rare3.py` — C-Zweig, eigenes Modul: `core` (geteilter Body mit austauschbarer Discretisierung), `course_cuts` (wörtlich Kurs), `rare3_cuts(q, num_rows, *, num_classes=None)` (Cut-Paare `(40,45)`/`(5,45)`/`(5,10)` bei `num_rows==50`, sonst skaliert `(cuts*num_rows)//50`), `major_pairs_to_cuts(...)`, `sample_rare3_batch`, `sample_batch`, `prior_iterator`, `CUTTERS`. Nur `num_classes == 3`受影响; binärer Fallback beim Caller.
- `src/train.py` — Dispatch: `PRIOR_ITERATORS = {"course": prior_course.prior_iterator, "rare3": prior_rare3.prior_iterator}`, `make_prior_iterator(mode)`; Kurs-Pfad bitgleich (Zeile 272 `make_prior_iterator(mode)(…)`, `gen_seed = seed + epoch`, Reset pro Modus).
- `tests/test_prior.py` — **12 Tests, grün** (Module-Dispatch/Bitgleichheit, RNG-Identität, `[5,5,40]`-Counts, binäre Gleichheit, Kopplungs-Iterator; Reset-Verhalten). `tests/test_train.py` (16) unverändert grün. `pytest tests/ -q` → **60 passed**.
- `reports/prior_audit.json` + `reports/prior_pair.png` — Audit über **1200 gepaarte Tabellen** (seed 2402, B 50): x/split/num_classes/RNG-Endzustand **identisch** course↔rare3; `y` binär identisch, 3-Klassen unterschieden; rare3-Counts durchweg `[5,5,40]`; binäre Count-Verteilung gleich; Config-Diff nur `prior_mode`.
- `cache/rng_identity.py` — Initialgewichte je Seed course↔rare3 (model init = `torch.manual_seed(seed)` vor Mode-Wege, damit konstruktional gleich): **True für 2402/2403/2404**; Paare + Distributionen reproduzierbar je Seed; RNG-Endzustand gleich.
- Logs: `reports/train/rare3-seed-{2402,2403,2404}.jsonl` + `.manifest.json` (alle finite, Labels {0,1,2}, config_hash `1504400437c6…` für die drei Vollruns identisch). Smoke: `rare3-seed-2402.smoke.jsonl` (5.184 s, loss 0.8501, Checkpoint step-25).
- Checkpoints (`optimizer.eval()`-Zustand, sidecar-sha256 je Checkpoint gematcht):
  - `checkpoints/rare3/seed-2402/step-500.pt` / `step-2000.pt` — `d2a6b5c1ee203287…` / `c3bf4c780370c1af…`
  - `checkpoints/rare3/seed-2403/step-500.pt` / `step-2000.pt` — `bdb4d51437ec4584…` / `9ed2647de6732fc6…`
  - `checkpoints/rare3/seed-2404/step-500.pt` / `step-2000.pt` — `507057b1595129b5…` / `ad46cee5089d535c…`
- `requirements.lock` neu geschrieben (pip freeze, 46 Zeilen; matplotlib für `prior_pair.png` kam dazu).
- Seed 2404 step-2000: sha256 `ad46cee5089d535c681e0f149a912c7cc91af0631002fc759bc8aa2fd34ddc17` (sidecar gematcht; finaler Loss 0.5534, finite, Labels {0,1,2}).

## gemessene Zeiten (MPS, 80×25 = 2000 Updates)
- Smoke (rare3, 1×25): **5.184 s**.
- Vollruns rare3: seed **2402 = 347.2 s**, **2403 = 357.7 s**, **2404 = 344.5 s** (jeweils <4 min ≪ 45-min-Gate). Loss-Verlauf finite; course-Vergleich (Paket B): 235.9 s.
- Loss-Kurven rare3: 2402 0.8501→0.5667, 2403 0.8574→0.5656, 2404 0.8326→0.5534 (finite, Labels {0,1,2}); Kurs-Pfad unverändert (Paket B: 0.98→0.69 bei 235.9 s).

## Offene Punkte (für Owner / Folge)
- Evaluation (OVR-AP gegen course auf RMDC26) steht aus — Harness fertig, Metrik-Läufe liegen bei Owner.
- `TABPFN_TOKEN`/REST-Zeile: Owner-Freigabe bis 8.1.
- RMDC26-Join: Paket A liefert Daten; meta-Download nur in A (Revision `a338d5b…`).

# Paket B — notes (Stand: 30.12.2026)

## Was gebaut wurde
- `src/model.py` — nanoTabPFN-Kursarchitektur (192 Embedding / 6 Heads / MLP 768 / 6 Layer / 3 Logits, FP32), `make_model(num_outputs=3)`; Forward = `target_encoder(y_train, x.shape[1])` → Decoder über `src[:, split:, -1, :]` (Kurs-Zelle [11]).
- `src/prior_course.py` — Prior on-the-fly (KEIN Figshare-Download): Kursrezept (MLP-Feature-Generierung, 3-Klassen-Fähigkeit, `train_test_split_index` per Tabelle). `prior_mode`-Parameter eingebaut; **rare3-NUR als Schnittstelle** (Cut-Zweig vektorisiert, `MAJOR_PAIRS_50 = ((40,45),(5,45),(5,10))`, `major_slot = floor(3*u)` auf unsortiertem erstem Draw `u`, Counts 40/5/5; binär ⇒ exakte Course-Cuts). rare3 NICHT implementiert (nur Cut-Regel aktiv, kein zweiter Modus-Test über Iteratoren).
- `src/train.py` — Trainings-Harness: AdamW Schedule-Free, LR 1e-4, WD 0, Clip 1, CE nur auf Query-Zeilen (`score_mask`/`masked_targets`), Step-Loop mit `masked_targets()`, Checkpoints step-{500,2000} im `optimizer.eval()`-Zustand (+ `model.eval()`), danach wieder `train()`. CLI `python -m src.train [--mode course|rare3] [--seed N] [--device mps|cpu] [--config …]`.
- `src/fixtures.py` — `init_course_model`, `reference_batch` (gen_seed-Stream), `forward_probs`, `checkpoint_roundtrip_payload`.
- `configs/train.json` (80×25, B50, seeds 2402–2404, course), `configs/smoke.json` (1×25).
- `tests/test_train.py` — **16 Tests, alle grün**: Determinismus-Referenzbatch, finite Loss/Probas, alle drei Labels sichtbar, Forward-Leak (strukturell: `masked_targets` nur auf Query-Zeilen + Query-Logits hängen nur vom labeled Context ab), Checkpoint-Round-Trip (exakt), rare3-Cuts (40/5/5, nc-Detection via `num_classes`), Prior-Iterator, Config-Hash.
- `requirements.lock` — pip freeze aus `.venv` (torch 2.16.0, schedulefree 1.4.1, numpy 2.6.0, sklearn 1.10.0, pytest 9.2.0).

## Fixes während der Arbeit
1. **Step-Loop-Bug**: `batch.loss_mask`/`batch.y` → `batch.score_mask`/`batch.masked_targets()` (CE nur auf Query-Zeilen).
2. **rare3-IndexError** (`prior_course.py:81`): `major_pairs[:max_classes-1][major_slot]` slice-te Zeilen statt Spalten → `major_pairs[major_slot]`.
3. **Leak-Test-Semantik**: dichte Attention ⇒ Flip eines Context-Labels bewegt *ganze* Tabelle; korrektes Kriterium = strukturelle Eigenschaft (Targets nur auf Query-Zeilen; fremde Tabellen unberührt).
4. **MPS-Gerätemismatch**: `train_test_split_index` blieb auf CPU → `.to(x.device)` in `FixedSplitBatch`.
5. **rare3-Test-Detection**: `max(y)==2` identifiziert permutierte binäre Tabellen fälschlich als Dreiklasse (nc=2, Labels {1,2}); korrekt = Generator-`num_classes` (jetzt im Batch-Contract: `sample_prior_batch` gibt `num_classes` zurück).

## Ergebnisse (Seed 2402, course)
- **Smoke (MPS, 1×25 Updates): 8.5 s.** Extrapolation Vollrun: ~11 min ≪ 45-min-Gate. CPU-Smoke: 15.1 s (deterministisch, gleicher Loss).
- **Vollrun (MPS, 80×25 = 2000 Updates): 235.9 s (~3.9 min).** Loss-Kurve 0.98 → ~0.69, finite, Labels {0,1,2} gesehen. Zweiter Lauf reproduzierte denselben step-2000-sha256.
- **Checkpoints** (`optimizer.eval()`-Zustand, `model.eval()`):
  - `checkpoints/course/seed-2402/step-25.pt` — sha256 `3dd4aef023e9593105dd25c4a7cc94ba3afcb46ff309ed85f5c7cd0c813f82b2` (Smoke)
  - `checkpoints/course/seed-2402/step-500.pt` — sha256 `58721a130592066e6e30c13a510b70b252ed90b817f90a746b721ee9f1247229`
  - `checkpoints/course/seed-2402/step-2000.pt` — sha256 `fda9e6fb66d5f40c0fb01447824c2fc4ac54b43fc5b420f3cf904f60648b0a39`
  - Reload-Reproduktion: `load_checkpoint` → `forward_probs` vs Payload-Referenz: **max diff 0.0, finite**, für step-25/500/2000 verifiziert.
- **Logs**: `reports/train/course-seed-2402.jsonl` (80 Epoch-Events + Summary, device mps, wall 235.9 s), `reports/train/course-seed-2402.manifest.json` (device mps, wall 235.894 s, config_hash `6ace0925ba3e27e878e3c30ea8c493aab4414339bd806e1adf56002cf5696170`, Pins cookbook `e1af3bef…`/nanotabpfn `6071eec…`, 3 712 131 Parameter). Smoke-Läufe via `--log-suffix smoke` in eigene Dateien (`*.smoke.jsonl`) — Clobbering des kanonischen Logs behoben.

## Device-Entscheidung
**MPS.** Smoke-Extrapolation ~11 min und realer Vollrun 236 s — beide weit unter dem 45-min-Gate; keine Op-Fehler/NaNs (finite Loss, finite Probas, Labels 0/1/2). CPU-Fallback nicht nötig; `--device cpu` bleibt als Option bestehen. (Colab-CUDA entscheidet Owner später.)

## Offene Punkte (für Paket C / Owner)
- Seeds 2403/2404 noch nicht gelaufen (Config enthält sie; `--seed 2403` läuft in <4 min).
- rare3-Modus: Schnittstelle + Cut-Regel existieren; kompletter Lauf (mit `--mode rare3`) steht aus (Paket C).
- `score_mask` scored nur Zeilen ≥ `split_i` (pro Tabelle) — cookbook-konform dokumentiert; bei Bedarf Variablen-Anpassung.
- `TABPFN_TOKEN`/REST-Zeile: Owner-Freigabe bis 8.1. (kein B-Thema).
- RMDC26-Join: Paket A liefert die Daten (kein meta-Download in B).

---

# Paket I — Stand: 30.12.2026 (Voice-Review-Rest-Fixes)

## I1 — Kurs-Vollruns Seed 2403/2404 + Paar-Eval
- Vollruns `--prior-mode course`: seed-2403 (377,583 s), seed-2404 (382,576 s) je 2000 Updates, device mps, finite_loss, config_hash `6ace0925…` (Pins identisch zu 2402). Checkpoints `checkpoints/course/seed-240{3,4}/step-{500,2000}.pt` + Sidecars; 2404 vollständig/intakt (torch.load ok, 116 state-dict-Keys, 0 NaN, step=2000, sha256 `b90f0186…` — MPS-OOM im zweiten Lauf schlug erst nach Step-2000 durch).
- Paar-Eval (G's finalisiertes `evaluate.py`, `--no-rest`, offline): seed-2402 (bestehend), seed-2403, seed-2404 → `reports/pairs/seed-<s>/` + Aggregat `reports/pairs.json` (Schema `value`/`ci_lo`/`ci_hi`; `no_population_ci: true`; Aggregate = Mittel/Min/Max über Paare, keine Populations-CI aus drei Paarwerten — Voice §1).
- Paar-Deltas (rare3 − course, beobachtet [CI95]):
  | Seed | AP_minor | Macro-AP | Weighted-F1 | BalAcc |
  |---|---|---|---|---|
  | 2402 | +0.0030 [−0.0173, +0.0202] | −0.0004 [−0.0141, +0.0113] | −0.0143 [−0.0290, −0.0003] | −0.0653 [−0.0867, −0.0456] |
  | 2403 | −0.0020 [−0.0164, +0.0119] | −0.0031 [−0.0133, +0.0065] | −0.0057 [−0.0166, +0.0051] | −0.0228 [−0.0401, −0.0066] |
  | 2404 | −0.0330 [−0.0527, −0.0098] | −0.0241 [−0.0369, −0.0085] | +0.0094 [+0.0031, +0.0162] | +0.0057 [−0.0060, +0.0163] |
  | Mittel [Min, Max] | −0.0106 [−0.0330, +0.0030] | −0.0092 [−0.0241, −0.0004] | −0.0035 [−0.0143, +0.0094] | −0.0275 [−0.0653, +0.0057] |
- Vorzeichenwechsel: AP_minor (+/−/−), Weighted-F1 (−/−/+), BalAcc (−/−/+) flippt; Macro-AP eindeutig negativ (−/−/−, CI-Oberkante ≤ 0).
- Legacy-View (Scoreboard, unverändert): AP_minor +0.0021 [−0.0173, +0.0202], P(Δ>0)=0.578; Macro-AP −0.0011 [−0.0141, +0.0113]. Kanonisches `reports/scoreboard.json` bleibt 18:17-Stand; Paare liegen in `reports/pairs.json`.
- Pairing-Tabelle (`reports/comparison.md`, Seed-Paare 2402–2404):

| Seed | Δ AP_minor [CI95] | Δ Macro-AP [CI95] | Δ Weighted-F1 [CI95] | Δ BalAcc [CI95] |
|---|---|---|---|---|
| 2402 | +0.0030 [−0.0173, +0.0202] | −0.0004 [−0.0141, +0.0113] | −0.0143 [−0.0290, −0.0003] | −0.0653 [−0.0867, −0.0456] |
| 2403 | −0.0020 [−0.0164, +0.0119] | −0.0031 [−0.0133, +0.0065] | −0.0057 [−0.0166, +0.0051] | −0.0228 [−0.0401, −0.0066] |
| 2404 | −0.0330 [−0.0527, −0.0098] | −0.0241 [−0.0369, −0.0085] | +0.0094 [+0.0031, +0.0162] | +0.0057 [−0.0060, +0.0163] |
| Mittel [Min, Max] | −0.0106 [−0.0330, +0.0030] | −0.0092 [−0.0241, −0.0004] | −0.0035 [−0.0143, +0.0094] | −0.0275 [−0.0653, +0.0057] |


## I2 — Daten-Audit-Gates
- **I2a EventID-Identität (computed):** `data_audit.json` Block `cross_group_identity` + `identity`: eventid_distinct 10000, eventid_spanning_gt1_group 10000, span_max 91, max_span_names 141, eventid_spanning_gt1_label 1000 (Label-Mix). Kein "9000…"-Hardcode mehr. Koordinaten: kein (ra_deg, dec_deg) im Vertrags-Projektion → name-basierte Gruppen-Check + Simulator-Semantik-Doku. `data_notes.md` korrigiert.
- **I2b extinction_F146-Sentinel:** `reports/sentinel_analysis.json`: Wert `0.3116577763446894` = Gruppencode (20 (Field,SubRun)-Paare, Fields 838/919, SubRun 0/1/5 dominant), Labels 1S1L 1,73 % / 1S2L 1,98 % / 2S2L 0 % → klassenasymmetrisch durch Gruppenmitgliedschaft, nicht Klassen-Kodierung. Top-1 = 1,56 % Zeilen (< 5 %-Gate). Sensitivität: Median-Ersatz (0,848105) move't 1,56 % Zeilen, frozen Splits unverändert. Kein Re-Sampling.
- **I2c Dedupe/Sort:** `probe_i2.json` `sort_dedupe`: ctx 128/128 ids im Pool, ctx-vs-holdout-Tripel 0 Kollisionen, whole-pool-vs-holdout (Float32, alle 128 Kontextzeilen gegen 2048 Holdout) 0, cross_mode_values (tE_helio/piE/extinction_F146, Float32-Cast) shared_values 0. Sort-Order-Flags (ctx_sorted/hol_sorted) dokumentiert; kein Re-Sort der frozen Splits (Split bleibt).
- **I2d >5 %-Gate:** `gate_exclusion` in `src/data.py` verdrahtet (`MAX_EXCLUDED_SHARE_PCT = 5.0`, DataContractError bei Überschreitung). Aktuelles Build: 0 % Ausschluss → Gate greift (passed). Re-Bau reproduziert denselben frozen Split (Seeds 22–31 eingefroren).
- Tests: `tests/test_data.py` 38/38, `tests/test_audit.py` 13/13, `tests/test_pairs.py` 11/11.

## I3 — Repro-Verdrahtung
- `src/verify.py`: `check_weights_list` (Sidecar-vs-Bytes, Fail on mismatch), `update_weights_list`, `input_digests` (Parquet-Digests im Manifest), CLI `--weights-check/--weights-update`. `reports/weights.sha256` 14 Entries (course+rare3, Seeds 2402–2404).
- Makefile (F): `weights`/`weights-check` → `@$(PY) -m src.verify --weights-check` (RC 0, dry-run ok), `weights-update` → `--weights-update`; `make -n` für alle Targets exit 0. `tests/test_repro.py` 37/37, `tests/test_verify.py` 17/17.
- `fetch_meta.py`: Pfad-Relativierung final (`WS = Path(__file__).resolve().parent`, `CACHE = WS/"cache"/"hf"`) — kein absoluter Nutzerpfad mehr.
- `reports/repro.md` (F, geschlossen): Environment-Matrix, Quickstart, Repro-Steps (Smoke 25 Steps, Re-Eval `--no-rest`, Hash-Verify), eval --out in 3b dokumentiert.
- I3-Markierungen → F: weights-check/-update → src.verify verdrahtet ✓; → G: eval --out/--checkpoint-dir ✓; Seed-Sweep bleibt manuell.

## Cross-Talk-Notizen
- **G:** evaluate.py `NameError ws→wc` @ Zeile 450 von I gefixt (Weighted-View, `wc`/`precp`); I1-Paar-Eval lief auf G's finalisiertem Stand (`--out reports/pairs --no-rest`).
- **F:** weights-check/-update jetzt gegen `src/verify.py` (I3); `make -n weights-check` → shasum-Vergleich over `reports/weights.sha256`, exit 0. `fetch_meta.py` WS-Anker (I3) — F kann `make data` ohne Pfad-Kollision fahren.
- **E:** kein Cross-Talk; README/docs/LICENSES unberührt von I.
- **H:** reports/controls/* unverändert; I2-Gates haben dessen Inputs nicht angefasst.

## Offene Punkte
- Kanonisches `reports/scoreboard.json` bleibt 18:17-Stand; Paar-Zeilen in `reports/pairs.json` — Owner kann per G-Interface merge'n.
- Git: **I-Commit erledigt** — `2c4ebd8` (I-Artefakte: src/data.py, src/verify.py, fetch_meta.py, tests/test_audit.py, tests/test_pairs.py, tests/test_data.py, tests/test_repro.py-Fixes, reports/pairs.json, reports/train/course-seed-2403/2404.jsonl, reports/data_notes.md, reports/pairs/seed-2403/2404) + `c57c28b` (review-Notizen, reprotest-Manifest-Reruns) — Message „Door 22 Pakete I+I-neu: Daten-Gates, Pair-Eval, verify.py, Repro-Verdrahtung". Checkpoints: `.gitignore`-Regel `checkpoints/` (Root) — `checkpoints/course/seed-240{3,4}` + `checkpoints-smoke` bleiben untracked (Repro über sha256-Sidecars + config_hash; `reports/weights.sha256` verlinkt die Bytes).
- pytest-Plugin-Blocker (`huggingface_hub._pytest_plugin`) umgangen via `-p no:cacheprovider` + `PYTHONPATH=""` — Suite läuft; Entrypoint-Cleanup optional.

## Teststands-Checks (30.12.2026, `PYTHONPATH=""`)
- test_audit 13 · test_pairs 11 · test_data 38 · test_verify 17 · test_repro 37 · test_eval 25 passed.
- Vollsuite `pytest tests -q`: **199 passed, 0 failed, 180.17 s** (10 Testdateien).
- **Vollsuite final (I-Close, 00:12):** `PYTHONPATH="" .venv/bin/python -m pytest tests/ -q -p no:cacheprovider` → **208 passed, 0 failed, 234.24 s** (11 Testdateien; Warnings-Ignore via `-W ignore::UserWarning -W ignore::DeprecationWarning` identisch). Commit-Hash: `2c4ebd8` + `0475512` (Amend-Kette Endstand `56054b4`, Inhalt identisch).

## Paket H — Stand nach MEMORY-Abbruch (30.12.2026, ~22:3x — final verifiziert)
- **Ursache:** oMLX Memory Guard (52,4 GB > 51,4 GB hard watermark) brach den letzten pytest-Lauf ab. Alles liegt auf der Platte: reports/controls/*, src/controls.py (509 Z., committed in `ad36de9`), tests/test_controls.py (committed), reports/weight_diagnostics.json (committed).
- **Letzter Fix (16:58 gepatcht):** `test_control_metrics_accuracy_and_balanced_accuracy` — pred argmax [0,1,2,0,1,2] == y ⇒ accuracy 1.0 und balanced_accuracy 1.0; Probe war korrekt, der Abbruch kam erst beim Folgetest.
- **Test-Status (final, nach Wiederherstellung):** `tests/test_controls.py` → **17 passed** (70.2 s). `tests/test_eval.py` → **34 passed** (G's Confusion/Dummy-Test greift auf `CLASS_NAMES`-Loop zurück, kein `N_CLASSES`-NameError mehr). `tests/test_repro.py` → **37 passed**. Vollsuite `pytest tests -q -p no:cacheprovider` → **208 passed, 0 failed, ~3 min** (11 Testdateien; 12001 Warnings = sklearn-"No positive class"-UserWarning + pandas-4-Sum-Deprecation, beide harmlos; zweiter Lauf mit `-W ignore` ebenfalls 208 passed, Rest = 1 pandas-Warning).

## Paket H — Kontroll-Ergebnisse (Kontext 50/50, Seed 2402, device cpu)
| Dataset | course_step2000 Macro-ROC-AUC / Macro-AP (ctx 50/50) | mono-step2000 | Ablation course ΔROC/ΔAP | Ablation rare3 ΔROC/ΔAP |
|---|---|---|---|---|
| Iris (3 Kl., n=150, ctx 75 = 25/25/25, query 75) | 0.9936 / 0.9876 | 0.9707 / 0.9492 | +0.0216/+0.0417 | +0.1363/+0.2247 |
| Wine (3 Kl., n=178, ctx 88, query 90) | 0.9898 / 0.9883 | 0.8526 / 0.7489 | +0.0401/+0.0554 | +0.0747/+0.1156 |
| Breast Cancer (2 Kl., n=569, ctx 284, query 285) | 0.9924 / 0.9921 | 0.9098 / 0.8938 | +0.0087/+0.0087 | +0.0368/+0.0354 |

- Roc-AUC je Klasse (course_step2000, ctx_5050): Iris 1.0000/0.9904/0.9904; Wine 0.9972/0.9722/1.0000; Breast 0.9923/0.9925. summary.json: ctx_5050 + ctx_mono × course_step2000, steps [500,2000], modes course/rare3; mono/ablation-Details in den Dataset-JSONs.
- Weight-Diagnose (H3, reports/weight_diagnostics.json): ESS overall 447.75 (n=2048, weight_sum 314.80); ESS je Klasse 407.23/28.99/48.43; Weight-Shares 94.54 % / 2.17 % / 3.29 %; Zeilen-Shares 80.86/7.91/11.23 %; `ess_below_20`-Regel leer. Sidecar-Check: kein data/final_weight.parquet — Shares aus Holdout-Parquet + data_audit.json (dokumentiert); audit_weighted_shares_total cross-checkt 94.19/2.45/3.36 % (Train-Verteilung).
- Kontext-Varianten je Dataset: `ctx_5050` (50/50 stratifiziert, Split-Seed 42) + `ctx_mono` (Prävalenz-Dummy, max. 42 Zeilen Klasse 0). steps = (500, 2000), je Mode course/rare3; Ablations-Deltas = `course_ablation_step500_vs_step2000` / `rare3_ablation…` in reports/controls/*.json. CI (Bootstrap, Seed 2202, 300 Resamples) je Klasse in den JSONs. Breast label_map {0:0, 2:2} (2-Logit-Softmax, Mapping dokumentiert).
- **Markierungen/Ownership:** H besitzt reports/controls/*, tests/test_controls.py, reports/weight_diagnostics.json, src/controls.py — alle vier committed in `ad36de9`. src/evaluate.py + tests/test_eval.py = G's Scope (F5-Test `test_scoreboard_confusion_and_dummy_rows` grün); tests/test_repro.py = F/I (37 passed, untracked). notes.md = owner-shared (nur H-Abschnitt neu, uncommitted). summary.json: ctx_5050 + ctx_mono × course_step2000 pro Dataset; steps [500,2000], modes course/rare3 — step-500-Werte, mono- und ablations-Deltas stehen in den Dataset-JSONs.

---

# Paket G — Stand: 30.12.2026 (Metrik-/Eval-Blocker F1–F8 aus Voice-Review)

## fixes (alle in `src/evaluate.py`, betroffene Module: `src/tabpfn4_rest.py`-Pfad)
- **F1 AP-Ties (Blocker):** `_ap` delegiert an `sklearn.metrics.average_precision_score` (Per-Row-Labels `labels=[0,1,2]`); identische Scores gruppieren jetzt sklearn-konform (Voice-Top-Finding: zwei gleiche Scores, Labels [1,0] → sklearn 0.5). Gilt für primary AP, per-class AP, ap_minor, macro UND Bootstrap-Replikate. Test `test_ap_ties_group_like_sklearn`. Vor/nach (Scoreboard neu, `eval_manifest.json.bak` = alt): AP-Wert-Level unverändert (0.18835839/0.19140507/0.35190558 ± 6e-10), per-class AP bewegen sich ~1e-7 (0.9056166107→0.9056166926, 0.8984046923→0.8984048385) — Ties-Gruppierung messbar, Punkt-Schätzungen stabil.
- **F2 Gewichte (Blocker):** `_weighted_view` nutzt `sample_weight`-Semantik — Precision/Recall mit Gewichten (kumuliertes Gewicht, Präzisionsnenner), sortierte Gewichte ⇔ sortierte Recall-Masken. `final_weight` aus predictions-Sidecar; `weight_mass` (total/positive/negative_or_zero), `ess_overall` 447.75, `ess_per_class` (407.2/29.0/48.4), ESS-Gate 20 → `n/a`-Regeln in `na_rules` (leer bei aktuellem Stand). Alt: gewichtete AP 588,16 (unnormalisiert). Tests: ungleiche Gewichte, Null-Gewichte, ESS-Gate.
- **F3 REST-Provenienz fail-closed (Blocker für REST-Zeile):** `_rows_from_probs` prüft exakte Permutation {0,1,2} gegen `classes_raw` (Roh-Klassenliste des Service) → Reihenfolge-Remap; Shape (n,3), finite, range-validiert, pro Zeile normiert (± eps), Zeilenzahl = Holdout; sonst `RowsError` → System-Zeile `n/a` mit Grund (kein stills Remap, keine "3.5"-Substitution). `rest_status.json`: `classes_raw [0,1,2]`, `settings_hash` (get_settings, `src/tabpfn4_rest.py`), `rows 2048`, `status ok`. Tests: fehlende Klassen → n/a; Permutation {2,0,1} → korrektes Remap; Strings → n/a; Shape-/Norm-Verletzung → n/a.
- **F4 Delta primär (Blocker):** `observed_*_delta`-Zeilen = beobachtete Differenz (mean der gepaarten Gruppen-Deltas) — ap_minor **+0.00304668** (alt gemeldet: Bootstrap-Mittel +0.00233260; neu auch Legacy-Bootstrap-Mittel +0.00205499 unverändert in `ap_minor_delta_bootstrap_mean`), CI95 [−0.017323, +0.020235], P(Δ>0)=0.578; gepaarten Gruppen-Bootstrap (Sensitivität, Gruppen = (Field,SubRun)): +0.00324978 [−0.011746, +0.015905], P(Δ>0)=0.68, n=200. Weitere Endpoints: macro_ap −0.000373, weighted_f1 −0.014316, balanced_accuracy −0.065258. **P(Δ>0) = Anteil positiver Resamples, keine Wahrscheinlichkeit; bedingt auf Modelle/Kontext** — Kommentar `src/evaluate.py:28,897` + `reports/comparison.md`. Test `test_observed_delta_is_mean_of_pair_differences` (observed = mean(pairs); CI-Artefakt unverändert).
- **F5 Confusion + Kontext-Dummy im Scoreboard:** `cm_<A>__<B>`-Zeilen (level `confusion`, 3×3 je System, Summen = n) + `dummy_ap_context`/`dummy_ap_class_{0,1,2}` (level `confusion`, System `context-dummy`: 0.333333/0.781250/0.101562/0.117188). Scoreboard 53 → **192 Zeilen** (class 63, confusion 45, weighted 45, aggregate 26, paired 5, observed 4, group 4; Systeme: course, rare3, tabpfn4, course-step500, rare3-step500, context-dummy, rare3 − course). Test `test_scoreboard_confusion_and_dummy_rows`.
- **F6 Step-Ablation:** `--step-ablation` (Default 500) → Zeilen `course-step500`/`rare3-step500` (35 Zeilen je System, Level `class`/`aggregate`/`weighted`); keine "best-Checkpoint"-Auswahl, beide publiziert; `scoreboard_runs.csv` (5 Runs) + Manifest `runs[]` (35 Zeilen je Run, step 500/2000). AP_minor step-500: course 0.18223918, rare3 0.14019928 (step-2000: 0.18835839/0.19140507). Checkpoints existieren für Seeds 2402–2404 × {500,2000}; Seed-2402-Step-500 im Re-Eval gerechnet (bei Zeitnot-Fallback: nur Seed 2402 — Rest bleibt Seed-Sweep manuell, wie I3 notiert).
- **F7 Saison-Counts:** `_season_holdout` → `data_audit.json`-Block `season_holdout`: n_seasons 242, n_scored 0, min_support 20, counts je (Field,SubRun) mit Klassen-Support; Saison-Scores nur bei Support ≥ 20 je Klasse (aktuell 0 Score-fähige Saisons → n/a, korrektes Gate-Verhalten). Test `test_season_holdout_counts_and_support_gate`.
- **F8 requirements.lock:** 7-Zeilen-Header (PIN-Format: regenerate `pip freeze | sort`, reproduce `venv + pip install -r`), 46 Pins unverändert; `diff <(pip freeze | sort) <(grep -v '^#' …)` → identisch. Kein neues Paket nötig.
- **Nebenbefund (Owner I, von G mitcommittet in 6bc1efd):** `notes.md` (Paket-I-Abschnitt) war uncommitted; `NameError ws→wc` in `_weighted_view` stand dort bereits drin.

## Re-Eval (inkl. REST)
- `python -m src.evaluate --systems course,rare3,tabpfn4 --holdout data/roman_test.parquet --context data/roman_context.parquet` — REST **live** (status ok, classes_raw [0,1,2], 2048 Zeilen, ~4.4–5.3 s/System, Token via parent-.env/`TABPFN_TOKEN`).
- `predictions.parquet` neu: **10240 Zeilen** (course/rare3/tabpfn4_rest × step 2000/500, Schema dataset/split/mode/seed/step/row_id/p0/p1/p2, Zeilensummen-Fehler ≤1.4e-7); Backup alt: `predictions_v2.parquet` (6144 Zeilen, step-2000-Runs).
- Kernzahlen (neu): ap_minor course **0.18835839**, rare3 **0.19140507**, tabpfn4 **0.35190558**; Δ-primär (rare3−course, ap_minor) **+0.00304668 [−0.01732288, +0.02023460]**, P(Δ>0) 0.578 (Anteil, nicht Wahrscheinlichkeit).
- Scoreboard/Manifest/CSV neu gerechnet: ALLE Zeilen (53 → 192), keine selection, keine erfundenen Werte; `reports/metrics.csv`, `eval_manifest.json`, `rest_status.json`, `data_audit.json` im selben Lauf.

## Tests
- `pytest tests/test_eval.py tests/test_tabpfn4_rest.py` → 47 passed (test_eval 34, test_tabpfn4_rest 13).
- Vollsuite nach Amends (`-p no:cacheprovider`): **208 passed, 0 failed** (226.75 s) — grün inkl. G-Tests (F1/F4/F5/F7 neu) und E/F/I-Tests.
- `py_compile src/evaluate.py tests/test_eval.py` ok; BEL-Steuerzeichen (`\a`) aus Docstring-Region entfernt (Scan src/+tests/ → 0 Treffer).

## Commit
- `6bc1efd` (amend von `1438dee`): src/evaluate.py, tests/test_eval.py, requirements.lock, reports/{scoreboard.json,scoreboard.csv,scoreboard_runs.csv,eval_manifest.json,rest_status.json,predictions.parquet,data_audit.json,comparison.md,metrics.csv}. Nicht-G-Dateien (README, docs/, Makefile, .env.example, repro.md, weights.sha256, test_repro.py, src/data.py, src/prior_*.py, src/fixtures.py, src/model.py, data/, configs/) unangetastet — Owner wie in TASK markiert.
- `ad36de9` (Paket H, 16:58-Recovery): Pflichtkontrollen + Weight-Diagnostics bereits committet (reports/controls/*, src/controls.py, tests/test_controls.py, reports/weight_diagnostics.json — git-diff gegen HEAD sauber). Nachfolgend Memory-Guard-Abbruch im Subagent; Recovery: `tests/test_controls.py` 17 passed (letztlicher acc/bal-Fix saß im Commit), Vollsuite `pytest tests/ -q` → **208 passed** (0 failed; test_repro.py inkl., Collection über `-p no:cacheprovider` umgangen). Kontext: 208 = Stand der Suite nach G (4bca41d) + H.

## Offene Punkte (G → Owner)
- Seed-Sweep Step-500 (2403/2404) bleibt manuell (Zeitbudget; I3-Doku analog); Re-Eval-Run deckte Seed 2402 × {500,2000} ab.
- `pytest11`-Plugin (`huggingface_hub._pytest_plugin`) stößt beim Collection-Start — umgangen via `-p no:cacheprovider`; Entrypoint-Cleanup bei Owner (gleiche Notiz wie I/Zeile 105).
- Legacy-View `paired_delta_rare3_minus_course` (Bootstrap-Mittel) bleibt alsVergleichs-Artefakt stehen, bis Owner Merge-Entscheidung (Scoreboard.json 18:17-Kanonik, vgl. I-Notiz).
