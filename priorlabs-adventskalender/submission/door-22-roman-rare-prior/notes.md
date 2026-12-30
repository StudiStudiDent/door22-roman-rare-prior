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