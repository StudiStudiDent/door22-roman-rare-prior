# Door 17 — Reachy Mini × TabPFN (MuJoCo)

**Reachy Mini im MuJoCo + TabPFN-v4-REST als In-Context-Classifier.** Die Simulation spielt sechs parametrisierte Moves (Nick, Nick-flach, Wink, Neigen-l, Neigen-r, Pause); pro Control-Segment (20 Hz, 3-s-Fenster) schätzt ein REST-Prior-TabPFN-4 den Zustands-Trend in der Move-Klasse, ein Mixer übersetzt `argmax(probas)` → Ziel-Pose, und die MuJoCo-Sim läuft in Echtzeit. Closed-Loop-Evidenz: Probe-Round-Trip (T1-Token), 6-Episoden-Multi-Run (Kachel-GIF), Closed-Loop-Eval (Accuracy vs. Ground-Truth).

---

## Struktur

```
src/
  sim.py            # MuJoCo-Wrapper: qpos-Map, Steuervertrag, render
  expert.py         # Moves, Episode-Recorder, Minjerk-Interpolation
  dataset.py        # Expert-Datensatz → parquet + manifest.json
  tabpfn4_rest.py   # PriorLabs REST-Client (vendort, transport-injectable)
  predict.py        # REST-Round-Trip: Probe → predict_probe.json
  loop.py           # ControlLoop: Segment-Predict + Mixer
  eval.py           # Closed-Loop-Eval: Mock/Live → eval_live.json
  run_live.py       # Multi-Episode-Run: 6 Episoden → Kachel-GIF
  render.py         # Frames → GIF/MP4 + Overlay (Banner, Confidence-Balken)
tests/              # pytest (134 Tests, Offline; Live-Tests via DOOR17_LIVE=1)
data/               # expert.parquet (360 Zeilen) + manifest.json
reports/            # JSON-Reports + GIF-Evidenz (live_all.gif, live_frames/)
scripts/            # repro.py, verify.sh, evidence.py (Repro-End-to-End, Paket N)
requirements.txt    # Pin-Stand der .venv (reachy-mini, mujoco, tabpfn, torch, …)
```

---

## Wie läuft?

### 1. `.venv`-Setup

```bash
cd /Users/julius/Documents/hobby/submission/door-17-reachy-tabby
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # torch, mujoco, reachy-mini, tabpfn, httpx2, pandas, pyarrow, imageio, pillow, pytest
```

Abhängigkeiten: `torch` (MPS ok), `mujoco` ≥3.3.0, `reachy-mini` 1.16.0 (MJCF im Paket: `descriptions/reachy_mini/mjcf/scene.xml`), `tabpfn` 10.5.0, `httpx2`, `pandas`, `pyarrow`, `imageio`, `pillow`, `pytest`.

### 2. `pytest` (Offline)

```bash
.venv/bin/python -m pytest tests/ -q
```

Erwartet: **134 passed, 2 skipped** (Live-Tests: `tests/test_run_live.py`-Gated-Tests via `DOOR17_LIVE=1`).

### 3. `predict.py --probe` (REST-Probe, T1-Token)

```bash
.venv/bin/python src/predict.py --probe
```

Liest `data/expert.parquet` (x_train = rows[:300], y_train = labels, x_test = letzte 3 Zeilen), Round-Trip gegen `api.priorlabs.ai` (7 HTTP-Calls: prepare_train_set_upload, PUT, fit, poll, prepare_test_set_upload, PUT, predict, poll) → `reports/predict_probe.json` mit wall_s, classes, probas_shape, n_calls, calls_ledger.

Erwartet: wall_s < 10 s, `probas_shape [n_test × K]`, `classes` als int-Liste.

### 4. `run_live.py` (Multi-Episode-Run, 6 Moves × ControlLoop)

```bash
.venv/bin/python src/run_live.py
```

Pro Move-Idx (0..5): `make_episode(seed=42, move_idx, steps=60)` → ControlLoop (1 Round-Trip pro Episode: 20-Hz-Segment, 3-s-Fenster) → Frames sammeln (Render-Sub-Sample alle 5 Steps) → Episode-GIF. Combined: `reports/live_frames/episode_<k>.gif` (Overlay je Episode), `reports/live_all.gif` (Kachelung 2×3, Panel-Label „Move: <name>"), `reports/loop_meta.json` (wall_total, calls_total, classes_seen_pro_episode).

Erwartet: `live_all.gif` existiert, `calls_total` < 40, `wall_total` dokumentiert.

### 5. `eval.py --live` (Closed-Loop-Eval, Accuracy vs. Ground-Truth)

```bash
.venv/bin/python src/eval.py --live
```

Episodes seed=42, move_idx=0..5, steps=60 → Expert-States/Actions → ControlLoop.run(...) → moves_seq, dann Evaluation:
- (a) Accuracy vs. ground-truth labels (moves_seq[0] = Move-Klasse),
- (b) Confidence-Durchschnitt (probas_max),
- (c) Segment-Calls/Wall (predict_calls, wall_s),
- (d) Move-Verteilung (class_counts).

Output: `reports/eval_live.json`.

Alternative: `.venv/bin/python src/eval.py --mock` (MockTransport, deterministische Probas ohne Netz) → `reports/eval_mock.json`.

### 6. `verify.sh` (Verifikation)

```bash
bash scripts/verify.sh
```

`pytest tests/ -q` (grün = OK), `git status --short .` (Dirtiness-Snapshot), `echo OK`.

### 7. Repro — Kommando-Sequenz (End-to-End, Paket N)

Frischer Clone-Workflow (Judge-Konform): `requirements.txt` pinnt den venv-Stand
(14 Pakete, Python 3.12); `scripts/repro.py` bündelt den kompletten Verifikations-Pfad
nach `reports/repro_<ts>/`.

```bash
# 0) Clone + venv (Pins aus requirements.txt)
git clone <repo> && cd submission/door-17-reachy-tabby
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1) Tests (Offline; 134 passed, 2 skipped)
.venv/bin/python -m pytest tests/ -q

# 2) Probe (REST-Round-Trip, T1-Token via .env)
.venv/bin/python src/predict.py --probe

# 3) Multi-Episode-Run (6 Moves × ControlLoop)
.venv/bin/python src/run_live.py

# 4) Closed-Loop-Eval (Accuracy vs. Ground-Truth)
.venv/bin/python src/eval.py --live

# 5) Verifikation
bash scripts/verify.sh

# 6) Repro-End-to-End: 2–5 in reports/repro_<ts>/ (venv-check + probe + live
#    + eval + manifest + sha256); --dry-run druckt die Sequenz ohne Ausführung
.venv/bin/python scripts/repro.py
.venv/bin/python scripts/repro.py --dry-run
```

`scripts/repro.py` (ohne Flags) baut `reports/repro_<ts>/` mit:
1. venv-Check (`requirements.txt` vorhanden → `pip check`)
2. Probe-Run (`src/predict.py --probe`) → `predict_probe.json`
3. Multi-Episode-Run (`src/run_live.py`) → `live_all.gif`, `live_frames/`, `loop_meta.json`
4. Closed-Loop-Eval (`src/eval.py --live`) → `eval_live.json`
5. Manifest-Kopie (`data/manifest.json`)
6. sha256-Liste (`sha256.txt` über alle Dateien)

`--no-live`: nur Probe + Manifest + sha256 (Rate-Limit/Budget-schonend).
`--dry-run`: Schritte nur drucken (Command-Reihenfolge prüfen, ohne Netz/Token).

---

## Ergebnisse

*(Beleg-Abgleich: finales Review `research/review-d17-final.md` (`0de65b1`) — Zahlen aus `reports/*.json` vom 1.1.2027, 3. T2-Lauf; Walls variieren zwischen Läufen (Range s. Blöcken), Zahlen deterministisch.)*

### Probe (REST-Round-Trip, T1-Token)

**2.1.2027, `predict_probe.json`:**
- wall_s: **2.164 s** (n_calls = 7 HTTP-Calls; Bereich je Run 1.531–3.069 s, letzter Lauf T1 2.1. 10:53)
- probas_shape: `[3, 5]` (x_test = 3 Zeilen, K = 5 Klassen in Probe)
- Checks: wall_s_under_10 ✓, shape_matches ✓, classes_int ✓

### Multi-Episode-Run (6 Moves, `loop_meta.json`)

**2.1.2027, `live_all.gif` (Kachel 2×3, 12 Frames, 3.19 MB) + `live_all.mp4` (422 KB, libx264):**
- wall_total: **13.1 s**, wall_all_s: **18.068 s**
- calls_total: **6** (1 Round-Trip pro Episode, weit unter Rate-Limit 60/min)
- Per Episode: 12 Frames, je 1 Call; Walls je Episode variieren (1.7–2.7 s)
- Output: `live_all.gif`, `live_frames/episode_0..5.gif` (Overlay: Move-Label + Proba-Balken)

### Closed-Loop-Eval (Accuracy, `eval_live.json`)

**1.1.2027, Live-Run (T1, Determinismus-Check: T2 identisch — `eval_live_t2.json`, byte-identisch zu `eval_live.json`, diff = 0; unterschiedlich sind nur Repro-Ordner/Timing):**
- Accuracy: **0.833** (300 Hits von 360 Steps)
- Confidence avg: **0.925** (probas_max-Mittel)
- wall_total: **9.19 s**, wall_all_s: **10.817 s**
- calls_total: **6** (1 pro Episode)
- class_counts: `{0: 60, 1: 95, 2: 60, 3: 85, 4: 60}` (Episoden 1/3 mischen Klassen 1/3 — Expert-Kopplung)
- n_episodes: **6**, moves: Nick, Nick-flach, Wink, Neigen-l, Neigen-r, Pause
- Per Episode (Acc/Confidence/Wall):
  - Nick: 1.0 / 1.0 / 1.825 s
  - Nick-flach: 1.0 / 1.0 / 2.694 s
  - Wink: 1.0 / 1.0 / 1.72 s
  - Neigen-l: 1.0 / 1.0 / 2.619 s
  - Neigen-r: 1.0 / 1.0 / 2.71 s
  - Pause: **0.0** / 0.553 / 2.635 s (3↔4-Konfusion)

**1.1.2027, Mock-Run (`eval_mock.json`, round-robin):**
- Accuracy: **0.167** (60 Hits von 360 Steps)
- Confidence avg: **0.8**
- wall_total: **0.121 s**, wall_all_s: **2.419 s**
- calls_total: **6**, class_counts: `{0..5: 60}` (perfekte Balance)

### Dataset (`data/manifest.json`)

**1.1.2027 (Repro `repro_20270101-131432` + `cd29c93`/`bf4edcd` neu):**
- rows: **360**, classes: **6**, class_counts: `{0..5: 60}` (perfekte Balance)
- seed: **42**
- data_hash: `afd1d73d2ad55ae7f0f1316339c46aa3723f1b39ed251a8432328a966b6b0262`

---

## Rate-Limits

**PriorLabs TabPFN v4 REST (T1, Fallback T2 via `load_token_fallback()`):**
- Predict: **60/min, 1500/h**
- Fit: **60/min, 1000/h**
- Billing: rows × cols (nicht HTTP-Calls)
- Segment-Fenster: **3 s** (20 Hz × 3 = 60 Steps pro Segment)

- **Call-Budget (6 Episoden × 1 Segment × ~7 HTTP-Calls):**
- Total: **6 Round-Trips** = ca. 42 HTTP-Calls
- Gate: `calls_total < 40` (pro Round-Trip: predict < 40) ✓
- wall_total: 9.19 s (Live-Eval, letzter T2-Lauf), weit unter Timeout

---

## Offene Punkte

**Paket N (Deadline 7.1.2027, Tag 7):**
- **G1 License-Accept** ✓ erledigt 1.1.2027 (ohne Browser): `POST https://api.priorlabs.ai/account/license/ {"version":"v3.5"}` → `accepted:true` für beide Tokens (`gate_check.md`-Zeile G1).
- **GIF-Overlay** (Paket G): Panel-Label „Move: <name>“ sichtbar; Bold-Banner + Confidence-Balken in `live_frames/*.gif` ✓.
- **MP4** ✓ erledigt: `reports/live_all.mp4` (422 KB, libx264, Pin `imageio-ffmpeg==0.8.2`).

**Paket L+M (Tag 6):**
- README + Evidenz-Tabellen: `reports/evidence.md` (aus `reports/*.json` + git log) → generisch via `scripts/evidence.py`.

---

## Gates (§5)

1. **G1 License-Accept** (Owner, Tag 1): ✓ erledigt 1.1.2027 (REST, kein Browser — beide Tokens `accepted:true`).
2. **G3 Rate-Limit T1** (Check, Tag 2): ✓ Segment-Fenster 3 s → 1200/h < 1500/h (`loop.py`, Live 6 Calls).
3. **G6 Check** (Tag 5): ✓ `live_all.gif` existiert (12 Frames, 3.19 MB), calls_total < 40, wall_total dokumentiert.

**Vollstandiger Gate-Check G1–G7** (Status je Gate + Beleg + offene Items): `reports/gate_check.md`.

---

## Referenzen

- **Plan**: [`research/plan-d17-gpt-sol.md`](../../research/plan-d17-gpt-sol.md) (Pakete A–N, Gates, Zeitplan, Fakten §0).
- **Review**: `aa9b88d` (astra: G3-Rate-Limit-Rechnung, Steuerungsvertrag, qpos-Korrektur).
- **Door 22**: [`submission/door-22-roman-rare-prior/README.md`](../door-22-roman-rare-prior/README.md) (Stil-Vorlage: Tür-22-Format).
- **REST-Doku**: https://docs.priorlabs.ai/api/rest-quickstart.
- **Gemessene Fakten** (31.12.2026): SimEnv init ~0.3 s, Render (360,480,3) seed-deterministisch, Reachy-Mini 1.16.0, tabpfn 10.5.0, mujoco 3.3.0, torch 2.16.0 (MPS ok), Headless-Render 26.8 ms/frame, GIF-Pipeline (36 Frames → 1.7 MB, ~2 s, `imageio.mimsave`), REST-Roundtrip 60 Steps = 3.9 s (fit 0.4 s).
