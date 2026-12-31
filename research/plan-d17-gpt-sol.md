# Plan D17 — Reachy Mini × TabPFN (MuJoCo)

**Advent of TabPFN-4 · Tür 17 „Give Tabby Limbs" · Deadline 7.1.2027 23:59 CET (7 Tage)**
**Repo:** `submission/door-17-reachy-tabby/` · **Owner-Style:** Deutsch, knapp, Markdown.
**Basis:** `research/brief-d17-plan.md`, verifizierte Fakten 31.12. (unten §0), zwei Out-of-Band-Fakten aus dem Parallel-Prototyp (§0.3).

---

## 0. Verifizierter Faktenstand (31.12.2026, gemessen — nicht aus Memory)

### 0.1 MuJoCo / reachy-mini (venv: `door-17-reachy-tabby/.venv`, Python 3.12.16)
- ⚠ **Root-`.gitignore` fressbart Assets:** `*.gif`/`*.mp4` (git check-ignore bestätigt, Review-P0) → `reports/reachy_tabby.gif` braucht `!reports/*.gif`-Negation oder `.gitignore`-Fix in `submission/door-17-reachy-tabby/`.
- **Paket B fertig (`14a40ea`, 29 Tests):** `SimEnv` (init 0.3 s, 100 Steps ≈ 2 ms, `(360,480,3)`-Render, Seed-Determinismus); **qpos-Korrektur: Antennen = `qpos[35:37]`, `body_yaw = qpos[0]`**; Antennen-Steuerung `ctrl[7:9] = −target` (Getriebe, ~½-Δ nach 10 Ticks); Head-Pose via `get_mj_present_head_pose()` (nicht `get_current_head_pose()` — stale ohne `run()`); `mj_forward` in `__init__` nötig.
- reachy-mini 1.16.0, tabpfn 10.5.0, mujoco 3.3.0, torch 2.16.0 (MPS ok), numpy, pandas, pyarrow, httpx2, imageio, matplotlib installiert.
- **`MujocoBackend(headless=True)`**: init ~0,3–0,6 s. `scene.xml`: **nu=9, nq=37, timestep 0,002 s, decimation=10** (= 100-Hz-Control-Loop des Daemons). 9 Aktoren: `yaw_body`, `stewart_1..6` (Head/Kopf, `ctrl[:7]`), `right_antenna`, `left_antenna` (`ctrl[7:9]`).
- **`run()` ist ein ENDLOSER Sim-Loop** (`while not should_stop`, Step → `time.sleep(ts − took)`), kein Einzel-Step. **Richtiges Muster:** Backend einmal initten, dann direkt `b.data.ctrl[:7] = ziel; mujoco.mj_step(b.model, b.data)` in der eigenen Schleife. `b.current_head_joint_positions` ist eine **Eigenschaft** (kein Call) — wird nur vom Daemon-Loop gepflegt; für eigene Steps: `b.data.qpos[:7]` (Head-Joints) bzw. `b.get_present_head_joint_positions()`.
- **Headless-Render funktioniert:** `mujoco.Renderer(model, 360, 480)` + Kamera `studio_close` → 26,8 ms/Frame; 36 Frames → GIF via `imageio.mimsave` (1,7 MB, ~2 s Laufzeit). **GIF/Video-Pipeline validiert.**
- Direct-Stepping-Rate: >20 kHz (CPU-MaSchine, irrelevant für 100-Hz-Ziel).

### 0.2 TabPFN
- **Lokales `tabpfn` 10.5 defaultet auf gated Model v3.5 → License-Accept nötig; beide Tokens (T1, T2) = `accepted=false`.** Lokales `.fit()` läuft also nur nach Browser-Accept auf ux.priorlabs.ai → Gate, kein Happy Path.
- **REST-Referenz (Tür 22, bewiesen):** `src/tabpfn4_rest.py` → `TabPfnV4Client.predict(x_train_df, y_train_series, x_test_df)` → Round-Trip **60 Steps: 3,9 s total (fit 0,4 s)**, `probabilities`-Matrix, `classes`, `calls`-Ledger, `wall_s`, `input_hash`. Contract: `/tabpfn/prepare_train_set_upload` → PUT parquet → `/tabpfn/fit` (poll `get_fit_status`) → `/tabpfn/prepare_test_set_upload` → `/tabpfn/predict` (poll `get_predict_result`), `model_path="v4_default"`, `output_type="probas"`. Doku: https://docs.priorlabs.ai/api/rest-quickstart.
- Token: **T1 (`TABPFN_TOKEN` in `~/Documents/hobby/.env`) hat Budget**; T2 (`TABPFN_TOKEN_2`) gelaufen bis 1.1.2027 (429 Monthly limit, Reset). Rate-Limits T1: 60/min, 1.500/h; billed = Zeilen × Spalten.
- `load_token()` im Tür-22-Client: ENV `TABPFN_TOKEN` → `.env`-Kandidaten via `parent.parent.parent.parent` — **gleiche Tiefe nach Kopie nach `door-17-reachy-tabby/src/`** → funktioniert unverändert.

### 0.3 Out-of-Band-Fakten (Parallel-Prototyp, gelaufen)
- Sim-Hänge-Falle: `run()` = Endlos-Loop ( oben gelöst: init einmal + `mj_step`-Schleife).
- REST-Client-Round-Trip mit `class-labels als int argmax-Skala`: 60 Steps, 3,9 s, probas-Matrix zurück. **Token T1.**

---

## 1. Ziel & Idee (Tür 17)

**„Reachy Mini lernt Kopf-Nicken durch TabPFN."** Reachy Mini (Grand-Prize-Roboter) in MuJoCo; eine **Expert-Policy** (parametrisierte `goto_target`-Bewegungen) erzeugt Episoden `(state, action)`; **TabPFN v4 klassifiziert im Regelkreis**, welchen der K Bewegungsmoves (Nicken/Winken/Neigen …) der Roboter als Nächstes ausführt bzw. ob ein State „im Korridor" ist — ein predict-Call pro Control-Segment, Probas als Confidence-Signal, das den Bewegungs-Mixer steuert. Judge-Sicht: „Does it work, and is TabPFN doing real work in the loop" — sichtbar im GIF (Kopf + Antennen bewegen sich, Probas als Overlay-Text).

**Warum Reachy Mini statt Menagerie-Baseline:** Grand Prize = Reachy Mini Wireless; Tür-Text fordert Humanoid/Arme; der Daemon liefert fertige High-Level-API (`goto_target`, `set_target`, Head-Pose, Antennen) → weniger Sim-Zimmertrocken, mehr Show.

**Architektur-Entscheidung (Kurzfassung, Details §2):**
0. **Steuerungsvertrag (Review-P0):** TabPFN liefert `probas [n_test × K]` → **Mixer-Vertrag**: `argmax(probas)` = Move-Klasse; Probas-Max = Confidence; Mixer = „Move-Ziel + Tempo" (minjerk-Rampe). Episode = ein durchlaufender Segmentstrom; Determinismus: Seed → Frame-Index + Ziel-Pose je Frame.
1. **Sim = MuJoCo direkt** (`MujocoBackend(headless=True)` + eigener `mj_step`-Loop @ 100 Hz), **kein Daemon-Client** (`reachy-mini-daemon --sim`) — beide laufen auf demselben Rechner; der direkte Weg ist deterministischer, testbar (Mock-Sim) und rendert offline in dieselbe Pipeline. Daemon nur als Fallback, falls `reachy-mini`-Eigenbau-Details haken (unwahrscheinlich, da bereits verifiziert).
2. **Backend = REST** (`TabPfnV4Client`, Tür 22 vendort), weil lokales tabpfn-10.5 am License-Gate scheitert. **Vendoring nach `door-17-reachy-tabby/src/tabpfn4_rest.py`** (Kopie, keine Pfad-Importe über Submission-Grenzen hinweg — Tür-17-Repo muss standalone klonen/load).
3. **Expert-Policy = parametrisierte `goto_target`-Moves** (minjerk-Interpolation, head-pose + antennas + body_yaw), **nicht** ein gelabeltes Dataset: Labels = Move-Klasse (int argmax-Skala, bewiesen im Prototyp). TabPFN-Klassifikation 5–8 Klassen → Probas → Mixer.
4. **Control-Frequenz:** Expert-Data bei 20 Hz (Segments à 50 ms, wie duckpfn's 50-Hz-Feel), Sim-Render/Playback bei 100 Hz interpoliert. TabPFN-REST-Latenz ~4 s/Sample **nicht im 100-Hz-Loop**: Loop = 1 predict pro *Segment* (**3-s-Fenster, Review-P0-G3: 1500/h-Limit → 1200/h bei 3 s**), nicht pro Frame — ein „real work in the loop" wird sichtbar, die Latenz wird ehrlich gerendert (Overlay zeigt `predict #k, wall_s`).

## 2. Architektur im Detail

### 2.1 Datenfluss (ein Durchlauf)
```
Expert-Policy ──(goto_target-Moves, Seeds)──► Episode-Recorder
   state_t  = [head_pose(4×4→6 feat), antennas(2), body_yaw(1), phase, …]
   action_t = [head joints (7), antennas (2), body_yaw (1)]  + class label
        │  (20 Hz, ~60–200 Steps/Episode, M Episoden)
        ▼
   dataset.parquet  (x_train, y_train, x_test, classes)  ──┐
        │                                                   │
        │   TabPfnV4Client.predict (REST, v4_default) ◄─────┘
        │        probas [n_test × K], classes, wall_s
        ▼
   Probas → Confidence → Bewegungs-Mixer (welcher Move als nächstes)
        │
        ▼
   Playback-Loop (100 Hz): mj_step + ctrl-Ziele + GIF-Overlay (Frame#, Predict#, Probas)
```

### 2.2 State-/Action-Space (fix, Qwen-Tauglichkeit)
- **State (10 feat):** `head_pose` xyz (mm) + rpy (°) = 6, `antennas` r/l (rad) = 2, `body_yaw` (rad) = 1, `phase` (0–1 im Segment) = 1.
- **Action (10 feat):** `head_joints[7]` (rad), `antennas[2]` (rad), `body_yaw` (rad).
- **Label:** Move-Klasse `c ∈ {0..K−1}`, K = 6 (Nick, Nick-flach, Wink, Neigen-l, Neigen-r, Pause) → **int argmax-Skala** (Prototyp-bewiesen), keine Strings.
- **Klassenbalance:** je Klasse ~1 Episode, K=6 → ≤ 600 Steps total; In-Context-Fenster groß genug (TabPFN-4 verträgt bis ~1.1M Zeilen, hier trivial).

### 2.3 Backend-Entscheidung: REST vs. lokal (Tabelle)

| | REST (`TabPfnV4Client`) | lokal (`tabpfn` 10.5) |
|---|---|---|
| Model | v4_default (nicht gated) | v3.5 gated → **License-Gate** |
| Status | **bewiesen: 60 Steps, 3,9 s** | ungetestet (Token accepted=false) |
| Abhängigkeit | httpx2, pyarrow, pandas (alle da) | + torch (da), aber Gate |
| Repro (Judge) | needs `.env`-Token | needs License-Accept im Browser |
| Rate-Limit | 60/min, 1.500/h, billed=Z×S | lokal, free |
| **Entscheidung** | **REST als Primary** | lokal = Stretch (Gate G1) |

**Vendoring-Entscheidung:** `tabpfn4_rest.py` **nach `door-17-reachy-tabby/src/` kopieren** (264 Zeilen, standalone: nur httpx2/pandas; `load_token` findet `<repo>/.env` via `parent.parent.parent.parent` — nach Kopie identische Tiefe). Kein `sys.path.insert` über Submission-Grenzen: Tür-17 muss ohne Tür-22-Repo funktionieren (Judge klont nur `submission/door-17-reachy-tabby/`). tests/test_eval.py-Muster (MockTransport) mitnehmen.

### 2.4 Sim-Setup (reproduzierbar)
- Ein `venv` (bestehend, Python 3.12.16): `reachy-mini==1.16.0`, `mujoco==3.3.0`, `tabpfn==10.5.0`, `torch 2.16.0`, `imageio`, `pandas`, `pyarrow`, `httpx2`. Kein `reachy-mini[mujoco]`-Extras-Problem — MJCF liegt im Paket (`descriptions/reachy_mini/mjcf/scene.xml`, Kamera `studio_close`).
- `MujocoBackend(headless=True, scene="empty")` → init < 1 s. **Kein Daemon-Client** (`ReachyMini()`-SDK-Wrapper) im Happy Path; nur für Expert-Policy-Generierung optional (Daemon `--sim` als Fallback G2).
- Rendering: `mujoco.Renderer(model, H, W)` + `mj_name2id(..., "studio_close")`; GIF via `imageio.mimsave(duration=0.06, loop=0)`; MP4 optional via imageio-ffmpeg.

## 3. Pakete A…N (Qwen-tauglich)

> Jedes Paket: Ziel · Input · Output · Verifikation · Aufwand · Abhängigkeiten. Reihenfolge = Abhängigkeits-Topologie; A–C laufen parallel (Grün), D–J sequenziell auf D, K–N auf J.

| # | Paket | Ziel | Input | Output (Artefakte) | Verifikation | Aufwand | Abh. |
|---|---|---|---|---|---|---|---|
| **A** | Rest-Client vendoren | Standalone-Client in `src/` | `door-22/src/tabpfn4_rest.py` | `src/tabpfn4_rest.py` (Kopie), `tests/test_rest_client.py` | `pytest tests/test_rest_client.py` grün (MockTransport; `.env`-Token-Resolve testet Depth-Fallback) | S (0,5 h) | – |
| **B** | Sim-Wrapper `sim.py` | Deterministischer MuJoCo-Adapter | Facts §0.1 | `src/sim.py`: `SimEnv` (init, `step(ziel_head7, ziel_ant2)` @ mj_step, `observe()→state`, `set_targets`, `render(cam,size)→frame`, `head_pose()`), kein `run()`-Blocker | `pytest tests/test_sim.py`: init<1 s, 100 Steps <0,1 s, state-Shape (10,), Antennen-Ctrl-Vorzeichen (`ctrl[7:9]=−angles`) | M (1,5 h) | – |
| **C** | Expert-Policy `expert.py` | Parametrisierte Moves + Episode-Recorder | §2.2-Spaces, `goto_target`-Moves (minjerk), B | `src/expert.py`: `make_episode(seed, move, steps)→(states, actions, label)`, `EpisodeRecorder` → DataFrame | `pytest tests/test_expert.py`: 6 Klassen je 1 Episode, Balancing, `(state,action,cls)`-Schema, Seed-Determinismus | M (1,5 h) | – |
| **D** | Datensatz `dataset.py` | Parquet-Artefakt + Manifest | C | `src/dataset.py`, `data/expert.parquet`, `data/manifest.json` (rows, classes, hashes, seed) | `pytest tests/test_dataset.py`: Schema-Check, Klassen je ≥1 Episode, `data_hash` reproduzierbar | S (0,5 h) | C |
| **E** | REST-Round-Trip | 1 predict auf Expert-Data | A, D | `src/predict.py`: `run_predict(x,y,x_test)→probas,wall_s,calls`; `reports/predict_probe.json` | **Smoke:** `python src/predict.py --probe` → `wall_s < 10 s`, `probabilities`-Shape `[n_test × K]`, `classes` = int-Skala; Call-Ledger im JSON | S (0,5 h) | A, D |
| **F** | Loop-Runner `loop.py` | predict-pro-Segment + Mixer | B, C, E | `src/loop.py`: `ControlLoop.run(episode)`: Segment→state→REST→probas→Mixer→ctrl-Ziele→100-Hz-Interpolation; `predict_calls`-Counter | `pytest tests/test_loop.py` (MockTransport): 5 Segmente, Mixer wählt Klasse ≥1×, Probas-monoton, Counter plausibel; Live: 1 Episode durch, GIF-Frames entstehen | M (2 h) | D, E |
| **G** | GIF/Video-Renderer | Frame-Capture + Overlay | F, B | `src/render.py`, `reports/reachy_tabby.gif` (+ `reachy_tabby.mp4`), `reports/frames/*.png` | `python src/render.py --demo`: GIF >1 MB, Frame-Zahl ≥50, Overlay-Text (`predict #k`, `wall`, Probas) sichtbar; `duration` plausibel | M (1,5 h) | F |
| **H** | Sim-Expert-Data-Set | ≥20 Episoden, alle Klassen | C, D | `data/expert_full.parquet`, Manifest | `pytest tests/test_dataset_full.py`: 20+ Episoden, je Klasse ≥3, Balance-Faktor ≤2 | S (0,5 h) | C, D |
| **I** | REST-Edge/Robustheit | Latenz-/Fehler-Handling | E | `src/predict.py`-Extensions: Retry/Backoff, Timeout, Fallback (Heuristic), `reports/latency.json` | Test: MockTransport 429/500 → Retry greift; Timeout → Fallback-Move; `wall_s`-Verteilung dokumentiert | S (0,5 h) | E |
| **J** | Testsuite | pytest-Set | A–I | `tests/` (6 Files), `pytest.ini` | `pytest -q` grün, <30 s, kein Netz (MockTransport) | S (1 h) | A–I |
| **K** | README + Claims | Submission-Story | alles | `README.md` (Tür-17-Claims, Run-Anleitung, GIF-Embed, Rest-Kurzfassung, „TabPFN doing real work") | README-Lint: Run-Kommandos existieren, GIF-Pfad gültig, keine Em-Dashes (Repo-Konvention), Claims ≤5 | S (0,5 h) | F, G |
| **L** | Repro-Script | `make run` / `run.sh` | J, K | `scripts/run_all.sh`, `Makefile` | `bash scripts/run_all.sh` auf frischem Clone ohne Handarbeit → Artefakte entstehen | S (0,5 h) | K |
| **M** | Erklär-Text | 150-Wort-Explainer (Judge) | K | `reports/explainer.md` | Claims deckungsgleich README; „show us the thing moving" adressiert | S (0,5 h) | K |
| **N** | Final-Check | Gate-Liste abhaken | L, M | `reports/gate_check.md` (alle Gates §5 tick) | Jede Gate-Zeile mit Beleg (Datei/Output) verlinkt | S (0,5 h) | L, M |

**Aufwands-Summe ≈ 11 h Reine-Bauzeit (Qwen), 7 Kalendertage inkl. Puffer. Kritischer Pfad: C→D→E→F→G→K→L.**

### 3.1 Qwen-Übergaben (pro Paket)
Jeder Qwen-Subagent bekommt: Paket-Zeile + betroffene Facts (§0) + Space-Definition (§2.2) + Abh.-Pakete mit deren Output-Dateien. Jedes Paket bleibt **eigenständig** über seine Output-Verträge — kein Paket kennt internere Details anderer Pakete. `sim.py` (B) ist die einzige „Falle"-Stelle (`run()`-Loop) → Fact §0.1 wörtlich mitgeben.

## 4. Repo-Layout (Ziel, nach Tür-22-Konvention)

```
submission/door-17-reachy-tabby/
├── README.md                 # Claims, Run, GIF, Rest-Kurzfassung
├── Makefile                  # make run → scripts/run_all.sh
├── scripts/run_all.sh        # Repro: dataset→predict→loop→gif→tests
├── src/
│   ├── sim.py                # B: MuJoCo-Adapter (headless, mj_step)
│   ├── expert.py             # C: goto_target-Moves + Recorder
│   ├── dataset.py            # D: parquet + manifest
│   ├── tabpfn4_rest.py       # A: REST-Client (vendored)
│   ├── predict.py            # E/I: Round-Trip + Edge-Handling
│   ├── loop.py               # F: Control-Loop + Mixer
│   └── render.py             # G: Frames + Overlay → GIF/MP4
├── tests/
│   ├── test_sim.py           # B
│   ├── test_expert.py        # C
│   ├── test_dataset.py       # D (+ full, H)
│   ├── test_rest_client.py   # A (MockTransport)
│   ├── test_predict.py       # E/I
│   ├── test_loop.py          # F
│   └── test_render.py        # G (frame-count, overlay)
├── data/
│   ├── expert.parquet        # D
│   ├── expert_full.parquet   # H
│   └── manifest.json         # hashes, rows, classes, seed
├── reports/
│   ├── reachy_tabby.gif      # G (Haupt-Asset)
│   ├── reachy_tabby.mp4      # G (optional)
│   ├── predict_probe.json    # E (wall_s, calls, classes)
│   ├── latency.json          # I
│   ├── explainer.md          # M
│   └── gate_check.md         # N
└── .env                      # gitignore — TABPFN_TOKEN (Root-`.env`-Fallback greift)
```

`.venv` bleibt außen (Root-Konvention: `.venv` auf `submission/`-Ebene oder Repo-Root, gitignored). Root-`.env` (`~/Documents/hobby/.env`) via `load_token`-Fallback.

## 5. Risiko- & Gate-Liste

| Gate | Risiko | Schwelle | Fallback | Wer |
|---|---|---|---|---|
| **G1 License-Accept** | lokales tabpfn 10.5 (v3.5) braucht Browser-Accept; T1/T2 `accepted=false` | Owner akzeptiert License auf ux.priorlabs.ai **oder** REST reicht | **REST primary** (bereits bewiesen) — Gate wird optional | Owner |
| **G2 Daemon-Fallback** | `MujocoBackend`-Eigenbau hakt an Detail (z. B. `HeadKinematics`) | `pytest test_sim.py` grün | `reachy-mini-daemon --sim --headless` + `ReachyMini()`-SDK | Qwen |
| **G3 Rate-Limit T1** | 60/min, 1.500/h; billed = Z×S (Review-P0: „1 s Fenster" = 3600 Calls/h → **rechnerisch über Limit**; Fit/Upload haben eigene Limits: fit 60/min+1000/h, upload 120/min+3000/h) | Segment-Fenster **2 s** (→ 1800/h < 1500? nein: 2 s = 1800/h → **3 s Fenster = 1200/h safe**); Fit/Upload nur pro Episode (Batch) | T2 ab 1.1.2027 (Reset, monatlich) | Qwen |
| **G4 Render-Framerate** | 26,8 ms/Frame (360×480) → 100 Hz-Playback = Echtzeit knapp | Frames ≥50 bei ≤512×384 | Render-Downscale 320×240 oder Preview bei 50 Hz; MP4 via imageio-ffmpeg | Qwen |
| **G5 T1-Budget** | Restkontingent ungewiss | `get_settings` + Probe | Segment-Fenster größer; T2 ab 1.1.2027 (Reset) | Owner/Qwen |
| **G6 Deadline** | 7 Tage, kritischer Pfad 6 Pakete | C→G bis 5.1. | GIF früh (G mit Frame-Count-Smoke am Tag 3), Rest nach | gpt-sol |
| **G7 Repro/Judge** | `.env`-Token im Clone | README erklärt `.env`-Anlage; Run-Skript bricht sauber | REST optional → Heuristic-Fallback (I) zeigt „works offline" | Qwen |

**Steakholder-Gate:** G1 (Owner, Tag 1) · G3 (Dynamik, Tag 2) · G6 (Check, Tag 5).

## 6. Zeitplan (7.1.2027 = Deadline, Start 31.12.2026)

| Tag | Datum | Pakete | Meilenstein |
|---|---|---|---|
| 1 | Do 31.12. | A, B, C (+G1-Check Owner) | Client vendort, Sim-Wrapper grün, Expert-Recoder; **erster GIF-Fragebogen: geht `mj_step`?** |
| 2 | Fr 1.1. | D, H, E | Dataset + REST-Probe (`wall_s` first light); T2 wird freigeschaltet |
| 3 | Sa 2.1. | F, I | Loop läuft (MockTransport-Test grün); Edge-Rettung |
| 4 | So 3.1. | G | **Erstes echtes GIF** (Head bewegt sich, Probas-Overlay) — Zwischen-Foto |
| 5 | Mo 4.1. | J, K | Testsuite grün, README |
| 6 | Di 5.1. | L, M | Repro-Skript, Explainer |
| 7 | Mi 6.1. | N + Puffer | Gate-Check, Polish, Einreichung |
| **7.1. 23:59** | | | **Deadline** |

**Puffer:** Tag 7 halb leer; G1/G3 sind die einzigen Owner-Abhängigkeiten.

## 7. Offene Entscheidungen (Owner)

1. **G1 — License-Accept:** Owner öffnet ux.priorlabs.ai → Licenses tab → Accept (macht lokales tabpfn optional).*Nötig?* Nur wenn REST-Limit/Timeout beimjudge-Test durchrutscht — sonst egal. **Entscheidung: später, G1 bleibt optional.**
2. **T1-Budget-Reserve:** Sollen 20 % für Spät-Checks reserviert werden? (Segment-Fenster 2 s statt 1 s deckt das.) *Empfehlung: ja.*
3. **GIF-Untertitel/Overlay-Sprache:** Deutsch (Repo-Konvention) vs. Englisch (Judge). *Empfehlung: Deutsch, wie Tür-22.*
4. **MP4 vs. GIF-only:** GIF = Judge-Magnet („show us the thing moving"), MP4 = Pflicht? *Empfehlung: GIF primary, MP4 bonus wenn imageio-ffmpeg da.*
5. **Klassen-K=6 vs. K=8:** mehr Moves = mehr „real work", mehr Daten. *Empfehlung: K=6 (Prototyp-bewiesen), K=8 als Stretch.*
6. **`.venv`-Standort:** bleibt in `door-17-reachy-tabby/.venv` (bestehend) — Root-Konvention der Samples? *Bestehender Stand gewinnt.*

## 8. Erste drei Schritte

1. **A + B spawnen (parallel, Qwen):** `tabpfn4_rest.py` vendoren (`src/tabpfn4_rest.py`, tests) + `sim.py`-Wrapper mit Fact §0.1 (`run()`-Falle wörtlich). *Verifikation: `pytest tests/test_rest_client.py tests/test_sim.py`.*
2. **C + D spawnen (Qwen, nach B):** `expert.py` (goto_target-Moves, Recorder) + `dataset.py` (parquet, Manifest). *Verifikation: `data/expert.parquet` existiert, Schema-Check grün.*
3. **E-Smoke (Qwen, nach D):** `predict.py --probe` gegen T1 → `reports/predict_probe.json` mit `wall_s`, `classes`, Call-Ledger. *Erster echter TabPFN-Round-Trip auf Reachy-Data — Gate G3/G5-Budget-Check mit `get_settings`.*

---

### Quellen (Recherche, zitiert)
- REST-Contract: https://docs.priorlabs.ai/api/rest-quickstart · https://docs.priorlabs.ai/api-reference/prediction/predict-tabpfn-json-api.md
- Tür-22-Client (bewiesen): `submission/door-22-roman-rare-prior/src/tabpfn4_rest.py` (264 Zeilen; MockTransport-Tests)
- reachy-mini API: https://huggingface.co/docs/reachy_mini/API/reachymini (`goto_target`, `set_target`, Antennen/body_yaw) · https://huggingface.co/docs/reachy_mini/SDK/python-sdk
- MuJoCo-Facts: gemessen am venv (§0.1): `scene.xml` nu=9/nq=37/timestep 0,002/decimation 10; `studio_close`-Kamera; `MujocoBackend.run()` = Endlos-Loop.
- Brainstorm: `research/ideen-brainstorm-alt-v1.md` (Idee 17.1).
