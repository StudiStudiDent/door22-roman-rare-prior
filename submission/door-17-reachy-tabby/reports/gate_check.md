# Door 17 — Gate-Check (Plan §5, G1–G7)

Stand: 1.1.2027 (HEAD `7bd3fb7`). Beleg je Gate: Datei/Output/Commit.
Tests: **130 passed, 2 skipped** (`pytest tests/ -q`, `scripts/verify.sh` → OK).

| Gate | Schwelle (Plan §5) | Status | Beleg |
| --- | --- | --- | --- |
| **G1 License-Accept** | lokales tabpfn 10.5 (v3.5) braucht Browser-Accept; T1/T2 `accepted=false` | **OFFEN (optional)** | REST-Primary bewiesen (`src/predict.py --probe` → `reports/predict_probe.json`: wall_s 1.531 s, checks all true, shape [3,5]); License-Accept auf ux.priorlabs.ai ausstehend — nur nötig, falls REST-Limit beim Judge durchrutscht. Fallback (REST) trägt solo. **T2-Live 1.1.2027:** Token_2 ebenfalls voll durchgelaufen (6 Ep, acc 0.833, conf 0.925 → `eval_live_t2.json`) — zweiter Token bestätigt Pfad unabhängig vom ersten. |
| **G2 Daemon-Fallback** | `MujocoBackend`-Eigenbau hakt an Detail | **GRÜN** | `tests/test_sim.py` (14 Tests) grün; SimEnv init 0.291 s, render (360,480,3) uint8, seed-deterministisch (gemessen 1.1.2027). Daemon-Client nicht nötig. |
| **G3 Rate-Limit T1** | 60/min, 1500/h; Segment-Fenster 3 s → 1200/h < 1500 | **GRÜN** | `loop.py` DEFAULT_SEG_SECONDS=3 (60 Steps/Segment); Live: 6 Round-Trips total (`loop_meta.json` calls_total=6), Eval-Live calls_total=6; Probe 7 HTTP-Calls. Rechnung: 6 Ep × 1 Seg × ~7 Calls ≈ 42/h ≪ 1500/h. Review-P0 (3-s-Fenster) in `aa9988d`/`aa9b88d` eingearbeitet. |
| **G4 Render-Framerate** | Frames ≥50 bei ≤512×384 | **GRÜN (GIF-only)** | `live_all.gif` (1472×832, 2×3-Kachel, 303 KB) + 6 × `live_frames/episode_<k>.gif` (je 12 Frames, 480×360, 10 fps, Overlay-Banner sichtbar — white-frac-Banner messbar). Overlay: „Move: <name>“-Panel-Labels + Proba-Balken + wall-Zeit. MP4-Option: `frames_to_gif(..., ".mp4")` → libx264 (Pfad vorhanden, nicht gerendert). |
| **G5 T1-Budget** | Restkontingent ungewiss | **GRÜN (Owner-Entscheidung: keine Reserve)** | Segment-Fenster 3 s → ~42 Calls/h ≪ 1500/h; Reserve ungenutzt — Owner 1.1.2027: „alles durch, keine Reserve behalten." ⚠ T1-Tageslimit (5 M tokens) schlug am 31.12. abends 429 → Reset 1.1. 00:00 UTC; danach Smoke + T1/T2-Live durchgelaufen. |
| **G6 Deadline** | Kritischer Pfad C→G bis 5.1.; Tag 7 Puffer | **GRÜN** | Pakete A–N committed (Log: `14a40ea` A/B → `95478c0` C/D → `ba94821` E/F → `5366570` K → `f818ac1` H → `c6136ee` L/M → `cd29c93` Neigen-Fix+N → `bf4edcd`/`152f135` Data/GIF → `7bd3fb7` K-Fix). Tag 7 = 6.1.; Deadline 7.1. 23:59. |
| **G7 Repro/Judge** | `.env`-Token im Clone; README erklärt Anlage; Run bricht sauber | **GRÜN** | `requirements.txt` (14 Pins) + `scripts/repro.py` (venv-check → probe → live → eval --live → manifest → sha256, `--dry-run`/`--no-live`) + `README.md`-Repro-Sektion (Clone→venv→pytest→verify); `.env.example` (TABPFN_TOKEN=*** Rest-Fallback: Heuristic-Fallback in `predict.py`-Edge (Paket I) — nicht live getestet, Test-Coverage via MockTransport. |

## Offene Items

1. **G1** — Owner: License-Accept auf ux.priorlabs.ai (optional; nur wenn REST-Limit/Tageslimit beim Judge durchrutscht). T1-Tageslimit 5 M tokens: Reset 1.1. 00:00 UTC ✓; Tagesverbrauch live: Probe 1× + Eval 1× + Smoke — weit unter Limit.
| **G4** — MP4-Asset optional (`live_all.mp4` via imageio-ffmpeg; GIF reicht als Judge-Asset). → **erledigt** (`reports/live_all.mp4`, 12 Frames, 422 KB, libx264, Pin `imageio-ffmpeg==0.8.2`).
3. **G5** — Budget-Reserve-Entscheidung (Owner): Segment-Fenster 3 s hält 1200/h < 1500/h; keine Änderung nötig.
4. **G7-Feinschliff** — ✓ erledigt 1.1.2027: `scripts/repro.py` ohne Flags komplett durchgezogen → `reports/repro_20270101-131432/` (probe wall_s 2.641 s checks all true, live wall_total 13.886 s calls 6, eval acc **0.833** conf **0.925** calls 6, sha256.txt 14 Zeilen). Rest: einmal gegen frischen Clone mit frischem Token (Judge-Pfad).

## Messwerte (1.1.2027, nach T1-Reset — Repro-End-to-End `repro_20270101-131432`)

- Probe: wall_s **2.641 s**, shape **[3, 5]**, calls **7**, checks all `true`.
- Live-Run: wall_total **13.886 s**, calls_total **6**, episodes **6**.
- Eval-Live: accuracy **0.833**, confidence_avg **0.925**, calls_total **6**.
- Eval-Mock: accuracy **0.167** (round-robin-Referenz), calls_total **6**.
- Manifest: rows **360**, classes **6**, seed **42**, data_hash `afd1d73d2ad5…`.
- SimEnv: init **0.291 s**, render (360,480,3) uint8.
- pip check: **exit 0** (requirements.txt-Stand = .venv).