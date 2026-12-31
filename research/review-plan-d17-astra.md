# Review: Plan D17 „Reachy Mini × TabPFN" (gpt-sol) — Astra

**Stand:** 31.12.2026 · Review zu `research/plan-d17-gpt-sol.md` (commit `97c3502`, 202 Zeilen).
**Methode:** Fakten-Stichproben aus dem venv (`submission/door-17-reachy-tabby/.venv`), Tür-22-Client-Quellcode, Prior-Labs-Doku (rate-limits, metering) + Sim-Smoke (`MujocoBackend(headless=True)` init, `mj_step`, Render, `get_settings` live).

**Vergleich §0 ↔ gemessen:** nu=9 (`yaw_body`, `stewart_1..6`, `right_antenna`, `left_antenna`), nq=37, timestep=0,002, decimation=10, `ctrl[7:9] = −antenna`, `qpos[:7]`=Head, `run()`=Endlos-Loop, `current_head_joint_positions` erst nach Daemon-Loop gesetzt, Init 0,297 s, Render 26,9 ms/Frame (360×480, `studio_close` existiert), REST-Contract (`v4_default`, Parquet, Polling, `load_token`-Tiefe 4), Rate-Limits 60/min + 1500/h — **alles bestätigt**. Gesamturteil: Plan konsistent mit den Fakten; die Probleme sitzen in der Loop-Raten-Logik (G3), der Episode-Semantik (§1) und Repo-/Repro-Dingen.

## Befund

### Positiv (verifiziert)
- §0 ist ehrlich gemessen; Ausreißer nur Kosmetik (Punkt-Komma-Dekimal, 17 Em-Dashes vs. Repo-Konvention „keine").
- Vendoring-Argument trägt: `load_token` findet nach Kopie `<repo>/.env` (Tiefe 4 = Repo-Root) ✓; `.env` + beide Tokens vorhanden; `src/tabpfn4_rest.py` (264 Zeilen) liegt in Tür-17 bereits als Kopie vor.
- Paketschnitt A–N überwiegend sauber: Verträge eigenständig (Parquet-Schema, JSON-Felder, GIF-Pfade), kritischer Pfad C→D→E→F→G→K→L plausibel, A–C parallel spawnbar.
- Gate-Qualität: G1/G3/G6 mit Owner/Zuweisung; T2-Reset 1.1.2027 als Fallback richtig eingeplant.
- Sim-Smoke grün: Init 0,297 s, `ctrl[:7]`=Head/`ctrl[7:]`=−Antennen, `get_present_*` gibt (7,)/(2,) zurück, Property `current_head_joint_positions` = None vor Daemon-Loop (Plan-Falle bestätigt).

### Probleme (Kern)
1. **G3 ist rechnerisch falsch.** „1 s Fenster" + „20-Hz-Segmente" ⇒ 1 Call/s = 3 600/h vs. Limit 1 500/h — G3 zitiert selbst „~1.200/h **enger als Limit!**" und meint damit ≈1 Call/3 s. Die 2–3-s-Fenster-Lösung im Fallback ist richtig; das Eingangs-Segment-Fenster (1 s) und „20-Hz-Segmente" in §1.4/§2.1 sind es nicht. Zusätzlich haben `fit` (60/min, **1000/h**) und Upload-Vorbereitung (120/min, 3000/h) **eigene** Limit-Größen (Prior-Labs-Doku, verifiziert) — pro Call-Pipeline 1 Fit + 2 Vorbereitungen + 1 Predict, nicht nur „1 Call".
2. **Klassifikation vs. „lernt Kopfnicken" (§1):** TabPFN klassifiziert Move-Klassen aus einem `(state, action)`-Fenster — es *mixt* Moves, es *lernt* das Nicken nicht. Der Plan nennt den Mixer, aber nie den Steuerungs-Vertrag (welches Signal → welches ctrl-Ziel, inkl. „Pause"-Klasse); ohne den ist „TabPFN doing real work" nur Overlay-Text.
3. **Haupt-Asset wird von `.gitignore` gefressen:** Root-`.gitignore` enthält `*.gif` und `*.mp4` (`git check-ignore` bestätigt) — `reports/reachy_tabby.gif/mp4` (Paket G, Judge-Haupt-Asset) landet nie im Repo. Fix: Negation (`!…reports/*.gif`) oder `reports/frames/*.png` als Primär-Asset (PNG nicht ignoriert, s. Tür-22 `prior_pair.png`).
4. **Repro/Judge (G7):** `.env` gitignored, Root-Fallback nur lokal gültig; Tür-22 hat `.env.example` + README-Anleitung — D17 braucht beides (Paket L/K). „Frisher Clone ohne Handarbeit" (L) ist ohne `.env.example` + Fallback-Doku formal nicht erfüllbar.
5. **Sim-Frequenz-Kosmetik:** decimation=10 × ts=0,002 ⇒ Sim-Loop **500 Hz**, Control-Tick **50 Hz** (Backend-Kommentar: „-> 50hz control loop"); Plan sagt mehrfach „100 Hz". Für die Architektur egal (Expert bei 20 Hz), aber §0.1/§1.4/G4-Zahlen sollten koherent sein.
6. **G4-Prämisse fragil:** „100 Hz-Playback = Echtzeit knapp" — bei GIF ~12–25 fps (Duration 0,06 ⇒ 16,7 fps) ist Render-Zeit irrelevant; erst MP4/Echtzeit-Vorschau hätte das Problem.

### Lücken
- **Episode-Definition:** `make_episode(seed, move, steps)` ohne Länge/Split/„Pause"-Semantik; Label = Konstante je Episode ⇒ ein Klassifikator aus Segment-States ohne Action-Varianz. Kein Holdout-Vertrag für E (train vs. test-Row-Split existiert nur implizit).
- **Determinismus:** Seed nur in C/Manifest; Render-/GIF-Reihenfolge und Frame-Numbering↔Predict-Index-Zuordnung (welcher Frame = Segment k, Latenz-Stempel) fehlen als Verträge.
- **Antennen-Ctrl-Vorzeichen:** in B verifiziert ✓, aber nur in der Verifikationszeile — explizit in §0.1/§2.2 aufnehmen (Qwen-Falle, wie die `run()`-Falle).
- **T2 ab 1.1.:** im Zeitplan nur „wird freigeschaltet"; kein Wechsel-Vertrag (welcher Codepfad nutzt T2, Fallback-Kette T1→T2→Heuristic).
- **`goto_target`-Mechanik:** existiert (Backend `async goto_target`, minjerk default ✓) — aber C erzeugt `(state, action, label)`-Zeilen; wer interpoliert, wenn nicht der Daemon? (minjerk im Recorder nachbilden oder Backend-`set_target` + eigene Schleife — entscheiden.)
- **Kleinere:** „26,8 ms" (gemessen 26,9); `MujocoBackend`-Importpfad in §0.1/§3.1 benennen (`from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend`, Szene `descriptions/reachy_mini/mjcf/scene.xml` ✓ im Plan korrekt); „Steakholder" (§5) → Stakeholder.

## Priorisierte Korrekturen

| P | Korrektur | Wo | Empfehlung (1 Satz) |
|---|---|---|---|
| **P0** | G3-Ratenmathematik: Segment-Fenster auf **2–3 s** festlegen (≈1 200–1 800/h < 1 500/h) und Fit/Upload-Limits mitzählen | §1.4, §2.1, G3 | Fenster = 2 s (30/min) setzen und den `predict_calls`-Ledger gegen Fit/Upload-Limits (60/min, 1000/h bzw. 120/min, 3000/h) gegenprüfen. |
| **P0** | `.gitignore`-Fix für GIF/MP4 (Negation oder `reports/frames/*.png` als Primär-Asset) | Root-`.gitignore`, Pakete G/L/K | vor Paket-Spawn klären, sonst verschwindet das Judge-Haupt-Asset beim Commit. |
| **P0** | Steuerungs-Vertrag TabPFN→Mixer definieren (Argmax/Probas→Ziel, „Pause"-Handling) + Episode-Definition (Länge, Split, Holdout) | §1, §2.2, Pakete C/E/F | ein Absatz „Mixer-Vertrag" vor C spawnen, damit C/E/F denselben Contract bekommen. |
| **P1** | `.env.example` + README-Anleitung + Fallback-Doku (T1→T2→Heuristic) | Pakete K/L, G7 | Tür-22-Muster (`.env.example`, README) 1:1 übernehmen; Judge-Clone ohne Handarbeit lauffähig machen. |
| **P1** | Episode-/Render-Determinismus festzurren (Seed-Kette bis Frames, Frame-Numbering-Vertrag Overlay) | Pakete C/G | Seed aus Manifest bis in den Frame-Index durchreichen, damit „gleiches GIF" reproduzierbar ist. |
| **P1** | Sim-Frequenz-Angleichung (500-Hz-Loop/50-Hz-Control/20-Hz-Expert) in §0.1/§1.4/G4 + `MujocoBackend`-Importpfad + Antennen-Vorzeichen in §2.2 | §0, §2, G4 | Zahlen einmal durchrechnen und die drei Qwen-Fallen (Import, Vorzeichen, `run()`) wörtlich in §3.1 sammeln. |

**Fazit:** Spawnbar nach den drei P0-Korrekturen; kein Umbau nötig. Kritischer Pfad und Paket-Schnitt tragen; größte Restrisiken: G3-Mathematik (vor E) und Gitignore (vor G).
