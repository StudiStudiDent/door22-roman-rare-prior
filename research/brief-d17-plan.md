# Briefing: Plan D17 — „Reachy Mini × TabPFN" (Advent of TabPFN-4, Tür 17)

Du bist Planer. Erstelle einen umsetzbaren Build-Plan für die nächste Einreichung.
Sprich den Plan **Deutsch, knapp** (Tabelle/Listen ok). Output-Datei: `research/plan-d17-gpt-sol.md`.

## Kontext (alles Wichtige steht hier)

### Wettbewerb
- **Advent of TabPFN-4**, Prior Labs. Event: https://platform.priorlabs.ai/advent
- Tür-Notizen/Scrapes: `~/Documents/hobby/research/doors-fulltext.txt` (Tür-Texte als Klartext, inkl. Tür 17).
- Preis pro Tür: €500 Gift Card; Grand Prize (beste Overall über alle Doors): **Reachy Mini Wireless** (Pollen Robotics).
- **Tür 17 „Give Tabby Limbs"** (Deadline **7.1.2027 23:59 CET**): TabPFN in Roboter-/Drohnen-/Sensor-Loop.
  - Minimum: eine Prediction im Regelkreis (Aktuator/Bewegung/Warnung), Simulator oder public dataset zählt, kurzes Video/GIF, Repo+README.
  - Standouts: Ant/Humanoid statt HalfCheetah, Drohne, **MuJoCo-Menagerie-Modelle (arms, quadrupeds, humanoids)**, Control aus Pixeln, Edge-Deployment.
  - Judge-Kriterien: „Does it work, and is TabPFN doing real work in the loop", kreativer Use Case, Erklärvideo („show us the thing moving"), Clarity/Reproduzierbarkeit.
  - Inspiration: 🥈duckpfn — Microduck zu 50 Hz learned aus ~60k Sensorzeilen; Trick: alle Outputs in EINE Tabelle → ein predict-Call pro Control-Step. 🥇sEMG-Gesten. Starterkits: Lunar Lander (Box2D) + HalfCheetah (MuJoCo), Colab T4, gated TabPFN-3.5-Weights via HF_TOKEN.
- Volltext Tür 17: siehe doors-fulltext.txt zwischen `===== DOOR 17 =====` und `===== DOOR 22 =====`.

### Gewählte Idee: **17.1 — „Reachy Mini × TabPFN (MuJoCo)"**
- **Reachy Mini** = der Grand-Prize-Roboter selbst in der eigenen Einreichung (Judge-Magnet).
- Ansatz aus dem Brainstorm (`research/ideen-brainstorm-alt-v1.md`, Idee 17.1): Reachy Mini in MuJoCo-Sim
  (`pip install "reachy-mini[mujoco]"`, `reachy-mini-daemon --sim`), TabPFN klont eine Referenz-Head-/Gesture-Policy
  aus `(state, action)`-Episoden ins In-Context-Fenster; ein predict-Call pro Control-Step (duckpfn-Trick);
  Video: Roboter bewegt sich sichtbar. Apple-Silicon-tauglich (MuJoCo nativ arm64).
- Deadline 7.1. → **7 Tage** (Start heute, 31.12.).

### Arbeitsmodus (vom Owner festgelegt)
- **Planen/Überwachen:** gpt-sol + astra (Review) — dieser Plan ist der gpt-sol-Anteil; ein astrа-Review folgt.
- **Umsetzung/aufwändige Tasks:** ausschließlich Qwen4-35B (lokales oMLX, `http://127.0.0.1:8000/v1`, via Subagenten).
- Plane daher **Pakete/Phasen mit klaren Abgabepunkten**, die ein Qwen-Subagent einzeln abarbeiten kann
  (je Paket: Ziel, Input, Output-Artefakte, Verifikation, grobe Aufwands-Schätzung, Reihenfolge/Abhängigkeiten).

### Maschine (verifiziert 31.12.2026)
- macOS 27.3.1, Apple Silicon (M5 Pro, 64 GB RAM). oMLX-Server auf :8000 (Qwen4-35B-A3B-Uncensored-4bit; API-Key-Auth, läuft).
- Python: System 3.9.6 (/usr/bin), Homebrew 3.12.16 (/opt/homebrew/bin/python3.12), `uv` installiert.
- **MuJoCo + reachy-mini 1.16.0:** ✅ installiert + läuft (`submission/door-17-reachy-tabby/.venv`, Py 3.12.16; torch MPS ok). `MujocoBackend(headless=True)` init ~1 s; ⚠ `run()` = endloser `while not should_stop`-Loop — Steps direkt via `mujoco.mj_step(model, data)` + `b.data.ctrl[:7] = ziel` (7 Head-Joints; ctrl[7:9] Antennen). `reachy_mini.xml` lädt: 37 DOF, 9 Aktoren.
- **TabPFN lokal (`tabpfn` 10.5):** default v3.5 → **gated** (License-Accept); T1+T2 `accepted: false` (`/account/license/?version=tabpfn_3_5`; account-level, ein Klick auf ux.priorlabs.ai). **V4 nur per REST.**
- **TabPFN v4 REST (Tür-22-Client bewiesen):** `TabPfnV4Client.predict()` Round-Trip **3.9 s** (fit 0.4 s, Polling via get_predict_result), Parquet-Format, httpx2/pyarrow/pandas installiert; Labels als int-Skala; T1-Token. Client: `submission/door-22-roman-rare-prior/src/tabpfn4_rest.py`.
- `TABPFN_TOKEN` (Prior-Labs-API, v4) in `~/Documents/hobby/.env`. **HF_TOKEN: fehlt** (gated TabPFN-3.5-Weights) — im Plan als Gate/Entscheidung führen.
- **Token-Kontingent (geprobeht 31.12., beide `tabpfn_sk_*` in `.env`: `TABPFN_TOKEN`, `TABPFN_TOKEN_2`):**
  - T1 (`…pHPk`, = `TABPFN_TOKEN`): fit+predict auf Iris 200 OK — **funktioniert, Budget vorhanden**.
  - T2 (`…vH18`): 429 „Monthly usage limit reached. … 5 000 000 tokens. Resets on 2027-01-01" — **gelaufen, ab 1.1. wieder da**.
  - Rate limits: `POST /tabpfn/predict` 60/min, 1 500/h; billed units = Zeilen × Spalten. `GET /tabpfn/get_settings` liefert Default-Model v4 + Limits (test_set_max_rows 1.1M, max_cols 23k).
  - Endpoint-Basis `https://api.priorlabs.ai`, JSON-Endpoints: `/tabpfn/prepare_train_set_upload`, `/tabpfn/prepare_test_set_upload`, `/tabpfn/fit`, `/tabpfn/predict` (signed S3-PUTs für CSV-Parts, `required_headers` inkl. Content-Type/Length-Range mitschicken, Host-Header weglassen). fitted_train_set_id ist **token-gebunden**.
- Vorhandene Struktur: Repo-Root `~/Documents/hobby` (Git), `submission/door-22-roman-rare-prior/` (fertige Tür 22, eigener .venv), `submission/door-15-tabpfn-rel/data/olist/` (Olist-Cache), `research/`.
- Konventionen: Deutsch, knapp, Git-Repo. Tür-22-Struktur als Vorbild (README, reports/, src/, tests/, Repro via make).

### Was der Plan enthalten soll
1. **Architektur-Entscheidung:** Wie genau sitzt TabPFN im Loop? (z. B. Reachy-Head/Gesture-Policy klonen vs. Goal-Conditioned; Action-Rate 50 Hz vs. niedriger; duckpfn-Trick: ein predict-Call pro Step, Outputs in einer Tabelle). Empfehlung + Begründung.
2. **Expert-Policy:** Woher? (Reachy-Mini-eigene Policies/APP? PD-Controller? Teleop-Demos?) — realistisch für 7 Tage.
3. **TabPFN-Backend-Entscheidung:** TabPFN-4-API (TABPFN_TOKEN vorhanden, priorlabs REST) vs. TabPFN-3.5 lokal/gated (HF_TOKEN fehlt) vs. nanoTabPFN aus Tür 22 (eigene Weights, MPS). Tradeoffs + Empfehlung.
4. **Sim-Setup:** reachy-mini[mujoco] auf macOS arm64 — installierbarkeit, Daemon/Sim-Modus, Rendering; Fallback falls reachy-mini sich nicht bauen lässt (z. B. direkt MuJoCo-Menagerie reachy_mini.xml?).
5. **GIF/Video-Render:** MuJoCo-Renderer → GIF/MP4; was für „show us the thing moving" braucht.
6. **Repo-Layout:** neuer Unterordner `submission/door-17-reachy-tabby/` (eigener .venv?) + Struktur nach Tür-22-Vorbild.
7. **Pakete A…N** mit Abhängigkeiten, je Qwen-tauglich geschnitten; inkl. Verifikations-Schritten (Tests/Checks).
8. **Risiko-/Gate-Liste:** reachy-mini-Python-Python-Compat, MuJoCo-arm64, HF_TOKEN-Gate, Control-Frequenz vs. TabPFN-Latenz, Deadline-7-Tage-Realität. Fallback-Optionen (z. B. Crazyflie/Drohne als Standout „something that flies", oder Reachy nur als Rendering-Showcase mit simplem PD-Loop).
9. **Zeitplan** bis 7.1. (7 Tage, Qwen-Subagenten parallelisierbar?).
10. **Öffentliche Fragen an Owner/User:** was muss entschieden werden (z. B. HF_TOKEN, Welcher Sim-Modus, Video-Sprache?).

### Format
- Markdown, Überschriften + Tabellen, Pakete als Checkliste. Am Ende: „Offene Entscheidungen" und „Erste drei Schritte".
- Schreibe `research/plan-d17-gpt-sol.md` (relativ zu `~/Documents/hobby`).
- Recherchiere bei Bedarf selbst (Web: reachy-mini docs, MuJoCo Menagerie, TabPFN-Docs) — zitieren (URL).