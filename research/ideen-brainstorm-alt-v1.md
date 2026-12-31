# Advent of TabPFN-4 — Ideen-Brainstorm (Stand 30.12.2026)

Kontext: Julius hat **bereits Einreichungen für alle offenen Türen** (10, 15, 17, 22, 24).
Bis zu **3 Einreichungen pro Tür**, editierbar bis Tür-Schluss. Fokus hier: Zusatz-Ideen, die die bestehende Einreichung stärken oder sich klar differenzieren.
Builder-Profil: macOS (Apple Silicon), Python, 3D-Printing-Hobby; **kein Robotik-Hardware-Zwang** (Door 17: „Hardware is welcome but not required. A simulator counts." — bestätigt im Türtext).

Legende Aufwand: **S** = <1 Tag · **M** = 1–3 Tage · **L** = 4+ Tage

---

## Door 10 · 🤖 Best Predictive Agent (Deadline MORGEN 31.12. 23:59 CET!)

Mindest-Anforderung: Agent (Frage + tabellarische Datei), Routing „Prediction vs. Lookup", TabPFN-Call mit Zielspalten-Wahl, Kurzvideo.
Standout-Kriterien laut Text: echte Use Cases/UX, Umgang mit ambigen Fragen + Erklärung der Routing-Entscheidung, Daten-Check (Zeilen/Spalten-Limits, Klassifikation vs. Regression), mehr als eine Zahl (Unsicherheit, Feature-Wirkung), **saubere Integration via MCP/Tool-Call/Skill statt Hand-Roll-Glue**, End-to-End auf echtem Datensatz.

### Idee 10.1 — „Tinsel-Router" (Quick Win, MCP-first) · S
Schlanker Python-Agent (Claude API o. ä.): erhält Frage + CSV → LLM-Routing-Prompt klassifiziert lookup vs. prediction → bei prediction: Zielspalte ableiten, **TabPFN via offiziellem MCP-Server** (`api.priorlabs.ai/mcp/server`, OAuth), Unsicherheits-Intervalle zurückgeben. Video: 1 Prediction- + 1 Lookup-Frage.
**Warum sticht:** MCP-Integration ist explizites Standout-Kriterium; „Tinsel"-Story aus dem Türtext spiegeln = Judge-Friendly.
**Ressourcen:** Prior-Labs-Account (MCP-Token), Claude/OpenAI-Key, Beispiel-Inventar-CSV.
**Build:** `pip install tabpfn` bzw. MCP-Client; System-Prompt mit Router-Regeln + Few-Shots (lookup-Patterns: „how many … in …", „was the …"); pandas für Daten-Check (n_rows, n_cols, dtype-Ziel); matplotlib-Plot der Verteilung.

### Idee 10.2 — „Ambiguity-Handler" (Zusatz zur bestehenden) · S–M
Routing-Erklärung + Rückfrage bei Ambiguität: Agent sagt *warum* prediction vs. lookup, fragt nach („meinst du Umsatz oder Stückzahl?"), pre-flightt den Datensatz (TabPFN-Limits ~10k Zeilen/500 Feature-Spalten, Klassifikation vs. Regression, Zielspalten-Kardinalität).
**Warum sticht:** „Handles ambiguous questions and explains its routing choice" + „checks the data fits TabPFN" sind wörtliche Standout-Bullets — meist die seltensten Einreichungen.
**Build:** Router-Prompt mit Ausgabe-Schema `{decision, confidence, reason, target_col?, check_warnings}`; Limits-Check-Funktion; Streamlit-Chat als UX (Video-Footer).

### Idee 10.3 — „Workshop-Tinsel" als Claude-Code-Skill · M
Agent nicht als Skript, sondern als **Skill/Plugin** (analog Autofit von Prior Labs): `tinsel predict inventory.csv "welche Spielzeuge laufen vor dem 24. aus?"` → routed, ruft TabPFN auf, schreibt Markdown-Antwort mit Prediction + Erklärung.
**Warum sticht:** „a skill rather than hand-rolled glue" = Standout; recycelt Autofit-Pattern (open source, Apache 2.0) → reproduzierbar für „another elf".
**Build:** Claude Code Skill (SKILL.md + Scripts), MCP-Tool-Call statt eigenem Client; Inventar-CSV synthetisch (Weihnachtswerkstatt-Thema passt zur Story).

---

## Door 15 · 🔗 TabPFN-Rel (Deadline 5.1., Tracks: Apply / Integrate / Improve)

Mindesteinreichung: ≥2 verlinkte Tabellen, eine Vorhersage-Task, TabPFN-Rel-Run, README + Video. Standouts: echter Baseline-Vergleich (GBDT/GNN), „painful-to-flatten"-Problem, ehrliches Reporting wo es *nicht* hilft.

### Idee 15.1 — „3D-Print-Farm" (eigene relationale Daten, Apply) · M
Julius' 3D-Printing als Datenbank: `printers`, `filaments`, `jobs`, `failures` (Logs: Temperature, Layer-Height, Material, Printer) verlinkt per IDs. Task: „wird dieser Job fehlschlagen?" bzw. „welcher Drucker braucht als Nächstes Wartung?". Baselines: constant-global/per-entity + GBDT auf hand-gejointen Features.
**Warum sticht:** Eigene Daten = „your own data is even better"; echtes Flattening-Problem (Zeiten + FK-Graph); Judge-Memorie durch Hobby-Story.
**Ressourcen:** eigene Druck-Logs (oder CSV aus OctoPrint/Klipper-Export), `tabpfn-rel[api]`, sklearn.
**Build:** Cookbook-Rezept 1:1 (database.yaml + task.yaml mit SQL-Label-Query, anchor-time), `PredictiveContext` → `TabPFNRel(model="client").fit/predict`, ROC-AUC-Tabelle gegen Dummy-Baselines.

### Idee 15.2 — „Werkstatt-Datenbank" (Apply, Story-Fit) · S–M
Elfen-Story nachbauen: `children`, `wish_lists`, `toys`, `deliveries` (synthetisch oder aus Kaggle z. B. Olist-Umbenennung). Task: „welches Spielzeug wird vor Heiligabend knapp?" — relational, weil Nachfrage über Kinder↔Wunschlisten↔Lieferanten läuft.
**Warum sticht:** „genuinely relational use case Bramble sees" — Judge-Narrativ perfekt; schnell machbar mit RelBench/Olist-Rohdaten.
**Build:** Olist-CSVs (kagglehub, anonym) + Umbenenennung auf Werkstatt-Vokabular, oder RelBench-Dataset; gleiches YAML-Rezept wie 15.1.

### Idee 15.3 — „Tinsel-Rel" (Integrate: Agent × Rel — Querverweis zu Door 10) · M
Door-10-Agent bekommt relationales Backend: Frage „welche Spielzeuge laufen vor dem 24. aus?" → Agent erkennt Multitable-Need → TabPFN-Rel statt Flat-CSV. Ein Agent, zwei Doors verlinkt.
**Warum sticht:** „plug TabPFN-Rel into something people already use: an agent" = Integrate-Track wörtlich; zeigt Overall-Kohärenz (Grand-Prize-Signal).
**Build:** MCP bzw. Python-API von tabpfn-rel im Agent-Toolset; Routing-Erweiterung „relational?" → database.yaml+task.yaml Templates.

### Idee 15.4 — „Improve: Listen-Spalten" · L
TabPFN-Rel × Listen/Dicts/Sequenzen (z. B. Wunschliste als Liste pro Kind): eigenes Encoding (Multi-Hot, List-Length-Features, Embeddings) beisteuern.
**Warum sticht:** Improve-Track nennt Listen/Sequenzen explizit als Schwachstelle; novelty-maximal, aber riskanter (Timebox 5.1.).

---

## Door 17 · 🦾 Give Tabby Limbs (Deadline 7.1. — **Hardware optional, Simulator zählt**)

Mindesteinreichung: eine Prediction im Regelkreis (Aktuator/Bewegung/Warnung), Simulator oder public dataset, Video/GIF, Repo+README. Standouts: Ant/Humanoid statt HalfCheetah, Drohne, MuJoCo-Menagerie-Modelle, Camera-Pixel-Control, Edge-Deployment.

### Idee 17.1 — „Reachy Mini × TabPFN" (Grand-Prize-Crossover) · M
**Reachy Mini (genau der Grand Prize!) in MuJoCo-Sim:** `pip install "reachy-mini[mujoco]"`, `reachy-mini-daemon --sim` (läuft auf macOS). TabPFN klont eine Referenz-Head-/Gesture-Policy aus `(state, action)`-Episoden ins In-Context-Fenster; ein predict-Call pro Control-Step (duckpfn-Trick: alle Outputs in eine Tabelle). Video: Roboter bewegt sich sichtbar.
**Warum sticht:** Jurymagnet — der Grand-Prize-Robot *in* der Einreichung; „MuJoCo Menagerie: real robot models" + „show us the thing moving". Apple-Silicon-tauglich (MuJoCo läuft nativ arm64).
**Ressourcen:** reachy-mini[mujoco], TabPFN-3.5-Weights (HF_TOKEN, gated) oder TabPFN-4-API, Colab-T4 falls GPU-sneller.
**Build:** Starterkit „TabPFN in the control loop" (Lunar Lander/HalfCheetah-Muster) adaptieren: Expert-Policy (z. B. Reachy-APP oder simple PD-Controller) collect → `fit(context)` → predict im Loop → GIF via mujoco-renderer.

### Idee 17.2 — „Crazyflie-Drohne" (Something that flies) · M–L
Menagerie-Drohne (Crazyflie 2 / Skydio X2, plain MuJoCo — kein NVIDIA nötig) + TabPFN als Positions-Controller: expert-PID/PX4-Logs als Context, TabPFN predicted next thrust/attitude setpoints. Bonus: Trajectory-Prediction bei „Schneesturm" (Wind-Perturbation).
**Warum sticht:** „Something that flies" = Standout-Bullet, keine Starterkits vorhanden → weniger Konkurrenz.
**Build:** `mujoco` + Menagerie-XML; PX4-Sim-Logs oder eigener PID-Expert; gleiches BC-Rezept; GIF.

### Idee 17.3 — „Telemetry-Fehlerfrühwarnung" (public dataset, S–M)
Motor-Fault- oder Fall-Warnung aus Sensor-Tabellen: z. B. NASA-Turbofan-CMAPSS oder sEMG-Armband-Datensatz (Hackathon-Gewinner 🥇 nutzte 24-Kanal-sEMG). TabPFN als In-Context-Klassifikator: „läuft der Motor dem Fail zu?" mit Few-Shot-Adaptation pro Patient/Maschine.
**Warum sticht:** „Fast adaptation from a handful of examples" + „error state detection" = zwei Standout-Richtungen; kein Simulator-Bau nötig; ehrlich reproduzierbar.
**Build:** CMAPSS/UCI-Dataset, Sliding-Window-Tabellen, TabPFN predict + ROC/Lead-Time-Metrik.

### Idee 17.4 — „Camera-Pixel-Control" (ambitioniert) · L
Steuerung aus Pixeln statt Joint-Readings (duckpfn hat's vorgemacht): kleines Vision-Encoder-Fenster (z. B. frozen DINOv2/CLIP) → Feature-Row → TabPFN-Action. Erst wenn 17.1/17.2 sitzen.
**Warum sticht:** Standout-Bullet, high novelty, high risk.

---

## Door 22 · 🛠️ Train Your Own nanoTabPFN (Deadline 12.1.)

Bestehende Idee im Repo: **„The Elastic Prior"** (heavy-tailed Ziel-Prior + Interaktionsordnung, Sweep auf OpenML). Standouts: klare Hypothese, breite Evaluation, Laptop/Colab-Reproduzierbarkeit, newcomer-Erklärung, **geteilte Weights**.

### Idee 22.1 — „Elastic Prior" (bestehend, upgrade) · M
Bestehend + zwei Upgrades: (a) getunte Weights auf HF teilen (expliziter Standout-Bullet, kaum jemand macht's), (b) Hypothesen-Grid: 3–4 Priors × 6–8 OpenML-Datasets mit `skew`/`smooth`-Label → Heatmap „welcher Prior gewinnt auf welcher Datenform".
**Warum sticht:** macht aus „ein Knopf gedreht" eine Test-Theorie-Matrix — Judges sehen Understanding + honesty.

### Idee 22.2 — „Architektur-Ablation: Context Length" · M
Änderung = Context Length / Attention-Tiefe des nanoTabPFN: wie viel Kontext (Zeilen/Features im In-Context-Fenster) braucht's für welche Aufgabendichte? Saubere Ablation (Baseline vs. lang vs. kurz) auf gleichen Datasets.
**Warum sticht:** Architektur-Knopf mit klarer Frage („weniger Kontext, gleicher Gain?") — direkt ans „wie funktioniert ICL"-verständnis.

### Idee 22.3 — „Sprout-Video + Weights" (Packing, S)
Erklärvideo nach Sprout-Niveau (analog „Prior-Space-Knobs"-Animation aus tag22-Notiz) + HF-Weights-Upload. Reines Polish-Upgrade der bestehenden Einreichung — Video + Weights sind beide Standout-Bullets.

---

## Door 24 · 🖼️ Multimodal TabPFN (Deadline 14.1., STRABLE/MulTaBench)

Mindesteinreichung: 2–3 Datasets, Baseline = TabPFN-4 ohne Text/Bild-Spalten, Embeddings + Reduktion + TabPFN, Vergleichstabelle + README. Standouts: ein Rezept über alle Datasets (nicht per-Dataset getunt), smarte Feature-Limits-Handhabung, LLM-Summarisation, Ablation, ehrliches Reporting.

### Idee 24.1 — „LLM-Kompressor-Rezept" · M–L
Statt nur Embeddings: freie Textspalten werden pro Zeile per LLM auf **3–5 semantische Features** komprimiert (z. B. Sentiment, Formalität, Themen-Tags als Ordinal-Scores) → passt nativ in TabPFN-Feature-Limits. Vergleich: Embeddings+PCA vs. LLM-Kompressor vs. Drop-Baseline.
**Warum sticht:** „summarisation via an LLM" ist Standout-Bullet; Adressiert die Kernfrage („how to compress rich columns into few useful features") direkt; ein Rezept, dataset-unabhängig.
**Ressourcen:** STRABLE (108 Datasets) oder MulTaBench (40), OpenAI/Claude-Key (Batch-API), TabPFN-4-API.

### Idee 24.2 — „Embedding-Benchmark: was komprimiert?" · M
Systematischer Vergleich 3–4 Encoder-Paare (Text: e5-small vs. LLM-Embedding; Bild: DINOv2/CLIP) × Reduktion (PCA-30 vs. Feature-Selection vs. UMAP) auf denselben Datasets, mit **Ablationstabelle** (welcher Teil des Pipelines treibt den Gain?).
**Warum sticht:** „ablation showing which part drives the gain" + „recipe across datasets" = zwei Standouts; Benchmarks know their own baselines (e5-small/DINOv3 in den Papers) → fairer Vergleich.

### Idee 24.3 — „Ehrliches Negativ-Reporting" · S
Bewusst eine Dataset-Kategorie wählen, wo Multimodal *nicht* hilft (z. B. Bildspalten mit wenig Information), und das quantifizieren + erklären (Wann lohnt Kompression?).
**Warum sticht:** „honest reporting where the extra columns didn't help" — rare Bullet, high Judge-Impact bei geringem Aufwand; perfekt als 3. Einreichung neben 24.1/24.2.

---

## Priorisierung

### (a) Quick Win Door 10 — 2. Einreichung bis MORGEN 23:59 CET
1. **10.1 Tinsel-Router (MCP-first)** — S: Routing-Prompt + MCP-Call + Limits-Check + Video. MCP = Standout-Bullet, Story-Fit „Tinsel".
2. **10.2 Ambiguity-Handler** — S–M: Routing-Erklärung + Rückfrage + Daten-Check. Zwei seltene Standout-Bullets abdecken.
3. **10.3 Skill-Form** — M (nur wenn Zeit): als Claude-Code-Skill verpacken; „skill rather than glue".
→ Empfehlung: **10.1 + 10.2 in einem Build** (Router mit Explainability + Pre-Flight-Checks), Video deckt beide ab.

### (b) Top-3 gesamt (Grand-Prize-Strategie: Kohärenz über alle Doors)
Leitmotiv: **„Die Elfen-Werkstatt läuft auf TabPFN — Ende-zu-Ende."** Gleicher Agent (Tinsel) frägt, gleiches relational-Backend (TabPFN-Rel) antwortet, derselbe Roboter (Reachy Mini) führt aus.

1. **Door 17.1 Reachy Mini × TabPFN (Sim)** — der Grand-Prize-Robot in der eigenen Einreichung; „show us the thing moving"; ohne Hardware machbar (MuJoCo, Apple Silicon). Höchster Judge-Impact je Aufwand.
2. **Door 15.1 3D-Print-Farm (eigene relationale Daten)** — eigene Daten, echter Baseline-Vergleich, Hobby-Memorie; stabilste „Apply"-Wette. Optional 15.3 verdrahtet sie mit dem Door-10-Agenten (Integrate-Track).
3. **Door 10.1/10.2 Tinsel-Router (MCP + Explainability)** — morgen fertig, sichert die frühe Tür und liefert den Agenten-Kern für die Querverlinkung.

Danach: 24.1/24.2 (Multimodal, Zeit bis 14.1.), 22.1+22.3 (Polish der bestehenden nanoTabPFN-Idee), 17.2 als Stretch (Drohne) wenn Reachy läuft.
