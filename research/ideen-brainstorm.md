# Ideen-Brainstorm (Advent of TabPFN-4) — v3

> **Status:** v2 (G1: Roman) → heute v3, weil der User „überlege, zu welchem Door Roman passt".
> Olist-Cache bleibt: `submission/door-15-tabpfn-rel/data/`, ~42 MB, .gz.
> Quelle der Türtexte: `research/doors-fulltext.txt` (Scrape vom Event-Site).

---

## Das映射: Roman-Microlensing (RMDC26) × die fünf offenen Doors

### ⭐ Door 22 — „Train Your Own nanoTabPFN" — **DER MATCH**
> Briefing: tiny TabPFN from scratch → **change ONE thing** → compare. „You don't need to beat the real TabPFN."
> „A creative use case: **a change that targets a real kind of data or problem, not a random knob**."

- **Das eine Ding:** Roman-Events sind *kursive* tabellarische Probleme —
  `1S1L` (299k) vs. `1S2L` (35,6k) vs. `2S2L` (42,9k) = **starkes Klassen-Imbalance (~8:1:1)**
  + Anomalien (`ObsGroup_0_chi2`-Schwelle) + `is_out_of_season`-Lücken.
- **Hypothese (exakt das, was die Judges wollen):** *„Ein Prior, der unbalancierte, anomalienschiebe-
 ichtige Tabellen sieht (z. B. via class-aware synthetic sampling beim nanoTabPFN-Training),
  hilft auf Roman-artigen Events — und wird am echten TabPFN auf denselben Events gemessen."*
- **Evaluation:** nanoTabPFN-Baseline vs. variant (unser Change) auf meta-Tabellen (372k, ≤60 Spalten,
  Laptop-Standard; Subsample pro Klasse für die kleinste Variant) + echte TabPFN-Referenz,
  Metrik pro Klasse. `final_weight`-Resampling = zweite, ehrliche Achse.
- **Dokumentierter Vergleichspunkt:** BinML (arXiv 2612.04300) — NN auf partiellen Kurven:
  AP 0.843 (finetuned) vs. 0.436 (in-house GBDT-Achse) → wir vergleichen *dieselbe* Achse,
  mit TabPFN als drittem Pol.
- **Warum 22 und nicht 10/15/17:** (a) Roman braucht keine Sim/Robotik, (b) nanoTabPFN = ehrlicher,
  kleiner Scope als „300+-Spalten-Tabellen in 5 Tagen", (c) „change one thing" = unsere Bias-Story
  trifft das wörtliche Kernkriterium.

### Door 10 — „Best Predictive Agent" — **ZWEITER TRÄGER (Deadline HEUTE!)**
> Briefing: LLM-Agent, der Frage+CSV annimmt, Routing „prediction vs. lookup" macht, sonst TabPFN ruft.

- **Roman-Frisch-Trick:** Frage-Sample = echte RMDC26-Fragen („Ist dieses Event planetary?
  Welcher planetare Kandidat? Welches Event hat Anomalie?"), Dataset = meta-CSV.
  Routing-Entscheidung wird für den User sichtbar + begründet („prediction, weil Y gesucht wird").
- **Standout-Features** fast geschenkt: TabPFN-4-`feature_importances` als „welche Features
  zählten"-Erklärung, uncertainty = „wie sicher ist die Anomalie?", MCP-Server statt Handglue.
- **Aber:** Deadline **heute 23:59 CET**. Nur machbar als *Schlank-Variante* (Agent + Routing +
  Video ≈ 1 Tag) — oder als späterer Zweittür-Eintrag für D22 (gleiche Daten, anderer Frame!).

### Door 17 — „Give Tabby Limbs" — **ROMAN ALS CONTROL-LOOP? SCHWACH**
> Briefing: TabPFN in Roboter-/Drohnen-/Sensor-Loop; „A simulator counts."

- Roman ist eine *beobachtete* Population, kein Loop. Mögliche Umwege:
  - **Slew-Scheduling:** TabPFN sagt „nächstes Event vs. Warteliste" → Simulator (Weltraum-Teleskop-Sim,
    z. B. GULLS-Tools) → aber mehr Bauarbeit als Ertrag.
  - **Mentimeter-Trick:** Sensor-Loop aus dem RMDC26 `_obs`-Substream (Epoch-Positionen) → Flotten-
    Management. Konstruiert.
- → Nur wenn User unbedingt den Loops-Slot will; nicht der natürliche Ort für Roman.

### Door 15 — „TabPFN-Rel" — Olist bleibt (relational), Roman passt *nicht*
- RMDC26 ist eine flache meta-Tabelle (Event = Zeile). Relational nur erzwungen:
  event↔epoch↔obs (1:N) — aber genau das ist der 172-GB-Teil, den wir remote sampeln müssten.
- → Olist-Kandidat steht weiter zur Wahl (relational = Olists Herz), Roman in D15 erzwungen.

### Door 24 — „Multimodal TabPFN" — Roman als *Zweit*-Eintrag möglich
- STRABLE/MulTaBench sind Pflicht; Roman könnte dort als Extra-Datensatz rein
  (Beschreibungen/Bilder zu Events?) — aber die Roman-Faszination sitzt in der *Tabelle*,
  nicht im Bild. → Schwaches Verhältnis Aufwand/Ertrag.

---

## Empfehlung

1. **Door 22 (nanoTabPFN) = Roman-Heimat.** Story: „Ein nano-TabPFN, der imbalance- und
   anomalien-schiube Richttaffen lernt — gemessen an RMDC26 (Roman Microlensing Data Challenge 2026)."
   Deadline 12.1. → 13 Tage. Changes auf dem Laptop, Referenz = echtes TabPFN-4.
2. **Door 10 (Agent), falls heute Abend noch Zeit ist** — identische Daten, anderer Frame
   (Routing/Explainability). Sonst als zweiter Slot bei D22 oder später bei D24-Duselfrage? nein.
3. **Olist für D15** weiter im Standby (5.1.) — relational ist Olists自然; Roman verdrängt es nicht.
4. G2 (Exoplanet-Transit, NASA Archive) bleibt Plan-B: gleiche Story, schwächer „das neue"-Faktor.

## Nächste Schritte (Vorschlag)
- [ ] User bestätigt: D22 als Roman-Ziel (+ optional D10 heute)
- [ ] `RGES-PIT/MachineLearning` meta+epoch remote pullen (DuckDB `hf://`), Subsample ~50k Events,
      Klassen-Balance-Report + erste TabPFN-4-Baseline-Klassifikation (3-Klassen)
- [ ] daraus: nanoTabPFN-Variante (imbalance-aware prior) spezifizieren + Trainingsplan (Laptop)
- [ ] README-Gerüst + Video-Sketch für die Judges