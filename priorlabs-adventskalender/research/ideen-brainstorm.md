# Ideen-Brainstorm (Advent of TabPFN-4) — v2

> **Status:** verworfen 30.12. — Subagenten abgebrochen, Kram aufgeräumt.
> Olist-Daten bleiben als Cache stehen (`submission/door-15-tabpfn-rel/data/`, 42 MB, .gz).
> Grund: Print-Farm-Idee (15.1) war Extrapolation aus leerem Repo-Stub; Owner-Wunsch nach neuen Ideen.
> Altes Repo `advent-tabpfn/` (hobby-Root): nur `tag22-nanoTabPFN.md` — eigener Scraping-Lauf, unverändert.
> **Vollständiger alter Text:** Git-History (Commit `8946b19` + Vorgänger) oder `research/plan-review-gpt-sol.md`.

---

## v2 — Suchkriterien des Users (30.12.): „fortschrittlich & aktuell"
> Initial: „was Neues überlegen" → dann „irgendetwas fortschrittliches, bspw. mit den…"
> und der Ausschlag: **„Grace Roman Space Telescope ist das neue"** (JWST = Vorgänger-Impuls).
> Recherche: Web-Suchen + Door-Fulltexts + Hugging-Face-Model-Cards (1.1.2027-Brücke).

## G1 · ROMAN-MICROLENSING — „Was Roman sehen wird — aus Tabellen" ⭐ Empfehlung

**Datenlage (RMDC26, public, CC0 — Roman Microlensing Data Challenge 2026):**
- Trainings-Tier `RGES-PIT/MachineLearning`: **372.655 Events**, 3 Parquet-Tabellen:
  - `_meta` (372k Zeilen): Labels `sim_label` + ~60 physikalische Parameter (tE_helio, u0lens1,
    piE/piEe/piEN, Planet_mass/q/s/period, Lens_Mass, fs_F146…, extinction) + `final_weight`
  - `_obs` (**18,4 Mrd. Zeilen, ~172 GB**): Flux-Zeitreihen (event_id, epoch_id, filt F087/F146/F213,
    flux_uJy, flux_err, true_flux, saturation_flag) — nie lokal speichern!
  - `_epoch` (98.974 Zeilen): bjd + Teleskop-Position (obs_x/y/z) → Parallaxe-Signatur
- 3 Sim-Klassen: `1S1L` (Einzel-Linse), `1S2L` (Stern+Planet), `2S2L` (+ binäre Quelle)
- Anomalie-Flag: `ObsGroup_0_chi2 > 160` → Anomalie (Planet-Perturbation, Caustics, finite-source)
- Zugriff: DuckDB remote auf `hf://datasets/RGES-PIT/MachineLearning/...` — per-Event-Query ohne Full-Download.

**Warum das gewinnt:**
1. **Topical:** Roman = *das* neue Weltraumteleskop (Launch ~2027; User-Exact-Wort: „das neue").
   RMDC26 lief 2026 als offizieller Community-Challenge — Daten frisch, Judges kennen das Teleskop.
2. **Rein tabular:** meta-Tabelle = normale Tabelle; keine Bilder, keine Light-Curve-Arrays nötig
   (falls doch: pro Event aggregierte Flux-Features aus `_obs` — aber meta reicht für Start).
3. **TabPFN-Passung:**
   - Klassifikation `sim_label` (1S1L vs. 1S2L vs. 2S2L) aus physikalischen Parametern
   - Regression `Planet_mass` (nur 1S2L/2S2L) — kleine Stichprobe (~31k bzw. ~41k Events) = TabPFN-Sweet-Spot
   - Binär: Anomalie (`ObsGroup_0_chi2`-Schwelle) — mit/ohne `is_out_of_season`-Filter als Ablation
4. **Story:** „TabPFN lernt, was Roman sehen wird — statt Light Curves zu fitten, liest es die
   Tabellen der Challenge." + ehrliche Vergleichsachse: `final_weight`-Resampling (bias-korrigiert) vs. roh.
5. **Aufwand:** meta+epoch sind klein (< 1 GB). `_obs` nur für aggregierte Features pro Event
   (median/amp/rise-time/peak-flux je Filter) — per remote-Query gesampelt (z. B. 20k Events).

**Machbarkeit & Grenzen:**
- v4-Limits: train_set_max_rows 10M ✓ (372k), max_cols 23k ✓, cells 20,48 Mrd ✓
- Fallstrick: `is_out_of_season`-Events (Peak in Lücke) sind schwer → Ablation zeigen, nicht verstecken.
- Referenzpunkt aus der Literatur: BinML (arXiv 2612.04300) — NN auf partiellen Kurven AP 0.843 vs.
  GBDT 0.436 → wir vergleichen TabPFN gegen *diese* Achse, Story schärft sich.

## G2 · Exoplanet-Transit-Triage (NASA Exoplanet Archive) — Fallback Nr. 1
- `toi`-Tabelle (ExoFOP-CSV): TESS-Disposition TFOPWG (CP/KP/FP/PC) + Period/Duration/Depth
- Klassifikation Disposition aus stellar-parametrischen Features; Ground Truth: Astronet/ExoMiner
- *Stärke:* riesige Community, verifizierbare Labels. *Schwäche:* weniger „fresh" (Kepler-Jahrmarkt).

## G3 · JWST-Spektren / Stellar-Population (Fallback Nr. 2)
- Public-Spectral-Libraries (NIRSpec/MIRI-Zoom) → Tabellen (Wellenlängen-Bins, Linien-Fluxes)
- Regression photometrische Rotverschiebung / Klassifikation Typ
- *Stärke:* JWST-Impuls bleibt erhalten. *Schwäche:* „das alte" Teleskop; Datasets schwer kuratiert.

## G4 · Duck-Pipeline (Door-17-Randnotiz — Keep for later)
- Microduck-Walk aus Sensoren, `duckpfn`-Trick (1 Table = 1 predict), Sturz-Prognose 0,5 s voraus
- Simulator zählt; eigener Spin statt bloßem Cookbook-Nachbau. Nur falls User Door 17 will.

---

## Empfehlung & offene Entscheidung

**G1 (Roman-Microlensing)** als neuer Hauptkandidat: topical, frisch, rein tabular, Tabular-Passung
(Kontext = Event, Population = 372k Events). Nächster Schritt: User entscheidet Ziel-Door —
D10 leer (31.12., heute!) · D15 (5.1., Olist-Fund bleibt) · D17 (7.1.) · D22 (12.1.) · D24 (14.1.).
**Frage:** Wo einreichen — und ob G1 auf die eine oder drei Slots soll?