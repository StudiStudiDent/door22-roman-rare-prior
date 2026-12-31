# Video script — Door 22 · Roman Rare-Class Prior (60–90 s)

> **Status (31.12.2026): kein Take.** Delivered as the self-contained HTML explainer [`docs/video-explainer.html`](video-explainer.html) — a scene-timed, playable 85-s presentation (three scenes, same timestamps as below, same numbers). This script remains the narrative source; no screen recording exists. The portal "Video" field therefore links the HTML file (see `docs/submission-copy.md`); the `[VIDEO_LINK]`-style placeholders are resolved, none remain.

Three scenes per plan §6 (0–20 / 20–50 / 50–85 s). **English voice-over, German stage directions** (Regie gern zweisprachig). All numbers from `reports/scoreboard.json`, `reports/eval_manifest.json`, `reports/train/*.manifest.json`, `reports/data_audit.json` — nothing invented.

**Overall framing (Voice-Review ADJUST, Punkt 1):** the claim is *"kein nachgewiesener Gewinn"* — a demonstrated non-gain on one frozen pair. Never "the prior was refuted", never "negative results" as a verdict; the non-gain **is** the result.

**Language:** EN voice-over lines, DE Regie. Timestamps are cumulative; target runtime ~85 s.

---

## Scene 1 · 0–20 s — Roman target & the three bars

**Bild / On-screen:**
- Intro card: *"Door 22 — Roman Rare-Class Prior"*, then the RMDC26 class bars (from Package A): one frequent class (1S1L, ~79 %) and two rarer simulator classes (1S2L ~7.9 %, 2S2L ~11.2 %) — raw counts, and `final_weight` in a second, visually separated bar set. Caption line: *"simulated metadata, not observed light curves."*
- Regie: Balkensätze aus `reports/data_audit.json` / Package-A-Plot (`raw` vs. `final_weight` getrennt, keine gemeinsame Achse). Die Prävalenz-Zahlen stehen als Text-Overlay daneben: **1S1L 80.9 % · 1S2L 7.9 % · 2S2L 11.2 %** (Holdout-Split, `reports/scoreboard.json`).

**Sprechtext (EN):**

> "[0–6 s] The Roman Galactic Bulge Survey, simulated: three classes of simulator metadata — one frequent, two rarer. About eight and eleven percent of the holdout, respectively."
>
> "[6–13 s] These are simulated events, not observed light curves. The features are three simulator columns — heliocentric time, parallax, extinction."
>
> "[13–20 s] One change, one question: if the pretraining prior makes rarer classes common, does the model get better at ranking them?"

**Regie-Hinweise:**
- Konsole/Werkzeug: Prevalenz-Zahlen come from the audit (`reports/data_audit.json`, splits section) — aufschreiben, nicht schätzen.
- Optional: `prior_pair.png` als zweite Grafik andeuten (Preview für Szene 2).

---

## Scene 2 · 20–50 s — Course cuts vs. 40/5/5, in-context explanation

**Bild / On-screen:**
- Left: a course-batch table — quantile cuts, roughly balanced thirds (≈17/17/16). Right: the same synthetic `X` with `rare3` cuts — **40/5/5**, one dominant class, two classes of five rows. Animate/mark: known context labels on the left vs. hidden labels on the right.
- Regie: **nicht** "balanced vs. imbalanced" und **nicht** "nur Prävalenz, gleiche Klassengrenzen" behaupten — der Eingriff ändert Häufigkeit **und** Cut-Intervalle (40/45, 5/45, 5/10), also die Klassengeometrie (Voice-Review Punkt 7). Text-Overlay: *"same x, same latent score, same RNG draws — only the rank cuts differ."*
- Konsole/Replay: echte Trainingskonsole oder als Replay markierter Mitschnitt mit gemessenem Device und Dauer: *Apple M5 Pro, MPS, 235.9 s course / 347.2 s rare3*. Replay-Banner: *"replay — measured on an Apple M5 Pro (MPS)"*.

**Sprechtext (EN):**

> "[20–28 s] Same architecture, same harness, same seeds. Only the rank cuts change: the course draws random quantiles — roughly balanced classes. The rare3 prior pins three-class tables to forty, five, five — two classes deliberately small."
>
> "[28–38 s] That changes prevalence *and* the rank intervals — the class geometry itself. Everything else is held: same features, same latent score, same random draws in the same order, verified over twelve hundred paired tables."
>
> "[38–46 s] At pretraining, the weights learn a rule from labeled examples. In-context at test time: the context is fixed — one hundred twenty-eight rows, thirteen and fifteen of them from the two rare classes — and we only add new examples. No fine-tuning."
>
> "[46–50 s] Measured: two hundred thirty-six seconds for the course run, three hundred forty-seven for the rare one. Laptop, not a cluster."

**Regie-Hinweise:**
- Zeitstempel-Konsole: Trainingsmanifeste `reports/train/course-seed-2402.manifest.json` (235.894 s) und `reports/train/rare3-seed-2402.manifest.json` (347.212 s) — echte Werte, Device MPS.
- Kontext-Prävalenz 13/15 aus `reports/data_audit.json` (splits.context) — als Overlay bei "[28–38 s]" zeigen, damit der Constraint sichtbar ist.
- Replay-Andeutung: Screen-Recording der Konsole (loss-Verlauf finite) oder `make smoke`-Lauf als Replay kennzeichnen.

---

## Scene 3 · 50–85 s — Result table, the argmax error picture, closing

**Bild / On-screen:**
- Table from Package D (`reports/scoreboard.json`): AP-minor course **0.1884** vs. rare3 **0.1914**, observed Δ **+0.0030**, CI **[−0.017, +0.020]**, P(Δ>0) = 0.578. TabPFN-4 row shown as the reference (AP-minor **0.3519**) — clearly marked *"reference, not target."*
- Argmax-Fehlerbild (Voice-Review Punkt 3): Recall-Spalte — 1S2L = **0.0** bei allen drei Systemen; 2S2L course **0.287** → rare3 **0.0**. Overlay: *"AP ranks; it is not an operating point."*
- Closing card: what the prior changed, what it does not model, where the jury finds the replay and the weights.

**Sprechtext (EN):**

> "[50–60 s] On this frozen split, the two rare classes: AP minor zero point one eight eight four versus zero one nine one. Observed difference, plus zero point zero zero three — with a paired interval from minus zero point zero one seven to plus zero point zero two. Zero point five eight of resamples positive. One pair, and the interval crosses zero."
>
> "[60–70 s] At argmax, all three systems score exactly zero recall on the middle class; rare3 also loses the course's twenty-nine percent on the other one. The higher accuracy is the majority rate, not a rare-class win. AP measures ranking — no threshold was tuned."
>
> "[70–78 s] For scale: TabPFN-4 reaches zero three five minor AP — the reference, not the target. This is one pair, one split: a demonstrated non-gain, not a refutation."
>
> "[78–85 s] The prior models class scarcity — not anomaly shapes, not observing gaps. Replay, weights and hashes are in the repository."

**Regie-Hinweise:**
- Zahlen ausschließlich aus `reports/scoreboard.json` (ap_minor course/rare3, tabpfn4 aus dem publierten `make eval-rest`-Stand, `reports/scoreboard.json.bak` 53-Zeilen-Stand) und `reports/eval_manifest.json` (recall/confusion). G's Tie-Fix-Recompute ist gelandet (Stand 2026-12-30 18:17): beobachtetes Δ unverändert +0.0030467, Bootstrap-P(Δ>0) jetzt 0.578 — falls ein weiterer Recompute vor dem Freeze kommt, Szene-3-Zahlen erneut prüfen.
- Schluss-Overlay mit Pfaden: `README.md` (Start here), `reports/repro.md`, `reports/weights.sha256`, `LICENSES.md`.

---

## Timing budget

| Scene | Slot | Runtime |
|---|---|---:|
| 1 — Roman target & bars | 0–20 s | 20 s |
| 2 — Cuts & in-context | 20–50 s | 30 s |
| 3 — Result & closing | 50–85 s | 35 s |
| **Total** | | **85 s** (innerhalb 60–90 s) |

**Regie:** Sprechtext pro Szene ~1.7 Wörter/s — bei 85 s Gesamtbudget passen. Delivered: `docs/video-explainer.html` (kein Take, HTML-Explainer mit denselben Timestamps) — Aufnahmereihenfolge nur für einen späteren Take relevant: Konsole/Replay zuerst (Device-Banner muss echt sein), dann Tabellen, dann Intro. Portal-Video-Feld zeigt auf `docs/video-explainer.html`.
