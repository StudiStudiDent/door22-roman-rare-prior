# Review QWEN

## Befund (Was steht da?)

- **Isolation der einen Änderung belegt:** `src/prior_course.py` vs. `src/prior_rare3.py`, einziger Config-Diff `prior_mode` (`reports/prior_audit.json`); paired invariants `x_identical`, `rng_end_state_identical`, split-Identität über 1.200 gepaarte Tabellen (601 binary / 599 three-class), `rare3_all_5_5_40 = true` (README §"The prior diff"). Die Intervention verschiebt Prävalenz *und* Rank-Intervalle — offen geräumt.
- **Kernzahlen live verifiziert:** `scoreboard.json` course ap_minor 0.188358…, `observed_ap_minor_delta` +0.0030467, CI [−0.01732, +0.02023], `dummy_ap_context` 0.3333; `pairs.json` pro Seed (2402 +0.0030 / 2403 −0.0020 / 2404 −0.0330), Mittel −0.010622, `sign_flip: true`, `no_population_ci: true`. Step-Ablation in `comparison.md` (course-step500 0.1822, rare3-step500 0.1402) — deckt sich mit dem Stand.
- **Negative-Result-Disziplin:** P(Δ>0)=0.578 explizit als Resample-Share definiert, „three seeds ≠ three pairs" geräumt, Recall 0.0 auf 1S2L bei allen drei Systemen, Kontext nur 13/15 Minor-Zeilen (`data_audit.json` context.per_class 13/15), „What this does not claim"-Sektion. Claim-Wording konsistent über README, `submission-copy.md`, `video-script.md`.
- **Repro/Tests live nachgeprüft (dieser Review):** `make weights-check` → „all entries match"; Vollsuite `pytest -q` → **208 passed / 0 failed** (158.96 s); `rest_status.json` status ok, `settings_hash`, `classes_raw [0,1,2]`; Controls `summary.json` Iris course_step2000 macro_ap 0.98763 (deckt sich mit Stand).
- **Judge-Paket vollständig:** Ergebnis oben, Prior-Diff-Tabelle, Video-Script mit Timestamps, `LICENSES.md` mit offenen Punkten inkl. cookbook-LICENSE-404-Klausel.

## Schwachstellen (Ranking, top 3)

1. **Cherry-Picking-Optik: das Headline-Paar ist der einzige positive Seed.** Aggregate über alle drei verfügbaren Paare: Mittel −0.0106, und Seed 2404 ist *signifikant negativ* (Δ ap_minor −0.0330, CI [−0.0527, −0.0098]; macro_ap bei 2403/2404 ebenfalls signifikant negativ). Abstract und Portal-Copy foregrounden +0.0030467 vom einen günstigen Seed. Kritik: ein feindlicher Reviewer nennt das Selektionseffekt, obwohl `pairs.json` das Aggregat enthält. Fix: ein Satz im Abstract/README — „Across the three available pairs the aggregate is −0.0106 [−0.0288, +0.0074]; seed 2404 is significantly negative; the frozen 2402 pair is the mildest case."
2. **Stale Zahlen in Judge-Docs.** „weights.sha256 13/13" (README L83, submission-copy, LICENSES.md „13 files") — die Datei hat **14 Einträge** (live: `make weights-check` prüft 14, alle match). README L87 „gate is pending Package G" obwohl `data_audit.json` Gates/exclusion_gate und `probe_i2.json` fertig; README L92 „ablation rows pending" obwohl `comparison.md` die step500-Zeilen trägt. Kritik: Judge gleicht Docs gegen Artefakte ab — jede Diskrepanz ist ein Glaubwürdigkeits-Steuer auf ein sonst ehrliches Paket. Fix: ein Konsistenz-Pass, alle Zahlen aus Artefakten regenerieren (13/13 → 14/14, Pending-Zeilen streichen).
3. **Offene Owner-Punkte mit hartem Datum.** cookbook-LICENSE-404 am gepinnten SHA (Fallback-Formulierung „course material" gut, aber ungeklärt), `[VIDEO_LINK]` + Release-/Repo-Links Platzhalter, REST-Zeile „Owner-Freigabe bis 8.1." (`notes.md:24`), Colab-CUDA-Decision Owner. Kritik: Einreichung bis 14.1. — Platzhalter am Einreichungstag sind Visible Gaps. Fix: datierte Owner-Checkliste; Signed-out-Verify 11.01. per Plan §7.

## Judge-Sicht (Ausblick)

Das Paket liest sich wie ein selten diszipliniertes Negative Result: One-Change-Isolation mit RNG-Invarianten, fail-closed REST-Provenienz, Step-Ablation, Controls, 208 grüne Tests, Checkpoint-Hashes die live matchen. Was überzeugt: die „what this does not claim"-Sektion, die explizite P(Δ>0)-Definition und die saubere Trennung beobachtetes Δ vs. Bootstrap-Sicht. Was stört: der Headline-Sentence trägt den einzigen positiven Seed, während das Dreier-Aggregat leicht negativ ist — mitigiert, aber visible; dazu die stale „13/13"/„pending"-Stellen, die ein_cross-checkender Judge in zwei Minuten findet. Netto: Überzeugungsgrad hoch, Kosmetik-Finish nötig, bevor gepusht wird.

## Entscheidung

- **VERDICT: ADJUST**
- Fix 1 (höchste Priorität): Aggregat-Satz (−0.0106 [−0.0288, +0.0074], Seed 2404 signifikant negativ, 2402 = mildest case) in Abstract + README — cherry-picking-Optik präventiv auflösen.
- Fix 2: Konsistenz-Pass der Judge-Docs: „13/13" → 14/14 (`weights.sha256` hat 14 Einträge, live verifiziert), README „pending Package G" / „ablation rows pending" auf Stand bringen.
- Fix 3: Owner-Checkliste mit Datum: cookbook-License-Klärung, `[VIDEO_LINK]`/Release-Links, REST-Zeile bis 8.1., Signed-out-Verify 11.01.

session_id: local-71c907c9c2c47d599e549e8e1e3bdf3771a771ebe71eb6efa703e0d14240657c
