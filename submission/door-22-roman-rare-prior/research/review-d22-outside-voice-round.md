# Review-Runde D22 — Outside Voices (qwen + sol)

## Stand
- Review-Briefing: `research/review-briefing.md` (Befund/Schwachstellen/Judge/Entscheidung-Schema).
- QWEN (Qwen4-35B-A3B-Uncensored-4bit, lokal): `research/review-d22-outside-voice-qwen.md` — **VERDICT: ADJUST**.
- SOL (gpt-6.2-sol via codex-Profil): `research/review-d22-outside-voice-sol.md` — **VERDICT: ADJUST**.
- Beide Stimmen deckungsgleich: Observed Delta als primaerer Schaetzer ✓, n=1 pair ✓, TabPFN-4-Luecke ehrlich ✓, README-Delta-Tabelle = Stellschraube (stale G-Werte).

## Fixes (diese Commits-Serie, Stand vor Score-Freeze)
1. README Delta-Tabelle: `AP 1S2L` / `AP 2S2L` — Observed-Δ-Spalte war stale (.bak-Werte): jetzt +0.0040172 / +0.0020761 (rare3 − course, Stand G 18:17), Bootstrap-mean-Spalte befuellt (+0.0042795 / −0.0001696). Quelle: `eval_manifest.json` `per_class_ap_delta` + `metrics.ap`.
2. README L5: Kontext-Prävalenz 10.16 % / 11.72 % (13/15 von 128) + Holdout-Prävalenz 7.91 % / 11.23 % getrennt (vorher vermischt).
3. README/SUBMISSION-COPY/LICENSES: "13/13" → **14/14** (weights.sha256 = 14 Einträge, `make weights-check` ✓ — live verifiziert von QWEN).
4. README "One pair carries this delta": Aggregate-Framing ergänzt (seed-2402 = mildeste Pair; Aggregate mean −0.0106, CI avg [−0.0288, +0.0074]; seed 2404 Sign-Flip) — QWEN-Verifikation via `pairs.json` ✓.
5. README L87: Gate "pending Package G" → I2b-Auflösung (`reports/sentinel_analysis.json`: Top-Wert = Gruppen-Code, 1.56 % < 5 %-Gate, Splits unverändert) + EventID-Kreuz-Identität bleibt dokumentiert-offen (10k distinct, max span 91, kein belegter Leak) — QWEN-Judge-Kriterium.
6. README L92: Step-500-Ablation-Dummy "pending" → "landed" (Ablation-Zeilen in `comparison.md`: course-step500 0.4249, rare3-step500 0.3595, Dummy 0.3333).
7. Controls-Header "(planned / running)" → "(landed)".
8. SUBMISSION-COPY: "running or published" → "published" + Aggregate-Framing (2402 mildest, 2404 Flip).
9. Reprotest-Outputs (tmp-path-churn) committet (eb6fd15).

## Offene Alt-Punkte (unverändert)
- cookbook-LICENSE-404 (Upstream), Video-/Release-Links = Placeholders (Owner), REST-Zeile bis 8.1., Colab-CUDA-Decision (Owner), `_obs` = 174 GB.

## Judge-Sicht (konsens)
- QWEN: "Erste-Eindruck-Karte: Observed-Delta-Spalte; stale Per-Class-Werte = Stellschraube."
- SOL: "Zwei Stimmen, eine Diagnose: Die README-Ergebnistabelle traegt die Submission."
