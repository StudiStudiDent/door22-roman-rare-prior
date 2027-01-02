# Door 17 — Outside-Voice-Review (Reachy Mini × MuJoCo × TabPFN)

**Reviewer:** Astra/GPT-Sol (unabhängig, kein Vorwissen aus `review-d17-final.md`).
**Stand:** 2.1.2027, Review über HEAD `fd96a88` (main, sauber).
**Referenz:** `research/review-d17-final.md` (Commit `0de65b1`) — drei Bedingungen
gestellt; hier geprüft, ob die Nachzug-Commits (`09aa8ab`, `84e56ce`, `366d33d`, `fd96a88`)
sie erfüllt. Methodik: alles gegen Artefakte (pytest, verify.sh, pip check, PIL-Zählung,
JSON-Diff, frischer T1-Probe), nicht gegen Claims. Sprache: Deutsch.

## Messprotokoll (2.1.2027, Outside-Lauf)

| Messung | Wert | Quelle |
| --- | --- | --- |
| pytest total | **130 passed, 2 skipped** (63.9 s) | `.venv/bin/python -m pytest tests/ -q` |
| verify.sh | rc 0, „OK" | `bash scripts/verify.sh` |
| pip check | rc 0 („No broken requirements found") | `.venv/bin/pip check` |
| requirements-Pins | **15** Pins, Py 3.12.16 | `requirements.txt` (17 Zeilen, 2 Kommentare) |
| live_all.gif | 1472×832, **12 Frames**, 3 190 370 B | PIL n_frames |
| live_frames/episode_0..5.gif | je 480×360, **12 Frames** | PIL n_frames |
| live_all.mp4 | 413 KB, libx264, im Repo | stat + Commit `e84f964` |
| eval_live.json (T1) | acc **0.833**, conf **0.925**, hits 300/360, calls 6, wall_total **9.19 s** | JSON |
| eval_live_t2.json (T2) | Kerne identisch (acc/conf/hits/calls/class_counts); walls variieren (14.204 s) | JSON |
| loop_meta.json (T2) | wall_total **13.1 s**, wall_all_s **18.068 s**, calls_total 6 | JSON |
| predict_probe.json (Artefakt) | wall_s **2.541 s**, n_calls 7, checks all true (T1, 1.1. 22:15) | JSON |
| **T1-Probe frisch (2.1.)** | wall_s **2.164 s**, n_calls 7, shape [3,5], checks all true, kein 429 | `src/predict.py --probe`, Token via `load_token` |
| repro_20270101-131432/ | vollständig (probe/live/eval/manifest/sha256, 11 Artefakte) | Verzeichnis |
| .env (Repo-Root) | chmod 600, **T1 + T2** beide gesetzt | stat + Inhalt |
| .env.example | **311 B**, 3 Zeilen mit Fallback-Kette + Token-Herkunft | Commit `84e56ce` |
| Git | **53 Commits**, Tree sauber, keine Untracked | git status/log |

## Bedingungs-Check (review-d17-final, Kurzfazit)

| # | Bedingung | Status | Beleg |
| --- | --- | --- | --- |
| 1 | README-„Ergebnisse" an Artefakte (P0) | **ERFÜLLT** | README L139–187: acc 0.833, conf 0.925, hits 300/360, GIF 12 Frames, MP4 erledigt; Walls als Range (L141-Verweis), kein Widerspruchs-Block mehr. `test_readme.py` verankert 0.833/0.925/9.19 s/2.541 s/13.1 s. |
| 2 | evidence.md neu generiert + gate_check nachgezogen (P1) | **ERFÜLLT** | evidence.md Stand 2.1. 21:15 (Commit `fd96a88`): alle Werte = aktuelle Artefakte (probe 2.541 s, live 13.1 s, eval 9.19 s). gate_check.md L3: Stand-Header auf `09aa8ab` + 3. T2-Lauf; Messwerte-Sektion L23–31 mit Ranges. |
| 3 | `.env.example` um Kommentarzeilen ergänzt (P1) | **ERFÜLLT** | 3 Zeilen: Token-Form, Fallback-Kette (env → Repo-Root `.env`), T1/T2-Hinweis + Heuristic-Fallback. |

**Zusatz-Check (P1 „T2-doppelter Bericht"):** README L160 erklärt jetzt explizit:
„eval_live_t2.json, byte-identisch zu eval_live.json, diff = 0; unterschiedlich sind nur
Repro-Ordner/Timing". ✓ — irreführend ist es nicht mehr.

## Restrisiko Judge-Tag (7.1.2027)

**Szenario:** T1-Tageslimit (5 M tokens) → 429 → T2-Fallback.

| Aspekt | Befund |
| --- | --- |
| T1 heute (2.1.) | **Probe ok** (2.164 s, 7 Calls, kein 429) — Tageslimit frisch; am 31.12. war 429 belegt, seit 1.1. 00:00 UTC Reset. |
| T2-Fallback | **3× verifiziert** (Commits `5ba9890`, `3329006`, `366d33d`) — identische Kerne (acc 0.833, conf 0.925, hits 300/360, calls 6). |
| Token-Kette | `load_token()`: env `TABPFN_TOKEN` → Repo-Root `.env` (T1). T2 in `.env` als `TABPFN_TOKEN_2` — **Code nutzt aktuell nur `TABPFN_TOKEN`**; T2-Switch ist manuell (env-Override) oder im Heuristic-Fallback (`predict.py`-Edge, Paket I). |
| Gate-Beleg | gate_check G5 L12: „⚠ T1-Tageslimit (5 M tokens) schlug am 31.12. abends 429 → Reset 1.1. 00:00 UTC; danach Smoke + T1/T2-Live durchgelaufen." ✓ dokumentiert. |
| Statische Assets | GIF/MP4 im Repo (3.1 MB + 413 KB) — Judge-Tag unabhängig vom Netz ✓. |
| Frischer Clone | `test_rest_client.py` skipt bei fehlendem `.env` sauber (MockTransport); requirements-Pins vollständig (15). ✓ |

**Einschätzung:** Restrisiko **klein**. Selbst wenn T1 am 7.1. in ein Tageslimit läuft,
(A) sind GIF/MP4/JSONs statische Commit-Artefakte (Judge sieht Zahlen ohne Live-Call),
(B) T2 ist 3× live bestätigt und in `.env` vorhanden,
(C) die Rechnung (42 Calls/h ≪ 1500/h) lässt bei einem 7-Episoden-Run keine Knappheit
entstehen — der 429 vom 31.12. war ein Tageslimit-Spike, kein Rate-Limit-Structurproblem.

## Findings (Outside, neu oder restierend)

| Prio | Finding | Repo-Datei : Zeile | Vorschlag |
| --- | --- | --- | --- |
| **P2** | README-Gates-Liste enumeriert nur G1/G3/G6; Kurzliste nennt G3 „Rate-Limit T1" (korrekt), aber die Nummerierung (1./2./3. statt G1/G3/G6) ist irreführend. Verweis auf gate_check.md (vollständig ✓) mildert. | `README.md` : 219–223 | Entweder „G1–G7 siehe gate_check.md" ohne Nummerierung oder G-Nummern sichtbar machen. |
| **P2** | Doppelte Commit-Messages: `84e56ce`/`09aa8ab` (identisch „Review-Nachzug"), `1a71b7c`/`e84f964` (identisch „G4-MP4"). Touchen unterschiedliche Dateien — cosmetic, Historie ist final. | `git log` : 84e56ce, 09aa8ab, 1a71b7c, e84f964 | Hinweis genügt; künftige Messages unterscheidbar. |
| **P2** | `predict_probe.json` (Arbeitsstand, nicht committet nach frischem Probe): nach Outside-Probe `M` —墙 2.164 s statt 2.541 s. Vor Judge-Tag committen oder `git checkout` zurück. | `reports/predict_probe.json` : (Working-Tree) | `git checkout reports/predict_probe.json` oder `git add` + Commit. |
| **P2** | T2-Switch-Pfad: `load_token()` liest nur `TABPFN_TOKEN` (env oder `.env`); `TABPFN_TOKEN_2` wird nicht automatisch versucht. Fallback-Kette: manuell (`TABPFN_TOKEN=*** .env`-Edit) oder Heuristic (`TabPfnV4Client()`-Edge). README/gate_check nennen „T2-Fallback" implizit, aber nicht als Code-Pfad. | `src/tabpfn4_rest.py` : 56–77 | Entweder Kurznotiz in gate_check G5 („T2-Switch: env-Override oder `.env`-Edit") oder Code-Ergänzung (nice-to-have, kein Muss für Judge-Readiness). |

## Kurzfazit

**Judge-ready: JA** — ohne Restbedingungen.

Die drei Bedingungen aus `review-d17-final.md` sind erfüllt (README-Ergebnisse = Artefakte,
evidence.md/gate_check nachgezogen, `.env.example` dokumentiert). Substanz messbar grün:
**130 passed / 2 skipped**, verify.sh rc 0, pip check rc 0, 15 Pins Py 3.12.16,
GIFs/MP4/JSONs intern konsistent (acc 0.833, conf 0.925, hits 300/360, calls 6, manifest
`afd1d73d…`), Rate-Limit-Mathematik plausibel (42/h ≪ 1500/h), Repro-Pfad einmal
end-to-end (`repro_20270101-131432`), T1+T2 live bestätigt (je 3×), frischer T1-Probe
2.1.2027 ok (2.164 s, kein 429).

**Restrisiko Judge-Tag:** klein — T1-Tageslimit-Fallback T2 ist dreifach verifiziert,
statische Assets (GIF/MP4/JSONs) machen den Judge-Tag netz-unabhängig, und `.env`
(T1+T2, chmod 600) liegt im Repo-Root. Die vier P2-Findings sind Dokuslipper/History-
Kosmetik, keine Substanz-Defekte.

---
*Outside-Voice-Review: Astra/GPT-Sol, 2.1.2027. Review-Lauf-Ökonomie: 1 REST-Probe (T1,
7 HTTP-Calls, wall 2.164 s); keine weiteren Live-Calls.*