# Door 17 — Finales Review (Reachy Mini × MuJoCo × TabPFN als in-context Policy)

Stand: 1.1.2027, Review über HEAD `8307687` (main, sauber). Methodik: alles gegen
gemessene Realitäten geprüft (pytest-Lauf, verify.sh, pip check, PIL-Zählung der GIFs,
JSON-Rewrites der Reports, Git-Historie, ein frischer REST-Probe-Roundtrip mit T1),
nicht gegen Claims. Sprache: Deutsch.

## Messprotokoll (1.1.2027, Review-Lauf)

| Messung | Wert | Quelle |
| --- | --- | --- |
| pytest total | **130 passed, 2 skipped** (51.7 s) | `.venv/bin/python -m pytest tests/ -q` |
| verify.sh | rc 0, „OK" | `bash scripts/verify.sh` |
| pip check | rc 0 („No broken requirements found") | `.venv/bin/pip check` |
| requirements-Pins | **15** Pins, Py 3.12.16 | `requirements.txt` (17 Zeilen, 2 Kommentare) |
| live_all.gif | 1472×832, **12 Frames**, 3 190 370 B | PIL n_frames |
| live_frames/episode_0..5.gif | je 480×360, **12 Frames** | PIL n_frames |
| live_all.mp4 | 422 570 B, libx264 | stat + Commit 1a71b7c |
| eval_live.json | acc **0.833**, conf **0.925**, hits 300/360, calls 6 | JSON |
| eval_live_t2.json | identisch zu eval_live.json (diff = 0 Zeilen) | JSON |
| loop_meta.json | wall_total **13.324 s**, calls_total 6 | JSON |
| predict_probe.json (Artefakt) | wall_s **2.698 s**, n_calls 7, checks all true | JSON |
| REST-Probe frisch (Review) | wall_s **2.854 s**, n_calls 7, shape [3,5], checks all true | T1, `src/predict.py --probe` |
| repro_20270101-131432/ | vollständig (probe/live/eval/manifest/sha256) | Verzeichnis |
| repro.py --dry-run | rc 0, Reihenfolge venv→live→eval→probe→manifest→sha256 | Lauf |
| Git | 48 Commits, Tree sauber, keine Untracked, kein verwaistes File | git status/log |

**Rate-Limit-Mathematik (G3):** 6 Episoden × 1 Segment × ~7 HTTP-Calls ≈ 42 Calls/h
≪ 1500/h; 3-s-Fenster → theoretische Obergrenze 1200/h < 1500/h. Plausibel (Faktoren:
20 Hz, seed=42 deterministisch, Fit/Upload haben eigene Limits 1000/h bzw. 3000/h). ✓

## Findings

| Prio | Finding | Repo-Datei : Zeile | Vorschlag |
| --- | --- | --- | --- |
| **P0** | README-„Ergebnisse"-Block zeigt durchweg **alten Stand** vom 31.12.: Probe wall_s 1.531 s (Artefakt: 2.698 s), Live wall_total 15.653 s (loop_meta: 13.324 s), Eval **Acc 0.667 / Conf 0.75 / 240 Hits / walls 14.211/16.555** (eval_live.json: **0.833 / 0.925 / 300 / 14.204/15.841**), data_hash `d8469fae…` (manifest: `afd1d73d…`), GIF „289 KB" (tatsächlich 3 190 370 B), „aktuell GIF-only" (MP4 seit 1a71b7c gerendert).Judge-visible: README und Reports widersprechen sich. | `README.md` : 144, 152, 166–178, 186–191, 215 | Abschnitt „Ergebnisse" aus den Artefakten neu ziehen (bzw. `scripts/evidence.py`-Werte referenzieren); T1- und T2-Lauf benennen. |
| **P1** | gate_check-Meßwerte veralten innerhalb eines Tages: G1-Beleg nennt wall_s 1.531 s (Artefakt 2.698 s), Offene-Item-4 nennt Repro-Werte 2.641/13.886 s (Späterlauf 3329006: eval wall_total 14.204 s). Repro-Werte sind Lauf-variiert — die Zeile suggeriert Reproduzierbarkeit der Zahlen, nicht der Struktur. | `reports/gate_check.md` : 8, 21 | Stand-Zeile (L3: „HEAD 7bd3fb7") + Messwerte auf den letzten Stand (HEAD 8307687, Eval-Lauf 3329006) aktualisieren; variierte Walls als „~2–3 s/Ep." formulieren. |
| **P1** | evidence.md (generiert 1.1. 12:16) nennt Probe wall_s **2.822 s**, Multi-Run walls **15.505/20.612 s**, Eval wall_total **14.520 s** — alles Zwischenstände; aktuelle Artefakte: 2.698 / 13.324/18.461 / 14.204 s. Deterministische Kernwerte (acc 0.833, conf 0.925, hits 300, calls 6, manifest) stimmen ✓. | `reports/evidence.md` : 7, 16–17, 29 | `scripts/evidence.py` erneut laufen lassen und evidence.md committen (ein Befehl, keine Handarbeit). |
| **P1** | T2-doppelter Bericht leicht irreführend: `eval_live.json` = T2-Lauf (Commit 3329006), `eval_live_t2.json` = T2-Lauf aus 5ba9890 — die beiden Dateien sind **byte-identisch**, nur Repro-Ordner/Timing unterschieden sich. Kein unabhängiger Zweitbeleg, aber akzeptabel (Zahlen identisch, beide Tokens live bestätigt). | `reports/eval_live.json` + `reports/eval_live_t2.json` | In gate_check/README je ein Satz: „eval_live.json = T2-Lauf (3329006); eval_live_t2.json = Erst-Lauf T2 (5ba9890), Zahlen identisch". |
| **P1** | `.env.example` hat **15 Bytes** (`TABPFN_TOKEN=` + Leerzeichen, kein Newline) — README §7 sagt „.env.example (TABPFN_TOKEN=*** Format dokumentiert", gate_check G7 verweist darauf. Judge-Konformität: Format implizit ok, Doku minimal. | `.env.example` : 1 | Zwei Zeilen: `TABPFN_TOKEN=***` + Kurzkcomments (Woher: PriorLabs-Dashboard; Fallback: Repo-Root `.env`). |
| **P2** | gate_check-Offene-Items: Listen-Nummerierung bricht (Zeile 19 beginnt mit `|` statt `2.` — Markdown-Liste reißt); Zeile 11 (G4) sagt „MP4 … nicht gerendert", Zeile 19 (Item 2) „→ erledigt … 422 KB". | `reports/gate_check.md` : 11, 19 | G4-Zeile auf „gerendert (Item 2 erledigt)" angleichen; Listennummer 2 ergänzen. |
| **P2** | README-Gates-Liste (§222–226) enumeriert nur G1/G3/G6 und nennt G3 „Dynamik" — Plan §5 hat G3 = Rate-Limit, G2 = Daemon-Fallback. Verweist auf gate_check.md (vollständig ✓), aber die Kurzliste ist irreführend. | `README.md` : 222–228 | Kurzliste auf „G1–G7 siehe gate_check.md" straffen oder G3-Bezeichnung korrigieren. |
| **P2** | git log: `1a71b7c` und `e84f964` haben identische Message („G4-MP4 … erledigt"), touching unterschiedliche Dateien (mp4+Pin+gate_check vs. test_rest_client.py) — doppelter Commit, cosmetic. | `git log` : 1a71b7c, e84f964 | Hinweis genügt (Historie ist final); künftige Messages unterscheidbar wählen. |
| **P2** | README Struktur-Zeile „tests/ (130 Tests)" zählt 130 collected (128 + 2 skipped live-gated); pytest-Ausgabe „130 passed, 2 skipped" = 132 collected. Consistent, aber die Zahl means-unterschiedlich. | `README.md` : 20, 47 | Entweder „132 Tests (130 offline, 2 live-gated)" oder bei „130 passed, 2 skipped" stehen lassen (passt schon). |
| **P2** | Restrisiken Judge-Tag (7.1.): (a) T1-Tageslimit 5 M tokens → bereits am 31.12. 429 belegt; T2 als Fallback existiert (beide live). (b) GIF/MP4 sind statische Commit-Artefakte — dauerhaft ✓ (3.1 MB GIF + 422 KB MP4 im Repo). (c) `.env`-Token-Expiry nicht prüfbar vom Repo aus; `.env.example` + Fallback-Kette (env → Repo-Root `.env`) dokumentiert. (d) Frischer Clone: test_rest_client skipt bei fehlendem `.env` sauber ✓; requirements-Pins vollständig (15). | `.env`, `.env.example`, `src/tabpfn4_rest.py` : 43–48 | Probe vor Judge-Tag einmal mit T2 laufen (`TABPFN_TOKEN_2`); Tageslimit-Beobachtung in gate_check nachziehen. |

## Kurzfazit

**Judge-ready: JA** — unter drei Bedingungen:
1. README-„Ergebnisse"-Block (P0) an die Artefakte angleichen (acc 0.833, conf 0.925,
   hits 300/360, GIF 12 Frames, MP4 erledigt) — sonst widerspricht sich README und Reports.
2. evidence.md neu generieren (P1, ein Befehl) + gate_check-Stand-Zeile/Messwerte nachziehen.
3. `.env.example` um zwei Kommentarzeilen ergänzen (P1, Judge-First-Run-Komfort).

Substanz ist messbar grün: 130 passed / 2 skipped, verify.sh rc 0, pip check rc 0,
15 Pins Py 3.12.16, GIFs/MP4/JSONs stimmen intern, Rate-Limit-Mathematik plausibel
(42/h ≪ 1500/h), Repro-Pfad end-to-end einmal durchgelaufen (repro_20270101-131432),
T1+T2 live bestätigt, frischer Probe-Roundtrip im Review 2.854 s / 7 Calls / checks ✓.
Die Findings sind Durchlauf-Veraltung und Dokuslipper, keine Substanz-Defekte.

---
*Review: gpt-sol/astra, 1.1.2027. Review-Lauf-Ökonomie: 1 REST-Probe (T1, 7 HTTP-Calls,
wall 2.854 s); keine weiteren Live-Calls.*
