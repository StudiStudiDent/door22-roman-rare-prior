# Door 17 — Evidenz

Aus ``reports/*.json``, ``data/manifest.json`` und dem door17-Commit-Log generiert (``scripts/evidence.py``, Stand 2027-01-01T14:43:26Z — Zahlen aus den Artefakten nach T2-Lauf; deterministische Kerne: acc/conf/hits/calls/manifest; Walls variieren je Run, Range s. README).

Hinweis: ``eval_live.json`` (T2-Lauf, ``3329006``) und ``eval_live_t2.json`` (``5ba9890``) sind **byte-identisch** (diff = 0): derselbe Determinismus-Check mit Token T2 — gleiche Zahlen wie T1, unterschiedlicher Repro-Ordner/Timing.

| Metrik | Wert | Quelle |
| --- | --- | --- |
| Probe wall_s | 2.698 s | reports/predict_probe.json |
| Probe n_calls | 7 | reports/predict_probe.json |
| Probe probas_shape | [3, 5] | reports/predict_probe.json |
| Probe ts | 2027-01-01T13:25:11.905312 | reports/predict_probe.json |
| Probe checks | {"wall_s_under_10": true, "shape_matches": true, "classes_int": true} | reports/predict_probe.json |
| Loop-Demo episode.move_name | Nick | reports/loop_demo.json |
| Loop-Demo steps | 60 | reports/loop_demo.json |
| Loop-Demo wall_s | 1.544 s | reports/loop_demo.json |
| Loop-Demo probas_max (max) | 1.000 | reports/loop_demo.json |
| Multi-Run wall_total | 13.324 s | reports/loop_meta.json |
| Multi-Run wall_all_s | 18.461 s | reports/loop_meta.json |
| Multi-Run calls_total | 6 | reports/loop_meta.json |
| Multi-Run episodes | 6 | reports/loop_meta.json |
| Multi-Run combined_gif | live_all.gif | reports/loop_meta.json |
| Multi-Run fps | 10 | reports/loop_meta.json |
| Multi-Run seed | 42 | reports/loop_meta.json |
| Multi-Run segment_hz | 20 | reports/loop_meta.json |
| Multi-Run seg_seconds | 3 | reports/loop_meta.json |
| Eval-Live accuracy | 0.833 | reports/eval_live.json |
| Eval-Live hits_total | 300 | reports/eval_live.json |
| Eval-Live steps_total | 360 | reports/eval_live.json |
| Eval-Live confidence_avg | 0.925 | reports/eval_live.json |
| Eval-Live wall_total | 14.204 s | reports/eval_live.json |
| Eval-Live wall_all_s | 15.841 s | reports/eval_live.json |
| Eval-Live calls_total | 6 | reports/eval_live.json |
| Eval-Live n_episodes | 6 | reports/eval_live.json |
| Eval-Live class_counts | {"0": 60, "1": 95, "2": 60, "3": 85, "4": 60} | reports/eval_live.json |
| Eval-Mock accuracy | 0.167 | reports/eval_mock.json |
| Eval-Mock wall_total | 0.121 s | reports/eval_mock.json |
| Eval-Mock calls_total | 6 | reports/eval_mock.json |
| Eval-Mock n_episodes | 6 | reports/eval_mock.json |
| Manifest rows | 360 | data/manifest.json |
| Manifest classes | 6 | data/manifest.json |
| Manifest seed | 42 | data/manifest.json |
| Manifest data_hash | afd1d73d2ad55ae7… | data/manifest.json |
| Manifest class_counts | {"0": 60, "1": 60, "2": 60, "3": 60, "4": 60, "5": 60} | data/manifest.json |
| Commit | 0de65b1 — door17: finales Review (gpt-sol/astra) | git log --grep=door17 |
| Commit | 8307687 — door17: G1 GRÜN — License-Accept via POST /account/license/ (v3.5), beide Tokens accepted:true; kein Browser nötig | git log --grep=door17 |
| Commit | e95f812 — door17: G5 GRÜN — Owner-Entscheidung: keine Reserve (3-s-Fenster, keine Änderung) | git log --grep=door17 |
| Commit | 3329006 — door17: T2-Live-Belege (GIFs neu, loop_meta, eval_live.json = T2-Lauf) | git log --grep=door17 |
| Commit | 5ba9890 — door17: H-Live über Token_2 — identische Zahlen (acc 0.833, conf 0.925, hits 300/360); zweiter Token bestätigt REST-Pfad | git log --grep=door17 |
| Commit | e84f964 — door17: G4-MP4 (live_all.mp4, 12 Frames) + imageio-ffmpeg-Pin + gate_check erledigt | git log --grep=door17 |
| Commit | 1a71b7c — door17: G4-MP4 (live_all.mp4, 12 Frames) + imageio-ffmpeg-Pin + gate_check erledigt | git log --grep=door17 |
| Commit | 6bd6dc3 — door17: Paket N (Repro-End-to-End) — gate_check.md (G1-G7 Status + Beleg + Offene Items), README-Link; Repro dry-run/--no-live verifiziert (130 passed) | git log --grep=door17 |
| Commit | 7bd3fb7 — door17: Paket-K-Fix — _probe-Test mockt Client (T1-Tageslimit-429 machte Probe-Test flaky/live); FakeApi n_test aus Upload | git log --grep=door17 |
| Commit | 152f135 — door17: live_all.gif neu (Neigen-l/r sichtbar) + loop_meta | git log --grep=door17 |
| Evidenz-Stand | 2027-01-01T14:43:26Z | scripts/evidence.py |
