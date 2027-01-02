# Door 17 — Evidenz

Aus ``reports/*.json``, ``data/manifest.json`` und dem door17-Commit-Log generiert (``scripts/evidence.py``, Stand 2027-01-02T09:56:32Z). Fehlende Reports erscheinen als ``—`` mit Quellen-Vermerk.

| Metrik | Wert | Quelle |
| --- | --- | --- |
| Probe wall_s | 3.069 s | reports/predict_probe.json |
| Probe n_calls | 7 | reports/predict_probe.json |
| Probe probas_shape | [3, 5] | reports/predict_probe.json |
| Probe ts | 2027-01-02T10:53:17.568950 | reports/predict_probe.json |
| Probe checks | {"wall_s_under_10": true, "shape_matches": true, "classes_int": true} | reports/predict_probe.json |
| Loop-Demo episode.move_name | Nick | reports/loop_demo.json |
| Loop-Demo steps | 60 | reports/loop_demo.json |
| Loop-Demo wall_s | 1.544 s | reports/loop_demo.json |
| Loop-Demo probas_max (max) | 1.000 | reports/loop_demo.json |
| Multi-Run wall_total | 13.100 s | reports/loop_meta.json |
| Multi-Run wall_all_s | 18.068 s | reports/loop_meta.json |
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
| Eval-Live wall_total | 9.190 s | reports/eval_live.json |
| Eval-Live wall_all_s | 10.817 s | reports/eval_live.json |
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
| Commit | 73c3cc0 — door17: T2-Fallback als Code-Pfad (load_token_fallback, fallback_token=True) + 4 Tests (Review-P2, Outside-Review) | git log --grep=door17 |
| Commit | 75ef2d2 — door17: Outside-Review-Nachzug — Probe-Range + gate_check auf frischen Stand (2.1. 10:29, T1 ok) | git log --grep=door17 |
| Commit | 572c6d6 — door17: Outside-Voice-Review (Astra/GPT-Sol) - judge_ready true | git log --grep=door17 |
| Commit | fd96a88 — door17: T1-Tageslimit-Check direkt — Probe T1 ok (wall_s 2.541 s, 7 Calls), kein Switch nötig; gate_check/evidence/test_readme nachgezogen | git log --grep=door17 |
| Commit | 366d33d — door17: 3. T2-Lauf (Probe 2.021 s, Live wall_total 13.1 s, Eval-Live 9.19 s — Kerne identisch) + README/gate_check-Ranges + test_readme-Ranges mitgezogen | git log --grep=door17 |
| Commit | 84e56ce — door17: Review-Nachzug (0de65b1) — README-Ergebnisse neu aus Artefakten (1.1.2027, T2-Lauf, Walls als Range), gate_check-Stand/Messwerte, evidence.py regeneriert, .env.example + Determinismus-Hinweis | git log --grep=door17 |
| Commit | 09aa8ab — door17: Review-Nachzug (0de65b1) — README-Ergebnisse neu aus Artefakten (1.1.2027, T2-Lauf, Walls als Range), gate_check-Stand/Messwerte, evidence.py regeneriert, .env.example + Determinismus-Hinweis | git log --grep=door17 |
| Commit | 0de65b1 — door17: finales Review (gpt-sol/astra) | git log --grep=door17 |
| Commit | 8307687 — door17: G1 GRÜN — License-Accept via POST /account/license/ (v3.5), beide Tokens accepted:true; kein Browser nötig | git log --grep=door17 |
| Commit | e95f812 — door17: G5 GRÜN — Owner-Entscheidung: keine Reserve (3-s-Fenster, keine Änderung) | git log --grep=door17 |
| Evidenz-Stand | 2027-01-02T09:56:32Z | scripts/evidence.py |
