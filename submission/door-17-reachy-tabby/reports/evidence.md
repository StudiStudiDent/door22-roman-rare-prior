# Door 17 — Evidenz

Aus ``reports/*.json``, ``data/manifest.json`` und dem door17-Commit-Log generiert (``scripts/evidence.py``, Stand 2027-01-01T12:16:04Z). Fehlende Reports erscheinen als ``—`` mit Quellen-Vermerk.

| Metrik | Wert | Quelle |
| --- | --- | --- |
| Probe wall_s | 2.822 s | reports/predict_probe.json |
| Probe n_calls | 7 | reports/predict_probe.json |
| Probe probas_shape | [3, 5] | reports/predict_probe.json |
| Probe ts | 2027-01-01T13:07:25.642395 | reports/predict_probe.json |
| Probe checks | {"wall_s_under_10": true, "shape_matches": true, "classes_int": true} | reports/predict_probe.json |
| Loop-Demo episode.move_name | Nick | reports/loop_demo.json |
| Loop-Demo steps | 60 | reports/loop_demo.json |
| Loop-Demo wall_s | 1.544 s | reports/loop_demo.json |
| Loop-Demo probas_max (max) | 1.000 | reports/loop_demo.json |
| Multi-Run wall_total | 15.505 s | reports/loop_meta.json |
| Multi-Run wall_all_s | 20.612 s | reports/loop_meta.json |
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
| Eval-Live wall_total | 14.520 s | reports/eval_live.json |
| Eval-Live wall_all_s | 16.394 s | reports/eval_live.json |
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
| Commit | 0dfb924 — door17: Paket N (Repro-End-to-End) — gate_check.md (G1-G7 Status + Beleg + Offene Items), README-Link; Repro dry-run/--no-live verifiziert (130 passed) | git log --grep=door17 |
| Commit | 7bd3fb7 — door17: Paket-K-Fix — _probe-Test mockt Client (T1-Tageslimit-429 machte Probe-Test flaky/live); FakeApi n_test aus Upload | git log --grep=door17 |
| Commit | 152f135 — door17: live_all.gif neu (Neigen-l/r sichtbar) + loop_meta | git log --grep=door17 |
| Commit | bf4edcd — door17: expert.parquet neu gebaut (data_hash-Change, Moves unterscheidbar) | git log --grep=door17 |
| Commit | cd29c93 — door17: Neigen-l/r/Pause-Identitaet behoben (pose_to_head_joints x/y-Kopplung + make_episode head_yaw) — Moves jetzt visuell unterscheidbar | git log --grep=door17 |
| Commit | c6136ee — door17: Paket L (README) + M (Evidenz) | git log --grep=door17 |
| Commit | 5366570 — door17: Paket K (Verifikation + Repro) | git log --grep=door17 |
| Commit | f818ac1 — door17: Paket H (Closed-Loop-Eval) | git log --grep=door17 |
| Commit | ba94821 — door17: Paket E (REST-Probe) + F (Loop-Runner) | git log --grep=door17 |
| Commit | 95478c0 — door17: Paket C (Expert-Policy) + D (Dataset+Manifest) | git log --grep=door17 |
| Evidenz-Stand | 2027-01-01T12:16:04Z | scripts/evidence.py |
