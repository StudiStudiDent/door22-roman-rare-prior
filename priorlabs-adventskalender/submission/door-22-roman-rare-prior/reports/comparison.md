# Scoreboard · Roman rare-class prior (Door 22)

Holdout `2048` rows · context `128` rows · features `tE_helio, piE, extinction_F146` · labels 1S1L/1S2L/2S2L · seed 2402 · step 2000 · unweighted primary, `final_weight` sidecar.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| course | 0.9056 | 0.0826 | 0.2941 | 0.1884 | 0.4274 | 0.3986 | 0.7671 |
| course-step500 | 0.9104 | 0.0941 | 0.2704 | 0.1822 | 0.4249 | 0.3737 | 0.7944 |
| rare3 | 0.8984 | 0.0866 | 0.2962 | 0.1914 | 0.4271 | 0.3333 | 0.8086 |
| rare3-step500 | 0.7982 | 0.0665 | 0.2139 | 0.1402 | 0.3595 | 0.3333 | 0.8086 |
| tabpfn4 | 0.9647 | 0.1873 | 0.5166 | 0.3519 | 0.5562 | 0.3435 | 0.8120 |
| tabpfn4-step500 | n/a | n/a | n/a | n/a | n/a | n/a | n/a —  |
| context-dummy | — | — | — | — | 0.3333 | — | — |

Observed delta (rare3 − course, full holdout): AP_minor +0.003047 — primary (bootstrap CI [-0.017323, +0.020235], P(Δ>0)=0.578 = share of resamples, not a probability; conditioned on models/context).

Paired bootstrap mean (legacy view): AP_minor +0.0021 [-0.0173, +0.0202], P(Δ>0)=0.578. Macro-AP -0.0011 [-0.0141, +0.0113].

REST: ok · 1.616 s · rows {"context": 128, "holdout": 2048} · model /app/tabpfn_models/tabpfn-v4-20261116.safetensors · settings_hash 635b4c87b2d1c177bd547cfd53e51381cc48c6db66e6cf206b3b7fe09263b56c

## Pairing (rare3 − course, Seed-Paare 2402–2404; beobachtete Deltas, keine Populations-CI — Voice §1)

| Seed | Δ AP_minor [CI95] | Δ Macro-AP [CI95] | Δ Weighted-F1 [CI95] | Δ BalAcc [CI95] |
|---|---|---|---|---|
| 2402 | +0.0030 [−0.0173, +0.0202] | −0.0004 [−0.0141, +0.0113] | −0.0143 [−0.0290, −0.0003] | −0.0653 [−0.0867, −0.0456] |
| 2403 | −0.0020 [−0.0164, +0.0119] | −0.0031 [−0.0133, +0.0065] | −0.0057 [−0.0166, +0.0051] | −0.0228 [−0.0401, −0.0066] |
| 2404 | −0.0330 [−0.0527, −0.0098] | −0.0241 [−0.0369, −0.0085] | +0.0094 [+0.0031, +0.0162] | +0.0057 [−0.0060, +0.0163] |
| Mittel [Min, Max] | −0.0106 [−0.0330, +0.0030] | −0.0092 [−0.0241, −0.0004] | −0.0035 [−0.0143, +0.0094] | −0.0275 [−0.0653, +0.0057] |

Quellen: `reports/pairs.json` (Aggregat, `no_population_ci: true`), `reports/pairs/seed-<s>/scoreboard.json`. CI = Bootstrap-CI je Paar (B aus Eval-Manifesten); Zeilen = beobachtete Δ, Signifikanz nur je Paar, nicht über Paare aggregiert. Vollruns: course/seed-2403 377.583 s, course/seed-2404 382.576 s (device mps, 2000 Updates, finite_loss).
