# Scoreboard · Roman rare-class prior (Door 22)

Holdout `2048` rows · context `128` rows · features `tE_helio, piE, extinction_F146` · labels 1S1L/1S2L/2S2L · seed 2404 · step 2000 · unweighted primary, `final_weight` sidecar.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| course | 0.9007 | 0.0861 | 0.3382 | 0.2122 | 0.4417 | 0.3310 | 0.7759 |
| course-step500 | 0.9106 | 0.1110 | 0.2647 | 0.1878 | 0.4287 | 0.3966 | 0.7773 |
| rare3 | 0.8944 | 0.0961 | 0.2624 | 0.1792 | 0.4176 | 0.3367 | 0.8076 |
| rare3-step500 | 0.8909 | 0.0838 | 0.2422 | 0.1630 | 0.4056 | 0.3378 | 0.8042 |
| context-dummy | — | — | — | — | 0.3333 | — | — |

Observed delta (rare3 − course, full holdout): AP_minor -0.032953 — primary (bootstrap CI [-0.052724, -0.009849], P(Δ>0)=0.003 = share of resamples, not a probability; conditioned on models/context).

Paired bootstrap mean (legacy view): AP_minor -0.0313 [-0.0527, -0.0098], P(Δ>0)=0.003. Macro-AP -0.0229 [-0.0369, -0.0085].

REST: skipped · n/a s · rows {"context": 128, "holdout": 2048} · model v4_default
