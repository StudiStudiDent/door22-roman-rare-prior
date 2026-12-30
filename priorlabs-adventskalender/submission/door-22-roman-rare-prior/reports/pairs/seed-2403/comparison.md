# Scoreboard · Roman rare-class prior (Door 22)

Holdout `2048` rows · context `128` rows · features `tE_helio, piE, extinction_F146` · labels 1S1L/1S2L/2S2L · seed 2403 · step 2000 · unweighted primary, `final_weight` sidecar.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| course | 0.8993 | 0.0887 | 0.2987 | 0.1937 | 0.4289 | 0.3553 | 0.7715 |
| course-step500 | 0.9079 | 0.1089 | 0.2800 | 0.1945 | 0.4323 | 0.3686 | 0.7974 |
| rare3 | 0.8938 | 0.0925 | 0.2910 | 0.1918 | 0.4258 | 0.3325 | 0.8066 |
| rare3-step500 | 0.8465 | 0.0758 | 0.2686 | 0.1722 | 0.3970 | 0.3333 | 0.8086 |
| context-dummy | — | — | — | — | 0.3333 | — | — |

Observed delta (rare3 − course, full holdout): AP_minor -0.001961 — primary (bootstrap CI [-0.016425, +0.011911], P(Δ>0)=0.351 = share of resamples, not a probability; conditioned on models/context).

Paired bootstrap mean (legacy view): AP_minor -0.0028 [-0.0164, +0.0119], P(Δ>0)=0.351. Macro-AP -0.0037 [-0.0133, +0.0065].

REST: skipped · n/a s · rows {"context": 128, "holdout": 2048} · model v4_default
