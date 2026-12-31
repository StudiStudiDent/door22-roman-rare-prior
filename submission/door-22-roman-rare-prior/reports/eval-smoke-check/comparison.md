# Scoreboard · Roman rare-class prior (Door 22)

Holdout `2048` rows · context `128` rows · features `tE_helio, piE, extinction_F146` · labels 1S1L/1S2L/2S2L · seed 2402 · step 25 · unweighted primary, `final_weight` sidecar.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| course | 0.8106 | 0.0740 | 0.2124 | 0.1432 | 0.3657 | 0.3333 | 0.8086 |
| rare3 | 0.7916 | 0.0619 | 0.2037 | 0.1328 | 0.3524 | 0.3333 | 0.8086 |

Paired delta (rare3 − course, bootstrap 1000, seed 2202): AP_minor -0.0104 [-0.0162, -0.0044], P(Δ>0)=0.000. Macro-AP -0.0135 [-0.0230, -0.0042].

REST: skipped · n/a s · rows {"context": 128, "holdout": 2048} · model v4_default
