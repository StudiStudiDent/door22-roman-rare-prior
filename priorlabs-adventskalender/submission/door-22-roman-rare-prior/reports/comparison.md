# Scoreboard · Roman rare-class prior (Door 22)

Holdout `2048` rows · context `128` rows · features `tE_helio, piE, extinction_F146` · labels 1S1L/1S2L/2S2L · seed 2402 · step 2000 · unweighted primary, `final_weight` sidecar.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP_minor | Macro-AP | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| course | 0.9056 | 0.0826 | 0.2941 | 0.1884 | 0.4274 | 0.3986 | 0.7671 |
| rare3 | 0.8984 | 0.0866 | 0.2962 | 0.1914 | 0.4271 | 0.3333 | 0.8086 |
| tabpfn4 | 0.9647 | 0.1873 | 0.5166 | 0.3519 | 0.5562 | 0.3435 | 0.8120 |

Paired delta (rare3 − course, bootstrap 1000, seed 2202): AP_minor +0.0023 [-0.0170, +0.0203], P(Δ>0)=0.590. Macro-AP -0.0009 [-0.0139, +0.0115].

REST: ok · 1.714 s · rows {"context": 128, "holdout": 2048} · model /app/tabpfn_models/tabpfn-v4-20261116.safetensors
