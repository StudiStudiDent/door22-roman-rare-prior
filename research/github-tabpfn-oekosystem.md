# TabPFN-Ökosystem auf GitHub — Recherche (Stand 30.12.2026)

Quellen: GitHub-Search/API, PriorLabs-Org, Blog `priorlabs.ai/blog-posts/tabpfn-4`, `docs.priorlabs.ai`, Kaggle-Tag `TabPFN`.

---

## 1. Repos der PriorLabs-Org (priorlabs.ai)

| Repo | Stars | Aktivität | Was |
|---|---|---|---|
| [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN) | 8.685 | pushed 22.12.26 | Kern-Modell; lokale Inferenz (PyTorch), Colab-Demos, Nature-Paper (Hollmann et al.) |
| [PriorLabs/tabpfn-time-series](https://github.com/PriorLabs/tabpfn-time-series) | 488 | pushed 28.12.26 | Zero-Shot-Time-Series-Forecasting (NeurIPS-Workshops) |
| [PriorLabs/tabpfn-extensions](https://github.com/PriorLabs/tabpfn-extensions) | 352 | pushed 11.12.26 | Community-Extensions: interpretability (SHAP), many_class, monotone, unsupervised (Imputation/Outlier), embedding, **image** (Bilder als Spalten, DINOv3), tabebm, pval_crt, bayesian_optimization |
| [PriorLabs/autofit](https://github.com/PriorLabs/autofit) | 267 | pushed 28.12.26 | Claude-Code-Plugin/Data-Science-Agent für Tabular-Prediction auf TabPFN-4 → **Door 10 (Predictive Agent)**, auch Kaggle-Challenge Door 3 |
| [PriorLabs/tabpfn-client](https://github.com/PriorLabs/tabpfn-client) | 265 | pushed 29.12.26 | API-Client (hosted), sklearn-kompatibel; meist genutzter Einstieg |
| [PriorLabs/relarena](https://github.com/PriorLabs/relarena) | 84 | pushed 23.12.26 | Offenes Benchmarking für Relational Learning → **Door 15 (TabPFN-Rel)** |
| [PriorLabs/awesome-tabpfn](https://github.com/PriorLabs/awesome-tabpfn) | 59 | pushed 29.06.26 | Kuratierte Liste: **215 Use Cases** (Healthcare 104, Energy 27, Industrial 41, Finance 9, Other 34) — beste Fundgrube für Paper/Repo-Referenzen |
| [PriorLabs/tabpfn-rel](https://github.com/PriorLabs/tabpfn-rel) | 45 | pushed 29.12.26 | Relational Harness: Feature Engineering via Deep Feature Synthesis, TabPFN als Backend; hostet TabPFN-4 (API) oder lokal TabPFN-3.5 → **Door 15** |
| [PriorLabs/R-tabpfn](https://github.com/PriorLabs/R-tabpfn) | 24 | 09.26 | R-Binding |
| [PriorLabs/tabpfn-cookbook](https://github.com/PriorLabs/tabpfn-cookbook) | 18 | pushed 28.12.26 | ~30 Notebooks: quickstart, TabPFN-4-vs-Baselines, Thinking-Mode, **relational_predictions**, **tabpfn_in_the_control_loop** (Robotics!), **tabpfn_with_images** (Multimodal), **pretrain_nanotabpfn** (Door 22), fraud detection, insurance, zomato |
| [PriorLabs/matsci-bo-bench](https://github.com/PriorLabs/matsci-bo-bench) | 5 | 20.12.26 | Bayesian Optimization in Materials Discovery (NeurIPS 2026 AI4Mat) |
| [PriorLabs/tabpfn-football-predictions](https://github.com/PriorLabs/tabpfn-football-predictions) | 8 | 06.26 | Demo |

**Offizieller MCP-Server:** Remote-MCP mit OAuth unter `https://api.priorlabs.ai/mcp/server` (Modell TabPFN-3.5-Plus), Integrationen für Claude, ChatGPT, Cursor, Codex CLI, n8n → [docs](https://docs.priorlabs.ai/agentic/mcp). Dazu neuer DeepLearning.AI-Kurs (Andrew Ng) "Tabular Foundation Models for Data Science Agents" → **Door 22**.

## 2. Drittparteien-Projekte / Integrationen

### Agenten & MCP (Door 10)
- [VELVRINN/orthomm-tabpfn4](https://github.com/VELVRINN/orthomm-tabpfn4) — Leak-freie multimodale Kompression (RoFE, Dual Vision + Qwen3-VL), Door-24-Eintrag, MulTaBench Core-40.
- [VELVRINN/tinsel-tabpfn4](https://github.com/VELVRINN/tinsel-tabpfn4) / [mario-koddenbrock/DOOR_10-predictive-agent](https://github.com/mario-koddenbrock/DOOR_10-predictive-agent) — "Tinsel": 4-Wege-Hybrid-Routing-Agent (System-One 0.17 ms + Gemini) → Door 10.
- [tmacleod/tabpfn_advent_day10](https://github.com/tmacleod/tabpfn_advent_day10) — Agent, der sich selbst testet, bevor er Vorhersagen macht ("Can We Pour Tomorrow?"), Python, aktiv (30.12.26) → Door 10.
- [WeBuildDatabases/tabpfn-advent-sprig-agent](https://github.com/WeBuildDatabases/tabpfn-advent-sprig-agent) — Router: SQL vs. Claude vs. TabPFN-Prognose je Frage.
- [parulnith/MeterLens](https://github.com/parulnith/MeterLens) — Stromzähler-Daten in natürlichem Englisch, pandas + TabPFN.
- [VectorInstitute/tabctx](https://github.com/VectorInstitute/tabctx) — Serving-Engine für mehrere Foundation Models inkl. TabPFN, MCP-fähig.
- [NeelayS/tabpfn-mcp](https://github.com/NeelayS/tabpfn-mcp), [dianaprior/table-predictions-skill](https://github.com/dianaprior/table-predictions-skill), [qasim418/flipscope](https://github.com/qasim418/flipscope), [prabhaingit/precedent](https://github.com/prabhaingit/precedent) — diverse MCP-Server/Agent-Skills um TabPFN.
- [TuanaCelik/predictive-agents-workshop](https://github.com/TuanaCelik/predictive-agents-workshop) (10★) — Workshop "Predictive Agents @ AI Dev NYC".
- [fawad-karimi/tabpfn-agentic-ml](https://github.com/fawad-karimi/tabpfn-agentic-ml) — TabPFN als Prediction-Layer für DS-Agenten.

### Robotics / Sensoren (Door 17)
- [nikikilbertus/duckpfn](https://github.com/nikikilbertus/duckpfn) (6★) — simulierter Roboter-Ente läuft per TabPFN-3.5-Joint-Kommandos; interaktives Notebook, vom Prior-Labs-Blog beworben.
- [kirill271204/Rowver](https://github.com/kirill271204/Rowver) — drei simulierte Mars-Rover teilen eine Fahr-Erfahrungstabelle; 128 Pfade in einem TabPFN-Pass (MuJoCo + Isaac Sim).
- [simon-bachhuber/tabpfn-sEMG-human-gesture-detection](https://github.com/simon-bachhuber/tabpfn-sEMG-human-gesture-detection) — sEMG-Armband, 84,7 % Genauigkeit über 4 ungelesene Personen, ohne Kalibrierung.
- [WahidSaeed/blindgrasp](https://github.com/WahidSaeed/blindgrasp) — Blindgriff-Roboterarm, TabPFN in-context; [ebeling-rump/puck-golf](https://github.com/ebeling-rump/puck-golf), [ebeling-rump/Hacklab](https://github.com/ebeling-rump/Hacklab) (Unitree A1), [shiinalight/Foresight](https://github.com/shiinalight/Foresight), [himanshu748/tabpfn-parcel-checkpoint](https://github.com/himanshu748/tabpfn-parcel-checkpoint) — weitere Roboter-/Sensor-Demos.
- Cookbook `tabpfn_in_the_control_loop.ipynb` — TabPFN im Regelkreis.

### SQL/Integration (sklearn, DuckDB, R, Plattformen)
- [DataZooDE/anofox-tabfm](https://github.com/DataZooDE/anofox-tabfm) (12★) — **DuckDB-Extension**: Zero-Shot-Classification/Regression direkt in SQL (`tabfm_classify(...)`), inkl. Claude-Code-Skills.
- [tidymodels/tabpfn](https://github.com/tidymodels/tabpfn) (39★) — R/tidymodels via reticulate; [PriorLabs/R-tabpfn](https://github.com/PriorLabs/R-tabpfn).
- [databricks-industry-solutions/tabpfn-databricks](https://github.com/databricks-industry-solutions/tabpfn-databricks) — Solution Accelerator für Databricks.
- TabPFN-4-Verfügbarkeit: Prior-Labs-API, demnächst Amazon SageMaker, Azure AI Foundry, SAP AI Core.

### Training / Fine-Tuning (Door 22)
- [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN) (247★) — "<500 LOC"-Reimplementierung, Pretraining auf Prior-Dumps (Figshare), arxiv 2511.03634 → Referenz für Door 22; Cookbook-Notebooks `pretrain_nanotabpfn*.ipynb`.
- [Caseinn/tabpfn4-nanotabpfn-prior-stress](https://github.com/Caseinn/tabpfn4-nanotabpfn-prior-stress) — Door-22-Eintrag: nanoTabPFN from scratch + Stress-Test des synthetischen Priors.
- [LennartPurucker/finetune_tabpfn_v2](https://github.com/LennartPurucker/finetune_tabpfn_v2) (82★), [yandex-research/tabpfn-finetuning](https://github.com/yandex-research/tabpfn-finetuning) (43★), [automl/Drift-Resilient_TabPFN](https://github.com/automl/Drift-Resilient_TabPFN) (32★).

### Multimodal (Door 24)
- [charlottebepbop/door24-multimodal](https://github.com/charlottebepbop/door24-multimodal) — Door-24-Eintrag (Text-/Bild-Kompression).
- [VELVRINN/orthomm-tabpfn4](https://github.com/VELVRINN/orthomm-tabpfn4) (s.o.) — "Smart Modality Routing Law" über 57 Benchmarks.
- Cookbook `tabpfn_with_images.ipynb`; tabpfn-extensions `image/`.

### Relational (Door 15)
- [mario-koddenbrock/DOOR_15-tabpfn-rel](https://github.com/mario-koddenbrock/DOOR_15-tabpfn-rel) — TabPFN-Rel auf rel-amazon User-Churn.
- [PriorLabs/relarena](https://github.com/PriorLabs/relarena) (Benchmarking) + [yandex-research/G2T-FM](https://github.com/yandex-research/G2T-FM) — Tabular FMs → Graph FMs (24★).

### Fachliche Wrapper
- [ersilia-os/chempfn](https://github.com/ersilia-os/chempfn) (35★) — Ensemble-Wrapper für Chemie-Datasets, sklearn-API, SMILES-Embeddings.
- [noahho/CAAFE](https://github.com/noahho/CAAFE) (208★) — LLM-gestützte Feature Engineering, auf TabPFN-Benchmarks gestützt.
- [david-rundel/tabpfn_iml](https://github.com/david-rundel/tabpfn_iml) (53★) — Interpretability; [sebhaan/TabPFGen](https://github.com/sebhaan/TabPFGen) (49★) — synthetische Daten.
- [Cloudy1225/Awesome-Prior-Data-Fitted-Networks](https://github.com/Cloudy1225/Awesome-Prior-Data-Fitted-Networks) (94★) — PFN-Papers-Sammlung.
- AI-sandbox [TabBioMed](https://github.com/AI-sandbox/TabBioMed) — TabPFN-4 als Benchmark-Baseline (94 Datasets, HF-Leaderboard).
- [MulTaBench PR #364](https://github.com/alanarazi7/MulTaBench/pull/364) — TabPFN-4 multimodaler Benchmark (merged, 17.12.26).

## 3. Kaggle, Blogposts, Papers

- **Kaggle-Tag [TabPFN](https://www.kaggle.com/code?tagIds=17199-TabPFN)**: u.a. Airline-Satisfaction-S6E10 (325k Kontext), MNIST mit TabPFN-3.5, Titanic mit Polars, Stellar Class, Bank Marketing.
- **Prior Labs Technical Report** ([tabpfn-4-preview](https://priorlabs.ai/technical-reports/tabpfn-4-preview)): 38 geschlossene Kaggle-Wettbewerbe mit je 1 Late Submission; TabPFN-4 hätte 14× gewonnen/gleichauf, Gold-Zone in 8/13 Prize-Money-Comps.
- **TabArena-Leaderboard (Dez. 2026)**: TabPFN-4-Thinking (xhigh) Elo 2.122 (Platz 2 gesamt), TabPFN-4-Plus 2.037.
- **Cookbooks** (docs.priorlabs.ai/cookbook): Credit-Card-Fraud (AUPRC 0.90 vs. Kaggle-XGBoost 0.83), Insurance (zero_inflated, Gini 0.35), TabPFN-4-vs-Baselines (10× schneller als 3.5 bei 400k Rows), Jev-vs-TabPFN-Routing, Hierarchical Forecasting.
- **Nature-Paper** [s41586-024-08328-6](https://www.nature.com/articles/s41586-024-08328-6) (TabPFN), nanoTabPFN-Paper [arxiv 2511.03634](https://arxiv.org/pdf/2511.03634).
- **awesome-tabpfn**: 215 dokumentierte Anwendungspaper — healthcare-lastig (NMR-Metabolomics-Pankreaskrebs, EEG-Seizure-Klassifikation, Radiomics), Industrial (BETON/Stahl, IIoT-Intrusion-Detection, Photonics-Sensing), Energy.
- **Advent-Community-Entries** (51 Repos im Suchindex "advent tabpfn"): u.a. [antonpstahl/advent-tabpfn4-door1](https://github.com/antonpstahl/advent-tabpfn4-door1) (10M-Kontext für Rare Events: Backblaze/Flight Delays), [fernandocucci/tabpfn4-flight-delays](https://github.com/fernandocucci/tabpfn4-flight-delays), [StudiStudiDent/*](https://github.com/StudiStudiDent/advent-tabpfn4-door10-agent) (doors 1/3/8/10), [parulnith/Advent_of-_TabPFN-4](https://github.com/parulnith/Advent_of-_TabPFN-4), [Rishab26/tabpfn-experiments](https://github.com/Rishab26/tabpfn-experiments), [vu1n/advent-of-tabpfn](https://github.com/vu1n/advent-of-tabpfn), [WeBuildDatabases/tabpfn-advent-thinking-budget](https://github.com/WeBuildDatabases/tabpfn-advent-thinking-budget).

## 4. Overlap-Matrix (Doors ↔ Community)

| Door | Thema | Beste Community-Referenzen |
|---|---|---|
| 10 | Predictive Agent | tmacleod/day10, VELVRINN Tinsel, autofit (offiziell), tabctx, MCP-Server-Ökosystem |
| 15 | Relational | tabpfn-rel (offiziell), relarena, DOOR_15-tabpfn-rel, G2T-FM, TabArena-Relational |
| 17 | Robotics/Sensors | duckpfn, Rowver, sEMG, blindgrasp, Hacklab, cookbook "in the control loop" |
| 22 | nanoTabPFN-Training | automl/nanoTabPFN, Caseinn-Stress-Test, cookbook pretrain_nanotabpfn, DeepLearning.AI-Kurs |
| 24 | Multimodal | VELVRINN OrthoMM, door24-multimodal, extensions/image, cookbook with_images, TabBioMed, MulTaBench |

## 5. Erkenntnisse / Ideenableitung

1. **Kontext ist der Hebel**: Viele Einträge spielen 10M Rows / Large-Context aus (Door-1-Repos, Backblaze, Smart Meters) — Vergleichsstudien "was kaufen 100k→10M Rows?" fehlen noch.
2. **Routing-Muster**: Mehrere Agenten-Projekte (Tinsel, Sprig, Jev-Cookbook) routen zwischen LLM/SQL/TabPFN — das ist im Kern Door 10; wiederverwendbares Pattern: Intent-Erkennung → Context-Fitting → Confidence/Leakage-Check.
3. **Robotics ist jung**: duckpfn/Rowver/sEMG zeigen TabPFN als Zero-Shot-Policy in Sim + realen Sensoren; eigene Pipeline (Drone/Roboter-Telemetrie → Tabelle → Prediction) kaum besetzt.
4. **SQL-nahe Integration** (anofox DuckDB, Databricks, tidymodels) = Muster für "TabPFN überall": Extension/UDF-Ansatz statt Python-Client.
5. **Leakage-Disziplin** ist bei Multimodal-Entries das dominante Qualitätskriterium (OrthoMM: "leak-free", Tinsel: "silent CSV leakage checks") — gute Learning für eigene Entries.
6. **nanoTabPFN** ist didaktisch gut zugänglich (<500 LOC, fertige Prior-Dumps); Door 22 = Training + Stress-Test des Priors (Caseinn) als Referenz.
