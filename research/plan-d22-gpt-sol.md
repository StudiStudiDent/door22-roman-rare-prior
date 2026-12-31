# Door 22 · Roman Rare-Class Prior · Implementierungsplan

**Abgabe:** 12.01.2027, 23:59 CET; intern bis 20:00 CET. **Arbeitsordner:** `priorlabs-adventskalender/submission/door-22-roman-rare-prior/` relativ zum Git-Root `~/Documents/hobby`. Alle folgenden Artefaktpfade sind relativ zum Arbeitsordner. **Stand:** Plan, keine Trainings- oder Eval-Ergebnisse.

## 1. Was wir zeigen

Zwei nanoTabPFN-Modelle auf dem Laptop von Zufallsgewichten an trainieren. Nur die Regel für Klassengrenzen in synthetischen Dreiklassentabellen ändern. **Hypothese:** Ein Prior, der regelmäßig Tabellen mit zwei kleinen Klassen erzeugt, verbessert die mittlere One-vs-Rest Average Precision (AP) der beiden selteneren Simulationsklassen in RMDC26. Gemessen wird mit identischen gelabelten Kontextzeilen und identischem Holdout. Ein Null- oder Negativbefund ist ein gültiges Ergebnis; TabPFN-4 ist Referenz, nicht Zielmarke.

**Was das nicht zeigt:** RMDC26 simuliert den Roman Galactic Bulge Survey. Das Modell klassifiziert Simulator-Metadaten, keine beobachteten Lichtkurven, keine echten Teleskopdaten und keine Planeten im laufenden Betrieb. Der Prior modelliert Klassenknappheit, nicht Anomalieformen oder Beobachtungslücken. Die drei kleinen realen Kursdatensätze bleiben im Scoreboard: [Door 22](doors-fulltext.txt#L329) verlangt den Vergleich auf mehreren kleinen realen Datensätzen; RMDC26 allein genügt nicht.

## 2. Datenvertrag · A produziert, D konsumiert

| Zweck | Vertrag |
|---|---|
| Quelle | [RGES-PIT/MachineLearning](https://huggingface.co/datasets/RGES-PIT/MachineLearning), CC0-1.0, Revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`. Nur `RMDC26_ML_Data_meta.parquet` (~149 MB laut HF). `hf_hub_download(repo_type="dataset", filename=…, revision=…)` ohne Token zuerst, lokal DuckDB mit Spaltenprojektion. Fallback: revisionsfester `/resolve/`-Download, SHA-256 und Größe prüfen. Kein `snapshot_download`, kein `_obs`-Scan, kein Epoch-Join. |
| Hauptlabel | Exakt `RMDC26_1S1L_ML → 0`, `RMDC26_1S2L_ML → 1`, `RMDC26_2S2L_ML → 2`. Unbekannte Labels stoppen den Build. Die öffentliche Dataset-Karte zeigt 299.466 / 31.633 / 41.556 als Beispielausgabe, abweichend von den Vorabzahlen; verbindlich sind A's `COUNT(*)` und gewichtete Summen der gepinnten Revision. |
| Feature-Allowlist, in dieser Reihenfolge | **`tE_helio`, `piE`, `extinction_F146`**. Drei numerische Größen, passend zur synthetischen Eingabebreite. Keine Spalte nach Score auswählen. Alle drei sind Simulator-Metadaten, keine garantierten Messgrößen. Für den Hauptlauf nur Zeilen mit drei endlichen Float32-Werten; Ausfälle samt Klassenzählung vor/nach Filter ausweisen. Keine Imputation oder Missingness-Indikatoren. Bei klassenspezifischer Kodierung/Sentinels oder >5 % Ausschluss in einer Klasse: A stoppt und eskaliert vor der Freigabe. |
| Nur Audit / Sidecar | `event_id`, `name`, `EventID`, `SubRun`, `Field`, `sim_label`, `final_weight`, `ObsGroup_0_chi2`, `is_out_of_season`. Keine IDs, Saison-/Fitflags, Zielproxies (`Planet_*`, `Source2_*`, `Source_Is_Binary`) oder weiteren Truth-Felder in `X`. `u0lens1` und `t0lens1` bewusst ausschließen: GULLS-Koordinatentransformation kann Simulationsregime verraten. Auch die Allowlist kann Simulator-Artefakte tragen; A prüft per Klasse Quantile, Null/Nullwert/Sentinels und exakte Feature-Duplikate. |
| Gruppierung & Stichprobe | Sortiere nach `event_id`; keine Null-/doppelten Primärschlüssel. Gruppenschlüssel `(Field, SubRun)` (endliche Werte, keine stillen Nullgruppen); A prüft, ob Roh-`EventID`/`name` nachweislich Simulationen über Gruppen hinweg verbinden, und prüft exakte Allowlist-Duplikate. Nachweislich gleiche Events nicht trennen; zusätzlich Holdout-Zeilen entfernen, deren Float32-Feature-Tupel im Kontext-Pool vorkommen, und Verluste zählen. `GroupShuffleSplit(test_size=0.25)` auf deterministischer Eingabereihenfolge: erster gültiger Seed aus 22–31, gewählt nur anhand Daten-/Supportchecks, nicht anhand von Scores. Mindestens drei Gruppen in jedem Pool. Kontext: 128 ohne Zurücklegen per `StratifiedShuffleSplit(train_size=128, random_state=2201)` aus Kontext-Pool, mit dessen natürlichen Anteilen und mindestens 5 pro Klasse. Holdout: 2.048 Zeilen gleichverteilt ohne Zurücklegen aus Holdout-Pool (`default_rng(2202)`), mindestens 50 pro Klasse. Wenn kein Seed die Gates erfüllt: kein stiller Row-Split; Gruppenschlüssel mit Owner klären und Vertrag vor Eval aktualisieren. |
| Ausgabe | `data/roman_context.parquet`, `data/roman_test.parquet`, `data/splits.parquet` (`event_id,group_id,split,position` für die ausgewählten Zeilen), `reports/data_audit.json`. Feature-/Label-/Sidecar-Spalten explizit trennen, ausgewählte Reihenfolge via `position` fixieren. Audit: Revision, Quell- und Split-Hashes, Gruppen-/Zeilenzahlen, Null-/Duplikat-Checks, rohe und gewichtete Shares im Gesamtbestand, nach Feature-Filter und pro Split. `final_weight` nie in `X`, Kontextsampling, Loss oder REST-Payload. |

**Anomalien / Saison.** Primär sind alle drei Klassen enthalten, unabhängig von Saison oder χ². Separate Score-Zeilen in/out of season nur bei ≥20 Fällen je Klasse pro Slice, sonst Counts und `n/a`; fehlende Flags separat zählen. Optionaler binärer Probe-Task **nur** innerhalb `1S2L` und `2S2L` mit endlichem `ObsGroup_0_chi2`: `y = (ObsGroup_0_chi2 > 160)`. Laut Datensatzkarte hat χ² für `1S1L` eine andere Definition; die Klasse darf hier weder als Negativsatz noch als Teil eines vorgeschalteten Filters mit vorhergesagten Labels dienen. Aus den eingefrorenen Gruppenpools einen eigenen festen 128er Kontext (native Anteile) und bis zu 2.048 zufällige Testzeilen ziehen, Seeds 2203/2204, gleiche Allowlist; nur mit ≥5 Kontext- und ≥50 Testfällen je Binärklasse, sonst weglassen. Keine neue Modellvariante; beide bestehenden Checkpoints mit 2 Logits. Das ist ein Truth-Proxy, kein Timing-/Detektionsbenchmark. [BinML](https://arxiv.org/abs/2612.04300) nutzt partielle Lichtkurven und andere Labels/Prävalenzen; seine AP-Zahlen gehören nicht in unsere Vergleichstabelle.

## 3. Genau ein Change · B und C

**Baseline `course`:** [offizielles Kurs-Cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn), Notebook `notebooks/pretrain_nanotabpfn.ipynb` auf `e1af3bef59872eaff2fe241538ab70dc49138c80`. Architektur nach [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN) (Referenz-SHA `6071eec58a1a3225854480125001d5a62e279f6d`), aber das dreiklassenfähige Kursrezept als tatsächliche Baseline. Nicht das binäre Figshare-HDF5-Rezept aus Upstream `train.py`; der Kursgenerator läuft lokal und on-the-fly, ohne Download oder HF-Gating für den Prior.

**Variante `rare3`:** Nur die Rang-Cuts für `num_classes == 3` ersetzen. Kurs zieht zwei Quantile in `[.15,.85)`, sortiert sie und macht daraus `cuts`. Variante nutzt denselben unsortierten ersten Uniform-Draw `u` *vor* der Kurs-Skalierung und setzt `major_slot = floor(3*u)`. Bei 50 Zeilen sind die Cut-Paare für Slots 0/1/2 entsprechend `(40,45)`, `(5,45)`, `(5,10)`. Das erzeugt jeweils 40/5/5, wobei das breite Intervall links, mittig oder rechts liegen kann. Binärtabellen behalten exakt die Kurs-Cuts. Gleiche Features, latenter Score, MLP/Rauschen, Klassen-ID-Permutation, Kontextgrenze und RNG-Ziehungen; keine zusätzlichen Draws und keine Garantie, dass jede Klasse in jedem synthetischen Kontext vorkommt. Die Quantilregel ändert die Klassenanteile **über** die Ranggrenzen, nicht durch Resampling oder Loss-Gewichte. Auch die Kursbaseline kann bereits Schieflage erzeugen: Histos beider Priors zeigen statt „balanced vs. imbalanced“ zu behaupten.

| Fest für beide | Wert |
|---|---|
| Modell | 192 Embedding, 6 Heads, MLP 768, 6 Layers, 3 Logits (Kurs). |
| Pretraining | 80 × 25 Updates, Batch 50, je Tabelle 50 Zeilen × 3 Features; AdamW Schedule-Free, LR `1e-4`, Weight Decay 0, Clip 1, Cross-Entropy nur auf maskierten Query-Zeilen. FP32. |
| Paare | Seeds `2402, 2403, 2404`; gleiche Initialgewichte je Paar, separater deterministischer CPU-Prior-RNG mit Kursregel `seed + epoch`; Reset pro Modus. Gleicher Device- und Softwarepfad pro Paar, kein RMDC26 im Pretraining und keine Auswahl nach realen Scores. |
| Checkpoints | `checkpoints/{course,rare3}/seed-{seed}/step-{500,2000}.pt`; Snapshot im `optimizer.eval()`-Zustand zusammen mit `model.eval()`, danach für weitere Updates beide zurück auf `train()`. `reports/train/{mode}-seed-{seed}.jsonl`: tatsächlich absolvierte Updates, Epochen-Loss, synchronisierte Train-Wandzeit und Gesamtzeit, Device/Hardware/Pins/Config-Hash. Gewichte als `state_dict`, SHA-256 im Manifest. |
| Geräte-Gate | 25 Updates MPS inkl. Snapshot/Reload und drei Klassen testen; bei Op-Fehler, NaN oder >45 min hochgerechneter Zeit pro Vollrun auf freie Colab-CUDA-Laufzeit mit gleichem Rezept, CPU für Smoke/Notfall. 4 min auf M4 Max sind Cookbook-Angabe, kein vorab gemessenes Budget. Bei Zeitnot zuerst weitere Seeds streichen: Seed 2402 immer als vollständiges Paar, weitere nur paarweise. |

## 4. Evaluation · D

- **Hauptvergleich:** ungegewichtetes `AP_minor = (AP(1S2L) + AP(2S2L)) / 2` bei 2.000 Updates, `average_precision_score` je One-vs-Rest-Klasse, gleiche IDs/Features/Klassenreihenfolge. Pro Modell pro Klasse AP, Recall (argmax), Anzahl und Prävalenz; zusätzlich Macro-AP, Balanced Accuracy, Accuracy und Confusion-Matrix. Kontext-Prävalenz-Dummy als Plausibilitätsanker, optional ungewichtete logistische Regression mit Kontext-only Scaling. Keine Testschwellen oder Test-Features zur Modellauswahl.
- **Gewichtete Sicht:** dieselben Predictions, `sample_weight=final_weight` für gewichtete AP und Recall; daneben gewichtete Klassenanteile `Σw_c/Σw`, effektive Stichprobengröße `(Σw)²/Σw²` insgesamt und je Klasse. Nichtendliche/negative Gewichte nur aus der gewichteten Sicht ausschließen und zählen; Nullgewichte sind zulässig; bei fehlender gewichteter Positiv-/Negativmasse oder Klassen-ESS <20 betreffende Zeilenmetrik `n/a`. Keine Gewichts-Neuzuordnung oder erneutes Fit. Gewichte illustrieren eine andere Populationsmischung, keinen unverzerrten Roman-Yield.
- **Ablation 1 – Schritte:** `course` vs. `rare3` nach 500 statt 2.000 Updates, aus denselben Trainingsläufen. Beide Schrittstände zeigen; keine Auswahl des besseren Checkpoints.
- **Ablation 2 – Eval-Set:** dieselben finalen Gewichte auf Iris, Wine und Breast Cancer (scikit-learn, stratifiziert 50/50, Seed 42, originale Features, alle Klassen im Kontext); je Dataset ROC-AUC (binär bzw. macro OvR) und Macro-AP. Kurskontrollen und RMDC26 nicht zu einem Score mischen. Saison-Slices ergänzen die Diagnose, ersetzen sie nicht.
- **Interpretation:** gepaarte Seed-Deltas (`rare3 − course`) auf exakt denselben Testzeilen, Mittelwert und Min/Max; kleine Seed-Streuung ist kein Populationsintervall. „Verbesserung auf diesem Split“ nur bei positivem mittlerem Delta und transparentem Seed-/Klassenbild; bei Vorzeichenwechsel ausdrücklich „seed-abhängig“, bei einem Paar „Einzellauf“. Kein Ranking nach gewichtetem statt ungewichtetem Ergebnis umdrehen.
- **Nano-Inferenz:** `fit` speichert nur Kontext; `predict_proba` im Eval-Modus FP32, feste Query-Blöcke à 128, Kontext unverändert. Chunking auf Fixture gegen ungeteilten Forward testen (gleiche Klassen, `atol=1e-5` bei CPU). Der Kontext ist absichtlich klein; 2.048 Queries sind keine 2.048 Kontextzeilen. Zeit und Hardware getrennt für Pretraining und Inferenz; für REST Upload/Fit/Predict als Wandzeit, nicht als lokaler Geschwindigkeitsvergleich.
- **REST-Referenz:** öffentlicher RMDC26-Hauptsplit, dieselben 128/2.048 Zeilen und drei Spalten; nur `X_context`, `y_context`, `X_query` übertragen, keine IDs, Gewichte oder Testlabels. `.env` mit `TABPFN_TOKEN` (gitignored); optional `--with-rest`. [REST-Quickstart](https://docs.priorlabs.ai/api/rest-quickstart): `/tabpfn/get_settings`, signierte Train-/Test-Uploads, `/tabpfn/fit` mit `v4_default`, `/tabpfn/predict` mit `output_type="probas"` bzw. dokumentiertes Status-Polling; kein Thinking. Limits und Kostenschätzung vor Upload prüfen, zuerst 16 Query-Zeilen als Auth-/Klassenreihenfolge-Smoke. Wahrscheinlichkeiten in 0/1/2 umordnen; bei nicht belegbarer Spaltenreihenfolge kein Score. Logge Modell-ID, Settings-/Input-Hash, Status, Zeiten und Quote, keine Secrets/URLs. Zeitlimit 45 min für Integration/Smoke; bei Key-, Quota- oder Vertragsblocker `n/a` mit Grund. Keine stille 3.5-Substitution.

## 5. Arbeitsaufträge A–F

Qwen-Subagents bekommen jeweils diese Spezifikation plus die angegebenen Inputs. **A ∥ B**, C nach B; D darf parallel mit Fixtures starten, realer Lauf erst nach A/B/C. E kann Textgerüst und Videoablauf parallel entwerfen, keine Scores erfinden. **F integriert** und besitzt gemeinsame Runner/README-Check, kein paralleles Bearbeiten derselben Dateien. Owner besitzt Login, Videoaufnahme und Abgabe. Schätzungen: Arbeitszeit, ohne lange Geräte-/Netz-Wartezeiten.

| Paket / Ziel | Inputs | Outputs (eigener Schreibbereich) | Abnahme | Aufwand |
|---|---|---|---|---:|
| **A · RMDC26 und Splits** | §2, HF-Revision, CC0-Karte | `src/data.py`, `tests/test_data.py`, `data/*.parquet`, `reports/data_audit.json` | Gepinnte Meta-Datei verarbeitet; eindeutige IDs/kein Group-Overlap; Support-Gates, Feature-Audit und Counts/Weights nachvollziehbar; zweiter Export ergibt identisches ID-/Feature-Manifest; kein `_obs`-Zugriff. | 2–3 h |
| **B · Kursbaseline & Harness** | §3, gepinntes Cookbook; keine Roman-Eingabe | `src/model.py`, `src/train.py`, `src/prior_course.py`, `configs/train.json`, `requirements.lock`, `tests/test_train.py`, Kurs-Checkpoints und Logs | CPU-Smoke und Vollrun Seed 2402; finite Loss/Probas, alle drei Labels, test labels nie im Forward; CPU-Referenzbatch gegen Notebook bei gleicher RNG-Sequenz; Reload von eval-Snapshot reproduziert Fixture-Probabilities. | 3–4 h |
| **C · Eine Prior-Regel** | B-Schnittstelle, §3; D darf keine Scores zum Tunen liefern | `src/prior_rare3.py`, `tests/test_prior.py`, `reports/prior_audit.json`, `reports/prior_pair.png`, Rare3-Checkpoints und Logs | ≥1.000 gepaarte synthetische Tabellen: gleiche `x`, gleiche Kontextgrenze, gleicher RNG-Endzustand und identische `y` auf binären Tabellen; sortierte Counts `5,5,40` für alle 3er-Tabellen der Variante. Differenz der effektiven Run-Config nur `prior_mode`; Vollrun 2402 plus verfügbare Paare. | 2–3 h |
| **D · Scoreboard** | A's Parquet/Manifest, B/C-Checkpoints, §4; REST optional | `src/evaluate.py`, `src/tabpfn4_rest.py`, `tests/test_eval.py`, `reports/predictions.parquet`, `reports/metrics.csv`, `reports/comparison.md`, `reports/eval_manifest.json`, `reports/rest_status.json` | Lokal ohne Key lauffähig; Prediction-Schema `dataset,split,mode,seed,step,row_id,p0,p1,p2` (`p2` null binär), jede erwartete Zeile genau einmal, endliche normierte Probabilitäten und korrekte Klassenordnung; reproduzierbare Metriken aus Predictions + Labels/Weights per ID; beide Ablationen; REST real validiert oder `n/a` mit Grund. | 3–4 h |
| **E · Judge-Paket** | Briefing, C-Plot, D-Tabellen, F-Manifest | `README.md`, `docs/video-script.md`, `docs/submission-copy.md`, `LICENSES.md` | „Start here“ mit Video-Link, Ergebnis/Limit, exakter Prior-Diff, Setup und echten Timings. Quellen/Lizenzen für Kurscode, RMDC26 und Checkpoints prüfen und Credits übernehmen; keine unverifizierten Daten-/Gewichtelinks. Owner hat fertige Copy fürs Portal. | 2–3 h |
| **F · Repro & Abgabepuffer** | A–E; sauberer Checkout, MPS bzw. freie Colab-Runtime | `Makefile`, `.gitignore`, `.env.example`, `reports/repro.md`, `reports/weights.sha256` | Clean-venv `make smoke`; primäres Paar aus Checkpoints erneut auswerten, Hashes/Zeilen/Delta abgleichen; Re-run eines 25-Step-Trainings ohne Secrets; öffentliche Repo-/Gewichte-/Video-Links in abgemeldetem Browser prüfen, Door-22-Eintrag nach Save neu laden. Falls Score-Delta null/negativ: genauso publizieren. | 2–3 h + Puffer |

**CLI-Vertrag** (F verdrahtet; A–D nutzen `python -m src.…`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
make smoke            # lokale Fixtures; kein Netz, kein REST, kein Meta-Download
make data             # nur revisionsfeste Meta-Datei
make train            # course/rare3, feste Seeds; DEVICE=mps bzw. cuda/cpu
make eval             # lokale Haupt-/Kontrollmetriken aus fertigen Checkpoints
make eval-rest        # optionaler v4_default-Referenzlauf
```

F loggt Python-/Paket-/Torch-/OS-Version, Chip/Device, Upstream-SHAs, Konfig-/Split-/Gewichte-Hashes, Threads und Zufallsseeds. MPS/CUDA nicht als bitgenau gleich versprechen. `.venv/`, `.env`, HF-/rohe Daten-Caches und große Ausgaben nicht in Git. Small reports, Repro-Skripte, Configs und Manifest in Git; eval-fähige Gewichte für beide Modi mindestens Seed 2402 als Release-Assets (nach Lizenzprüfung), mit lesbarer Anleitung und Hashes. Veröffentlichte Artefakte nicht mit Datenverfügbarkeit verwechseln: `make data` erzeugt die Splits neu.

## 6. Video · 60–90 Sekunden, drei Szenen

| Zeit | Bild und Erklärung |
|---|---|
| 0–20 s | Roman-Ziel und drei Balken aus A: eine häufige und zwei seltenere Simulator-Klassen, raw vs. `final_weight` in getrennten Balkensätzen. „Das sind simulierte Metadaten, keine beobachteten Kurven.“ |
| 20–50 s | Dasselbe synthetische `X` und derselbe latente Score zweimal, daneben Kurs-Cuts vs. 40/5/5. Animiert/markiert: bekannte Kontextlabels links, verdeckte Labels rechts. „Beim Pretraining lernen die Gewichte, aus Beispielen eine Regel abzuleiten. Bei Roman geben wir nur neue Beispiele in den Kontext; kein Nachtrainieren.“ Reale Konsole oder als Replay markierter Mitschnitt mit gemessenem Device und Dauer. |
| 50–85 s | Aus D erzeugte Tabelle/Plot: beide Minoritäts-APs, gepaartes Delta, evtl. schlechtere Klasse und ein Kurs-Kontrollresultat. REST nur zeigen, wenn gelaufen. Schluss: was der Prior änderte, was er nicht modelliert, wo die Jury Replay und Gewichte findet. |

## 7. Risiken, Termine und Owner-Entscheidungen

| Risiko | Stop-Regel / Umgang |
|---|---|
| 174 GB Observations trotz `WHERE` | Nicht einmal in den Runner einbauen. Meta-only ist Pflicht; Public Sample-Grafik allenfalls illustrativ mit Quelle, kein eigener Lightcurve-Pfad. |
| Proxy-Circularity / zweimalige Auswahl | χ² nicht als Feature und nicht zum Filtern der Primärstichprobe. Kein vorgeschalteter Klassifikator für den binären Probe-Task. Nebenaufgabe nur innerhalb bekannter Simulationsklassen; Supports/Prävalenz getrennt ausweisen. Audit-Stop bei Sentinels oder möglicher Gruppenleckage. |
| Geringe Klassen-/Gewichtsbasis | AP immer neben Prävalenz und Support; schwer gewichtete Einzelfälle via ESS sichtbar machen. Kein Oversampling und kein Test-Nachziehen nach Scores. |
| MPS, Download, API | MPS-Gate früh; Colab-CUDA statt ungleich schneller Modellvarianten. Figshare-Dump ist nicht im kritischen Pfad. HF-Meta anonym zuerst, Statuslog bei Rate-Limit; lokaler Mono-Datei-Cache mit Hash erst nach erfolgreichem Download. REST ist kein Abgabe-Gate; `.env` niemals loggen. |
| Repro vs. Abgabezeit | Erst vollständiges 2402-Paar plus drei reale Kontrollen, dann zusätzliche Seeds. Keine nachträgliche Prior- oder Feature-Suche; wenn ungültig, bestehende Einreichung nicht durch einen unvalidierten Build ersetzen. |

| CET | Meilenstein |
|---|---|
| **30.–31.12.** | D10 hat Vorrang. D22 nur Briefing-/Architektur-Freeze, Pfad, Meta-Quelle und Delegationsverträge festschreiben. |
| **1.–2.1.** | A und B anstoßen; bis 2.1. Daten-/Gruppen-Gate und 25-Step-Gerätebudget. D startet Fixtures. |
| **3.–5.1.** | D15 hat Vorrang. B liefert erstes Vollmodell an C; C liefert Prior-Audit und erstes vollständiges 2402-Paar, wenn Runs parallel zum Door-15-Build möglich sind. Keine Zusatzanalyse. |
| **6.–7.1.** | D17 hat Vorrang; D bereitet lokale/REST-Auswertung mit Fixtures vor, E legt Szenen und README-Struktur an. |
| **8.–9.1.** | Primärpaar plus Kurskontrollen, feste 500/2.000-Auswertung, dann weitere Paare. REST-Smoke und echter Referenzlauf nur bei erfolgreichem Preflight. |
| **10.1., 18:00** | Score-Freeze. Optionalen Anomalie-Task streichen, wenn Support, Paarläufe oder Abgabequalität nicht stehen. |
| **11.1.** | Clean-Replay, Releases/Hashes, README und Video finalisieren; Probe auf abgemeldetem Browser. |
| **12.1., 20:00** | Owner aktualisiert den vorhandenen Slot (1/3 belegt, editierbar; kein zweiter Slot für denselben Build) und prüft gespeicherte Links. 23:59 CET ist die offizielle Frist. |

**Offene Entscheidungen (Defaults gelten, bis ein Gate sie ändert):**

1. **Gruppierung falls A Leckageverdacht findet:** bestätigte gemeinsame Simulator-Identität gruppieren und Split-Vertrag vor Eval dokumentiert revidieren; kein stiller Zufallssplit. Ohne tragfähige Trennung kein Roman-Hauptclaim.
2. **REST-Key/Quote:** Owner prüft bis 8.1. vorhandenen `TABPFN_TOKEN` und akzeptable Quote. Ohne Freigabe oder belastbare Klassenordnung lokale Referenzen zeigen und REST-Zeile begründet leer lassen.
3. **Probe-Task:** standardmäßig aus. Nur einschalten, wenn 2402-Vollpaar, drei echte Kontrollen und reproduzierbares Scoreboard vor dem Freeze stehen und die Binär-Support-Gates halten.
4. **Slot/Sprachfassung:** vorhandenen Slot aktualisieren; Judge-README, Video und Portaltext auf Englisch, Plan und interne Notizen auf Deutsch.

**Lokale Referenzen:** [Türtext](doors-fulltext.txt#L289), [Roman-Mapping](ideen-brainstorm.md), [Review](plan-review-gpt-sol.md), [Ökosystem](github-tabpfn-oekosystem.md), [Teilnehmerfeld](wettbewerbslandschaft.md). Unterschied zum generischen Prior-Stresstest: ein messbarer Eingriff, konkrete Roman-Fehlerklassen und ein gepaarter, gewichteter Gegencheck – kein Anspruch, der erste nanoTabPFN-Eintrag zu sein.
