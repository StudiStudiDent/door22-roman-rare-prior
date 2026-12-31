# Advent of TabPFN — Tür 22: Train Your Own nanoTabPFN

**Quelle:** https://platform.priorlabs.ai/advent/day/22 (abgerufen 30.12.2026)

## Eckdaten
- **Door:** 22 · December 22 · Status: **Open**
- **Deadline:** Einsendeschluss 12. Jan, 23:59 CET (13 Tage)
- **Preis:** €500 Gift Card

## Challenge
Ein minimales nanoTabPFN von Grund auf selbst trainieren (läuft auf einem Laptop), dann **eine Sache ändern** und beobachten, was passiert.

Das "Eine Sache" kann sein:
- **Der Prior** (synthetische Trainingsdaten): neue Relationship-Typen, mehr Noise, andere Distributionen
- **Architektur:** Attention-Layer, Größe, Context Length
- **Training:** mehr Steps, anderer Schedule
- **Evaluation:** auf einer Datenart testen, wo der Baseline schwächelt

Man muss das echte TabPFN nicht schlagen — Ziel ist Verständnis + ein Resultat, das die Baseline nicht liefert.

## Einreichung (Minimum)
1. Baseline-nanoTabPFN aus dem Kurs trainieren
2. Etwas ändern (Prior/Architektur/Training) und erneut trainieren
3. Beide auf ein paar kleinen echten Datasets vergleichen
4. README (Was & Warum) + kurzes Video

### Standout-Submissions
- Klare Hypothese („ein Prior mit X hilft bei Daten mit Y") + Test
- Evaluation auf einer breiteren Menge echter Datasets
- Reproduzierbar auf Laptop/Colab, Runtime angegeben
- Erklärung, wie der Prior das Lernen prägt
- Trainierte Weights teilen

### Jurymaßstäbe
- Verständnis dessen, was gebaut wurde
- Kreativer Use Case (gezielte Änderung, kein Zufalls-Knopf)
- Erklärvideo (ideal: so, dass Sprout es versteht)
- Ehrlicher Vergleich gegen die Baseline
- Klarheit

## Ressourcen
- DeepLearning.AI Kurs (finalle Lesson): https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents?utm_medium=priorlabs-utm
- Pretrain-nanoTabPFN-Cookbook (Notebook): https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching
- nanoTabPFN Repo: https://github.com/automl/nanoTabPFN
- TabPFN Repo: https://github.com/PriorLabs/TabPFN
- Paper arXiv: https://arxiv.org/abs/2207.01848
- Paper Nature 2025: https://www.nature.com/articles/s41586-024-08328-6

## Submission
Free Prior-Labs-Account → „Advent of TabPFN-4" beitreten → Tür 22: https://platform.priorlabs.ai/login?redirect=%2Fadvent%2Fday%2F22

## Idee (Vorschlag): „The Elastic Prior"
**Hypothese:** Ein Prior mit heavy-tailed Zielen + Feature-Interaktionen hilft bei schiefen echten Daten (Einkommen, Energie, Bike-Sharing); ein glatter Gaussian-Prior gewinnt bei niedrig-dimensionalen glatten Daten. Die Form des Priors sagt vorher, auf welchen Datasets man gewinnt.

**Änderung am Baseline-Prior (drei Knobs):**
1. Tail-Exponent der Zielverteilung (Gaussian → heavy-tailed)
2. Ordnung der Interaktionen (additiv → multiplicativ/interacting)
3. Noise-Niveau

**Evaluation:** ~6–8 echte OpenML-Kleindatasets (skew vs. smooth), Baseline vs. getunte Priors, Tabellen + Plots. Alles auf Colab reproduzierbar.

**Video-Twist (für Sprout):** „Prior-Space-Knobs" animiert — man dreht an Priors... --> und sieht, wie sich das, was das Model lernt, verschiebt.

### Arbeitsplan (Deadline 12. Jan)
1. Repo: nanoTabPFN klonen, Baseline aus Cookbook auf Colab trainieren
2. Prior-Varianten als Config-Knobs implementieren
3. Sweep auf OpenML-Datasets, Vergleich
4. README + Videoskript + Weights (HF/Colab)
