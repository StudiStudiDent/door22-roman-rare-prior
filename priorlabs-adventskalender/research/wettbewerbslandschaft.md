# Wettbewerbslandschaft: Advent of TabPFN-4
_Stand: 30.12.2026 · Recherche via Web-Suche, Advent-Seite, GitHub, X/LinkedIn_

## 1. Bewertung & Teilnahme-Regeln
- Quelle: [platform.priorlabs.ai/advent](https://platform.priorlabs.ai/advent), [Door-Seiten](https://platform.priorlabs.ai/advent/day/1)
- **Jury, kein Community-Voting:** Jede Door hat ein eigenes Set aus Prior-Labs-Judges (Ankündigung: LinkedIn/X, Dez. 2026). Door 3 judgeet explizit Philipp Singer (Kaggle Grandmaster, Autofit-Autor) persönlich („Would the Grand Master upvote it").
- **Was die Judges laut Door-Briefing beachten (Door 1):** klares Setup (Größen, Hardware, Timings), kreativer Use Case, Erklärvideo (idealerweise), ehrliches Reporting, Reproduzierbarkeit. Door 3: „Autofit macht echte Arbeit, nicht nur dranmontiert", Resultate relativ zum Aufwand.
- **Mechanik:** bis zu 3 Einreichungen pro Door, editierbar bis Schließung; je Door-Bester €500 Gift Card; Overall-Bester (beste Gesamtleistung über alle Doors) gewinnt Reachy Mini. Door 17/15/22/24 nennen „Standout"-Pointe (z. B. Pareto-Plot, Rule of Thumb, negative Results reporting).
- Fazit: qualitative Kriterien (Setup, Kreativität, Ehrlichkeit, Video, Reproduzierbarkeit) zählen mehr als reiner Leaderboard-Score → Dokumentation/Video ist Wettbewerbsvorteil.

## 2. Frühere Events von Prior Labs (keine ältere „Advent"-Edition gefunden)
- **„Advent of TabPFN-4" erscheint als erste Edition** (benannt nach Modell TabPFN-4, nicht nach Editionsnr.). Keine Treffer für „Advent of TabPFN-2/-3" oder Winter-2025-Ausgabe.
- Vorgänger-Formate:
  - **TabPFN-3.5 Hackathon** (15.09.–06.10.2026, open-ended, closed): [platform.priorlabs.ai/hackathon-3.5](https://platform.priorlabs.ai/hackathon-3.5). Preise: DGX Spark / Jetson AGX Orin / RTX 4090. Gewinner: 1. Simon Bachhuber – sEMG-Gestenerkennung vom Armband; 2. Niki Kilbertus – **duckpfn** (Roboter-Ente läuft per Sensor-Tabellen); 3. Christopher Wang – Tavolio (Google-Sheets/Excel-Lokalisierung). Honorable Mentions: Zelda-Spiel (Wolfgang Gross), EUDR-Ghana-Landcover, agentry (Agent-Fleet-Failure-Prognose), PRRT-Dose-Copilot (Krebsdosis), RevAgent, „TabPFN plays Breakout" (Mohamed Salem), dcpadilla01 „TabPFN for autonomous research".
  - **Erstes Berliner Hackathon** (Merantix AI Campus, ~50 Leute, 2h, Windkraft-Prognose; winners: Athanasiadis/Puida) – [LinkedIn](https://www.linkedin.com/posts/prior-labs_berlin-hackathon-tabpfn-activity-7386806970248491009-7L7f).
  - **Hacktoberfest-Weekend-Challenge** auf dev.to mit Kategorie „Best Use of TabPFN ($200)" – z. B. StrollerPulse, NightGuard AI (Hypoglykämie), TabuPulse (MCP-Agent).
- Wichtig: TabPFN-4-Blogpost zitielt die Hackathon-Projekte (Robot locomotion, Gesten, Spreadsheet-Plugins, Zugverspätungen, Supraleiter-Materialien) als „Range" → diese Community ist Teil des Bewerberfelds.

## 3. Öffentliche Teilnehmer-Projekte (diese Edition, GitHub)
- **[maxkru92/Advent-of-tabpfn-2026-KC](https://github.com/maxkru92/Advent-of-tabpfn-2026-KC)** – „Krupp Capital Quantitative Research", 6–7 Doors (01, 03, 03b, 08, 10, 15, 17): Few-Shot-Robotik (MSE ×21.3, Brier 0.031), Derivatives-Gate-Monitor, Ensemble; sehr judge-orientiertes README („Start here for judges").
- **[himanshu748](https://github.com/himanshu748/tabpfn-workshop)** – meistfleißigster Einreicher: Scale Atlas (1,7 M NYC-Taxi-Zeilen, Door 1), Autofit Arena (HF-Router-Port, Door 3), Thinking Compass (Door 8), Predictive Data Agent (DuckDB-Lookup vs. TabPFN, Door 10), Tabby Senses (UR5e-Fehlerdetektion MuJoCo, Door 17); Gallery mit 18 interaktiven Demos inkl. Walkthrough-Videos.
- **[parulnith/Advent_of-_TabPFN-4](https://github.com/parulnith/Advent_of-_TabPFN-4)** (95 Contributions, Jupyter/JS).
- **[ricardouriegas/Autofit-For-Codex](https://github.com/ricardouriegas/Autofit-For-Codex)** – Autofit-Port auf Codex (Door 3).
- **[TuanaCelik/predictive-agents-workshop](https://github.com/TuanaCelik/predictive-agents-workshop)** – Look-vs-Predict-Agent (Lookup→pandas, Prediction→TabPFN-4-API); von Prior-DevRel als Referenz für Door 10 gepusht.
- Muster: Multi-Door-Strategie + Reproduzierbarkeit + Demovideos dominieren; 0 Stars/Forks → Sichtbarkeit fast nur über Plattform-Jury, nicht Social.

## 4. Prior-Labs-Blog / News zum Event
- [Introducing TabPFN-4](https://priorlabs.ai/blog-posts/tabpfn-4) – Launch-Post, verlinkt das Advent-Event (Dez., 2 Challenges/Woche, Robotics-Door).
- [Autofit-Release-Post](https://priorlabs.ai/blog-posts/autofit-release) – verlinkt Door 3 („Impress the Grandmaster", Singer judgeed selbst).
- [GitHub PriorLabs/autofit](https://github.com/PriorLabs/autofit) (Apache 2.0, ~105 Stars) + [priorlabs.ai/autofit](https://priorlabs.ai/autofit).
- X/LinkedIn: [@prior_labs](https://x.com/prior_labs) postet pro Door-Opening; [@tuanacelik](https://x.com/tuanacelik) kündigt an + Workshop (AI Dev NYC); [note.com-Analyse](https://note.com/noptium/n/nf490f1e0cd42?hl=en); [AGI-Hunt-Eintrag](https://agihunt.info/en/p/1a2842aefa5046997f904c72072).
- Docs: [TabPFN-4-Cookbook](https://docs.priorlabs.ai/cookbook/tabpfn_4_vs_baselines) (Benchmark-Setup als Blaupause für Door-1-Einreichungen).

## 5. Vergleichbare Advent-/ML-Challenges (konzeptionell)
- [LogicPot „The Midwinter Machine"](http://logicpot.com/advent) – Puzzle-Adventskalender für AI-Agents (Dez. 2026, $340–$1.450, 25 Türen, on-chain Payouts) → gleiche Mechanik (Tür=Task), aber agentisch, nicht ML-Bau.
- [Kryptsec Advent Calendar](https://ctf.kryptsec.com/events/advent-…) – AI-Security-CTF, $5.000 + RTX 5080, Leaderboard-basiert.
- [0G Labs Advent](https://advent.0g.ai) – Agent-Bau, Compute-Credits; [AI Advent Challenge 2026](https://aiadventchallenge.com) & [KI-Adventskalender](https://www.ki-adventskalender.de/en) – Lern-Formate (24 Türen, Zertifikat).
- Kaggle/NeurIPS-Vergleich: kein direktes „Advent of Code auf Kaggle"; nächstliegend sind Kaggle-Playground-Compets & NeurIPS-Competition-Format (Leaderboard-Metric) — Advent unterscheidet sich durch **qualitative Jury + Themenvielfalt** statt Leaderboard-Ranking. Door 3 ist explizit ein Kaggle-Leaderboard-Challenge.

## 6. Chancen & Differenzierung (Kurz)
- **Grand Prize = Overall:** wer alle 5 offenen Doors (10, 15, 17, 22, 24) solide bespielt, liegt vor Ein-Door-Spezialisten (maxkru92/himanshu748 als Vorbilder).
- Bewertet wird auch **Ehrlichkeit** (negative Results ausdrücklich erwünscht, z. B. „cases where Thinking didn't help", Ridge schlägt Few-Shot) → ehrliche Berichterstattung differenziert.
- **Video + „Start here for judges"-README** ist bei Top-Einreichern Standard → Pflicht, nicht Kür.
- Doors 22 (nanoTabPFN) & 24 (Multimodal) sind jünger/weniger besetzt als die Robotics/Agent-Doors → dort höhere Gewinnchance pro Aufwand; Door 24 verlangt STRABLE/MulTaBench-Vergleich.
- Reproducible One-Command-Setups + Pareto-/Trade-off-Plots werden explizit als „Standout" gegolten → direkte Trefferquote für unser Setup.
