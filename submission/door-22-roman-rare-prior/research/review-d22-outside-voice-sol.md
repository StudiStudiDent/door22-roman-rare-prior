# Review SOL
## Befund (Was steht da?)
- `README.md` und `reports/prior_audit.json`: `rare3` ersetzt bei drei Klassen die zufälligen Quantilschnitte durch 40/5/5-Rangschnitte. Der Audit über 1.200 gepaarte Tabellen belegt identische Features, Splitgrenzen und RNG-Endzustände. Die Intervention ändert Klassenhäufigkeit und Ranggeometrie, nicht nur die Häufigkeit.
- `reports/scoreboard.json`: AP-minor beträgt 0,18836 (`course`), 0,19141 (`rare3`) und 0,35191 (TabPFN-4, Referenz). Für Seed 2402 liegt Δ bei +0,00305 mit 95%-Bootstrap-Intervall [−0,01732; +0,02023]. Das ist kein nachgewiesener Gewinn, aber auch kein Nachweis der Gleichwertigkeit.
- `reports/pairs.json`: Auf demselben Holdout liegen die beobachteten AP-minor-Deltas für 2402/2403/2404 bei +0,00305 / −0,00196 / −0,03295. Bei 2404 liegt selbst das paarinterne Intervall ganz unter null [−0,05272; −0,00985]; es ist kein Intervall über Trainingsseeds.
- `reports/eval_manifest.json`: Bei Argmax bleibt der 1S2L-Recall für alle drei Systeme null. `rare3` sagt auf allen 2.048 Zeilen die Mehrheitsklasse voraus und verliert auch den 2S2L-Recall der Baseline (0,287 → 0). Die höhere Accuracy ist damit kein Beleg für bessere Minderheitenerkennung.
- `reports/weights.sha256` und `reports/repro.md` dokumentieren 13/13 geprüfte Checkpoints. Bei der Prüfung stand HEAD auf `fc6877f`, aber zwei getrackte `course-seed-2402.reprotest`-Dateien waren lokal verändert.

## Schwachstellen (Ranking, top 3)
- 1. Die Portal-Copy nennt das Ergebnis „demonstrated non-gain“ und zeigt nur das günstigste der drei vorhandenen Seed-Paare. Das überdehnt die Evidenz und lässt die Auswahl selektiv wirken. „No demonstrated gain“ schreiben und in README und Portal-Copy alle drei Paare zeigen, mit 2402 als primärer Auswertung und 2403/2404 als Sensitivitätscheck auf demselben Holdout.
- 2. Die README führt Step-Ablation und Datenaudit noch als offen und beschriftet die klassenweisen Deltas als beobachtet, obwohl sie nicht zu den danebenstehenden AP-Werten passen (2S2L: 0,2962 − 0,2941 ≈ +0,0021 statt −0,00017). Das untergräbt die Verlässlichkeit der zentralen Ergebnistabelle. Die Tabelle aus den finalen Reports ableiten, beobachtete Deltas von Bootstrap-Mittelwerten trennen und die Statuszeilen aktualisieren.
- 3. Die öffentliche Freigabe ist nicht abgesichert: `LICENSES.md` belegt keine Weitergabeberechtigung für den Cookbook-Port, und Video- sowie Release-Links sind noch Platzhalter. Attribution und lokale Hashes lösen weder die Rechtefrage noch den Zugriff für die Jury. Vor dem öffentlichen Push die Freigabe für den Port klären; vor Einreichung die veröffentlichten Links ohne Login und die Release-Gewichte gegen die Hashliste prüfen.

## Judge-Sicht (Ausblick)
Der enge Eingriff und der Same-RNG-Audit machen das Experiment nachvollziehbar. Dass das Paket Ranking und Argmax trennt und den Recall-Verlust offenlegt, stärkt das negative Ergebnis. Ein fremder Reviewer wird aber fragen, warum der Abstract ausgerechnet das einzige leicht positive Paar zeigt, obwohl die beiden anderen bereits ausgewertet sind. Drei sichtbare Paare und ein konsistenter Release-Stand würden mehr überzeugen als zusätzliche Läufe.

## Entscheidung
- VERDICT: ADJUST
- Seed-Tabelle und „no demonstrated gain“ in die öffentliche Ergebnisdarstellung übernehmen.
- README und Portal-Copy mit den finalen Reports abgleichen; die zwei lokalen Repro-Diffs vor dem Push prüfen.
- Cookbook-Freigabe klären und Video sowie Release-Assets aus Sicht eines ausgeloggten Reviewers verifizieren.

session_id: local-6921ef98cfb8fa97a9208e82dd23ec5e8327517e2a3938795f54b121fb67aba3
