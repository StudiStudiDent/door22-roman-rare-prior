# Door 22 · Roman Rare-Class Prior

**A one-change experiment on nanoTabPFN:** same architecture, same harness, same RMDC26 holdout — the only difference is how the synthetic pretraining tables cut classes into ranks. The course baseline draws random quantile cuts; `rare3` forces a 40/5/5 table whenever there are three classes, so the model repeatedly sees two small classes. Question: does that raise the average one-vs-rest AP of the two rarer RMDC26 simulator classes?

**Answer (one pair, seed 2402, frozen holdout of 2,048 rows): no demonstrated gain.** Observed AP-minor difference **+0.0030467**, paired bootstrap 95 % percentile interval **[−0.017, +0.020]** (1,000 resamples, seed 2,202); P(Δ>0) = **0.578** — the share of positive resamples, not a probability. At argmax, all three systems score **exactly 0.0 recall on 1S2L**, and `rare3` also loses `course`'s 2S2L recall (0.287 → 0.0). The pre-drawn context contains only **13 / 15** rows of the two minor classes (10.16 % / 11.72 % of its 128 rows; the holdout's minor-class prevalence is 7.91 % / 11.23 %) — a real constraint on any prior effect, reported with the result. TabPFN-4 (REST, `v4_default`) is a reference, not a target: it reaches AP-minor 0.3519.

![Prior pair — course quantile cuts vs. rare3 40/5/5 rank cuts on the same synthetic table](reports/prior_pair.png)

*One change: rank cuts for `num_classes == 3` — course quantile cuts (left, roughly balanced thirds) vs. `rare3` 40/5/5 (right, one large class and two of ~5 rows). Same `x`, same latent score, same RNG draws.* — source: `reports/prior_pair.png` (Package C artifact, shipped inline; no separate copy under `docs/assets/`).

## Results

Holdout: 2,048 RMDC26 rows, 3 features (`tE_helio`, `piE`, `extinction_F146`), labels mapped 1S1L→0, 1S2L→1, 2S2L→2. Identical 128-row labeled context and identical holdout rows for all systems (group split by `(Field, SubRun)`, test fraction 0.25). Unweighted primary; `final_weight` carried as a sidecar. Source: `reports/scoreboard.json`, `reports/eval_manifest.json`, `reports/comparison.md`.

| System | AP 1S1L | AP 1S2L | AP 2S2L | AP-minor | Macro-AP | BalAcc | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `course` (baseline) | 0.9056 | 0.0826 | 0.2941 | 0.1884 | 0.4274 | 0.3986 | 0.7671 |
| `rare3` (40/5/5) | 0.8984 | 0.0866 | 0.2962 | 0.1914 | 0.4271 | 0.3333 | 0.8086 |
| `tabpfn4` (REST, `v4_default`)¹ | 0.9647 | 0.1873 | 0.5166 | 0.3519 | 0.5562 | 0.3435 | 0.8120 |

¹ Published `make eval-rest` state (`reports/rest_status.json`): REST line verified at package_version **10.3.0** / model `v4_default`, status **ok** (wall ≈ 2.1 s total, runs measured 1.6–2.1 s). Without a token the REST client falls back to `n/a` with a reason — no silent substitution.

**Paired delta (`rare3 − course`, seed-2402 pair, seed 2402, step 2000):**

| Endpoint | Observed Δ | Bootstrap mean | 95 % percentile CI | P(Δ>0) |
|---|---:|---:|---|---:|
| AP-minor (primary) | **+0.0030467** | +0.0020550 | [−0.0173, +0.0202] | 0.578 |
| Macro-AP | −0.000373 | −0.0010544 | [−0.0141, +0.0113] | 0.424 |
| AP 1S2L | +0.0040172 | +0.0042795 | [+0.0009, +0.0080] | 0.993 |
| AP 2S2L | +0.0020761 | −0.0001696 | [−0.0385, +0.0367] | 0.502 |

- The observed difference is the primary estimator; the bootstrap mean and CI are the uncertainty view. Per-class rows: observed Δ = rare3 − course on the frozen pair; bootstrap mean = paired-resample mean (n=1000, seed 2402). P(Δ>0) = 0.578 is the **share of positive row-bootstrap resamples**, not a probability that the hypothesis is true. *G's tie-semantics and weighted-view recompute has landed in this stand (comparison.md, 2026-12-30 18:17): the observed Δ is unchanged at +0.0030467, the bootstrap statistics moved. Further G refreshes possible before the freeze.*
- **One pair carries this delta.** `rare3` has full runs at seeds 2402/2403/2404; `course` full runs at 2402–2404 (`reports/train/course-seed-240{3,4}.stdout.log`), but the scoreboard evaluates the seed-2402 pair only. Three seeds in the config ≠ three pairs; the frozen comparison is an explicit single pair. Paired evaluations of all three pairs (`reports/pairs.json`, `make eval-pairs`): seed-2402 is the mildest case — the aggregate is mean −0.0106 with average CI [−0.0288, +0.0074], and seed 2404 flips sign (course beats rare3 there). The non-gain is a property of the pair, not of the prior.
- **Argmax error picture:** confusion matrices in `reports/eval_manifest.json` — `course` predicts all-majority plus a few 2S2L (0.287 recall), `rare3` predicts 1S1L for every holdout row (1656/162/230 → all class 0). All three systems: **exactly 0.0 recall and F1 on 1S2L** at the reported checkpoint. AP measures ranking, not an operating point; no threshold was tuned on the holdout.
- AP-minor = (AP_1S2L + AP_2S2L)/2, unweighted, over the 162 + 230 holdout rows of the two minor classes.

## The prior diff (the one change)

`src/prior_course.py` (baseline, port of cookbook cell [6]) vs. `src/prior_rare3.py` (Package C). The only difference in the effective training config is `prior_mode` (`reports/prior_audit.json`, `config_diff_course_vs_rare3`). Concretely, for `num_classes == 3` tables at `num_rows = 50`:

| | Course | `rare3` |
|---|---|---|
| Rank cuts | two sorted quantiles `q ~ U(0.15, 0.85)`, `cuts = (q · 50).long()` | unsorted first draw `u ~ U(0,1)`; `major_slot = floor(3·u)` |
| Cut pairs (slots 0/1/2) | data-driven per table | **(40, 45), (5, 45), (5, 10)** — wide interval left, middle, or right |
| Resulting class counts | roughly balanced thirds (~17/17/16) | **40/5/5** in all 599 sampled 3-class tables (`rare3_all_5_5_40 = true`) |
| Binary tables | course cuts | exact course cuts (unchanged) |

Everything else is held: Gaussian features, random per-table MLP with noise, the scalar latent score, the class-id permutation, the context/test boundary, and **all RNG draws in the same order** — so the RNG end state per batch update is identical between the two modes (`paired_invariants`: `x_identical`, `train_test_split_index_identical`, `num_classes_identical`, `binary_y_identical`, `rng_end_state_identical` all true; `three_class_y_identical` false by design). Audit over **1,200 paired tables** (seed 2402, batch 50): 601 binary + 599 three-class. The intervention changes class prevalence **and** the rank intervals — i.e. the class geometry — not prevalence alone.

Caveats kept visible: `course` is a course adaptation (per-table context boundary instead of the notebook's batch scalar, applied to both arms), and `max_classes == 3` makes "not binary" equivalent to "exactly three" — no general contract for other `max_classes`.

## What this does not claim

- **No demonstrated gain on this split.** One pair, CI crossing zero, small minor-class support (13/15 context rows). Not "the prior was refuted" — the non-gain is the result.
- RMDC26 is a **simulation** of the Roman Galactic Bulge Survey: simulator metadata (3 features), not observed light curves, telescopes, or real planet yields. The prior models class scarcity, not anomaly shapes or observing gaps.
- No seed-robust effect claim, no practical-relevance threshold, no multiple-split generalization.

## Setup & timing

Python 3.12.16 · torch 2.16.0 · schedulefree 1.4.1 · scikit-learn 1.10.0 · pandas 3.1.2 · duckdb 2.0.1 (`requirements.lock`). Device: **Apple M5 Pro (18 cores), MPS**. 80 epochs × 25 steps × batch 50 = 2,000 updates. All times measured on this machine (`reports/train/*.manifest.json`, `reports/repro.md`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock

make smoke        # 25-step course+rare3, seed 2402 — no network, no REST, no secrets
make data         # pinned HF meta file only (RMDC26_ML_Data_meta.parquet, revision a338d5b…)
make train        # full runs course/rare3, seeds 2402–2404 (DEVICE=mps|cpu)
make eval         # local scoreboard: course/rare3 from checkpoints (no REST, no key)
make eval-rest    # optional TabPFN-4 REST reference (needs TABPFN_TOKEN; falls back to n/a)
make weights-check  # re-hash every checkpoint against reports/weights.sha256
```

| What | Time |
|---|---:|
| Smoke, both modes (`make smoke`, MPS) | 7.0 s (course) + 6.4 s (rare3) ≈ **13.4 s** total |
| Course full run, seed 2402 (2,000 updates, MPS) | **235.9 s** |
| `rare3` full runs, seeds 2402 / 2403 / 2404 | **347.2 s / 357.7 s / 344.5 s** |
| Course full runs, seeds 2403 / 2404 | 377.6 s / 382.6 s |
| `make eval` (local scoreboard, no REST) | **~4 s** total (course/rare3 ~0.8 s each, `reports/eval_manifest.json` `eval_wall_s`) |
| REST reference (`make eval-rest`, incl. upload/fit/predict) | ≈ **2.1 s** (`status: ok`; server wall time varies between runs, ~1.6–2.1 s observed) |

Checkpoint hashes for the release set in `reports/weights.sha256` (14/14 verified, sidecars are source of truth). Repro walkthrough: `reports/repro.md`.

## Data contract (short)

Single pinned file: `RMDC26_ML_Data_meta.parquet` from Hugging Face `RGES-PIT/MachineLearning` (dataset), revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`, SHA-256 `aab43c64…d78ba`, size 149,194,446 B — fetched by revision (no `_obs` scan, no epoch join). Rows projected to the allowlist `tE_helio, piE, extinction_F146` only, finite-Float32 rows only, labels `RMDC26_{1S1L,1S2L,2S2L}_ML` → 0/1/2 (unknown labels stop the build). Grouping `(Field, SubRun)`; first seed from 22–31 by support gates (chosen: **22**, `reports/data_audit.json`, `seed_selection`); holdout rows removed from context by Float32-tuple dedupe (0 removed on the drawn pair). Full audit: `reports/data_audit.json`, `reports/data_notes.md`. Audit item `extinction_F146` (5,888 × the modal value) resolved in I2b (`reports/sentinel_analysis.json`): the top value is a group code shared by 20 (Field, SubRun) pairs (Fields 838/919; SubRun 0/1/5 dominant), top-1 = 1.56 % of rows, under the 5 % gate — reported, not filtered, frozen splits unchanged. The `EventID` cross-group identity question stays documented-open (`cross_group_identity`: 10,000 distinct IDs, max span 91 groups, no proven leak).

## Controls & ablations (landed)

- **Real datasets** (Door 22 asks for "a few small real datasets"): **done, seed-2402 weights, no retraining** — Iris, Wine, Breast Cancer with the original features, 50/50 stratified context (seed 42) and a mono-context prevalence dummy, course vs. `rare3` at steps 500/2000. Results: `reports/controls/{iris,wine,breast_cancer}.{md,json}` (each table has all four systems; `summary.json` carries the course-side rollup, generated 2026-12-30 16:48). Headline (macro ROC-AUC, ctx 50/50): `rare3_step2000` ≈ `course_step2000` (Iris 0.9949 vs. 0.9936; Wine 0.9845 vs. 0.9898; Breast Cancer 0.9922 vs. 0.9924), and `rare3_step500` is clearly worse everywhere (Iris 0.8587, Wine 0.9098, Breast Cancer 0.9554) — the step-500/2000 picture is the same direction as the RMDC26 ablation.
- **Step-500 vs. step-2000 ablation** (G F6) and **context-prevalence dummy** (G F5): *landed* — ablation rows in `reports/comparison.md` (course-step500 macro-AP 0.4249, rare3-step500 0.3595), dummy row (Macro-AP 0.3333); checkpoints hashed (`reports/weights.sha256`, 14/14 verified).
- **Corrected AP tie semantics + weighted view** (G): *landed 2026-12-30 18:17* — observed Δ unchanged (+0.0030467), bootstrap statistics recomputed (mean +0.0020550, CI [−0.0173, +0.0202], P(Δ>0) = 0.578). Further refreshes possible before the freeze.

## Video

**Explainer video (HTML, opens from the repo):** [`docs/video-explainer.html`](docs/video-explainer.html) — the finished 60–90 s explainer (three scenes, same numbers as below); source script with timestamps and console/replay cues: [`docs/video-script.md`](docs/video-script.md).

## Where the jury finds what

| What | Where |
|---|---|
| Scoreboard numbers | `reports/scoreboard.json` (+ `.csv`), `reports/metrics.csv`, `reports/comparison.md` |
| Per-system metrics, CIs, confusion | `reports/eval_manifest.json` |
| Prior audit (1,200 paired tables) | `reports/prior_audit.json`, `reports/prior_pair.png` |
| Data contract audit | `reports/data_audit.json`, `reports/data_notes.md` |
| Training manifests (wall times, pins, hashes) | `reports/train/*.manifest.json` + `*.jsonl` |
| Real-dataset controls | `reports/controls/` |
| Checkpoint hashes | `reports/weights.sha256` |
| Repro walkthrough | `reports/repro.md`, `Makefile`, `.env.example` |
| Licenses & credits | `LICENSES.md` |
| Video script / portal copy | `docs/video-script.md`, `docs/submission-copy.md` |
| Explainer video (HTML) | `docs/video-explainer.html` |
| Release `door-22-v1.0.0` (tagged on main, weights hashes) | [github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0](https://github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0) |
| Submission repo | [github.com/StudiStudiDent/priorlabs-adventskalender](https://github.com/StudiStudiDent/priorlabs-adventskalender) |

## Credits

RMDC26 data (CC0-1.0, RGES-PIT) · course code & cookbook (Prior Labs, pinned SHAs) · nanoTabPFN (automl, Apache-2.0) · checkpoints (own work, hashed). Repo: [github.com/StudiStudiDent/priorlabs-adventskalender](https://github.com/StudiStudiDent/priorlabs-adventskalender) · Release `door-22-v1.0.0`: [releases/tag/door-22-v1.0.0](https://github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0) · Explainer video: [`docs/video-explainer.html`](docs/video-explainer.html). Full verification status, per-link HTTP checks and open items: `LICENSES.md`.
