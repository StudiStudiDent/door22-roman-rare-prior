# Portal submission copy — Door 22 · Roman Rare-Class Prior

Ready-to-paste text for the submission portal (English). All numbers from `reports/scoreboard.json`, `reports/eval_manifest.json`, `reports/train/*.manifest.json`, `reports/data_audit.json` — nothing invented. Explainer video: [`docs/video-explainer.html`](video-explainer.html) (HTML, opens from the repo); release: [`door-22-v1.0.0`](https://github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0).

---

## Title

**Roman Rare-Class Prior — a 40/5/5 nanoTabPFN change that did not pay off on the frozen split**

*(Alternatives: "One change: forcing rare classes in the nanoTabPFN prior" / "Door 22 — Roman Rare-Class Prior: a paired prior experiment with a non-gain")*

---

## Abstract (~150 words)

Two nanoTabPFN models, trained from random weights on a laptop, differing in exactly one thing: how the synthetic pretraining tables cut classes into ranks. The course baseline draws random quantile cuts; the `rare3` prior pins every three-class table to 40/5/5, so the model repeatedly sees two deliberately small classes. On a frozen RMDC26 holdout of 2,048 simulated Roman events (identical 128-row context, identical rows, one pair, seed 2402, step 2000), the observed difference in average one-vs-rest AP over the two minor classes is +0.0030, with a paired bootstrap interval of [−0.017, +0.020] and 0.58 of resamples positive. At argmax, all three systems — including the TabPFN-4 REST reference — score exactly zero recall on the middle class, and `rare3` also loses the baseline's 29 % on the other minor one. The pre-drawn context holds only 13 and 15 minor-class rows. The result is a demonstrated non-gain, not a refutation: the prior models class scarcity, and the split says it was not enough here.

---

## Result paragraph

On the frozen holdout (2,048 rows; labels 1S1L/1S2L/2S2L; features `tE_helio`, `piE`, `extinction_F146`), the seed-2402 pair gives AP-minor (mean OvR AP over the two minor classes) of **0.1884 (course)** vs. **0.1914 (rare3)** — observed Δ **+0.0030467**, bootstrap mean +0.0020550, 95 % percentile CI **[−0.017, +0.020]**, P(Δ>0) = 0.578 (share of positive resamples, not a probability). Macro-AP: −0.000373 observed, CI [−0.0141, +0.0113]. All three systems score **exactly 0.0 recall on 1S2L** at the reported checkpoint; `rare3` also loses `course`'s 2S2L recall (0.287 → 0.0), and its higher accuracy (0.809) is the majority rate. TabPFN-4 (`v4_default`, REST) reaches AP-minor **0.3519** — reference, not target. One pair carries the delta; `rare3` full runs exist at seeds 2402/2403/2404, and the step-500/2000 ablation plus three real-dataset controls (Iris, Wine, Breast Cancer, `reports/controls/`) are published alongside (`reports/pairs.json`): the seed-2402 pair is the mildest case — the aggregate over the three pairs is mean −0.0106, average CI [−0.0288, +0.0074], and seed 2404 flips sign (course beats rare3 there).

---

## Setup & reproduction paragraph

Python 3.12.16, torch 2.16.0, schedulefree 1.4.1, scikit-learn 1.10.0 (`requirements.lock`). Device: Apple M5 Pro (18 cores), MPS. 80 × 25 × batch 50 = 2,000 updates per run. Measured wall times: course 235.9 s; `rare3` 347.2 / 357.7 / 344.5 s (seeds 2402/2403/2404); smoke (25 steps, both modes) ≈ 13.4 s; `make eval` ≈ 4 s; REST line verified at package_version 10.3.0 / model `v4_default`, status ok (wall ≈ 2.1 s). Reproduce with:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
make smoke        # no network, no REST, no secrets
make data         # pinned RMDC26 meta only (HF revision a338d5bab…, CC0-1.0)
make train        # course/rare3, seeds 2402–2404 (DEVICE=mps)
make eval         # local scoreboard from checkpoints (no key)
make eval-rest    # optional TabPFN-4 reference (TABPFN_TOKEN)
```

Checkpoint hashes: `reports/weights.sha256` (14/14 verified). Data: one pinned file, `RMDC26_ML_Data_meta.parquet`, revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`, SHA-256 `aab43c64…d78ba` (149,194,446 B), no `_obs` scan. Full walkthrough: `reports/repro.md`.

---

## Credits

- **Data:** RMDC26 meta table, `RGES-PIT/MachineLearning` (Hugging Face datasets), revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`, **CC0-1.0** (card tag `license:cc0-1.0`, verified via HF API). Challenge context: [RGES-PIT Data Challenge](https://rges-pit.org/data-challenge).
- **Course code:** Prior Labs TabPFN Cookbook, "Pretrain a Tabular Foundation Model from Scratch" — repo pinned at SHA `e1af3bef59872eaff2fe241538ab70dc49138c80`, notebook `notebooks/pretrain_nanotabpfn.ipynb` (200 OK). Docs page: [docs.priorlabs.ai/cookbook/pretrain_nanotabpfn](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn) (200 OK). Repo carries **no LICENSE file** at the pinned SHA (404) — noted in `LICENSES.md`; code is used as course material, not vendored.
- **nanoTabPFN:** [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN), pinned at SHA `6071eec58a1a3225854480125001d5a62e279f6d`, **Apache-2.0** (LICENSE text verified at the pinned SHA; GitHub `license` field = `apache-2.0`). Reference: arXiv [2511.03634](https://arxiv.org/abs/2511.03634).
- **Checkpoints:** own work, trained in this repository; SHA-256 in `reports/weights.sha256`, sidecars as source of truth.
- **TabPFN-4 REST:** [api.priorlabs.ai](https://api.priorlabs.ai) (200 OK), model path `v4_default`, quickstart [docs.priorlabs.ai/api/rest-quickstart](https://docs.priorlabs.ai/api/rest-quickstart) (200 OK).
- **Video:** [`docs/video-explainer.html`](https://github.com/StudiStudiDent/priorlabs-adventskalender/blob/main/submission/door-22-roman-rare-prior/docs/video-explainer.html) (HTML explainer, opens from the repo; script: `docs/video-script.md`).
