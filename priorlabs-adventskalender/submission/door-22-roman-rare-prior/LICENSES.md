# LICENSES.md — Sources, licenses, credits (Door 22 · Roman Rare-Class Prior)

Every external source this build touches, with its license, the pin/revision used, and the verification status of its link. Checked 2026-12-30 (HTTP codes from `curl -L` against each URL; content checks as noted). Convention: **✓ verified** = link answered 200 and the license/content claim was confirmed from the source itself; **⚠** = noted gap or unverifiable claim.

## 1. Course code — Prior Labs TabPFN Cookbook

| | |
|---|---|
| What | "Pretrain a Tabular Foundation Model from Scratch" (nanoTabPFN pretraining cookbook). Source of the course baseline: `src/prior_course.py` ports cookbook cell [6] of `pretrain_nanotabpfn.ipynb`. |
| Repo | [PriorLabs/tabpfn-cookbook](https://github.com/PriorLabs/tabpfn-cookbook), pinned at SHA `e1af3bef59872eaff2fe241538ab70dc49138c80` (also the pin recorded in `src/prior_course.py`). |
| License | **No LICENSE file in the repo** (checked at the pinned SHA: `LICENSE`, `LICENSE.md`, `LICENSE.txt`, `COPYING` all 404; GitHub API `license` field = `null`; README has no license section). Used as course material — the port is credited, not vendored. ⚠ Unverified license: the cookbook itself carries none; treat the ported code as "course material, © Prior Labs, no explicit license" until the owner asks. |
| Notebook | [`notebooks/pretrain_nanotabpfn.ipynb`](https://raw.githubusercontent.com/PriorLabs/tabpfn-cookbook/e1af3bef59872eaff2fe241538ab70dc49138c80/notebooks/pretrain_nanotabpfn.ipynb) — ✓ 200 at the pinned SHA. |
| Docs page | [docs.priorlabs.ai/cookbook/pretrain_nanotabpfn](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn) — ✓ 200 (title: "Pretrain a Tabular Foundation Model from Scratch - Prior Labs"). |
| Credit line | Course code: Prior Labs, TabPFN Cookbook, "Pretrain a Tabular Foundation Model from Scratch" (pinned SHA `e1af3bef…`). |

## 2. nanoTabPFN — automl/nanoTabPFN

| | |
|---|---|
| What | Lightweight educational reimplementation of TabPFN; the architecture reference for `src/model.py` (192 embedding / 6 heads / MLP 768 / 6 layers, FP32). |
| Repo | [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN), pinned at SHA `6071eec58a1a3225854480125001d5a62e279f6d`. |
| License | **Apache-2.0** — ✓ verified twice: [LICENSE text at the pinned SHA](https://raw.githubusercontent.com/automl/nanoTabPFN/6071eec58a1a3225854480125001d5a62e279f6d/LICENSE) ("Apache License, Version 2.0") and GitHub API `license` field = `apache-2.0`. |
| Reference | nanoTabPFN paper: arXiv [2511.03634](https://arxiv.org/abs/2511.03634) — ✓ 200. (Second arXiv ref from the plan, [2612.04300](https://arxiv.org/abs/2612.04300) — ✓ 200; title not re-verified here.) |
| Credit line | nanoTabPFN: automl, Apache-2.0 (pinned SHA `6071eec5…`); ref. arXiv 2511.03634. |

## 3. RMDC26 data — RGES-PIT/MachineLearning (Hugging Face)

| | |
|---|---|
| What | The only data file this build consumes: `RMDC26_ML_Data_meta.parquet` (metadata only; no `_obs` observations, no epoch join). Fetched via `hf_hub_download(repo_type="dataset", …)`; revision-pinned `/resolve/` fallback with SHA-256 + size check (`fetch_meta.py`). |
| Repo | [huggingface.co/datasets/RGES-PIT/MachineLearning](https://huggingface.co/datasets/RGES-PIT/MachineLearning) — ✓ 200. Revision tree [a338d5bab441b5caf551d2fea9469aadfdc81ec1](https://huggingface.co/datasets/RGES-PIT/MachineLearning/tree/a338d5bab441b5caf551d2fea9469aadfdc81ec1) — ✓ 200 (and equals the current `sha` per the HF API). |
| License | **CC0-1.0** — ✓ verified from the dataset card: HF API `cardData.license = "cc0-1.0"` and tag `license:cc0-1.0`. |
| File pin | Revision `a338d5bab441b5caf551d2fea9469aadfdc81ec1`, size 149,194,446 B, SHA-256 `aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba` (verified `size_ok`/`sha256_ok` in `reports/data_audit.json`, `source.verify`). |
| Challenge context | [rges-pit.org/data-challenge](https://rges-pit.org/data-challenge) — ✓ 200. |
| Credit line | RMDC26 meta data: RGES-PIT, CC0-1.0 (HF revision `a338d5b…`, file SHA-256 `aab43c64…`). |

## 4. Checkpoints — own work

| | |
|---|---|
| What | All `.pt` checkpoints under `checkpoints/` (14 files: course/rare3 × seeds 2402–2404 × steps 25/500/2000 subset) — trained in this repository, no external weights, no downloaded model files. |
| License | Own work (© 2026, this submission). Released as release assets per plan §5 line F (owner publishes; hashes gate integrity, not a third-party license). |
| Integrity | SHA-256 per checkpoint in `reports/weights.sha256` (derived summary; per-file sidecars `.pt.sha256` are the source of truth, written by `src.train.save_checkpoint`). `make weights-check` re-hashes all 14 entries — ✓ 14/14 OK, exit 0 (`reports/repro.md` §3c). The evaluator re-hashes bytes at load time (`_load_nano_system`), so a stale/torn checkpoint cannot silently evaluate. |
| Credit line | Checkpoints: own work, SHA-256 in `reports/weights.sha256`. |

## 5. TabPFN-4 REST reference — api.priorlabs.ai

| | |
|---|---|
| What | `v4_default` reference predictions on the same 128 context / 2,048 holdout rows (`src/tabpfn4_rest.py`); optional, needs `TABPFN_TOKEN` (gitignored `.env`, never logged). Without a token the scoreboard row falls back to `status:"missing"` with a reason — no silent substitution. |
| Endpoint | [api.priorlabs.ai](https://api.priorlabs.ai) — ✓ 200. Quickstart: [docs.priorlabs.ai/api/rest-quickstart](https://docs.priorlabs.ai/api/rest-quickstart) — ✓ 200. |
| License | Prior Labs service (terms of the REST API apply; no separate repo license involved). Model file per `reports/repro.md` §5: `/app/tabpfn_models/tabpfn-v4-20261116.safetensors`, package version 10.3.0, wall 1.7 s (re-run 1.8 s, fresh server fit id — expected). |
| Credit line | TabPFN-4 reference: api.priorlabs.ai, `v4_default`. |

## 6. Python dependencies (runtime, not vendored)

Pinned in `requirements.lock` (46 lines; installed from the lock). Notable: torch 2.16.0, schedulefree 1.4.1, scikit-learn 1.10.0, pandas 3.1.2, duckdb 2.0.1, huggingface_hub 2.8.0, matplotlib 3.11.2 (prior-pair plot), numpy 2.6.0. Licenses per upstream packages (PSF/BSD/Apache/MIT mix) — no license audit performed; only the pins matter for reproducibility. ⚠ Not individually verified.

## 7. Assets

| Asset | Status |
|---|---|
| `reports/prior_pair.png` | Own work (Package C, matplotlib, commit `3cfd042`). Title text: "One change: rank cuts for num_classes == 3 — course quantile cuts vs rare3 40/5/5". Referenced from `README.md`; shipped inline in the portal copy (no separate copy under `docs/assets/`). |
| Video | Own recording (owner). Explainer video (HTML, `docs/video-explainer.html`) ships with the release `door-22-v1.0.0`; portal copy links to it (script: `docs/video-script.md`). |
| Repo links in the portal | Release tag [`door-22-v1.0.0`](https://github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0) (target: main, private repo), weights hashes in `reports/weights.sha256`, video explainer at `docs/video-explainer.html`. Verify signed-out on 11.01. per plan §7. |

## Verification summary (checked 2026-12-30)

| URL | HTTP | Note |
|---|---:|---|
| github.com/automl/nanoTabPFN | 200 | Apache-2.0 (API + LICENSE text) |
| raw…/automl/nanoTabPFN/6071eec5…/LICENSE | 200 | "Apache License, Version 2.0" |
| api.github.com/repos/PriorLabs/tabpfn-cookbook | 200 | `license: null` — no repo license |
| raw…/PriorLabs/tabpfn-cookbook/e1af3bef…/LICENSE | **404** | No LICENSE at the pinned SHA (also .md/.txt/COPYING 404) |
| raw…/PriorLabs/tabpfn-cookbook/e1af3bef…/README.md | 200 | No license section found |
| raw…/PriorLabs/tabpfn-cookbook/e1af3bef…/notebooks/pretrain_nanotabpfn.ipynb | 200 | Course notebook, pinned |
| docs.priorlabs.ai/cookbook/pretrain_nanotabpfn | 200 | Title verified |
| docs.priorlabs.ai/api/rest-quickstart | 200 | REST quickstart |
| huggingface.co/datasets/RGES-PIT/MachineLearning | 200 | cardData license `cc0-1.0` |
| …/tree/a338d5bab441b5caf551d2fea9469aadfdc81ec1 | 200 | Revision pin confirmed |
| rges-pit.org/data-challenge | 200 | Challenge context |
| api.priorlabs.ai | 200 | REST endpoint |
| arxiv.org/abs/2511.03634 | 200 | nanoTabPFN ref |
| arxiv.org/abs/2612.04300 | 200 | Plan ref (title not re-verified) |

**No unverifiable data/weights links remain**: the only external data file is the pinned, hashed, CC0 RMDC26 meta; the only external code pins are the two SHAs above; checkpoints are own work with hashes. The single ⚠ on external *license* text is the cookbook repo's missing LICENSE (item 1) — noted, not hidden.
