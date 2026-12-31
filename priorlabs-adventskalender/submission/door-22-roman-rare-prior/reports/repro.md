# Door 22 · Roman Rare-Class Prior — Reproducibility & Submission Buffer (Package F)

**Spec:** `research/plan-d22-gpt-sol.md` §5, line F. **Arbeitsordner:** `priorlabs-adventskalender/submission/door-22-roman-rare-prior/`.

---

## 1. Environment Matrix

### Hardware & OS

| Key | Value |
|-----|-------|
| Platform | macOS-27.3.1-arm64-arm-64bit |
| Chip | Apple M5 Pro (18 cores) |
| CPU count | 18 |
| Device | MPS (Apple Silicon GPU) |

### Python & Packages

| Key | Value |
|-----|-------|
| Python | 3.12.16 |
| torch | 2.16.0 |
| numpy | 2.6.0 |
| pandas | 3.1.2 |
| schedulefree | 1.4.1 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| huggingface_hub | 2.8.0 |
| duckdb | 2.0.1 |
| pyarrow | 27.0.0 |
| pytest | 9.2.0 |

Full pin: `requirements.lock` (46 lines, `pip freeze`).

### Upstream pins

| Package | SHA |
|---------|-----|
| tabpfn-cookbook | `e1af3bef59872eaff2fe241538ab70dc49138c80` |
| automl/nanoTabPFN | `6071eec58a1a3225854480125001d5a62e279f6d` |

### Data & Config hashes

| Artifact | SHA-256 |
|----------|---------|
| HF meta revision | `a338d5bab441b5caf551d2fea9469aadfdc81ec1` |
| Meta verify | `aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba` |
| Context parquet | `a76cea0596790ef8d6f2b750c077e9bf368d388da0ad45c9da4692b02b8e36d4` |
| Holdout parquet | `c765423b83d8ab244fb6fb5efaffc2dcf38a22797bbe463e52948bb66adb6d04` |
| Splits parquet | `b65877bdc89c157f181af8086d4127868592a896c2dd5555206040446fda2631` |
| train.json config_hash | `6ace0925ba3e27e878e3c30ea8c493aab4414339bd806e1adf56002cf5696170` (course), `1504400437c6…` (rare3) |

### Seeds & threads

| Seed | Role |
|------|------|
| 2402 | Primary pair (course + rare3, full runs) |
| 2403 | Additional pair |
| 2404 | Additional pair |
| 2202 | Bootstrap seed (eval) |

Threads: measured `torch.get_num_threads()` = 6 (torch default on this machine, not pinned). torch.save bytes are not thread-invariant (probe: same state dict hashed differently at 6 vs. 18 threads) — the full runs and this re-run both used the same default, so hashes are stable within this environment.

---

## 2. Clean-venv setup (Quickstart)

```bash
cd priorlabs-adventskalender/submission/door-22-roman-rare-prior
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

---

## 3. Re-run — Repro steps (25-step smoke without secrets)

### 3a. Smoke train (course + rare3, 25 steps, no network, no REST)

```bash
make smoke
```

Default device: `auto` (resolves to MPS on Apple Silicon). Override: `make smoke DEVICE=cpu`.

Checkpoints land in `checkpoints-smoke/{course,rare3}/seed-2402/step-25.pt` (gitignored). Logs: `reports/train/{mode}-seed-2402.smoke.{jsonl,manifest.json}` (`--log-suffix smoke`).

**Measured wall time (MPS, `make smoke` both modes, 2026-12-30):** total 12.62 s (`_repro_times.json` smoke_s); per mode ~4.3–4.4 s.

### 3b. Re-eval primary pair (course + rare3, seed 2402, step 2000, no REST)

```bash
make eval
```

Equivalently: `python -m src.evaluate --systems course,rare3 --no-rest`

This reads `data/roman_test.parquet` and `data/roman_context.parquet`, loads checkpoints `checkpoints/{course,rare3}/seed-2402/step-2000.pt`, and writes:
- `reports/scoreboard.json`
- `reports/scoreboard.csv`
- `reports/metrics.csv`
- `reports/predictions.parquet`
- `reports/eval_manifest.json`
- `reports/comparison.md`

**Measured wall time (2026-12-30):** `make eval` total 4.18 s (includes import/predict; eval_manifest per system: course 0.763 s, rare3 0.730 s, tabpfn4 REST 2.27 s).

**Scoreboard stand after the re-run:** compared against the pre-F backup (`reports/scoreboard.json.bak`, 53 rows incl. the tabpfn4 REST row): **36 of 53 rows re-computed, 0 value diffs** (course/rare3 rows + paired deltas identical). The tabpfn4 REST row (17 rows) is the published `make eval-rest` state; only timings/server-IDs differ between runs (measured 2026-12-30: REST wall 1.8 s, new fitted_train_set_id — expected, REST server state). Verdict against plan §5 line F: rows, values, and delta identical ⇒ hash/row/delta-abgleich passed.

**Delta vs. published:** AP_minor Δ (rare3 − course) `+0.0023` CI `[−0.0170, +0.0203]`, P(Δ>0) 0.590; Macro-AP Δ `-0.0009` CI `[−0.0139, +0.0115]`, P(Δ>0) 0.440. Small, CI crosses zero — published as-is.

### 3c. Hash verification (checkpoints vs. `reports/weights.sha256`)

```bash
make -s weights-check
```

For each `.pt` file listed in `reports/weights.sha256`, re-hash and compare. All must match. Sidecar `.pt.sha256` files (written by `src.train.save_checkpoint`) are the source of truth; `reports/weights.sha256` is a derived summary for the release manifest.

**Measured (2026-12-30, post-I):** `make -s weights-check` → 14/14 entries OK, exit 0. The single hash authority is `src/verify.py` (I): `make weights-check` → shell re-hash of `reports/weights.sha256`; `python -m src.verify --weights-check` additionally fails on checkpoints not listed; `python -m src.verify --weights-update` (=`make weights-update`) rewrites the list from the sidecars, repo-relative paths, covering every `checkpoints/**/*.pt` (course+rare3 × seeds 2402/2403/2404, steps 25/500/2000; 14 entries). Release-set layout unchanged: seed-2402 steps 25/500/2000 for course+rare3.

**Sidecar-vs-bytes (voice review §5, item 4):** the evaluator no longer only *reads* the sidecar — `_load_nano_system` re-hashes the file bytes and returns `status:"missing"` with a reason on mismatch, so a stale/torn checkpoint cannot silently evaluate. The same re-hash runs in `make weights-check`. Once package I lands `src/verify.py`, this becomes the single hash authority (see Open items).

---

## 4. Full train (course + rare3, seeds 2402/2403/2404, 2000 steps)

```bash
make train
```

**Measured wall time (MPS):**
- course seed-2402: 235.9 s
- rare3 seed-2402: 347.2 s
- rare3 seed-2403: 357.7 s
- rare3 seed-2404: 344.5 s

All <45-min gate. Devices: MPS.

**State of the full runs (2026-12-30, after I):** course and rare3 each have seed-2402/2403/2404 full runs (steps 500/2000; seed-2402 also step-25 smoke). I1 pair eval covers the three (course,rare3) seed pairs. Measured wall times (MPS, `total_wall_s` from `reports/train/*.manifest.json`): course seed-2403 377.6 s, course seed-2404 382.6 s (re-run after MPS-OOM at epoch ~55 under GPU contention; completed_updates 2000, finite_loss true, config_hash `6ace0925…` pinned).

---

## 5. REST reference (optional, needs `TABPFN_TOKEN`)

```bash
cp .env.example .env
# edit .env, fill in your real TABPFN_TOKEN
make eval-rest
```

Or inline: `TABPFN_TOKEN=*** python -m src.evaluate --systems course,rare3,tabpfn4`

The REST client (`src/tabpfn4_rest.py`) resolves the token from env var `TABPFN_TOKEN`, else `<repo>/priorlabs-adventskalender/.env`, else `./.env`. Without a token, `tabpfn4` falls back to `status:"missing"` with a reason (no crash).

**Measured (rest_status.json, 2026-12-30):** wall 1.714 s total (prepare+upload+fit+predict); `model_path: v4_default`, `model_id: /app/tabpfn_models/tabpfn-v4-20261116.safetensors`, `package_version: 10.3.0`. On the F re-run (`make eval-rest`, 2026-12-30): REST total 1.8 s, a fresh `fitted_train_set_id` (server-side fit, expected to differ between runs); metrics/rows unchanged.

---

## 6. What's free from network/REST

| Target | Network? | REST? | Notes |
|--------|----------|-------|-------|
| `make smoke` | ✗ | ✗ | Prior runs on the fly (no Figshare, no HF, no meta download). |
| `make data` | ✓ | ✗ | Downloads pinned meta parquet from HF (revision `a338d5b…`). |
| `make train` | ✗ | ✗ | Course prior is local; rare3 prior is local. |
| `make eval` | ✗ | ✗ | Local checkpoints only (`--no-rest`). |
| `make eval-rest` | ✓ | ✓ | TabPFN v4 via REST (api.priorlabs.ai). |

**Smoke + eval are fully offline.** Data, train, and eval-rest require network.

---

## 7. Open Items (Owner + cross-package)

- **Public repo/weights/video links:** live — repo [github.com/StudiStudiDent/priorlabs-adventskalender](https://github.com/StudiStudiDent/priorlabs-adventskalender), release `door-22-v1.0.0` (tag on main), weights hashes `reports/weights.sha256`, video explainer `docs/video-explainer.html`. Re-check in a logged-out browser after portal save; check weights/links resolve.
- **TABPFN_TOKEN / REST quota:** Owner approval by 8.1.
- **Score delta:** negative results confirmed (AP_minor delta `+0.0023`, CI `[−0.0170, +0.0203]`, P(Δ>0)=0.59). Published as-is.
- **Portability of `make data` (voice §5, item 2):** `src/data.py` resolves the meta cache from the *cwd* (`default_meta_path`, relative `cache/hf/…`), and `fetch_meta.py` carries an absolute user path (`/Users/julius/…`) — the scratch fetch is not portable. Portable path: run `make data` from the submission dir with the pinned meta already verified, or `python -m src.data --meta <path>`; I's relativity fix (task-2) replaces the fetch. F verified: `make data` runs from any cwd as long as `--meta` (or `D22_WORKSPACE`-style cache under cwd) is given. **Marked pending on I** for the fetch leg.
- **Eval output separation (voice §5, item 3) — CLOSED (I, 2026-12-30):** `src/evaluate.py --out` (G's interface, default `reports/`) redirects every eval artifact (scoreboard.json/csv, metrics.csv, predictions.parquet, eval_manifest.json, comparison.md) into a target dir without touching the canonical reports. `--checkpoint-dir` overrides the checkpoint root for re-evals (smoke dirs, alternate seeds). Canonical `make eval` still writes `reports/`; use `--out reports/eval-rerun/` (or `--out reports/eval-smoke-check/`, verified) for side-by-side runs.
- **Eval manifest ↔ input digests (voice §5, item 5):** the eval manifest binds system results but not yet input parquet / prediction digests. Marked pending on G (evaluate.py owner).
- **AP tie-fix / weighted-view recompute (voice §4):** G re-computes the AP-tie numbers; F's re-abgleich above ran against the current (pre-fix) implementation — re-run `make eval` after G's fix and diff again; the diff procedure is documented in §3b.

### Public links (live since 2026-12-31)

| Artifact | URL | Status |
|----------|-----|--------|
| Repo (submission) | [github.com/StudiStudiDent/priorlabs-adventskalender](https://github.com/StudiStudiDent/priorlabs-adventskalender) | live |
| Weights release | [releases/tag/door-22-v1.0.0](https://github.com/StudiStudiDent/priorlabs-adventskalender/releases/tag/door-22-v1.0.0) (tag on main; hashes: `reports/weights.sha256`, 14 checkpoints) | live |
| Video (60–90 s) | [docs/video-explainer.html](https://github.com/StudiStudiDent/priorlabs-adventskalender/blob/main/submission/door-22-roman-rare-prior/docs/video-explainer.html) (HTML explainer, opens from the repo; script: `docs/video-script.md`) | live |

Verify each in a **logged-out browser** (incognito) after the Owner saves. Reload the Door-22 entry and confirm the links resolve.

---

## 8. Tests

```bash
.venv/bin/pytest tests/test_repro.py -v
```

Covers:
- Makefile targets exist (`smoke`, `data`, `train`, `eval`, `eval-rest`).
- `.env.example` completeness (TABPFN_TOKEN placeholder present).
- `reports/weights.sha256` matches checkpoint sidecars.
- `make smoke --dry-run` (or `make -n smoke`) is runnable without error.

**Result (as of 30.12.2026):** see `tests/test_repro.py` output below.

---

## 9. Checkpoint hashes (source: sidecars, re-derived in `reports/weights.sha256`)

All `.pt` files under `checkpoints/` (13 total, all with sidecars; primary pair seed 2402 = steps 25/500/2000, plus 2403/2404 partial runs). Full list: `reports/weights.sha256` (`<pfad>:<sha256>`, re-hashable via `make -s weights-check`).

---

## 10. Notes

- **MPS vs. CPU:** MPS measured; CPU fallback available (`--device cpu`). Not promised bit-identical across devices.
- **Negative results:** AP_minor delta is small and CI crosses zero. Published as-is (plan §5 line F: "Falls Score-Delta null/negativ: genauso publizieren").
- **Threads:** measured `torch.get_num_threads()` = 6 (torch default, unpinned; not the 18 cores). torch.save bytes are thread-sensitive (probe: same state dict → different bytes at 6 vs. 18 threads) — hashes stable within this environment, not promised across thread counts.
- **Bootstrap:** 1000 resamples, seed 2202, percentile CI. Paired delta: `rare3 − course` on common resample indices.
- **`.env` in git:** gitignored. Only `.env.example` is committed.
- **`reports/_test_fixtures/`:** gitignored (root `.gitignore` line: `reports/_test_fixtures/`).
- **`checkpoints-smoke/`:** gitignored (same pattern as `checkpoints/`).

---

*End of repro.md · Package F · Door 22 Roman Rare-Class Prior.*
