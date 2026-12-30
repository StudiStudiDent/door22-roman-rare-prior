# Door 22 · Roman rare-class prior — repro runner (Package F)
# CLI contract: research/plan-d22-gpt-sol.md §5.
#
# Smoke: course + rare3, seed 2402, 25 steps, configs/smoke.json, checkpoints
# under the gitignored checkpoints-smoke/ tree (step-25), logs to
# reports/train/{mode}-seed-2402.smoke.* — no network, no REST, no meta
# download (the prior generator runs locally on the fly). Override the device
# explicitly, e.g. `make smoke DEVICE=cpu`; default `auto` resolves to MPS.
#
# weights.sha256 releases the full checkpoint set (course + rare3, seeds
# 2402/2403/2404, steps 500/2000; seed-2402 primary pair also step-25 from
# the smoke runs) — same layout as `checkpoints/{mode}/seed-{seed}/step-{N}.pt`;
# sha256s come from the training sidecars (.pt.sha256). `make weights-check`
# re-hashes them live and fails on any mismatch; `make weights-update`
# rewrites the file from the sidecars (after a retrain), covering every .pt.

PY ?= .venv/bin/python
MODES ?= course rare3
SEED ?= 2402
DEVICE ?= auto
SMOKE ?= checkpoints-smoke

.PHONY: smoke data train eval eval-rest weights weights-update weights-check

smoke: ## 25-step smoke train, course + rare3, seed 2402; checkpoints under checkpoints-smoke/
	$(PY) -m src.train --config configs/smoke.json --mode course --seed 2402 \
		--device $(DEVICE) --checkpoint-step 25 --log-suffix smoke \
		--checkpoint-dir $(SMOKE)
	$(PY) -m src.train --config configs/smoke.json --mode rare3 --seed 2402 \
		--device $(DEVICE) --checkpoint-step 25 --log-suffix smoke \
		--checkpoint-dir $(SMOKE)

data: ## build data/*.parquet + reports/data_audit.json from the pinned HF meta (network)
	$(PY) -m src.data

train: ## full runs: course + rare3, seeds 2402/2403/2404, configs/train.json (device per DEVICE)
	for mode in course rare3; do \
		for seed in 2402 2403 2404; do \
			$(PY) -m src.train --config configs/train.json --mode $$mode --seed $$seed \
				--device $(DEVICE); \
		done; \
	done

eval: ## local scoreboard: course,rare3,tabpfn4 checkpoints, no REST (--no-rest)
	$(PY) -m src.evaluate --systems course,rare3,tabpfn4 --no-rest

eval-rest: ## optional TabPFN v4 REST reference (needs TABPFN_TOKEN); tabpfn4 falls back to n/a without a token
	$(PY) -m src.evaluate --systems course,rare3,tabpfn4

weights: weights-check ## alias: verify reports/weights.sha256 (fail on mismatch)

weights-check: ## re-hash every file listed in reports/weights.sha256; FAIL on any mismatch
	@ok=1; \
	for entry in $$(cat reports/weights.sha256); do \
		f=$${entry%%:*}; want=$${entry##*:}; \
		got=$$(shasum -a 256 $$f | cut -d' ' -f1); \
		if [ "$$got" = "$$want" ]; then \
			echo "OK   $$f"; \
		else \
			echo "FAIL $$f (want $$want, got $$got)"; ok=0; \
		fi; \
	done; \
	[ $$ok -eq 1 ] || { echo "weights.sha256 mismatch"; exit 1; }; \
	echo "weights.sha256: all entries match"

weights-update: ## rewrite reports/weights.sha256 from the training sidecars after a retrain
	@$(PY) -m src.verify --weights-update

