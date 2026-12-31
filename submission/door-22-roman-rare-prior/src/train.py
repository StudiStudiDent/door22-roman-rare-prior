"""Training harness for the course nanoTabPFN baseline (package B).

Recipe (research/plan-d22-gpt-sol.md §3, "Baseline course"):
* model: 192 embedding, 6 heads, MLP hidden 768, 6 layers, 3 logits (FP32)
* pretraining: 80 epochs x 25 updates, batch 50, tables of 50 rows x 3 features
* optimizer: AdamW Schedule-Free, LR 1e-4, weight decay 0, clip grad norm 1.0
* loss: cross-entropy on the masked query (test) rows only
* prior: course generator on the fly (``src/prior_course.py``), deterministic
  CPU prior RNG with course rule ``seed + epoch``; reset per mode
* checkpoints: ``checkpoints/{mode}/seed-{seed}/step-{500,2000}.pt`` in the
  ``optimizer.eval()`` state (eval weights swapped into ``model`` + a
  ``model.eval()`` flag), training continues afterwards with ``train()`` again
* logs: ``reports/train/{mode}-seed-{seed}.jsonl`` — completed updates,
  epoch loss, synchronised train wall time + total time, device/hardware/
  pins/config hash; weights as ``state_dict``, SHA-256 in the manifest

CLI: ``python -m src.train [--mode course|rare3] [--seed N] [--epochs N]
[--steps-per-epoch N] [--device mps|cpu|cuda] [--config configs/train.json]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import schedulefree
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import CourseConfig, NanoTabPFNModel, count_parameters
from src.prior_course import prior_iterator as course_prior_iterator
from src.prior_rare3 import prior_iterator as rare3_prior_iterator

# ``prior_mode`` -> iterator. ``course`` keeps the B module (bit-identical to the
# course checkpoints); ``rare3`` routes through the C module (same draws/order,
# only the ``num_classes == 3`` rank cuts change). Reset per mode: each epoch
# reseeds the CPU prior RNG (``seed + epoch``, course rule).
PRIOR_ITERATORS = {"course": course_prior_iterator, "rare3": rare3_prior_iterator}


def make_prior_iterator(mode):
    try:
        return PRIOR_ITERATORS[mode]
    except KeyError:
        raise ValueError(f"unknown prior_mode: {mode!r} (expected 'course' or 'rare3')")

DEFAULT_CONFIG = Path("configs/train.json")

# --------------------------------------------------------------------------
# environment / hardware metadata


def hardware_info():
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "chip": None,
        "cpu_count": os.cpu_count(),
    }
    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        info["chip"] = chip or None
    except Exception:
        pass
    return info


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def pins():
    """Upstream references: cookbook notebook and nanotabpfn model/train SHAs."""
    return {
        "cookbook": "tabpfn-cookbook notebooks/pretrain_nanotabpfn.ipynb @ e1af3bef59872eaff2fe241538ab70dc49138c80",
        "nanotabpfn": "automl/nanoTabPFN @ 6071eec58a1a3225854480125001d5a62e279f6d",
    }


def config_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    if path.is_absolute() or path.exists():
        with open(path) as fh:
            return json.load(fh)
    return json.loads(json.dumps(DEFAULT_CONFIG_FALLBACK))


DEFAULT_CONFIG_FALLBACK = {
    "epochs": 80,
    "steps_per_epoch": 25,
    "batch_size": 50,
    "num_rows": 50,
    "num_features": 3,
    "max_classes": 3,
    "lr": 1e-4,
    "weight_decay": 0.0,
    "clip": 1.0,
    "seeds": [2402],
    "prior_mode": "course",
    "model": dict(CourseConfig),
}

# --------------------------------------------------------------------------
# determinism / seeds


def set_seeds(seed, device="cpu"):
    """Same init weights per pair member: torch.manual_seed covers the model init."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)


class FixedSplitBatch:
    """One prior batch padded to a single shared train/test boundary.

    The course prior draws ``train_test_split_index`` per table; the model
    takes one shared int. Every table's rows stay in their original order and
    the shared boundary is the batch's *smallest* split ``s_min``:

    * ``y_train = y[:, :s_min]`` — the labeled context the model attends to;
    * ``x[:, s_min:]`` — query rows; the model emits logits for all of them;
    * ``score_mask`` (B, R - s_min) — True only on rows ``>= split_i`` of
      table ``i``, i.e. the table's own query rows. Rows in
      ``[s_min, split_i)`` of tables with a larger split are *extra context*
      for that table: they enter its forward pass as unlabeled query rows but
      are never scored, and their labels never appear in ``y_train`` of the
      model call. Per-table splits below ``s_min`` cannot occur by
      construction (``s_min`` is the minimum).

    The loss therefore only ever scores query rows (CE on masked query rows),
    and no test label is fed to a labeled row's forward pass.
    """

    def __init__(self, batch):
        split = batch["train_test_split_index"].to(batch["x"].device)  # (B,)
        self.split = int(split.min())  # shared boundary = smallest split
        x, y = batch["x"], batch["y"]
        self.x = x
        self.y = y
        rows = torch.arange(x.shape[1], device=x.device)
        self.score_mask = (rows.unsqueeze(0) >= split.unsqueeze(1)) & (rows.unsqueeze(0) >= self.split)
        self.score_mask = self.score_mask[:, self.split:]  # (B, R - s_min)

    def labeled(self):
        return self.y[:, : self.split]

    def masked_targets(self):
        """(B, R - s_min) long labels of the query rows; entries outside
        ``score_mask`` are zeroed and never contribute to the loss."""
        return self.y[:, self.split:].long() * self.score_mask.long()


def padded_batches(it):
    """Yield ``FixedSplitBatch`` per raw batch from ``prior_iterator``."""
    for batch in it:
        yield FixedSplitBatch(batch)


# --------------------------------------------------------------------------
# checkpoints (eval snapshot: optimizer.eval() state with eval weights in model)


def eval_snapshot(model, optimizer):
    """Return (state_dict, meta) with parameters swapped to the schedule-free
    eval (averaged) weights, as optimizer.eval() would expose them; the model
    is restored to its train weights afterwards."""
    train_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer.eval()
    eval_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(train_w)  # restore train weights; training continues after
    optimizer.train()
    meta = {"mode": "eval", "eval_state": True}
    return eval_w, meta


def save_checkpoint(path, model, optimizer, extra):
    eval_w, meta = eval_snapshot(model, optimizer)
    payload = {"model_state_dict": eval_w, "optimizer_state_dict": optimizer.state_dict(), "meta": meta}
    payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    with open(str(path) + ".sha256", "w") as fh:
        fh.write(f"{sha}  {path.name}\n")
    return sha


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    """Load a checkpoint; restores eval weights into ``model`` and the
    optimizer state when given. Returns (model, optimizer, meta)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return model, optimizer, payload.get("meta", {})


# --------------------------------------------------------------------------
# training


def train_one_run(cfg, mode, seed, device, checkpoint_steps=(500, 2000), log_path=None, manifest_path=None,
                  smoke=False):
    device = resolve_device(device)
    model_cfg = dict(cfg["model"])
    torch.manual_seed(seed)  # same initial weights per pair, per mode reset below
    model = NanoTabPFNModel(**model_cfg).to(device)
    optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    # checkpoint_dir is a destination, not part of the training recipe: strip it
    # (and its inherited default) so config_hash stays stable across --checkpoint-dir.
    recipe_cfg = json.loads(json.dumps(cfg))
    recipe_cfg.pop("checkpoint_dir", None)

    epochs = cfg["epochs"]
    spe = cfg["steps_per_epoch"]
    total_steps = epochs * spe
    checkpoints = {s: s for s in checkpoint_steps}

    log = log_path and Path(log_path)
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log, "w")
    manifest = manifest_path and Path(manifest_path)

    t_start = time.time()
    completed = 0
    epoch_records = []
    history = []
    finite_ok = True
    labels_seen = set()

    model.train()
    optimizer.train()
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        gen_seed = seed + epoch  # course rule: deterministic CPU prior RNG per epoch
        batches = padded_batches(
            make_prior_iterator(mode)(
                spe, cfg["batch_size"], gen_seed, device,
                num_rows=cfg["num_rows"], num_features=cfg["num_features"], max_classes=cfg["max_classes"],
                prior_mode=mode,
            )
        )
        total_loss = 0.0
        n_scored = 0
        for batch in batches:
            labels_seen.update(batch.y.unique().tolist())
            # shared boundary = smallest split; y_train holds only labeled rows
            logits = model(batch.x, batch.labeled(), train_test_split_index=batch.split)
            mask = batch.score_mask  # (B, R - s_min): True on the table's own query rows
            targets = batch.masked_targets()  # (B, R - s_min), zeroed outside mask
            loss = criterion(logits.reshape(-1, logits.shape[-1])[mask.reshape(-1)], targets.reshape(-1)[mask.reshape(-1)])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            optimizer.step()
            val = loss.item()
            total_loss += val
            n_scored += int(mask.sum())
            completed += 1
            if not math.isfinite(val):
                finite_ok = False
        epoch_loss = total_loss / spe
        history.append({"epoch": epoch, "loss": epoch_loss, "completed_updates": completed})
        sync(device)
        wall = time.time() - t_epoch
        record = {
            "event": "epoch",
            "epoch": epoch,
            "completed_updates": completed,
            "epoch_loss": epoch_loss,
            "scored_query_rows": n_scored,
            "epoch_wall_s": round(wall, 3),
            "elapsed_s": round(time.time() - t_start, 3),
            "device": device,
        }
        if log:
            log_fh.write(json.dumps(record) + "\n")
            log_fh.flush()
        print(f"epoch {epoch:3d} | {wall:5.1f}s | loss {epoch_loss:.4f} | updates {completed}", flush=True)

        # checkpoints at absolute update counts (eval state, then continue)
        for step_at in sorted(checkpoints):
            if completed >= step_at and step_at not in [r.get("step") for r in epoch_records if r.get("event") == "checkpoint"]:
                step_dir = Path(cfg.get("checkpoint_dir", ROOT / "checkpoints")) / mode / f"seed-{seed}"
                ck = step_dir / f"step-{step_at}.pt"
                sha = save_checkpoint(
                    ck, model, optimizer,
                    extra={
                        "mode": mode, "seed": seed, "step": step_at, "epoch": epoch,
                        "config": recipe_cfg, "config_hash": config_hash(recipe_cfg),
                        "device": device, "hardware": hardware_info(), "pins": pins(),
                        "num_parameters": count_parameters(model),
                    },
                )
                rec = {"event": "checkpoint", "step": step_at, "epoch": epoch, "path": str(ck), "sha256": sha,
                       "wall_s": round(time.time() - t_start, 3)}
                epoch_records.append(rec)
                if log:
                    log_fh.write(json.dumps(rec) + "\n")
                    log_fh.flush()
                print(f"checkpoint step-{step_at} -> {ck} sha256={sha[:16]}…", flush=True)

    sync(device)
    total_wall = time.time() - t_start

    summary = {
        "event": "summary",
        "mode": mode,
        "seed": seed,
        "device": device,
        "completed_updates": completed,
        "epochs": epochs,
        "steps_per_epoch": spe,
        "total_wall_s": round(total_wall, 3),
        "finite_loss": finite_ok,
        "labels_seen": sorted(labels_seen),
        "config": recipe_cfg,
        "config_hash": config_hash(recipe_cfg),
        "hardware": hardware_info(),
        "pins": pins(),
        "num_parameters": count_parameters(model),
        "checkpoints": [r["path"] for r in epoch_records if r.get("event") == "checkpoint"],
    }
    if log:
        log_fh.write(json.dumps(summary) + "\n")
        log_fh.close()
    if manifest:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest, "w") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")
    return model, optimizer, summary


# --------------------------------------------------------------------------
# CLI


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the course nanoTabPFN baseline.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--mode", choices=["course", "rare3"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    ap.add_argument("--checkpoint-step", type=int, action="append", default=None, dest="checkpoint_steps")
    ap.add_argument("--log-suffix", default=None, help="suffix for the log/manifest tag, e.g. 'smoke'")
    ap.add_argument("--checkpoint-dir", default=None,
                    help="override checkpoint destination (default: checkpoints/)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg = json.loads(json.dumps(cfg))  # deep copy
    if args.mode:
        cfg["prior_mode"] = args.mode
    if args.checkpoint_dir:
        cfg["checkpoint_dir"] = args.checkpoint_dir
    mode = cfg.get("prior_mode", "course")
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.steps_per_epoch:
        cfg["steps_per_epoch"] = args.steps_per_epoch
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    device = resolve_device(args.device)

    steps = tuple(args.checkpoint_steps) if args.checkpoint_steps else (500, 2000)

    print(f"mode={mode} seeds={seeds} device={device} epochs={cfg['epochs']}x{cfg['steps_per_epoch']} "
          f"batch={cfg['batch_size']} lr={cfg['lr']}")
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return 0

    results = []
    for seed in seeds:
        tag = f"{mode}-seed-{seed}"
        if args.log_suffix:
            tag = f"{tag}.{args.log_suffix}"
        log_path = ROOT / "reports" / "train" / f"{tag}.jsonl"
        manifest_path = ROOT / "reports" / "train" / f"{tag}.manifest.json"
        print(f"\n=== {tag} ===", flush=True)
        _, _, summary = train_one_run(
            cfg, mode, seed, device,
            checkpoint_steps=steps, log_path=log_path, manifest_path=manifest_path,
        )
        results.append(summary)
    print(f"\ndone: {len(results)} runs, total wall {sum(r['total_wall_s'] for r in results):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())