"""Shared fixtures for tests (no network): course-2402 model init, reference batch, checkpoint round-trip."""

from pathlib import Path

import numpy as np
import torch

from src.model import NanoTabPFNClassifier, count_parameters, make_model
from src.prior_course import sample_prior_batch

ROOT = Path(__file__).resolve().parent.parent


def init_course_model(seed=2402, device="cpu"):
    """Fresh model with the same initial weights as the pair seed (course recipe)."""
    torch.manual_seed(seed)
    return make_model().to(device)


def reference_batch(batch_size=6, seed=2402, gen_seed=2403, num_rows=50, num_features=3, max_classes=3,
                    device="cpu"):
    """Deterministic course-prior batch: same ``gen`` sequence, same tables, twice."""
    gen = torch.Generator().manual_seed(gen_seed)
    batch = sample_prior_batch(batch_size, num_rows=num_rows, num_features=num_features, max_classes=max_classes, gen=gen)
    batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def forward_probs(model, batch, split=None, device="cpu"):
    """One forward in eval mode: returns softmax probabilities for the query rows."""
    split = batch["train_test_split_index"].min().item() if split is None else split
    y_train = batch["y"][:, :split]
    logits = model(batch["x"], y_train, train_test_split_index=split)
    return torch.softmax(logits, dim=-1)


def checkpoint_roundtrip_payload(model, seed=2402, device="cpu"):
    """Save + reload a checkpoint on CPU; returns (payload, model2, classifier probs fn)."""
    import schedulefree
    from src.train import save_checkpoint, load_checkpoint

    tmp = Path(__file__).resolve().parent.parent / "reports" / "_test_fixtures"
    payload_path = tmp / f"roundtrip-seed-{seed}.pt"
    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=1e-4, weight_decay=0.0)
    # a few steps so eval weights diverge from train weights
    opt.train()
    crit = torch.nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(7)
    for _ in range(3):
        b = sample_prior_batch(8, gen=gen)
        s = b["train_test_split_index"].min().item()
        logits = model(b["x"].to(device), b["y"].to(device)[:, :s], train_test_split_index=s)
        loss = crit(logits.reshape(-1, 3), b["y"].to(device)[:, s:].long().reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    save_checkpoint(payload_path, model, opt, extra={"mode": "course", "seed": seed, "step": 3})
    model2 = make_model()
    opt2 = schedulefree.AdamWScheduleFree(model2.parameters(), lr=1e-4, weight_decay=0.0)
    model2, opt2, meta = load_checkpoint(payload_path, model2, opt2, device="cpu")
    model2.eval()
    return payload_path, model2, meta