"""Course prior: synthetic classification tables generated on the fly.

Port of the cookbook cell [6] (``pretrain_nanotabpfn.ipynb``, tabpfn-cookbook
SHA ``e1af3bef59872eaff2fe241538ab70dc49138c80``), verbatim except for the
``prior_mode`` seam and the ``train_test_split_index`` draw, which stays
per-table (like upstream nanotabpfn ``train.py``) instead of per batch.

Each table: ``NUM_ROWS`` Gaussian features, a random MLP (random depth, width,
activation, sparse weights, noise) scored per table, the scalar output cut at
random quantile ranks into ``num_classes`` classes (2..``max_classes``), class
ids permuted, and a random context/test boundary.

Course cut rule (``prior_mode="course"``): ``num_classes`` uniform in
``[2, max_classes]`` per table; quantiles ``q ~ U(0.15, 0.85)`` drawn for
``max_classes - 1`` slots, sorted, ``cuts = (q * NUM_ROWS).long()``; slots
beyond ``num_classes - 1`` set to ``NUM_ROWS``. Rank positions then map rows
to classes and ``perm`` shuffles class ids.

``prior_mode="rare3"`` seam (package C): the only difference allowed is the
rank cuts for ``num_classes == 3`` — the *unsorted first* uniform draw ``u``
*before* the course scaling sets ``major_slot = floor(3 * u)``, and the three
cut pairs for slots 0/1/2 become (40, 45), (5, 45), (5, 10) at 50 rows,
giving 40/5/5. Binary tables keep the exact course cuts. All other RNG draws
(x, MLP weights, noise, splits, permutations) and their order must be
unchanged; ``rare3`` itself is not implemented yet.
"""

import math

import torch

# Cut pairs for ``prior_mode="rare3"`` (package C seam): the wide interval
# ``(major_slot, major_slot+1)`` at 50 rows. major_slot 0 -> (40, 45),
# major_slot 1 -> (5, 45), major_slot 2 -> (5, 10). Only consulted when
# ``max_classes == 3``; pair k is ``(cuts[k], cuts[k+1])`` on the sorted cuts.
MAJOR_PAIRS_50 = ((40, 45), (5, 45), (5, 10))


def sample_prior_batch(batch_size, num_rows=50, num_features=3, max_classes=3, gen=None, prior_mode="course"):
    """Generates ``batch_size`` synthetic classification tables (all on CPU, fully batched)."""
    if prior_mode not in ("course", "rare3"):
        raise ValueError(f"unknown prior_mode: {prior_mode!r} (expected 'course' or 'rare3')")
    B = batch_size
    rint = lambda lo, hi, *shape: torch.randint(lo, hi + 1, shape, generator=gen)
    major_pairs = torch.tensor(MAJOR_PAIRS_50, dtype=torch.long)  # always 3 pairs (max_classes == 3)

    # --- 1. inputs
    x = torch.randn(B, num_rows, num_features, generator=gen)

    # --- 2. a random MLP per table: depth/width shared within the batch, weights/activation/noise per table
    depth = rint(1, 3).item()
    width = rint(8, 32).item()
    activation = rint(0, 2, B)  # 0: tanh, 1: relu, 2: identity (per table)
    h, in_dim = x, num_features
    for _ in range(depth):
        W = torch.randn(B, in_dim, width, generator=gen) / math.sqrt(in_dim)
        W = W * (torch.rand(B, in_dim, width, generator=gen) > 0.3)  # sparse connections
        b = 0.1 * torch.randn(B, 1, width, generator=gen)
        h = torch.bmm(h, W) + b
        act = activation.view(B, 1, 1)
        h = torch.where(act == 0, torch.tanh(h), torch.where(act == 1, torch.relu(h), h))
        in_dim = width
    W_out = torch.randn(B, in_dim, 1, generator=gen) / math.sqrt(in_dim)
    f = torch.bmm(h, W_out).squeeze(-1)
    noise_std = 0.3 * torch.rand(B, 1, generator=gen)
    f = f + noise_std * torch.randn(B, num_rows, generator=gen)
    f = (f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-8)

    # --- 3. discretize into classes via random quantile cuts, then shuffle class ids
    num_classes = rint(2, max_classes, B)
    q = 0.15 + 0.7 * torch.rand(B, max_classes - 1, generator=gen)
    if prior_mode == "rare3":
        # Seam (package C): only the rank cuts change, and only for num_classes == 3.
        # The unsorted first draw ``u`` (same as the course's first ``q`` slot, before
        # scaling) picks the wide interval via ``major_slot = floor(3 * u)``; at 50
        # rows the cut pairs for major_slot 0/1/2 are (40, 45), (5, 45), (5, 10),
        # giving counts 40/5/5 with the wide interval left, middle or right. Binary
        # tables keep the exact course cuts. No extra draws, same RNG end state.
        u = q[:, 0]
        major_slot = (3 * u).long().clamp(0, len(MAJOR_PAIRS_50) - 1)
        cuts = major_pairs[major_slot]  # (B, 2): the two sorted cut positions for the wide interval
        binary = (num_classes == 2)
        course_cuts = (q * num_rows).long().sort(dim=1).values  # exact course rule
        cuts = torch.where(binary.unsqueeze(1), course_cuts, cuts)
        cuts[torch.arange(max_classes - 1).expand(B, -1) >= (num_classes - 1).unsqueeze(1)] = num_rows  # unused cuts
    else:
        q = q.sort(dim=1).values
        cuts = (q * num_rows).long()  # rank positions of the cuts
        cuts[torch.arange(max_classes - 1).expand(B, -1) >= (num_classes - 1).unsqueeze(1)] = num_rows  # unused cuts
    ranks = f.argsort(dim=1).argsort(dim=1)
    y = (ranks.unsqueeze(-1) >= cuts.unsqueeze(1)).sum(-1)
    perm = torch.rand(B, max_classes, generator=gen).argsort(dim=1)
    y = torch.gather(perm, 1, y)

    # --- how many rows are labeled context; the rest must be predicted (per table, like upstream)
    # Course notebook cell [6] draws one scalar ``rint(10, num_rows - 3).item()`` per
    # batch; upstream nanotabpfn ``train.py`` draws one per table (``single_eval_pos``).
    # We keep the per-table draw (the ``FixedSplitBatch`` harness pads every table to
    # the batch's smallest split), which consumes ``B`` draws — the RNG contract is
    # pinned here, so the reference-batch test compares against this module, not the
    # notebook's scalar draw.
    train_test_split_index = torch.randint(10, num_rows - 3, (B,), generator=gen)
    return dict(x=x, y=y.float(), train_test_split_index=train_test_split_index, num_classes=num_classes)


def prior_iterator(num_steps, batch_size, seed, device, num_rows=50, num_features=3, max_classes=3,
                   prior_mode="course"):
    """One epoch of freshly generated tables. Seeded per epoch (course rule: ``seed + epoch``),
    so training curves are reproducible. Tensors are produced on CPU and moved to ``device``."""
    gen = torch.Generator().manual_seed(seed)
    for _ in range(num_steps):
        batch = sample_prior_batch(batch_size, num_rows=num_rows, num_features=num_features,
                                   max_classes=max_classes, gen=gen, prior_mode=prior_mode)
        yield dict(
            x=batch["x"].to(device),
            y=batch["y"].to(device),
            train_test_split_index=batch["train_test_split_index"],
        )