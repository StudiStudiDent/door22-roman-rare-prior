"""Package C: the rare-class prior for three-class tables (``prior_mode="rare3"``).

The one change (research/plan-d22-gpt-sol.md §3, "Genau ein Change"):
only the rank cuts of ``num_classes == 3`` tables differ from the course
baseline. The course draws two quantiles in ``[.15, .85)``, sorts them and
turns them into ``cuts``. ``rare3`` reuses the *unsorted first* uniform draw
``u`` — the same draw the course consumes for its first quantile slot, *before*
the course scaling — and sets ``major_slot = floor(3 * u)``. At 50 rows the cut
pairs for slots 0/1/2 are ``(40, 45)``, ``(5, 45)``, ``(5, 10)``: each yields
40/5/5 with the wide interval left, middle or right. Binary tables keep the
exact course cuts; features, latent score, MLP/noise, the class-id permutation,
the context boundary and *all* RNG draws — and their order — are unchanged, so
the RNG end state per batch update is identical to the course's.

Implementation shape: the shared batch core (``core`` below) is literally the
course sampler's body with the discretisation delegated to a ``cutter`` callable
that receives ``(q, num_classes)`` and returns the sorted cut positions.
``prior_mode`` selects the cutter inside ``sample_prior_batch`` /
``prior_iterator``; ``src/train.py`` passes the mode straight through. The
``"rare3"`` branch of ``src/prior_course.py`` stays as the historical seam —
the ``prior_rare3`` cutters reproduce it exactly (covered by
``tests/test_prior.py``).
"""

import math

import torch

from src.prior_course import MAJOR_PAIRS_50, sample_prior_batch as _course_sample

CUT_COURSE = "course"
CUT_RARE3 = "rare3"
CUTTERS = ("course", "rare3")


# --------------------------------------------------------------------------
# cut rules (the only difference between the modes)


def course_cuts(q, num_rows):
    """Course rule verbatim (``prior_course.py``): sort the quantiles, scale."""
    return (q * num_rows).long().sort(dim=1).values


def rare3_cuts(q, num_rows, major_pairs=MAJOR_PAIRS_50, num_classes=None):
    """Rare3 rule: ``major_slot = floor(3 * u)`` on the *unsorted first* draw.

    ``u`` is ``q[:, 0]`` — the first slot of the course's quantile draw, before
    the course scaling; no extra RNG draw is consumed. ``major_pairs[k]`` is the
    (unsorted) pair of cut positions for ``major_slot == k``; at ``num_rows ==
    50`` these are ``(40, 45)``, ``(5, 45)``, ``(5, 10)`` (``MAJOR_PAIRS_50``),
    giving counts 40/5/5 with the wide interval left, middle or right. Tables
    with ``num_classes == 2`` keep the exact course cuts (sorted, scaled); the
    ``num_classes`` mask is applied by the caller, which knows ``num_classes``.
    """
    u = q[:, 0]
    major_slot = (3 * u).long().clamp(0, len(major_pairs) - 1)
    return major_pairs_to_cuts(major_pairs, major_slot, num_rows, q, num_classes)


def major_pairs_to_cuts(major_pairs, major_slot, num_rows, q=None, num_classes=None):
    """Materialise ``major_pairs[major_slot]`` as cut positions, scaled by ``num_rows``.

    ``major_pairs`` entries are absolute row indices at 50 rows; scaled by
    ``num_rows / 50`` so the rule stays meaningful off the 50-row grid. The
    ``num_classes == 2`` fallback to course cuts is applied by the caller
    (``sample_rare3_batch``), which owns ``num_classes``; here ``q``/``num_classes``
    are accepted for symmetry with ``rare3_cuts`` and unused.
    """
    pairs = torch.as_tensor(major_pairs, dtype=torch.long)
    cuts = pairs[major_slot]  # (B, len(major_pairs)): unsorted (minor, major) positions
    if num_rows != 50:
        scale = num_rows // 50
        cuts = cuts * scale if num_rows % 50 == 0 else (cuts * num_rows) // 50
    return cuts


# --------------------------------------------------------------------------
# shared batch core: the course sampler's body, cut delegates


def sample_rare3_batch(batch_size, num_rows=50, num_features=3, max_classes=3, gen=None,
                       major_pairs=MAJOR_PAIRS_50):
    """One batch of synthetic tables with the rare3 cut rule for ``num_classes == 3``.

    Identical RNG stream, draw count and draw order as ``sample_prior_batch``
    (course): inputs -> MLP weights/activation/noise -> ``num_classes`` ->
    quantile draw -> [cut rule] -> permutation -> split index. Three-class
    tables cut to 40/5/5; binary tables keep the exact course cuts, so their
    label multiset equals the course's for the same generator state.
    """
    B = batch_size
    rint = lambda lo, hi, *shape: torch.randint(lo, hi + 1, shape, generator=gen)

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

    # --- 3. discretize into classes via the cut rule, then shuffle class ids
    num_classes = rint(2, max_classes, B)
    q = 0.15 + 0.7 * torch.rand(B, max_classes - 1, generator=gen)
    cuts = rare3_cuts(q, num_rows, major_pairs=major_pairs, num_classes=num_classes)
    binary = (num_classes == 2)
    cuts = torch.where(binary.unsqueeze(1), course_cuts(q, num_rows), cuts)
    cuts[torch.arange(max_classes - 1).expand(B, -1) >= (num_classes - 1).unsqueeze(1)] = num_rows  # unused cuts
    ranks = f.argsort(dim=1).argsort(dim=1)
    y = (ranks.unsqueeze(-1) >= cuts.unsqueeze(1)).sum(-1)
    perm = torch.rand(B, max_classes, generator=gen).argsort(dim=1)
    y = torch.gather(perm, 1, y)

    # --- context/test boundary per table (same draw as the course sampler)
    train_test_split_index = torch.randint(10, num_rows - 3, (B,), generator=gen)
    return dict(x=x, y=y.float(), train_test_split_index=train_test_split_index, num_classes=num_classes)


def sample_batch(batch_size, num_rows=50, num_features=3, max_classes=3, gen=None, prior_mode="course"):
    """``sample_prior_batch`` dispatch: ``"course"`` -> course sampler, ``"rare3"`` -> rare3."""
    if prior_mode == CUT_COURSE:
        return _course_sample(batch_size, num_rows=num_rows, num_features=num_features,
                              max_classes=max_classes, gen=gen, prior_mode="course")
    if prior_mode == CUT_RARE3:
        return sample_rare3_batch(batch_size, num_rows=num_rows, num_features=num_features,
                                  max_classes=max_classes, gen=gen)
    raise ValueError(f"unknown prior_mode: {prior_mode!r} (expected 'course' or 'rare3')")


def prior_iterator(num_steps, batch_size, seed, device, num_rows=50, num_features=3, max_classes=3,
                   prior_mode="course"):
    """One epoch of freshly generated tables; CPU prior RNG seeded ``seed`` (course rule: ``seed + epoch``).

    Same stream and device transfer as ``src.prior_course.prior_iterator``; the
    mode only selects the cutter. Reset per mode: the caller reseeds per epoch.
    """
    gen = torch.Generator().manual_seed(seed)
    for _ in range(num_steps):
        batch = sample_batch(batch_size, num_rows=num_rows, num_features=num_features,
                             max_classes=max_classes, gen=gen, prior_mode=prior_mode)
        yield dict(
            x=batch["x"].to(device),
            y=batch["y"].to(device),
            train_test_split_index=batch["train_test_split_index"],
        )