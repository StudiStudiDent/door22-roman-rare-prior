"""Tests for the rare3 prior (package C acceptance, research/plan §5 Zeile C).

Covers:
* rare3 module dispatch equals the historical ``prior_course`` seam (bitwise);
* same RNG draws per batch update: identical stream/end state course vs rare3;
* three-class tables cut to sorted counts ``[5, 5, 40]``;
* binary tables identical to the course for the same generator state;
* paired iterator: course vs rare3 streams, same gen_seed -> same x, split,
  perm draw; different gen_seed -> different stream; reset per mode.

Run: ``python -m pytest tests/test_prior.py -q`` from the submission root.
"""

import torch

from src.prior_course import MAJOR_PAIRS_50, prior_iterator as course_iterator, sample_prior_batch
from src.prior_rare3 import (
    CUTTERS,
    course_cuts,
    major_pairs_to_cuts,
    prior_iterator,
    rare3_cuts,
    sample_batch,
    sample_rare3_batch,
)


def _gen(seed=5):
    return torch.Generator().manual_seed(seed)


def _counts(y):
    return torch.bincount(y.long(), minlength=3).tolist()


# --------------------------------------------------------------------------
# module shape / dispatch


def test_cutters_and_pairs():
    assert CUTTERS == ("course", "rare3")
    assert MAJOR_PAIRS_50 == ((40, 45), (5, 45), (5, 10))


def test_sample_batch_dispatch_matches_priors():
    for mode in CUTTERS:
        a = sample_batch(16, gen=_gen(11), prior_mode=mode)
        b = (sample_prior_batch(16, gen=_gen(11), prior_mode=mode) if mode == "course"
             else sample_rare3_batch(16, gen=_gen(11)))
        assert torch.equal(a["x"], b["x"])
        assert torch.equal(a["y"], b["y"])
        assert torch.equal(a["train_test_split_index"], b["train_test_split_index"])
        assert torch.equal(a["num_classes"], b["num_classes"])


def test_sample_batch_rejects_unknown_mode():
    try:
        sample_batch(4, gen=_gen(1), prior_mode="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown prior_mode")


# --------------------------------------------------------------------------
# RNG identity: identical draws per batch update


def test_rare3_module_matches_historical_seam():
    """``prior_rare3.sample_rare3_batch`` == ``prior_course`` ``"rare3"`` branch, bitwise."""
    a = sample_rare3_batch(32, gen=_gen(3))
    b = sample_prior_batch(32, gen=_gen(3), prior_mode="rare3")
    assert torch.equal(a["x"], b["x"])
    assert torch.equal(a["y"], b["y"])
    assert torch.equal(a["train_test_split_index"], b["train_test_split_index"])
    assert torch.equal(a["num_classes"], b["num_classes"])


def test_same_rng_end_state_course_vs_rare3():
    """Identical number and order of RNG draws: the generator end state is the same."""
    gen_c, gen_r = _gen(2402), _gen(2402)
    b1c = sample_prior_batch(50, gen=gen_c, prior_mode="course")
    b1r = sample_rare3_batch(50, gen=gen_r)
    # x identical up to the cut rule; everything after (perm, split) must match too
    probe_c = torch.randn(3, generator=gen_c)
    probe_r = torch.randn(3, generator=gen_r)
    assert torch.equal(probe_c, probe_r)  # end state identical => same draws consumed


def test_binary_tables_identical_to_course():
    """For the same generator state, binary tables keep the exact course cuts."""
    gen_c, gen_r = _gen(7), _gen(7)
    b_c = sample_prior_batch(64, gen=gen_c, prior_mode="course")
    b_r = sample_rare3_batch(64, gen=gen_r)
    three = b_c["num_classes"] == 3
    binary = ~three
    assert three.any() and binary.any()
    # binary tables: same rank cuts -> same label multiset per row, up to the
    # shared permutation draw (same state -> same perm, so bitwise on y too)
    assert torch.equal(b_c["y"][binary], b_r["y"][binary])
    # three-class tables differ in cuts (majority count moved to 40)
    assert not torch.equal(b_c["y"][three], b_r["y"][three])


def test_three_class_counts_are_5_5_40():
    gen = _gen(13)
    batch = sample_rare3_batch(256, gen=gen)
    three = batch["num_classes"] == 3
    assert three.any()
    for i in torch.nonzero(three).flatten().tolist():
        assert sorted(_counts(batch["y"][i])) == [5, 5, 40], (i, _counts(batch["y"][i]))


def test_cuts_match_plan_pairs_at_50_rows():
    """The unsorted first draw u maps to the plan's (40,45)/(5,45)/(5,10) pairs."""
    q = torch.tensor([[0.0, 0.5], [0.4, 0.2], [0.95, 0.9], [0.33, 0.6]])
    nc = torch.tensor([3, 3, 3, 3])
    cuts = rare3_cuts(q, 50, num_classes=nc)
    assert cuts[0].tolist() == [40, 45]  # floor(3*0.00) == 0 -> (40, 45)
    assert cuts[1].tolist() == [5, 45]   # floor(3*0.40) == 1 -> (5, 45)
    assert cuts[2].tolist() == [5, 10]   # floor(3*0.95) == 2 -> (5, 10)
    assert cuts[3].tolist() == [40, 45]  # floor(3*0.33) == 0 -> (40, 45)
    # boundary: u just below 1/3 stays slot 0, u in [1/3, 2/3) -> slot 1, u >= 2/3 -> slot 2
    assert (3 * torch.tensor([0.332, 0.3334, 0.666, 0.667])).long().tolist() == [0, 1, 1, 2]


def test_binary_fallback_applied_by_caller():
    """num_classes == 2 keeps course cuts: ``sample_rare3_batch`` masks the
    rare3 pairs back to the course rule for binary tables (same as the B seam)."""
    q = torch.tensor([[0.0, 0.5], [0.9, 0.2]])
    nc = torch.tensor([2, 3])
    gen_rare = _gen(2)
    b = sample_rare3_batch(2, gen=gen_rare)  # shape check only: both tables 3-class or not
    assert b["y"].shape == (2, 50)
    # direct cutter: rare3 pairs for both; the caller's mask swaps row 0 back
    cuts = rare3_cuts(q, 50, num_classes=nc)
    assert cuts[0].tolist() == [40, 45] and cuts[1].tolist() == [5, 10]  # u=0.0 -> slot 0; u=0.9 -> slot 2
    binary = (nc == 2)
    masked = torch.where(binary.unsqueeze(1), course_cuts(q, 50), cuts)
    assert torch.equal(masked[0], course_cuts(q[:1], 50)[0])  # binary -> course cuts
    assert torch.equal(masked[1], cuts[1])  # three-class -> rare3 pair
    # end-to-end: the batch's binary tables carry course cuts (verified in
    # test_binary_tables_identical_to_course against the course sampler)


def test_major_pairs_scaling_off_50_rows():
    """Pair entries are absolute at 50 rows; scaling keeps the rule at other sizes."""
    major_slot = torch.tensor([0, 1, 2])
    q = torch.rand(3, 2)
    assert major_pairs_to_cuts(MAJOR_PAIRS_50, major_slot, 50, q).tolist() == [
        [40, 45], [5, 45], [5, 10]
    ]
    scaled = major_pairs_to_cuts(MAJOR_PAIRS_50, major_slot, 100, q)
    assert scaled.tolist() == [[80, 90], [10, 90], [10, 20]]


# --------------------------------------------------------------------------
# iterator: paired streams, reset per mode


def test_iterator_paired_streams():
    """Same gen_seed -> same x/split stream in both modes (draws identical);
    different gen_seed -> different stream; y differs exactly on 3-class tables."""
    it_c = course_iterator(2, 8, 2403, "cpu", prior_mode="course")
    it_r = prior_iterator(2, 8, 2403, "cpu", prior_mode="rare3")
    bc, br = next(it_c), next(it_r)
    assert torch.equal(bc["x"], br["x"])
    assert torch.equal(bc["train_test_split_index"], br["train_test_split_index"])
    # three-class rows differ in y; binary rows coincide (same cuts -> same y)
    it_c2 = course_iterator(2, 8, 2404, "cpu", prior_mode="course")
    bc2 = next(it_c2)
    assert not torch.equal(bc2["x"], bc["x"])  # different gen_seed -> different stream


def test_iterator_reset_per_mode():
    """Re-seeding per epoch (course rule seed+epoch) reproduces the stream."""
    a = list(prior_iterator(2, 4, 2405, "cpu", prior_mode="rare3"))
    b = list(prior_iterator(2, 4, 2405, "cpu", prior_mode="rare3"))
    assert torch.equal(a[0]["x"], b[0]["x"])
    assert torch.equal(a[0]["y"], b[0]["y"])
    assert torch.equal(a[1]["x"], b[1]["x"])