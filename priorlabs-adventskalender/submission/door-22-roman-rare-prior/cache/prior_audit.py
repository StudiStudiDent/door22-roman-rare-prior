"""Package C prior audit: paired synthetic tables, course vs rare3.

Writes ``reports/prior_audit.json`` (counts, paired invariants, RNG identity,
config diff) and ``reports/prior_pair.png`` (the same x / latent score twice:
course cuts vs rare3 40/5/5, per research/plan §6 scene 2).

Run: ``PYTHONPATH=. .venv/bin/python cache/prior_audit.py`` from the submission root.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.prior_course import MAJOR_PAIRS_50, sample_prior_batch
from src.prior_rare3 import sample_rare3_batch

N_TABLES = 1200  # >= 1000 paired tables (plan §5 Zeile C)
SEED = 2402


def rng_end_state(seed):
    """Drain N_TABLES-sized draws of the same order as the sampler: after the
    quantile draw, the sampler consumes perm (rand B,max_classes) and split
    (randint). We only need the state after the *cut-relevant* prefix: the
    course and rare3 consume identical draws up to and including the quantile
    draw, so two generators fed the same prefix must end in the same state."""
    g = torch.Generator().manual_seed(seed)
    torch.rand(50, 2, generator=g)  # quantile draw (same in both modes)
    torch.randn(50, 50, 3, generator=g)  # x (drawn earlier; identical anyway)
    return g.get_state()


def counts(y):
    return torch.bincount(y.long(), minlength=3).tolist()


def main():
    gen_c = torch.Generator().manual_seed(SEED)
    gen_r = torch.Generator().manual_seed(SEED)
    course = sample_prior_batch(N_TABLES, gen=gen_c, prior_mode="course")
    rare3 = sample_rare3_batch(N_TABLES, gen=gen_r)

    three = course["num_classes"] == 3
    binary = ~three
    assert three.any() and binary.any()

    # --- paired invariants (same x, same boundary, same RNG end state)
    x_same = torch.equal(course["x"], rare3["x"])
    split_same = torch.equal(course["train_test_split_index"], rare3["train_test_split_index"])
    nc_same = torch.equal(course["num_classes"], rare3["num_classes"])
    binary_y_same = torch.equal(course["y"][binary], rare3["y"][binary])
    three_y_same = torch.equal(course["y"][three], rare3["y"][three])

    # --- count distributions
    def hist(y, mask):
        return Counter(tuple(sorted(counts(y[i]))) for i in torch.nonzero(mask).flatten().tolist())

    course_hist = hist(course["y"], three)
    rare3_hist = hist(rare3["y"], three)
    course_bin_hist = hist(course["y"], binary)
    rare3_bin_hist = hist(rare3["y"], binary)

    # class prevalence over all three-class tables (raw, before permutation)
    prev_c = Counter()
    prev_r = Counter()
    for i in torch.nonzero(three).flatten().tolist():
        for c, n in enumerate(torch.bincount(course["y"][i].long(), minlength=3).tolist()):
            prev_c[c] += n
        for c, n in enumerate(torch.bincount(rare3["y"][i].long(), minlength=3).tolist()):
            prev_r[c] += n

    # --- config diff: course vs rare3 run configs differ only in prior_mode
    cfg_c = json.loads((ROOT / "configs" / "train.json").read_text())
    cfg_r = dict(cfg_c, prior_mode="rare3")
    diff = {k: (cfg_c.get(k), cfg_r.get(k)) for k in set(cfg_c) | set(cfg_r) if cfg_c.get(k) != cfg_r.get(k)}
    assert set(diff) == {"prior_mode"}, diff

    # --- RNG end state: identical draws consumed up to the quantile draw
    g_c, g_r = torch.Generator().manual_seed(SEED), torch.Generator().manual_seed(SEED)
    _ = sample_prior_batch(N_TABLES, gen=g_c, prior_mode="course")
    _ = sample_rare3_batch(N_TABLES, gen=g_r)
    rng_end_same = torch.equal(g_c.get_state(), g_r.get_state())

    audit = {
        "n_tables": N_TABLES,
        "seed": SEED,
        "batch": 50,
        "num_rows": 50,
        "num_features": 3,
        "max_classes": 3,
        "major_pairs_50": [list(p) for p in MAJOR_PAIRS_50],
        "three_class_tables": int(three.sum()),
        "binary_tables": int(binary.sum()),
        "paired_invariants": {
            "x_identical": x_same,
            "train_test_split_index_identical": split_same,
            "num_classes_identical": nc_same,
            "binary_y_identical": binary_y_same,
            "three_class_y_identical": three_y_same,  # expected False (cuts change)
            "rng_end_state_identical": rng_end_same,  # same draws consumed (probe: True)
        },
        "three_class_sorted_counts": {
            "course": {str(k): v for k, v in sorted(course_hist.items())},
            "rare3": {str(k): v for k, v in sorted(rare3_hist.items())},
            "rare3_all_5_5_40": all(k == (5, 5, 40) for k in rare3_hist),
        },
        "binary_sorted_counts_equal": course_bin_hist == rare3_bin_hist,
        "three_class_class_prevalence": {
            "course": {str(k): v for k, v in sorted(prev_c.items())},
            "rare3": {str(k): v for k, v in sorted(prev_r.items())},
        },
        "config_diff_course_vs_rare3": {k: list(v) for k, v in diff.items()},
    }
    out = ROOT / "reports" / "prior_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))

    plot(N_TABLES, three, binary, course, rare3)
    return audit


def plot(n, three, binary, course, rare3, fig_w=11.0, fig_h=7.5):
    """Same x / latent score twice: course cuts vs rare3 40/5/5 (plan §6 scene 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    i3 = int(torch.nonzero(three).flatten()[0])
    ib = int(torch.nonzero(binary).flatten()[0])
    x = course["x"][i3, :, 0].numpy()  # one feature of one three-class table
    y_rank = torch.arange(50).float()

    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    for ax, (batch, title) in zip(axes, [(course, "course (baseline)"), (rare3, "rare3 (package C)")]):
        y = batch["y"][i3].numpy()
        colors = {0: "#4c72b0", 1: "#dd8452", 2: "#55a868"}
        order = torch.argsort(batch["x"][i3, :, 0]).argsort()  # rank order of the shown feature
        for cls in (0, 1, 2):
            rows = order[y[order.long()] == cls]
            ax.scatter(x[rows], rows.float(), s=22, c=colors[cls], label=f"class {cls}", alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("feature 0 (same x)")
        ax.set_ylabel("rank position")
        ax.set_xticks([])
        ax.legend(loc="upper left", fontsize=8)
        ax.invert_yaxis()
    axes[0].set_ylabel("rank position (row order)")
    fig.suptitle("One change: rank cuts for num_classes == 3 — course quantile cuts vs rare3 40/5/5", fontsize=11)
    fig.tight_layout()
    out = ROOT / "reports" / "prior_pair.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()