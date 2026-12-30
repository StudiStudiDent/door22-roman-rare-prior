"""RNG identity check (plan §5 Zeile C, acceptance line):
--mode rare3 with seeds 2402/2403/2404, identity of initial weights to course
per seed, identical number of RNG draws per batch update, reproducible
course/rare batch distributions.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import NanoTabPFNModel
from src.prior_course import sample_prior_batch
from src.prior_rare3 import sample_rare3_batch

SEEDS = (2402, 2403, 2404)
MODEL_CFG = dict(embedding_size=192, num_attention_heads=6, mlp_hidden_size=768,
                 num_layers=6, num_outputs=3)


def init_state(mode_seed):
    """Exactly the train_one_run init path: manual_seed(seed) -> model."""
    torch.manual_seed(mode_seed)
    return NanoTabPFNModel(**MODEL_CFG)


def main():
    # --- 1. initial weights identical course vs rare3 per seed
    ident = {}
    for s in SEEDS:
        torch.manual_seed(s)
        m_course = NanoTabPFNModel(**MODEL_CFG)
        torch.manual_seed(s)
        m_rare = NanoTabPFNModel(**MODEL_CFG)
        sd_c, sd_r = m_course.state_dict(), m_rare.state_dict()
        keys = sorted(sd_c)
        assert keys == sorted(sd_r)
        same = all(torch.equal(sd_c[k], sd_r[k]) for k in keys)
        ident[s] = same
        print(f"seed {s}: init course==rare3 -> {same}")
    assert all(ident.values())

    # --- 2. same x/split/y(binary)/rng-end-state across modes at equal seed, and
    #     distribution reproducible per mode
    checks = {}
    for s in SEEDS:
        g_c = torch.Generator().manual_seed(s)
        g_r = torch.Generator().manual_seed(s)
        b_c = sample_prior_batch(120, gen=g_c, prior_mode="course")
        b_r = sample_rare3_batch(120, gen=g_r)
        ok = (
            torch.equal(b_c["x"], b_r["x"])
            and torch.equal(b_c["train_test_split_index"], b_r["train_test_split_index"])
            and torch.equal(b_c["num_classes"], b_r["num_classes"])
            and torch.equal(g_c.get_state(), g_r.get_state())
        )
        # distribution reproducibility: same seed -> same counts, twice
        b_c2 = sample_prior_batch(120, gen=torch.Generator().manual_seed(s), prior_mode="course")
        b_r2 = sample_rare3_batch(120, gen=torch.Generator().manual_seed(s))
        rep = (
            torch.equal(b_c["num_classes"], b_c2["num_classes"])
            and torch.equal(b_r["num_classes"], b_r2["num_classes"])
        )
        checks[s] = {"paired_identical": ok, "distribution_reproducible": rep}
        print(f"seed {s}: paired identical={ok}, reproducible={rep}")
        assert ok and rep

    # --- 3. course/rare3 batch draws consume identical RNG (draw counts equal)
    g_c = torch.Generator().manual_seed(2402)
    g_r = torch.Generator().manual_seed(2402)
    sample_prior_batch(120, gen=g_c, prior_mode="course")
    sample_rare3_batch(120, gen=g_r)
    print("rng end state identical course vs rare3:", torch.equal(g_c.get_state(), g_r.get_state()))

    print("\nRESULT:", ident, checks)


if __name__ == "__main__":
    main()