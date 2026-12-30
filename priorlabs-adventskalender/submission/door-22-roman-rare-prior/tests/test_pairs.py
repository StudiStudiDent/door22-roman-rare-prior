"""tests/test_pairs.py — Seed-Paar-Vollständigkeit (Paket I1).

Struktur-Checks für ``reports/pairs.json``: drei Paare (2402/2403/2404),
Delta = rare3 − course, CI je Seed (Bootstrap, keine Populations-CI),
Aggregate (Mittel/Min/Max) + Vorzeichenwechsel-Ausgabe.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
PAIRS = BASE / "reports" / "pairs.json"
METRICS = ["ap_minor", "macro_ap", "weighted_f1", "balanced_accuracy"]
SEEDS = ["2402", "2403", "2404"]


def _load():
    if not PAIRS.exists():
        pytest.skip("reports/pairs.json nicht gebaut (I1)")
    return json.loads(PAIRS.read_text())


@pytest.fixture(scope="module")
def data():
    return _load()


class TestPairsStructure:
    def test_seeds_complete(self, data):
        assert sorted(data["pairs"].keys()) == SEEDS, "Seed-Paare unvollständig"

    def test_no_population_ci_flag(self, data):
        assert data["no_population_ci"] is True

    def test_pair_rows_have_delta_and_ci(self, data):
        for seed in SEEDS:
            for met in METRICS:
                r = data["pairs"][seed].get(met)
                assert r is not None, f"{seed}/{met} fehlt"
                assert "value" in r and "ci_lo" in r and "ci_hi" in r, f"{seed}/{met} Delta/CI fehlt"
                assert r["ci_lo"] <= r["value"] <= r["ci_hi"], f"{seed}/{met} CI umschließt Delta nicht"
                assert isinstance(r["value"], float)

    def test_ci_within_bounds(self, data):
        for seed in SEEDS:
            for met in METRICS:
                lo, hi = data["pairs"][seed][met]["ci_lo"], data["pairs"][seed][met]["ci_hi"]
                assert -1.0 <= lo <= hi <= 1.0, f"{seed}/{met} CI außerhalb [-1,1]"

    def test_delta_sign_consistent_with_ci_center(self, data):
        # CI-Zentrum ≈ Delta (Bootstrap-Symmetrie-Näherung, loose)
        for seed in SEEDS:
            for met in METRICS:
                r = data["pairs"][seed][met]
                lo, hi = r["ci_lo"], r["ci_hi"]
                assert abs((lo + hi) / 2 - r["value"]) < 0.02, f"{seed}/{met} CI-Zentrum weicht ab"


class TestAggregate:
    def test_mean_min_max_present(self, data):
        for met in METRICS:
            agg = data["aggregate"][met]
            assert agg["mean"] == pytest.approx(
                sum(v["delta"] for v in agg["per_seed"].values()) / len(SEEDS), abs=1e-4)
            vals = [v["delta"] for v in agg["per_seed"].values()]
            assert agg["min"] == pytest.approx(min(vals), abs=1e-6)
            assert agg["max"] == pytest.approx(max(vals), abs=1e-6)

    def test_sign_flip_reporting(self, data):
        for met in METRICS:
            agg = data["aggregate"][met]
            vals = [v["delta"] for v in agg["per_seed"].values()]
            flip = min(vals) * max(vals) < 0
            assert agg["sign_flip"] == flip, f"{met}: sign_flip-Flag ≠ Vorzeichenwechsel"
            assert len(agg["sign"]) == len(SEEDS)

    def test_no_ci_of_three_pairs_as_population(self, data):
        # Mittel-CI-Avg = Durchschnitt der Seed-CIs (nicht CI der Paare)
        for met in METRICS:
            agg = data["aggregate"][met]
            lo_avg = sum(v["ci95"][0] for v in agg["per_seed"].values()) / len(SEEDS)
            hi_avg = sum(v["ci95"][1] for v in agg["per_seed"].values()) / len(SEEDS)
            assert agg["ci_avg"][0] == pytest.approx(lo_avg, abs=1e-4)
            assert agg["ci_avg"][1] == pytest.approx(hi_avg, abs=1e-4)


class TestProvenance:
    def test_sources_are_repro(self, data):
        for seed, src in data["sources"].items():
            assert (BASE / src).exists(), f"{src} fehlt ({seed})"

    def test_training_manifests_complete(self, data):
        for m in ("course", "rare3"):
            for s in ("2402", "2403", "2404"):
                key = f"{m}-{s}"
                assert key in data["training"], f"Manifest {key} fehlt"
                assert data["training"][key]["completed_updates"] == 2000

    def test_wall_times_present(self, data):
        for key, rec in data["training"].items():
            assert rec["total_wall_s"] and rec["total_wall_s"] > 0, f"{key}: total_wall_s fehlt"
            assert rec["finite_loss"] is True, f"{key}: finite_loss"
