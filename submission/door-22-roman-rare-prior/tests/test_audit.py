"""tests/test_audit.py — I2: Daten-Audit-Gates (Paket I).

Checks auf reports/data_audit.json (computed, nicht hardcoded),
reports/probe_i2.json und reports/sentinel_analysis.json:
I2a EventID-Identität, I2b extinction_F146-Sentinel, I2c Dedupe/Sort,
I2d >5%-Ausschluss-Gate (data.py gate_exclusion / MAX_EXCLUDED_SHARE_PCT).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
AUDIT = BASE / "reports" / "data_audit.json"
PROBE = BASE / "reports" / "probe_i2.json"
SENTINEL = BASE / "reports" / "sentinel_analysis.json"


@pytest.fixture(scope="module")
def audit():
    if not AUDIT.exists():
        pytest.skip("reports/data_audit.json nicht gebaut (I2)")
    return json.loads(AUDIT.read_text())


@pytest.fixture(scope="module")
def probe():
    if not PROBE.exists():
        pytest.skip("reports/probe_i2.json nicht gebaut (I2)")
    return json.loads(PROBE.read_text())


class TestIdentityI2a:
    def test_eventid_computed_not_hardcoded(self, audit):
        blk = audit["cross_group_identity"]
        assert blk["eventid_distinct"] == 10000
        assert blk["eventid_spanning_gt1_group"] == 10000, "Identitäts-Count ≠ computed"
        assert blk["eventid_group_span_max"] == 91
        assert "9000" not in json.dumps(blk), "alter Hardcode '9000' noch drin"

    def test_identity_note_matches_counts(self, audit):
        blk = audit["cross_group_identity"]
        assert blk["eventid_spanning_gt1_label"] == 1000, "Label-Mix-Zählung gewichen"
        assert "no (ra_deg, dec_deg) in the contract projection" in blk["note"] or "repeated index" in blk["note"]

    def test_probe_identity_block(self, probe):
        blk = probe["identity"]
        assert blk["event_id_unique"] > 0
        assert blk["eventid_distinct"] <= 10000


class TestSentinelI2b:
    def test_sentinel_report_exists(self):
        assert SENTINEL.exists(), "reports/sentinel_analysis.json fehlt"

    def test_sentinel_group_level_verdict(self):
        s = json.loads(SENTINEL.read_text())
        assert s["feature"] == "extinction_F146"
        assert s["value"] == pytest.approx(0.3116577763446894)
        assert s["rows_sentinel"] == 5888
        assert s["rows_pct"] < 5.0, "Sentinel-Anteil ≥ 5%-Gate"
        assert s["groups_sentinel_distinct"] == 20
        assert "group" in s["verdict"].lower()

    def test_sentinel_class_asymmetry(self):
        s = json.loads(SENTINEL.read_text())
        assert s["per_class_sentinel"]["RMDC26_1S1L_ML"] == 5182
        assert s["per_class_sentinel"]["RMDC26_1S2L_ML"] == 706
        assert s["per_class_sentinel"].get("RMDC26_2S2L_ML", 0) == 0

    def test_sentinel_sensitivity(self):
        s = json.loads(SENTINEL.read_text())
        assert s["sensitivity"]["replace_with"] == "median"
        assert s["sensitivity"]["rows_affected_pct"] < 2.0


class TestDedupeSortI2c:
    def test_sort_evidence(self, probe):
        blk = probe["sort_dedupe"]
        assert blk["ctx_ids_in_pool"] == 128
        assert blk["ctx_vs_hol_triple"] == 0, "Kontext-Holdout-Kollision in Frozen Splits"
        assert blk["whole_pool_vs_holdout_triple"] == 0, "Whole-Pool-Kollision gegen Holdout"

    def test_sort_order_flags(self, probe):
        blk = probe["sort_dedupe"]
        assert "ctx_sorted" in blk and "hol_sorted" in blk, "Sort-Order-Check fehlt"

    def test_cross_pool_values(self, probe):
        blk = probe["sort_dedupe"]
        assert "tE_helio" in blk["cross_mode_values"]
        assert blk["cross_mode_values"]["tE_helio"]["shared_values"] == 0


class TestGateI2d:
    def test_max_excluded_share_pct_contract(self):
        from src.data import MAX_EXCLUDED_SHARE_PCT, gate_exclusion
        assert MAX_EXCLUDED_SHARE_PCT == 5.0

    def test_gate_fires_above_threshold(self):
        import pandas as pd
        from src.data import gate_exclusion
        ctx = pd.DataFrame({"label": [0] * 100, "event_id": range(100), "field": 1.0, "subrun": 0.0,
                            "tE_helio": 1.0, "piE": 1.0, "extinction_F146": 1.0})
        hol = pd.DataFrame({"label": [0] * 100, "event_id": range(200, 300), "field": 1.0, "subrun": 0.0,
                            "tE_helio": 1.0, "piE": 1.0, "extinction_F146": 1.0})
        # 100 von 100 Kontextzeilen = 100 % Ausschluss einer Klasse → Gate
        rep = {"holdout_rows_before": len(hol),
               "duplicates_lost_per_class": {"RMDC26_1S1L_ML": len(ctx), "RMDC26_1S2L_ML": 0, "RMDC26_2S2L_ML": 0}}
        out = gate_exclusion(ctx, hol, rep, pool=ctx)
        assert out["max_excluded_share_pct"] == 5.0
        assert out["pass"] is False, "100%-Exclusion einer Klasse feuert nicht"
        assert out["fired"]

    def test_gate_passes_at_zero(self):
        import pandas as pd
        from src.data import gate_exclusion
        ctx = pd.DataFrame({"label": [0] * 100, "event_id": range(100), "field": 1.0, "subrun": 0.0,
                            "tE_helio": 1.0, "piE": 1.0, "extinction_F146": 1.0})
        hol = pd.DataFrame({"label": [0] * 100, "event_id": range(200, 300), "field": 1.0, "subrun": 0.0,
                            "tE_helio": 1.0, "piE": 1.0, "extinction_F146": 1.0})
        rep = {"holdout_rows_before": len(hol),
               "duplicates_lost_per_class": {"RMDC26_1S1L_ML": 0, "RMDC26_1S2L_ML": 0, "RMDC26_2S2L_ML": 0}}
        out = gate_exclusion(ctx, hol, rep, pool=ctx)
        assert out["pass"] is True
        assert out["fired"] == []
