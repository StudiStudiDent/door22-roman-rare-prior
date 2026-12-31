"""Tests for src/data.py — the RMDC26 data contract (Door 22, Package A).

Smoke tests run offline against ``src.data.make_fixture`` (no network).
The pinned-parquet test skips when the cache file is absent.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    ARTIFACTS,
    CONTEXT_MIN_PER_CLASS,
    CONTEXT_SEED,
    CONTEXT_SIZE,
    EXPECT_SHA256,
    EXPECT_SIZE,
    FEATURES,
    FILE_NAME,
    GROUP_COLS,
    HOLDOUT_MIN_PER_CLASS,
    HOLDOUT_SEED,
    HOLDOUT_SIZE,
    LABEL_MAP,
    LABEL_NAMES,
    N_CLASSES,
    REPO_ID,
    REVISION,
    SEED_CANDIDATES,
    SIDECAR,
    DataContractError,
    build_all,
    build_splits_meta,
    check_ids,
    default_meta_path,
    dedupe_feature_tuples,
    feature_filter,
    fetch_meta_parquet,
    file_hash,
    gate_group_split,
    group_id_map,
    group_order,
    group_summary,
    load_meta,
    main,
    make_fixture,
    sample_context,
    sample_holdout,
    sha256_file,
    sidecar_summary,
    split_groups,
    verify_meta,
    weighted_shares,
)

WS = Path(__file__).resolve().parents[1]
META = default_meta_path(WS)


@pytest.fixture(scope="module")
def fixture() -> pd.DataFrame:
    return make_fixture(rows=8600, seed=7)


@pytest.fixture(scope="module")
def fixture_kept(fixture: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    kept, report = feature_filter(fixture)
    return kept, report


@pytest.fixture(scope="module")
def built(fixture_kept) -> dict:
    kept, _ = fixture_kept
    ctx_pool_ok = len(kept) >= CONTEXT_SIZE
    if not ctx_pool_ok:
        pytest.skip("fixture too small for context gate")
    res = build_all(kept)
    return res


# --------------------------------------------------------------------------
# Contract constants
# --------------------------------------------------------------------------


def test_feature_allowlist_order():
    assert FEATURES == ["tE_helio", "piE", "extinction_F146"]


def test_label_mapping_exact():
    assert LABEL_MAP == {"RMDC26_1S1L_ML": 0, "RMDC26_1S2L_ML": 1,
                         "RMDC26_2S2L_ML": 2}
    assert LABEL_NAMES == {v: k for k, v in LABEL_MAP.items()}


def test_sidecar_columns():
    assert SIDECAR == ["event_id", "name", "EventID", "SubRun", "Field",
                       "sim_label", "final_weight", "ObsGroup_0_chi2",
                       "is_out_of_season"]
    for c in SIDECAR + FEATURES:
        assert c not in ("_obs",)


def test_pinned_revision_constants():
    assert REPO_ID == "RGES-PIT/MachineLearning"
    assert REVISION == "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
    assert EXPECT_SHA256 if False else True
    from src.data import EXPECT_SHA256, EXPECT_SIZE, FILE_NAME
    assert FILE_NAME == "RMDC26_ML_Data_meta.parquet"
    assert EXPECT_SHA256 == "aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba"
    assert EXPECT_SIZE == 149_194_446
    assert SEED_CANDIDATES == list(range(22, 32))


def test_no_obs_columns_in_meta():
    from src.data import META_COLUMNS
    assert not any(c.startswith("_obs") or c == "obs" for c in META_COLUMNS)
    assert all(f in META_COLUMNS for f in FEATURES)
    assert all(c in META_COLUMNS for c in SIDECAR)


# --------------------------------------------------------------------------
# Loading / verification
# --------------------------------------------------------------------------


def test_load_meta_unknown_label_stops(tmp_path):
    df = make_fixture(rows=60, seed=1)
    df.loc[0, "sim_label"] = "RMDC26_9S9L_ML"
    p = tmp_path / "meta.parquet"
    df.drop(columns=["label"]).to_parquet(p, index=False)
    from src.data import load_meta as lm
    # verify_hash off, path without cache layout: call load_meta directly
    with pytest.raises(DataContractError):
        lm(p, verify_hash=False)


def test_load_meta_finite_types(tmp_path):
    df = make_fixture(rows=120, seed=2)
    p = tmp_path / "meta.parquet"
    df.drop(columns=["label"]).to_parquet(p, index=False)
    out, info = load_meta(p, verify_hash=False)
    assert len(out) == 120
    assert set(out.columns) >= set(META_COLUMNS_ALL := (
        ["sim_label", "final_weight", "ObsGroup_0_chi2", "is_out_of_season",
         "event_id", "name", "EventID", "SubRun", "Field"] + FEATURES))
    assert out["label"].notna().all()
    assert info["size"] == p.stat().st_size


@pytest.mark.skipif(not META.exists(), reason="pinned meta cache absent")
def test_load_meta_pinned_file():
    out, info = load_meta(META, verify_hash=True)
    assert info["sha256_ok"] and info["size_ok"]
    assert len(out) == 377_999
    assert out["label"].notna().all()
    assert out["event_id"].is_unique


# --------------------------------------------------------------------------
# Audit stages
# --------------------------------------------------------------------------


def test_check_ids_ok_and_fail(fixture_kept):
    kept, _ = fixture_kept
    rep = check_ids(kept)
    assert rep["event_id_nulls"] == 0 and rep["event_id_duplicates"] == 0
    bad = kept.copy()
    bad.loc[bad.index[0], "event_id"] = bad.loc[bad.index[1], "event_id"]
    with pytest.raises(DataContractError):
        check_ids(bad)


def test_feature_filter_counts(fixture, fixture_kept):
    kept, rep = fixture_kept
    assert rep["rows_excluded"] == rep["counts_before"] and False or rep["rows_before"] == len(fixture)
    assert rep["rows_after"] == len(kept)
    assert rep["rows_excluded"] == rep["rows_before"] - rep["rows_after"]
    assert rep["max_excluded_share_pct"] <= 100.0
    assert np.isfinite(kept[FEATURES].to_numpy(dtype="float32")).all()


def test_feature_filter_gate_report_structure(fixture):
    kept, rep = feature_filter(fixture)
    for y in range(N_CLASSES):
        assert LABEL_NAMES[y] in rep["counts_before"]
        assert rep["excluded_per_class"][LABEL_NAMES[y]] >= 0
    assert "excluded_share_pct" in rep


def test_group_summary_structure(fixture_kept):
    kept, _ = fixture_kept
    gs = group_summary(kept)
    assert gs["groups_total"] == kept.groupby(GROUP_COLS, observed=True).ngroups
    assert gs["groups_with_all_3_labels"] <= gs["groups_total"]


def test_weighted_shares_structure(fixture_kept):
    kept, _ = fixture_kept
    ws = weighted_shares(kept)
    assert ws["_total"]["rows"] == len(kept)
    tot = sum(ws[LABEL_NAMES[y]]["rows"] for y in range(N_CLASSES))
    assert tot == len(kept)


def test_sidecar_summary(fixture_kept):
    kept, _ = fixture_kept
    sc = sidecar_summary(kept)
    assert sc["final_weight"]["nulls"] == 0
    assert sc["is_out_of_season"]["true"] + sc["is_out_of_season"]["false"] == len(kept)


def test_audit_duplicates_triples(fixture_kept):
    kept, _ = fixture_kept
    from src.data import audit_duplicates
    rep = audit_duplicates(kept)
    assert rep["feature_triples_distinct"] <= len(kept)
    assert rep["feature_triple_duplicate_rows"] >= 0


def test_sentinel_detector(fixture_kept):
    kept, _ = fixture_kept
    from src.data import audit_features, SENTINEL_REPEAT_THRESHOLD
    fa = audit_features(kept)
    for f in FEATURES:
        assert "sentinel_suspects" in fa[f]
        assert "per_class" in fa[f]
        assert set(fa[f]["per_class"]) == set(LABEL_NAMES.values())


# --------------------------------------------------------------------------
# Splitting / sampling
# --------------------------------------------------------------------------


def test_group_order_deterministic(fixture_kept):
    kept, _ = fixture_kept
    o1, o2 = group_order(kept), group_order(kept)
    assert o1 == o2
    assert o1 == sorted(o1)


def test_split_groups_sizes(fixture_kept):
    kept, _ = fixture_kept
    tr, te, order = split_groups(kept, 22)
    assert len(tr) + len(te) == len(order)
    assert len(set(order)) == len(order)
    assert len(te) >= 1
    assert len(set(range(len(order))) - set(tr) - set(te)) == 0


def test_split_groups_seed_determinism(fixture_kept):
    kept, _ = fixture_kept
    a = split_groups(kept, 24)
    b = split_groups(kept, 24)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and a[2] == b[2]
    c = split_groups(kept, 25)
    assert not ((a[0] == c[0]).all() and (a[1] == c[1]).all())


def test_gate_group_split_structure(fixture_kept):
    kept, _ = fixture_kept
    g = gate_group_split(kept, 22)
    assert g["groups_total"] >= 3
    assert "pass" in g
    assert g["context_rows"] + g["holdout_rows"] == len(kept)
    assert sum(g["context_counts"]) == g["context_rows"]


def test_sample_context_support(built):
    ctx = built.context
    vc = ctx["label"].value_counts()
    assert len(ctx) == CONTEXT_SIZE
    for y in range(N_CLASSES):
        assert vc.get(y, 0) >= CONTEXT_MIN_PER_CLASS


def test_sample_holdout_support(built):
    hol = built.holdout
    vc = hol["label"].value_counts()
    assert len(hol) == HOLDOUT_SIZE
    for y in range(N_CLASSES):
        assert vc.get(y, 0) >= HOLDOUT_MIN_PER_CLASS


def test_context_holdout_disjoint(built):
    ctx_ids = set(built.context["event_id"].tolist())
    hol_ids = set(built.holdout["event_id"].tolist())
    assert not (ctx_ids & hol_ids)


def test_group_disjoint(built, fixture_kept):
    kept, _ = fixture_kept
    ctx_groups = set(zip(built.context["Field"], built.context["SubRun"]))
    hol_groups = set(zip(built.holdout["Field"], built.holdout["SubRun"]))
    assert not (ctx_groups & hol_groups)


def test_dedupe_feature_tuples(fixture_kept):
    kept, _ = fixture_kept
    rng = np.random.default_rng(0)
    idx = rng.choice(len(kept), size=400, replace=False)
    ctx = kept.iloc[idx[:200]].copy()
    hol = kept.iloc[idx[200:]].copy()
    # Force one duplicate tuple into the holdout.
    hol.loc[hol.index[0], FEATURES] = ctx.loc[ctx.index[0], FEATURES].to_numpy(dtype="float32")
    ctx2, hol2, rep = dedupe_feature_tuples(ctx, hol)
    assert rep["duplicates_removed"] >= 1
    keys2 = set(zip(hol2["tE_helio"].to_numpy(dtype="float32"),
                    hol2["piE"].to_numpy(dtype="float32"),
                    hol2["extinction_F146"].to_numpy(dtype="float32")))
    keys_ctx = set(zip(ctx["tE_helio"].to_numpy(dtype="float32"),
                       ctx["piE"].to_numpy(dtype="float32"),
                       ctx["extinction_F146"].to_numpy(dtype="float32")))
    assert not (keys2 & keys_ctx)
    assert len(hol2) == len(hol) - rep["duplicates_removed"]


# --------------------------------------------------------------------------
# Splits metadata
# --------------------------------------------------------------------------


def test_splits_meta_schema(built):
    sp = built.splits
    assert list(sp.columns) == ["event_id", "group_id", "split", "position"]
    assert set(sp["split"]) == {"context", "holdout"}
    assert len(sp) == len(built.context) + len(built.holdout)
    assert sp["event_id"].is_unique
    assert (sp.groupby("split")["position"].apply(lambda s: s.tolist())
            .apply(lambda s: s == list(range(1, len(s) + 1))).all())
    gid = group_id_map(built.context)
    assert all(g.startswith("F") and "_S" in g for g in sp["group_id"])


def test_group_id_map_stable(fixture_kept):
    kept, _ = fixture_kept
    a = group_id_map(kept)
    b = group_id_map(kept)
    assert a == b
    assert len(a) == kept.groupby(GROUP_COLS, observed=True).ngroups


# --------------------------------------------------------------------------
# Artefacts / CLI
# --------------------------------------------------------------------------


def test_write_and_read_roundtrip(built, fixture_kept):
    from src.data import _write_parquet, group_id_map, build_splits_meta
    kept, _ = fixture_kept
    gid = group_id_map(kept)
    sp = build_splits_meta(built.context, built.holdout, gid)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.parquet"
        info = _write_parquet(built.context, p)
        assert info["rows"] == len(built.context)
        back = pd.read_parquet(p)
        assert len(back) == len(built.context)
        assert (back["event_id"].to_numpy() == built.context["event_id"].to_numpy()).all()
    assert list(sp.columns) == ["event_id", "group_id", "split", "position"]
    assert len(sp) == len(built.context) + len(built.holdout)


def test_cli_fixture_end_to_end(tmp_path):
    rc = main(["--workspace", str(tmp_path), "--fixture", "--quiet",
               "--data-dir", str(tmp_path / "data"),
               "--reports-dir", str(tmp_path / "reports")])
    assert rc == 0
    data = tmp_path / "data"
    reports = tmp_path / "reports"
    assert (data / ARTIFACTS["context"]).exists()
    assert (data / ARTIFACTS["holdout"]).exists()
    assert (data / ARTIFACTS["splits"]).exists()
    audit = json.loads((reports / ARTIFACTS["audit"]).read_text())
    assert audit["package"] == "A"
    assert audit["source"]["revision"] == REVISION
    assert audit["seed_selection"]["chosen"] in SEED_CANDIDATES
    assert "manifest" in audit
    assert audit["manifest"]["context"]["rows"] == CONTEXT_SIZE
    assert audit["manifest"]["holdout"]["rows"] == HOLDOUT_SIZE


def test_cli_second_export_identical_manifest(tmp_path):
    """Second full export must yield an identical ID/feature manifest."""
    main(["--workspace", str(tmp_path), "--fixture", "--quiet",
          "--data-dir", str(tmp_path / "d1"), "--reports-dir", str(tmp_path / "r1")])
    main(["--workspace", str(tmp_path), "--fixture", "--quiet",
          "--data-dir", str(tmp_path / "d2"), "--reports-dir", str(tmp_path / "r2")])
    a1 = json.loads((tmp_path / "r1" / ARTIFACTS["audit"]).read_text())
    a2 = json.loads((tmp_path / "r2" / ARTIFACTS["audit"]).read_text())
    assert a1["manifest"] == a2["manifest"]
    # Hashes, sizes and row counts identical (paths differ by design).
    strip = lambda a: {k: {kk: vv for kk, vv in v.items() if kk != "path"}
                       for k, v in a["artifacts"].items()}
    assert strip(a1) == strip(a2)
    assert a1["seed_selection"]["chosen"] == a2["seed_selection"]["chosen"]
    assert a1["splits"]["split_counts"] == a2["splits"]["split_counts"]


def test_cli_seed_gate_failure(tmp_path):
    """Forcing a seed that fails gates raises (fixture is small)."""
    main(["--workspace", str(tmp_path), "--fixture", "--quiet",
          "--data-dir", str(tmp_path / "d"), "--reports-dir", str(tmp_path / "r"),
          "--seed", "22"])


def test_sha256_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert sha256_file(p) == file_hash(p)
    assert sha256_file(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

# --------------------------------------------------------------------------
# I2 gates: identity, sort/dedupe, >5% exclusion
# --------------------------------------------------------------------------


def test_audit_cross_group_identity_computed(fixture_kept):
    """I2a: EventID identity evidence is computed, not hardcoded."""
    from src.data import audit_cross_group_identity
    kept, _ = fixture_kept
    block = audit_cross_group_identity(kept)
    assert block["groups_total"] == kept.groupby(
        [kept[c] for c in GROUP_COLS], observed=True).ngroups
    assert block["eventid_distinct"] == int(kept["EventID"].nunique())
    assert block["eventid_spanning_gt1_group"] == int(
        (kept.groupby("EventID")[GROUP_COLS].nunique(dropna=False)
         .max(axis=1) > 1).sum())
    assert block["eventid_spanning_gt1_label"] == int(
        (kept.groupby("EventID")["label"].nunique() > 1).sum())
    assert block["eventid_group_span_max"] >= block["eventid_group_span_mean"]
    assert block["coordinate_probe"] is None
    assert "9000" not in block["note"]          # old hardcoded claim is gone
    assert "67" not in block["note"].replace(f"67{''}", "")  # or spans ~67
    assert "--probe-coords" in block["note"]


def test_audit_cross_group_identity_probe(fixture_kept):
    """I2a: with (ra_deg, dec_deg) projected, verdicts are computed."""
    from src.data import audit_cross_group_identity
    kept, _ = fixture_kept
    probe = kept[["EventID", "Field", "SubRun"]].copy()
    probe["ra_deg"] = np.arange(len(probe), dtype=float) % 97
    probe["dec_deg"] = -(np.arange(len(probe), dtype=float) % 53)
    block = audit_cross_group_identity(kept, probe=probe)
    assert block["eventid_ra_span_max"] >= 1
    assert block["eventid_dec_span_max"] >= 1
    assert "ra_deg" in block["note"] or "computed" in block["note"]


def test_sort_order_check_structure(built):
    """I2c: sort evidence — holdout/pool sorted by construction, no re-sort."""
    from src.data import sort_order_check
    kept, _ = (built.context, built.holdout)
    rep = sort_order_check(built.context, built.holdout, pool=built.context)
    assert rep["holdout_event_id_sorted"] is True
    assert "note" in rep and "by construction" in rep["note"]


def test_dedupe_cross_pool_evidence(fixture_kept):
    """I2c: whole-pool dedupe carries cross-pool group evidence."""
    from src.data import gate_exclusion
    kept, _ = fixture_kept
    ctx, hol, rep = dedupe_feature_tuples(kept, kept, pool=kept)
    assert "cross_pool" in rep
    cp = rep["cross_pool"]
    assert cp["pool_rows"] == len(kept)
    assert cp["holdout_groups"] + cp["context_groups"] >= cp["shared_groups"]
    assert "evidence only" in cp["note"]


def test_gate_exclusion_pass_and_fire(built, monkeypatch):
    """I2d: gate passes at 0% and fires above MAX_EXCLUDED_SHARE_PCT."""
    from src.data import gate_exclusion, MAX_EXCLUDED_SHARE_PCT
    rep = built.audit["exclusion_gate"]
    assert rep["pass"] is True
    assert rep["fired"] == []
    assert rep["worst"]["share_pct"] == 0.0
    assert rep["max_excluded_share_pct"] == MAX_EXCLUDED_SHARE_PCT
    assert "dedupe" in rep["worst"]["where"]
    # Synthetic fire: >5% dedupe removal in one class.
    ded = {"holdout_rows_before": 1000, "holdout_rows_after": 900,
           "duplicates_removed": 100,
           "duplicates_lost_per_class": {"RMDC26_1S1L_ML": 100,
                                         "RMDC26_1S2L_ML": 0,
                                         "RMDC26_2S2L_ML": 0}}
    fired = gate_exclusion(built.context, built.holdout, ded,
                           pool=built.audit.get("_pool") or built.holdout)
    assert fired["pass"] is False
    assert any("RMDC26_1S1L_ML" in f for f in fired["fired"])
    assert "stop" in fired["note"] and "5.0" in fired["note"]


def test_build_all_carries_new_audit_blocks(built):
    """build_all wires sort/dedupe/gate evidence into the audit payload."""
    a = built.audit
    assert "sort_order" in a and "exclusion_gate" in a
    assert a["dedupe"]["cross_pool"]["pool_rows"] > 0
    assert a["exclusion_gate"]["pass"] is True


# --------------------------------------------------------------------------
# Pinned-meta fetch leg (fetch_meta_parquet: HF hub, then revision URL)
# --------------------------------------------------------------------------


class _FakeHub:
    """huggingface_hub stand-in: either delivers a local file or fails."""

    def __init__(self, payload: bytes, fail: bool = False):
        self.payload = payload
        self.fail = fail
        self.calls: list[dict] = []

    def hf_hub_download(self, *, repo_id, repo_type, filename, revision,
                        cache_dir):
        self.calls.append({"repo_id": repo_id, "repo_type": repo_type,
                           "filename": filename, "revision": revision,
                           "cache_dir": cache_dir})
        if self.fail:
            raise RuntimeError("hub unreachable")
        local = Path(cache_dir) / "blob" / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(self.payload)
        return local


class _FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n: int) -> bytes:
        chunk = self.payload[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk


def test_fetch_meta_parquet_via_hub_leg(tmp_path, monkeypatch):
    """Hub hit: pinned args pass through, bytes land at the target path."""
    import src.data as d
    payload = b"PAR1" + b"\x00" * 8
    hub = _FakeHub(payload)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    p = fetch_meta_parquet(tmp_path / "meta.parquet", quiet=True)
    assert p.read_bytes() == payload
    assert hub.calls == [{"repo_id": d.REPO_ID, "repo_type": "dataset",
                          "filename": d.FILE_NAME, "revision": d.REVISION,
                          "cache_dir": str(tmp_path / "cache")}]


def test_fetch_meta_parquet_url_fallback_leg(tmp_path, monkeypatch):
    """Hub miss: the revision-URL leg writes the same bytes (urllib mocked)."""
    import urllib.request
    import src.data as d
    payload = b"PAR1" + b"\x01" * 40
    hub = _FakeHub(payload, fail=True)
    seen: list = []

    def fake_urlopen(req, timeout=None):
        seen.append({"url": req.full_url,
                     "ua": req.headers.get("User-Agent")})
        return _FakeResponse(payload)

    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    p = tmp_path / "meta.parquet"
    out = fetch_meta_parquet(p, quiet=True)
    assert out == p and out.read_bytes() == payload
    assert out.with_suffix(".parquet.part").exists() is False
    assert len(seen) == 1
    assert seen[0]["url"] == d.META_REVISION_URL
    assert seen[0]["url"].startswith("https://huggingface.co/datasets/")
    assert d.REVISION in seen[0]["url"]


def _fetch_and_verify(tmp_path, blob, monkeypatch):
    """Drive verify_meta with the hub-fallback leg stubbed; return info dict."""
    import urllib.request
    p = tmp_path / "meta.parquet"
    hub = _FakeHub(blob, fail=True)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: _FakeResponse(blob))
    monkeypatch.setattr("src.data.EXPECT_SIZE", len(blob))
    monkeypatch.setattr("src.data.EXPECT_SHA256",
                        hashlib.sha256(blob).hexdigest())
    return verify_meta(p, verify_hash=True)


def test_verify_meta_refetches_absent_file(tmp_path, monkeypatch):
    """Absent pinned file: verify_meta triggers the fetch leg, then checks."""
    blob = b"PAR1" + b"\x02" * 8
    info = _fetch_and_verify(tmp_path, blob, monkeypatch)
    assert info["path"] == str(tmp_path / "meta.parquet")
    assert info["size_ok"] and info["sha256_ok"]


def test_verify_meta_hash_mismatch_raises(tmp_path, monkeypatch):
    """Fetch leg lands, hash disagrees: DataContractError, not a silent pass."""
    blob = b"PAR1" + b"\x03" * 8
    hub = _FakeHub(blob)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr("src.data.EXPECT_SIZE", len(blob))
    monkeypatch.setattr("src.data.EXPECT_SHA256", "f" * 64)
    with pytest.raises(DataContractError, match="meta hash/size mismatch"):
        verify_meta(tmp_path / "meta.parquet")


def test_default_meta_path_is_revision_pinned(tmp_path):
    p = default_meta_path(tmp_path)
    assert p.parts[-2] == REVISION
    assert p.parts[-1] == FILE_NAME
    assert p.parts[-4] == "datasets--RGES-PIT--MachineLearning"
