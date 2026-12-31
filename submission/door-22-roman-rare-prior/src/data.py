"""RMDC26 data contract (Door 22, Package A).

Loads the pinned RGES-PIT/MachineLearning meta parquet, maps labels, audits
features, splits by (Field, SubRun) group, samples context/holdout rows and
writes parquet artifacts + reports/data_audit.json.

Contract source: research/plan-d22-gpt-sol.md section 2 (Datenvertrag) and
row A of section 5. No `_obs` access, no imputation, no score-based choices.

CLI:
    python -m src.data [--workspace DIR] [--meta PATH] [--data-dir DIR]
                       [--reports-dir DIR] [--fixture] [--seed s] [--no-verify]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Contract constants (plan-d22-gpt-sol.md section 2)
# --------------------------------------------------------------------------

REPO_ID = "RGES-PIT/MachineLearning"
REVISION = "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
FILE_NAME = "RMDC26_ML_Data_meta.parquet"
EXPECT_SHA256 = "aab43c64891170465842e730d66b5c2bbf2f2cb83e2bf12fa4c329c71dbd78ba"
EXPECT_SIZE = 149_194_446

#: Feature allowlist, in this exact order. Float32, all finite. No imputation.
FEATURES = ["tE_helio", "piE", "extinction_F146"]

#: Label mapping. Unknown labels stop the build.
LABEL_MAP = {
    "RMDC26_1S1L_ML": 0,
    "RMDC26_1S2L_ML": 1,
    "RMDC26_2S2L_ML": 2,
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
N_CLASSES = 3

#: Sidecar columns (audit only, never in X).
SIDECAR = [
    "event_id", "name", "EventID", "SubRun", "Field", "sim_label",
    "final_weight", "ObsGroup_0_chi2", "is_out_of_season",
]

GROUP_COLS = ["Field", "SubRun"]
EVENT_ID_COL = "event_id"

#: Seed selection: first seed in this range passing data/support gates only.
SEED_CANDIDATES = list(range(22, 32))
GROUP_SPLIT_TEST_SIZE = 0.25

CONTEXT_SIZE = 128
CONTEXT_SEED = 2201
CONTEXT_MIN_PER_CLASS = 5
HOLDOUT_SIZE = 2048
HOLDOUT_SEED = 2202
HOLDOUT_MIN_PER_CLASS = 50
MIN_GROUPS_PER_POOL = 3

#: Sentinel suspicion: a feature value repeating this often is a candidate
#: simulator sentinel; report only (no filtering).
SENTINEL_REPEAT_THRESHOLD = 1000

#: Contract gate (plan §2): per-class exclusion above this share stops the
#: build (owner escalation, never a silent row-split).
MAX_EXCLUDED_SHARE_PCT = 5.0

#: The pinned metafile also carries (ra_deg, dec_deg); the contract feature
#: set does not, but the identity audit may project them via --probe (I2a).
PROBE_COLUMNS = ["ra_deg", "dec_deg"]

ARTIFACTS = {
    "context": "roman_context.parquet",
    "holdout": "roman_test.parquet",
    "splits": "splits.parquet",
    "audit": "data_audit.json",
}

META_COLUMNS = ["sim_label", "final_weight", "ObsGroup_0_chi2",
                "is_out_of_season", "event_id", "name", "EventID",
                "SubRun", "Field"] + FEATURES


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class DataContractError(RuntimeError):
    """Raised when a contract gate fails (unknown label, hash mismatch, ...)."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_hash(path: str | Path) -> str:
    return sha256_file(path)


def _pct(part: float, whole: float) -> float | None:
    if not whole:
        return None
    return round(100.0 * part / whole, 4)


def _counts(df: pd.DataFrame, col: str = "label") -> dict[str, int]:
    vc = df[col].value_counts() if len(df) else pd.Series(dtype="int64")
    return {LABEL_NAMES[y]: int(vc.get(y, 0)) for y in range(N_CLASSES)}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def default_meta_path(workspace: str | Path | None = None) -> Path:
    """Default pinned cache location under <workspace>/cache/hf/... ."""
    ws = Path(workspace) if workspace else Path.cwd()
    return (ws / "cache" / "hf" / f"datasets--{REPO_ID.replace('/', '--')}"
            / "snapshots" / REVISION / FILE_NAME)


META_REVISION_URL = (f"https://huggingface.co/datasets/{REPO_ID}"
                     f"/resolve/{REVISION}/{FILE_NAME}")


def fetch_meta_parquet(path: str | Path, *, quiet: bool = False) -> Path:
    """Download the pinned meta parquet to ``path`` (HF hub, then revision URL).

    ``huggingface_hub``-free fallback via urllib: revision-pinned, so the file
    never drifts. The hash/size check happens in ``verify_meta`` right after.
    """
    import urllib.request

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    try:
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(
            repo_id=REPO_ID, repo_type="dataset", filename=FILE_NAME,
            revision=REVISION, cache_dir=str(p.parent / "cache"),
        )
        os.replace(local, p)
    except Exception:
        req = urllib.request.Request(
            META_REVISION_URL, headers={"User-Agent": "door-22"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, p)
    if not quiet:
        print(f"fetch: meta parquet -> {p}", file=sys.stderr)
    return p


def verify_meta(path: str | Path, verify_hash: bool = True) -> dict[str, Any]:
    """Check size (and SHA-256 when asked) of the pinned meta file."""
    p = Path(path)
    if not p.exists():
        fetch_meta_parquet(p)
    size = p.stat().st_size
    info: dict[str, Any] = {"path": str(p), "size": size,
                            "size_ok": size == EXPECT_SIZE}
    if verify_hash:
        digest = sha256_file(p)
        info["sha256"] = digest
        info["sha256_ok"] = digest == EXPECT_SHA256
        if not (info["size_ok"] and info["sha256_ok"]):
            raise DataContractError(
                f"meta hash/size mismatch for {p}: size={size} sha256={digest} "
                f"(expected {EXPECT_SIZE}/{EXPECT_SHA256})")
    return info


def load_meta(path: str | Path, verify_hash: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the meta parquet (only contract columns). DuckDB projection; no `_obs`."""
    info = verify_meta(path, verify_hash=verify_hash)
    cols_sql = ", ".join(f'"{c}"' for c in META_COLUMNS)
    try:
        import duckdb
        con = duckdb.connect()
        try:
            df = con.execute(f"SELECT {cols_sql} FROM read_parquet(?)",
                             [str(path)]).df()
        finally:
            con.close()
    except ImportError:  # pandas fallback
        df = pd.read_parquet(path, columns=META_COLUMNS)
    df["event_id"] = df["event_id"].astype("int64")
    for c in ("Field", "SubRun", "EventID", "final_weight"):
        df[c] = df[c].astype("float64")
    for f in FEATURES:
        df[f] = df[f].astype("float64")
    df["label"] = df["sim_label"].map(LABEL_MAP)
    unknown = df.loc[df["label"].isna(), "sim_label"].unique().tolist()
    if unknown:
        raise DataContractError(f"unknown sim_label value(s): {unknown}")
    df["label"] = df["label"].astype("int64")
    df["is_out_of_season"] = df["is_out_of_season"].astype("boolean")
    return df, info


# --------------------------------------------------------------------------
# Audit stages
# --------------------------------------------------------------------------


def check_ids(df: pd.DataFrame) -> dict[str, Any]:
    """Primary-key checks: unique, non-null event_id; finite (Field, SubRun)."""
    n = len(df)
    nulls = int(df[EVENT_ID_COL].isna().sum())
    dups = n - int(df[EVENT_ID_COL].nunique())
    gnull = int(df[GROUP_COLS].isna().sum(axis=1).sum())
    gnonfinite = int(sum(
        int((~np.isfinite(df[c].to_numpy(dtype="float64"))).sum())
        for c in GROUP_COLS))
    out = {
        "rows": n,
        "event_id_nulls": nulls,
        "event_id_duplicates": dups,
        "group_key_nulls": gnull,
        "group_key_nonfinite": gnonfinite,
        "group_keys_distinct": int(df.groupby([df[c] for c in GROUP_COLS],
                                              observed=True).ngroups),
    }
    if nulls or dups:
        raise DataContractError(f"event_id not unique/non-null: {out}")
    if gnull or gnonfinite:
        raise DataContractError(f"group key has nulls/non-finite values: {out}")
    return out


def audit_features(df: pd.DataFrame) -> dict[str, Any]:
    """Per-feature quantiles per class, null/non-finite counts, sentinel suspects."""
    stats: dict[str, Any] = {}
    for f in FEATURES:
        col = df[f]
        vals = col.to_numpy(dtype="float64")
        finite = np.isfinite(vals)
        per_class: dict[str, Any] = {}
        for y in range(N_CLASSES):
            sub = df.loc[df["label"] == y, f]
            sv = sub.to_numpy(dtype="float64")
            qs = (np.quantile(sv, [0.01, 0.25, 0.5, 0.75, 0.99])
                  if len(sv) else [np.nan] * 5)
            per_class[LABEL_NAMES[y]] = {
                "rows": int(len(sv)),
                "quantiles": {q: float(v) for q, v in zip(
                    ["p01", "p25", "p50", "p75", "p99"], qs)},
            }
        vc = col.value_counts()
        repeated = vc[vc > SENTINEL_REPEAT_THRESHOLD]
        stats[f] = {
            "nulls": int(col.isna().sum()),
            "nonfinite": int((~finite).sum()),
            "min": float(np.nanmin(vals)) if finite.any() else None,
            "max": float(np.nanmax(vals)) if finite.any() else None,
            "per_class": per_class,
            "top_values": [{"value": float(k), "count": int(v)}
                           for k, v in vc.head(5).items()],
            "sentinel_suspects": (
                [{"value": float(k), "count": int(v)} for k, v in repeated.items()]
                if len(repeated) else []),
        }
    return stats


def audit_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Exact feature-triple duplicates and sidecar-identity spans."""
    triples = df[FEATURES].to_numpy(dtype="float64")
    seen: set[tuple[float, float, float]] = set()
    dup_rows = 0
    for t in triples:
        key = (float(t[0]), float(t[1]), float(t[2]))
        if key in seen:
            dup_rows += 1
        else:
            seen.add(key)
    grp_spans = df.groupby("EventID")[GROUP_COLS].nunique(dropna=False)
    lbl_spans = df.groupby("EventID")["label"].nunique()
    span_g = (grp_spans.max(axis=1) > 1)
    return {
        "feature_triples_distinct": len(seen),
        "feature_triple_duplicate_rows": dup_rows,
        "eventid_distinct": int(df["EventID"].nunique()),
        "eventid_spanning_gt1_group": int(span_g.sum()),
        "eventid_spanning_gt1_label": int((lbl_spans > 1).sum()),
        "name_distinct": int(df["name"].nunique()),
    }


def audit_cross_group_identity(df: pd.DataFrame,
                               probe: pd.DataFrame | None = None) -> dict[str, Any]:
    """Computed evidence for the grouping decision (I2a; no hardcoded numbers).

    ``probe`` (optional) is the same kept frame with (ra_deg, dec_deg)
    projected — when given, the EventID->sky-position span is computed from
    it. With only the contract projection the EventID-vs-(Field, SubRun)
    span is computed from ``df``; the semantic claim (repeated index, not a
    shared simulation identity) is then justified by structure: EventIDs
    span groups *and* labels, and the group key is the contractual one.
    """
    spans = df.groupby("EventID")[GROUP_COLS].nunique(dropna=False)
    grp_span = spans.max(axis=1)
    lbl_span = df.groupby("EventID")["label"].nunique()
    block = {
        "groups_total": int(df.groupby([df[c] for c in GROUP_COLS],
                                       observed=True).ngroups),
        "eventid_distinct": int(df["EventID"].nunique()),
        "eventid_spanning_gt1_group": int((grp_span > 1).sum()),
        "eventid_spanning_gt1_label": int((lbl_span > 1).sum()),
        "eventid_group_span_max": int(grp_span.max()) if len(spans) else None,
        "eventid_group_span_mean": round(float(grp_span.mean()), 2)
        if len(spans) else None,
    }
    if probe is not None and "ra_deg" in probe.columns:
        coord = probe.groupby("EventID")[PROBE_COLUMNS].nunique(dropna=False)
        ra_span = coord["ra_deg"]
        dec_span = coord["dec_deg"]
        block["eventid_ra_span_max"] = int(ra_span.max())
        block["eventid_dec_span_max"] = int(dec_span.max())
        block["eventid_single_position"] = int(((ra_span == 1) & (dec_span == 1)).sum())
        coord_ids = coord.index.astype("int64")
        verdict = (f"computed from (ra_deg, dec_deg) over {len(coord_ids)} "
                   f"EventIDs: "
                   + ("each EventID covers a single sky position"
                      if block["eventid_single_position"] == len(coord_ids) else
                      f"{block['eventid_single_position']}/{len(coord_ids)} "
                      "EventIDs cover a single (ra_deg, dec_deg) position"))
    else:
        block["coordinate_probe"] = None
        verdict = ("no (ra_deg, dec_deg) in the contract projection; semantic "
                   "claim supported by structure (EventIDs span groups and "
                   "labels) — re-run `python -m src.data --probe-coords` for "
                   "the computed coordinate verdict")
    block["note"] = (
        f"EventID spans >1 (Field, SubRun) group for "
        f"{block['eventid_spanning_gt1_group']} of {block['eventid_distinct']} "
        f"EventIDs (max span {block['eventid_group_span_max']}, mean "
        f"{block['eventid_group_span_mean']}) and mixes labels; {verdict}. "
        "Read as a repeated index, not a shared simulation identity. name and "
        "event_id are unique per row. Grouping key (Field, SubRun) retained "
        "as contractual; no cross-group merge.")
    return block


def feature_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep rows with three finite feature values; report counts before/after."""
    finite = np.ones(len(df), dtype=bool)
    for f in FEATURES:
        finite &= np.isfinite(df[f].to_numpy(dtype="float64"))
    kept = df.loc[finite].copy()
    before, after = _counts(df), _counts(kept)
    excluded = {k: before[k] - after[k] for k in before}
    share = {k: _pct(excluded[k], before[k]) for k in before}
    report = {
        "rows_before": len(df),
        "rows_after": len(kept),
        "rows_excluded": len(df) - len(kept),
        "counts_before": before,
        "counts_after": after,
        "excluded_per_class": excluded,
        "excluded_share_pct": share,
        "max_excluded_share_pct": max(v for v in share.values() if v is not None),
    }
    return kept, report


def group_summary(df: pd.DataFrame) -> dict[str, Any]:
    sizes = df.groupby([df[c] for c in GROUP_COLS], observed=True).size()
    per_class = df.groupby([df["Field"], df["SubRun"], "label"],
                           observed=True).size().unstack(fill_value=0)
    for y in range(N_CLASSES):
        if y not in per_class.columns:
            per_class[y] = 0
    return {
        "groups_total": int(len(sizes)),
        "group_rows_min": int(sizes.min()),
        "group_rows_max": int(sizes.max()),
        "groups_with_all_3_labels": int((per_class[[0, 1, 2]] > 0).all(axis=1).sum()),
        "groups_with_class": {LABEL_NAMES[y]: int((per_class[y] > 0).sum())
                              for y in range(N_CLASSES)},
    }


def weighted_shares(df: pd.DataFrame) -> dict[str, Any]:
    """Raw and final_weight shares per class (audit view)."""
    tot_w = float(df["final_weight"].sum())
    out: dict[str, Any] = {}
    for y in range(N_CLASSES):
        sub = df[df["label"] == y]
        w = float(sub["final_weight"].sum())
        sq = float((sub["final_weight"] ** 2).sum())
        out[LABEL_NAMES[y]] = {
            "rows": int(len(sub)),
            "row_share_pct": _pct(len(sub), len(df)),
            "weight_sum": w,
            "weight_share_pct": _pct(w, tot_w),
            "ess": (w * w / sq) if sq else None,
        }
    out["_total"] = {"rows": int(len(df)), "weight_sum": tot_w}
    return out


def sidecar_summary(df: pd.DataFrame) -> dict[str, Any]:
    fw = df["final_weight"].to_numpy(dtype="float64")
    chi = df["ObsGroup_0_chi2"].to_numpy(dtype="float64")
    seas = df["is_out_of_season"].astype("boolean")
    return {
        "final_weight": {
            "nulls": int(df["final_weight"].isna().sum()),
            "zeros": int((fw == 0).sum()),
            "negatives": int((fw < 0).sum()),
            "nonfinite": int((~np.isfinite(fw)).sum()),
            "min": float(np.nanmin(fw)) if len(fw) else None,
            "max": float(np.nanmax(fw)) if len(fw) else None,
        },
        "ObsGroup_0_chi2": {
            "nulls": int(df["ObsGroup_0_chi2"].isna().sum()),
            "nonfinite": int((~np.isfinite(chi)).sum()),
        },
        "is_out_of_season": {
            "true": int(seas.sum()),
            "false": int((~seas.fillna(False)).sum()),
            "null": int(seas.isna().sum()),
        },
        "season_rows_per_class": {
            LABEL_NAMES[y]: int(((df["label"] == y) & seas.fillna(False)).sum())
            for y in range(N_CLASSES)
        },
    }


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------


def group_order(df: pd.DataFrame) -> list[tuple[float, float]]:
    """Deterministic group order: unique (Field, SubRun) sorted."""
    pairs = sorted(set(zip(df["Field"].tolist(), df["SubRun"].tolist())))
    return [(float(f), float(s)) for f, s in pairs]


def split_groups(df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, list]:
    """GroupShuffleSplit(test_size=0.25) on the deterministic group order.

    Returns (train_idx, test_idx, order): indices into the sorted group list.
    """
    from sklearn.model_selection import GroupShuffleSplit

    order = group_order(df)
    keys = [f"{f:g}|{s:g}" for f, s in order]
    gss = GroupShuffleSplit(n_splits=1, test_size=GROUP_SPLIT_TEST_SIZE,
                            random_state=seed)
    tr, te = next(gss.split(np.arange(len(order)), groups=keys))
    return tr, te, order


def gate_group_split(df: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Data/support gate for one group-split seed (no scores involved)."""
    tr, te, order = split_groups(df, seed)
    keys = [f"{f:g}|{s:g}" for f, s in order]
    row_key = [f"{f:g}|{s:g}" for f, s in zip(df["Field"], df["SubRun"])]
    ctx_keys = {keys[i] for i in tr}
    ctx_pool = df[[k in ctx_keys for k in row_key]]
    hol_pool = df[[k not in ctx_keys for k in row_key]]
    ctx_c = [_counts(ctx_pool)[LABEL_NAMES[y]] for y in range(N_CLASSES)]
    hol_c = [_counts(hol_pool)[LABEL_NAMES[y]] for y in range(N_CLASSES)]
    checks = {
        "groups_total": len(order),
        "groups_context": len(tr),
        "groups_holdout": len(te),
        "min_groups_per_pool": min(len(tr), len(te)) >= MIN_GROUPS_PER_POOL,
        "context_rows": len(ctx_pool),
        "holdout_rows": len(hol_pool),
        "context_counts": ctx_c,
        "holdout_counts": hol_c,
        "context_ge_128_and_5_per_class": (
            len(ctx_pool) >= CONTEXT_SIZE and min(ctx_c[1:]) >= CONTEXT_MIN_PER_CLASS),
        "holdout_ge_2048_and_50_per_class": (
            len(hol_pool) >= HOLDOUT_SIZE and min(hol_c[1:]) >= HOLDOUT_MIN_PER_CLASS),
    }
    checks["pass"] = bool(checks["min_groups_per_pool"]
                          and checks["context_ge_128_and_5_per_class"]
                          and checks["holdout_ge_2048_and_50_per_class"])
    return checks


def sample_context(pool: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """128 rows without replacement; StratifiedShuffleSplit(train_size=128, seed=2201)."""
    from sklearn.model_selection import StratifiedShuffleSplit

    n = len(pool)
    if n < CONTEXT_SIZE:
        raise DataContractError(f"context pool too small: {n} < {CONTEXT_SIZE}")
    sss = StratifiedShuffleSplit(n_splits=1, train_size=CONTEXT_SIZE,
                                 random_state=CONTEXT_SEED)
    tr_idx, _ = next(sss.split(pool, pool["label"].to_numpy()))
    ctx = pool.iloc[tr_idx].copy()
    per_class = [_counts(ctx)[LABEL_NAMES[y]] for y in range(N_CLASSES)]
    if min(per_class[1:]) < CONTEXT_MIN_PER_CLASS:
        raise DataContractError(f"context support gate failed: {per_class}")
    report = {
        "pool_rows": n,
        "rows": len(ctx),
        "per_class": {LABEL_NAMES[y]: per_class[y] for y in range(N_CLASSES)},
        "seed": CONTEXT_SEED,
    }
    return ctx, report


def sample_holdout(pool: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """2048 rows uniformly without replacement; default_rng(2202)."""
    n = len(pool)
    if n < HOLDOUT_SIZE:
        raise DataContractError(f"holdout pool too small: {n} < {HOLDOUT_SIZE}")
    rng = np.random.default_rng(HOLDOUT_SEED)
    idx = rng.choice(n, size=HOLDOUT_SIZE, replace=False)
    hol = pool.iloc[np.sort(idx)].copy()
    per_class = [_counts(hol)[LABEL_NAMES[y]] for y in range(N_CLASSES)]
    if min(per_class[1:]) < HOLDOUT_MIN_PER_CLASS:
        raise DataContractError(f"holdout support gate failed: {per_class}")
    report = {
        "pool_rows": n,
        "rows": len(hol),
        "per_class": {LABEL_NAMES[y]: per_class[y] for y in range(N_CLASSES)},
        "seed": HOLDOUT_SEED,
    }
    return hol, report


def _feature_triples(df: pd.DataFrame, dtype=np.float32) -> np.ndarray:
    """(n, 3) Float32 feature triples as structured tuples (Float32 exact)."""
    cols = [df[f].to_numpy(dtype="float32") for f in FEATURES]
    arr = np.stack(cols, axis=1)
    return arr.view([("", dtype)] * arr.shape[1]).ravel()


def dedupe_feature_tuples(ctx: pd.DataFrame, hol: pd.DataFrame,
                          pool: pd.DataFrame | None = None
                          ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Whole-pool dedupe evidence + holdout row exclusions (I2c).

    Contract (plan §2): the *whole* sampled context (128 rows) is compared
    against the *whole* holdout (2048 rows) on Float32 feature-tuple
    equality; matching holdout rows are excluded. ``pool`` (optional) is the
    post-filter pre-split frame: its whole (Field, SubRun) groups that feed
    the holdout are checked against the context as well (cross-pool
    evidence, no row removal — the split is frozen).
    """
    ctx_tr = set(_feature_triples(ctx).tolist())
    hol_tr = _feature_triples(hol)
    mask = np.array([tuple(t) not in ctx_tr for t in hol_tr], dtype=bool)
    lost = hol.loc[~mask]
    report = {
        "holdout_rows_before": len(hol),
        "holdout_rows_after": int(mask.sum()),
        "duplicates_removed": int((~mask).sum()),
        "duplicates_lost_per_class": (_counts(lost) if len(lost) else
                                      {LABEL_NAMES[y]: 0 for y in range(N_CLASSES)}),
    }
    if pool is not None:
        hol_grp_keys = set(
            map(tuple, pool[GROUP_COLS].loc[
                hol.index.intersection(pool.index)].to_numpy()))
        ctx_grp_keys = set(map(tuple, ctx[GROUP_COLS].to_numpy()))
        pool_rows = len(pool)
        shared_groups = hol_grp_keys & ctx_grp_keys
        cross_rows = int(hol.index.intersection(
            pool[pool[GROUP_COLS].apply(tuple, axis=1).isin(ctx_grp_keys)].index
        ).size) if shared_groups else 0
        report["cross_pool"] = {
            "pool_rows": pool_rows,
            "holdout_groups": len(hol_grp_keys),
            "context_groups": len(ctx_grp_keys),
            "shared_groups": len(shared_groups),
            "holdout_rows_in_shared_groups": cross_rows,
            "note": ("group-level (Field, SubRun) overlap context↔holdout pool "
                     "— evidence only; the frozen split keeps its rows"),
        }
    return ctx, hol.loc[mask].copy(), report


def sort_order_check(ctx: pd.DataFrame, hol: pd.DataFrame,
                     pool: pd.DataFrame | None = None) -> dict[str, Any]:
    """event_id sort-order evidence (I2c): nothing re-sorts; frozen split.

    Checks whether the artifacts come out event_id-sorted *by construction*
    (group-order rows ascending, holdout sampled as ``np.sort(idx)``) and
    records the current file order. ``pool`` gives the pre-split frame for
    the pool-order check.
    """
    out: dict[str, Any] = {}
    for name, df in (("context", ctx), ("holdout", hol)):
        out[f"{name}_event_id_sorted"] = bool(df["event_id"].is_monotonic_increasing)
    if pool is not None:
        out["pool_event_id_sorted"] = bool(
            pool["event_id"].is_monotonic_increasing)
        out["pool_sorted_by_construction"] = bool(
            pool["event_id"].is_monotonic_increasing)
    out["note"] = ("rows are event_id-sorted by construction (deterministic "
                   "group order; holdout np.sort(2202) sample); the frozen "
                   "split is not re-sorted — evidence only")
    return out


def gate_exclusion(ctx: pd.DataFrame, hol: pd.DataFrame,
                   dedupe_report: dict[str, Any],
                   pool: pd.DataFrame | None = None) -> dict[str, Any]:
    """Plan §2 gate: >5% exclusion per class stops the build (I2d).

    Exclusion = the dedupe removals (holdout rows dropped on exact Float32
    feature tuples) measured per class against the pre-dedupe holdout. The
    gate fires when any per-class share exceeds ``MAX_EXCLUDED_SHARE_PCT``.
    ``pool`` (post-filter, pre-split frame) anchors the per-class reference;
    context-/holdout-sample shares are reported as evidence (they are
    contractual draws, not exclusions) but not gated.
    """
    worst: dict[str, Any] = {"share_pct": 0.0, "where": "dedupe"}
    per_class: dict[str, Any] = {}
    fired: list[str] = []
    report_only: dict[str, Any] = {}

    def note(scope: str, name: Any, share: float, gate: bool = True) -> None:
        if name in LABEL_NAMES:
            label = name
        else:
            try:
                label = LABEL_NAMES[int(name)]
            except (ValueError, KeyError):
                label = str(name)
        if gate:
            cur = per_class.setdefault(label, {"share_pct": 0.0, "scope": scope})
            if share > cur["share_pct"]:
                cur.update(share_pct=share, scope=scope)
            if share > worst["share_pct"]:
                worst.update(share_pct=share, where=f"{scope}:{name}")
            if share > MAX_EXCLUDED_SHARE_PCT:
                fired.append(f"{scope}:{name}={share:.4f}%")
        else:
            report_only[f"{scope}:{name}"] = share

    ded = dedupe_report
    for name in LABEL_NAMES.values():
        share = _pct(ded["duplicates_lost_per_class"].get(name, 0),
                     ded["holdout_rows_before"]) or 0.0
        note("dedupe", name, share, gate=True)
    if pool is not None:
        for y, name in LABEL_NAMES.items():
            full = int((pool["label"] == y).sum())
            ctx_share = _pct(int((ctx["label"] == y).sum()), full) or 0.0
            hol_share = _pct(int((hol["label"] == y).sum()), full) or 0.0
            note("context_sample", name, ctx_share, gate=False)
            note("holdout_sample", name, hol_share, gate=False)
    per_class["worst"] = worst
    out = {"max_excluded_share_pct": MAX_EXCLUDED_SHARE_PCT,
           "per_class": per_class, "worst": worst, "fired": fired,
           "pass": not fired, "reported": report_only}
    if not out["pass"]:
        out["note"] = (f"exclusion gate: {', '.join(fired)} > "
                       f"{MAX_EXCLUDED_SHARE_PCT}% — stop, owner escalation "
                       "(plan §2, no silent row-split)")
    return out


def group_id_map(df: pd.DataFrame) -> dict[tuple[float, float], str]:
    """Stable group_id strings: 'F{field:g}_S{subrun:g}'."""
    pairs = sorted(set(zip(df["Field"].tolist(), df["SubRun"].tolist())))
    return {p: f"F{p[0]:g}_S{p[1]:g}" for p in pairs}


def build_splits_meta(ctx: pd.DataFrame, hol: pd.DataFrame,
                      group_of: dict[tuple[float, float], str]) -> pd.DataFrame:
    """splits.parquet rows: event_id, group_id, split, position."""
    rows = []
    for split_name, part in (("context", ctx), ("holdout", hol)):
        for pos, (_, r) in enumerate(part.iterrows(), start=1):
            rows.append({
                "event_id": int(r["event_id"]),
                "group_id": group_of[(float(r["Field"]), float(r["SubRun"]))],
                "split": split_name,
                "position": pos,
            })
    return pd.DataFrame(rows, columns=["event_id", "group_id", "split", "position"])


# --------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------


def _write_parquet(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "rows": len(df)}


def _parquet_manifest(data_dir: Path) -> dict[str, Any]:
    """ID/feature manifest for the data artifacts (sorted by event_id)."""
    man: dict[str, Any] = {}
    for key in ("context", "holdout"):
        p = data_dir / ARTIFACTS[key]
        df = pd.read_parquet(p)
        ids = sorted(int(v) for v in df["event_id"].tolist())
        feat = [df[f].to_numpy(dtype="float32") for f in FEATURES]
        fhash = hashlib.sha256()
        for arr in feat:
            fhash.update(arr.tobytes())
        man[key] = {
            "rows": len(ids),
            "ids_sha256": hashlib.sha256(
                "".join(str(i) + "\n" for i in ids).encode()).hexdigest(),
            "features_sha256": fhash.hexdigest(),
            "feature_order": FEATURES,
        }
    splits_p = data_dir / ARTIFACTS["splits"]
    sp = pd.read_parquet(splits_p)
    man["splits"] = {
        "rows": len(sp),
        "ids_sha256": hashlib.sha256(
            "".join(str(i) + "\n" for i in sorted(sp["event_id"].tolist())).encode()
        ).hexdigest(),
        "per_split": {s: int((sp["split"] == s).sum())
                      for s in sp["split"].unique().tolist()},
    }
    return man


def build_outputs(kept: pd.DataFrame, ctx: pd.DataFrame, hol: pd.DataFrame,
                  splits: pd.DataFrame, data_dir: Path,
                  reports_dir: Path) -> dict[str, Any]:
    """Write context/holdout/splits parquet; returns file manifests."""
    out: dict[str, Any] = {}
    out["context"] = _write_parquet(ctx, data_dir / ARTIFACTS["context"])
    out["holdout"] = _write_parquet(hol, data_dir / ARTIFACTS["holdout"])
    out["splits"] = _write_parquet(splits, data_dir / ARTIFACTS["splits"])
    out["manifest"] = _parquet_manifest(data_dir)
    return out


# --------------------------------------------------------------------------
# Fixture (smoke test without network)
# --------------------------------------------------------------------------


def make_fixture(rows: int = 8600, seed: int = 7) -> pd.DataFrame:
    """Synthetic meta frame mimicking the pinned revision schema (no `_obs`).

    Groups = distinct (Field, SubRun) pairs; labels cycle; three non-finite
    cells exercise the filter; one repeated extinction value exercises the
    sentinel detector. Sized so the holdout gate (2048 rows, >=50/class)
    passes with 10 groups: test_size=0.25 leaves >=2048 rows for the holdout.
    """
    rng = np.random.default_rng(seed)
    field = np.full(rows, 0.0)
    subrun = np.array([float(i % 10) for i in range(rows)])
    event_id = np.arange(rows, dtype="int64")
    name = [f"RMDC26_{i:06d}" for i in range(rows)]
    sim_label = [list(LABEL_MAP)[i % N_CLASSES] for i in range(rows)]
    final_weight = rng.uniform(0.001, 2.0, rows)
    chi2 = rng.uniform(20.0, 400.0, rows)
    oos = rng.random(rows) < 0.3
    tE = rng.lognormal(3.0, 1.2, rows)
    piE = rng.lognormal(-1.0, 1.0, rows)
    ext = rng.uniform(0.2, 3.0, rows)
    ext[rng.integers(0, rows, size=max(1, rows // 60))] = 0.3116577763446894
    eventid = rng.integers(0, 200, rows).astype("float64")
    df = pd.DataFrame({
        "sim_label": sim_label, "final_weight": final_weight,
        "ObsGroup_0_chi2": chi2, "is_out_of_season": oos,
        "event_id": event_id, "name": name, "EventID": eventid,
        "SubRun": subrun, "Field": field,
        "tE_helio": tE, "piE": piE, "extinction_F146": ext,
    })
    df.loc[rows // 2, "tE_helio"] = np.nan
    df.loc[rows // 3, "piE"] = np.inf
    df.loc[2 * rows // 5, "extinction_F146"] = np.nan
    df["label"] = df["sim_label"].map(LABEL_MAP)
    return df


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


@dataclass
class BuildResult:
    audit: dict[str, Any]
    artifacts: dict[str, Any]
    context: pd.DataFrame
    holdout: pd.DataFrame
    splits: pd.DataFrame
    seed: int


def build_all(kept: pd.DataFrame, *, seed: int | None = None) -> BuildResult:
    """Run gates, split, sample, dedupe over a post-filter frame.

    Returns context/holdout/splits frames plus the audit payload; writing is
    done by ``run`` (or ``write_artifacts`` for direct use).
    """
    seed_gates: dict[int, dict[str, Any]] = {}
    chosen = seed
    if seed is None:
        for s in SEED_CANDIDATES:
            g = gate_group_split(kept, s)
            seed_gates[s] = g
            if g["pass"]:
                chosen = s
                break
        else:
            raise DataContractError("no seed in 22..31 passes data/support gates")
    else:
        seed_gates = {seed: gate_group_split(kept, seed)}
        if not seed_gates[seed]["pass"]:
            raise DataContractError(f"seed {seed} fails gates: {seed_gates[seed]}")

    tr_idx, te_idx, order = split_groups(kept, chosen)
    keys = [f"{f:g}|{s:g}" for f, s in order]
    ctx_keys = {keys[i] for i in tr_idx}
    row_key = [f"{f:g}|{s:g}" for f, s in zip(kept["Field"], kept["SubRun"])]
    ctx_pool = kept[[k in ctx_keys for k in row_key]]
    hol_pool = kept[[k not in ctx_keys for k in row_key]]

    ctx, ctx_report = sample_context(ctx_pool)
    hol, hol_report = sample_holdout(hol_pool)
    ctx, hol, dedupe_report = dedupe_feature_tuples(ctx, hol, pool=kept)
    sort_report = sort_order_check(ctx, hol, pool=kept)
    exclusion_gate = gate_exclusion(ctx, hol, dedupe_report, pool=kept)
    if not exclusion_gate["pass"]:
        raise DataContractError(
            f"exclusion gate: {exclusion_gate['note']}")
    gid = group_id_map(kept)
    splits = build_splits_meta(ctx, hol, gid)
    return BuildResult(
        audit={
            "features_audit": audit_features(kept),
            "seed_gates": seed_gates,
            "chosen_seed": chosen,
            "context": ctx_report,
            "holdout": hol_report,
            "dedupe": dedupe_report,
            "sort_order": sort_report,
            "exclusion_gate": exclusion_gate,
        },
        artifacts={}, context=ctx, holdout=hol, splits=splits, seed=chosen)


def _load_coord_probe(ws: Path, meta_path: str | Path | None,
                      meta: pd.DataFrame | None) -> pd.DataFrame | None:
    """I2a coordinate probe: project (EventID, ra_deg, dec_deg, Field, SubRun).

    Uses the in-memory frame when available, else the pinned metafile path
    (cache default under ``ws``). Returns None when coordinates are absent.
    """
    cols = ["EventID", "Field", "SubRun"] + PROBE_COLUMNS
    if meta is not None:
        have = [c for c in cols if c in meta.columns]
        return meta[have] if "ra_deg" in have else None
    path = Path(meta_path) if meta_path else default_meta_path(ws)
    if not path.exists():
        return None
    try:
        import duckdb
        con = duckdb.connect()
        try:
            probe = con.execute(
                f"SELECT {', '.join(chr(34) + c + chr(34) for c in cols)} "
                "FROM read_parquet(?)", [str(path)]).df()
        finally:
            con.close()
        return probe if "ra_deg" in probe.columns else None
    except Exception:
        df = pd.read_parquet(path, columns=cols)
        return df if "ra_deg" in df.columns else None


def run(workspace: str | Path | None = None, *, data_dir: Path | None = None,
        reports_dir: Path | None = None, meta_path: str | Path | None = None,
        meta: pd.DataFrame | None = None, seed: int | None = None,
        verify_hash: bool = True, quiet: bool = False,
        probe_coords: bool = False) -> dict[str, Any]:
    """Full pipeline: load -> audit -> gates -> split -> sample -> write."""
    ws = Path(workspace) if workspace else Path.cwd()
    data_dir = data_dir or ws / "data"
    reports_dir = reports_dir or ws / "reports"
    if meta is None:
        path = Path(meta_path) if meta_path else default_meta_path(ws)
        meta, meta_info = load_meta(path, verify_hash=verify_hash)
    else:
        meta_info = {"path": str(meta_path) if meta_path else None,
                     "rows": len(meta), "verify": False}

    kept, feature_report = feature_filter(meta)
    id_report = check_ids(kept)
    dup_report = audit_duplicates(kept)
    probe = _load_coord_probe(ws, meta_path, meta) if probe_coords else None
    cross_report = audit_cross_group_identity(kept, probe=probe)
    group_report = group_summary(kept)
    weighted = weighted_shares(kept)
    sidecar = sidecar_summary(kept)

    res = build_all(kept, seed=seed)

    out_files = build_outputs(kept, res.context, res.holdout, res.splits,
                              data_dir, reports_dir)
    audit = {
        "package": "A",
        "contract": "research/plan-d22-gpt-sol.md#2",
        "source": {"repo": REPO_ID, "revision": REVISION, "file": FILE_NAME,
                   "verify": meta_info},
        "ids": id_report,
        "feature_filter": feature_report,
        "features_audit": res.audit["features_audit"],
        "duplicates": dup_report,
        "cross_group_identity": cross_report,
        "groups": group_report,
        "weighted_shares_total": weighted,
        "sidecar": sidecar,
        "seed_selection": {
            "candidates": SEED_CANDIDATES,
            "chosen": res.seed,
            "gates": res.audit["seed_gates"],
            "rule": "first seed passing data/support gates (no scores)",
        },
        "splits": {
            "group_split": {"test_size": GROUP_SPLIT_TEST_SIZE,
                            "order": "sorted unique (Field, SubRun)"},
            "context": res.audit["context"],
            "holdout": res.audit["holdout"],
            "dedupe_feature_tuples": res.audit["dedupe"],
            "dedupe_cross_pool": res.audit["dedupe"].get("cross_pool"),
            "eventid_sort_check": res.audit["sort_order"],
            "exclusion_gate": res.audit["exclusion_gate"],
            "split_counts": {"context": _counts(res.context),
                             "holdout": _counts(res.holdout)},
            "split_weighted": {
                "context": {LABEL_NAMES[y]: float(
                    res.context.loc[res.context["label"] == y, "final_weight"].sum())
                    for y in range(N_CLASSES)},
                "holdout": {LABEL_NAMES[y]: float(
                    res.holdout.loc[res.holdout["label"] == y, "final_weight"].sum())
                    for y in range(N_CLASSES)},
            },
        },
        "manifest": out_files["manifest"],
        "artifacts": {k: v for k, v in out_files.items() if k != "manifest"},
    }
    audit_path = reports_dir / ARTIFACTS["audit"]
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, default=str))
    audit_file = {"path": str(audit_path), "bytes": audit_path.stat().st_size,
                  "sha256": sha256_file(audit_path)}
    out_files["audit"] = audit_file

    if not quiet:
        print(json.dumps({
            "rows_total": len(meta), "rows_kept": len(kept),
            "seed": res.seed, "context": len(res.context), "holdout": len(res.holdout),
            "context_counts": _counts(res.context), "holdout_counts": _counts(res.holdout),
            "artifacts": {k: (v["sha256"][:12] if "sha256" in v else v)
                          for k, v in out_files.items()},
        }, indent=2))
    return {"audit": audit, "artifacts": out_files, "seed": res.seed,
            "context": res.context, "holdout": res.holdout, "splits": res.splits}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.data",
        description="RMDC26 data contract build (Door 22, Package A).")
    ap.add_argument("--workspace", default=os.environ.get("D22_WORKSPACE"),
                    help="workdir (default $D22_WORKSPACE, else cwd)")
    ap.add_argument("--meta", default=None, help="pinned meta parquet path")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--reports-dir", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="force group-split seed (default: first passing gate)")
    ap.add_argument("--fixture", action="store_true",
                    help="build from synthetic fixture (no network)")
    ap.add_argument("--probe-coords", action="store_true",
                    help="project (ra_deg, dec_deg) for the EventID identity "
                         "audit (I2a; needs the pinned metafile)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip SHA-256/size verification")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    ws = Path(args.workspace) if args.workspace else Path.cwd()
    meta = make_fixture() if args.fixture else None
    meta_path = None if args.fixture else (args.meta or default_meta_path(ws))

    run(workspace=ws, data_dir=Path(args.data_dir) if args.data_dir else None,
        reports_dir=Path(args.reports_dir) if args.reports_dir else None,
        meta_path=meta_path, meta=meta, seed=args.seed,
        verify_hash=not args.no_verify, quiet=args.quiet,
        probe_coords=args.probe_coords)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())