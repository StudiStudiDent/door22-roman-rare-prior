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


def verify_meta(path: str | Path, verify_hash: bool = True) -> dict[str, Any]:
    """Check size (and SHA-256 when asked) of the pinned meta file."""
    p = Path(path)
    if not p.exists():
        raise DataContractError(f"meta file missing: {p}")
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


def audit_cross_group_identity(df: pd.DataFrame) -> dict[str, Any]:
    """Evidence for the grouping decision (probes, not guesses)."""
    return {
        "groups_total": int(df.groupby([df[c] for c in GROUP_COLS],
                                       observed=True).ngroups),
        "eventid_spanning_gt1_group": int(
            (df.groupby("EventID")[GROUP_COLS].nunique(dropna=False)
             .max(axis=1) > 1).sum()),
        "note": ("EventID spans multiple (Field, SubRun) groups but each EventID "
                 "covers distinct (ra_deg, dec_deg) sky positions (probes: all "
                 "9000 EventIDs mix label 0 and 2, spanning ~67 groups); probes "
                 "read it as a repeated index, not a shared simulation identity. "
                 "name and event_id are unique per row. Grouping key "
                 "(Field, SubRun) retained as contractual; no cross-group merge."),
    }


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


def dedupe_feature_tuples(ctx: pd.DataFrame, hol: pd.DataFrame
                          ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Drop holdout rows whose exact Float32 feature tuple occurs in context."""
    ctx_keys = set(zip(
        ctx["tE_helio"].to_numpy(dtype="float32"),
        ctx["piE"].to_numpy(dtype="float32"),
        ctx["extinction_F146"].to_numpy(dtype="float32"),
    ))
    keys = list(zip(
        hol["tE_helio"].to_numpy(dtype="float32"),
        hol["piE"].to_numpy(dtype="float32"),
        hol["extinction_F146"].to_numpy(dtype="float32"),
    ))
    mask = np.array([k not in ctx_keys for k in keys], dtype=bool)
    lost = hol.loc[~mask]
    report = {
        "holdout_rows_before": len(hol),
        "holdout_rows_after": int(mask.sum()),
        "duplicates_removed": int((~mask).sum()),
        "duplicates_lost_per_class": (_counts(lost) if len(lost) else
                                      {LABEL_NAMES[y]: 0 for y in range(N_CLASSES)}),
    }
    return ctx, hol.loc[mask].copy(), report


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
    ctx, hol, dedupe_report = dedupe_feature_tuples(ctx, hol)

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
        },
        artifacts={}, context=ctx, holdout=hol, splits=splits, seed=chosen)


def run(workspace: str | Path | None = None, *, data_dir: Path | None = None,
        reports_dir: Path | None = None, meta_path: str | Path | None = None,
        meta: pd.DataFrame | None = None, seed: int | None = None,
        verify_hash: bool = True, quiet: bool = False) -> dict[str, Any]:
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
    cross_report = audit_cross_group_identity(kept)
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
        verify_hash=not args.no_verify, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())