"""I2 probe: EventID identity, sentinel, sorting, dedupe, cross-mode pools.

Read-only. Prints JSON to stdout; writes reports/probe_i2.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (ARTIFACTS, FEATURES, LABEL_MAP, LABEL_NAMES, META_COLUMNS,
                      EXPECT_SIZE, EXPECT_SHA256, REPO_ID, REVISION, FILE_NAME,
                      default_meta_path, load_meta, sha256_file)

ROOT = Path(__file__).resolve().parent
TOP_SENTINEL = 0.3116577763446894
OUT: dict = {}


def triple_f32(df: pd.DataFrame) -> np.ndarray:
    cols = [df[f].to_numpy(dtype="float32") for f in FEATURES]
    h = hashlib.sha256()
    for arr in cols:
        h.update(arr.tobytes())
    return h.digest(), cols


def f32_key(arrs: list[np.ndarray]) -> list[tuple[float, float, float]]:
    return [tuple(a) for a in zip(*[arrs[i] for i in range(len(arrs))])]


def main() -> None:
    meta_path = default_meta_path(ROOT)
    meta, _ = load_meta(meta_path, verify_hash=True)
    m = meta

    # --- I2a: EventID identity -------------------------------------------
    ev = m["EventID"].astype("float64")
    ev_key = ev.astype("int64").to_numpy()  # EventID is integral doubles
    n_ev = int(len(set(ev_key.tolist())))
    spans = m.groupby("EventID")["name"].nunique(dropna=False)
    span_max = int(spans.max()) if len(spans) else 0
    span_hist = spans.value_counts().sort_index().to_dict()
    multi = spans[spans > 1]
    sample_name = None
    if len(multi):
        eid = multi.index[0]
        rows = m.loc[m["EventID"] == eid, ["name", "event_id", "label", "Field", "SubRun"]]
        sample_name = rows.head(6).astype(str).to_dict("records")
    coord_note = ("metafile (pinned revision a338d5b) carries ra_deg/dec_deg, but the "
                  "audit projection (META_COLUMNS) does not; coordinate probe therefore "
                  "name-based (name == unique per-row simulator identity).")
    lbl = m["label"].to_numpy()
    ev_rows = m["EventID"].to_numpy()
    lbl_by_ev: dict[int, set] = {}
    grp_by_ev: dict[int, set] = {}
    for e, l, f, s in zip(ev_rows, lbl, m["Field"], m["SubRun"]):
        e = int(e)
        lbl_by_ev.setdefault(e, set()).add(int(l))
        grp_by_ev.setdefault(e, set()).add((float(f), float(s)))
    mixing = sum(1 for v in lbl_by_ev.values() if len(v) > 1)
    multi_grp = sum(1 for v in grp_by_ev.values() if len(v) > 1)
    OUT["identity"] = {
        "event_id_unique": int(m["event_id"].nunique()),
        "event_id_max": int(m["event_id"].max()),
        "name_unique": int(m["name"].nunique()),
        "eventid_distinct": n_ev,
        "eventid_max_span_names": span_max,
        "eventid_span_hist": {str(k): int(v) for k, v in span_hist.items()},
        "eventid_gt1_label": mixing,
        "eventid_gt1_group": multi_grp,
        "sample": sample_name,
        "coord_note": coord_note,
        "verdict": None,
    }

    # --- I2b: extinction_F146 sentinel ------------------------------------
    ext = m["extinction_F146"].to_numpy(dtype="float64")
    top = (ext == TOP_SENTINEL).astype(int)
    rows_top = int(top.sum())
    rows_finite = int(np.isfinite(ext).sum())
    per_cls = {LABEL_NAMES[y]: int(((top == 1) & (lbl == y)).sum()) for y in range(3)}
    share_cls = {LABEL_NAMES[y]: (per_cls[LABEL_NAMES[y]] / max(1, int((lbl == y).sum())))
                 for y in range(3)}
    per_grp = m.assign(_t=top).groupby(["Field", "SubRun"], observed=True)["_t"].sum()
    groups_top = int((per_grp > 0).sum())
    per_grp_n = m.groupby(["Field", "SubRun"], observed=True).size()
    share_grp = (per_grp / per_grp_n)
    q = np.quantile(share_grp, [0.5, 0.75, 0.9, 0.95, 0.99])
    per_ev = m.assign(_t=top).groupby("EventID")["_t"].sum()
    ev_top = int((per_ev > 0).sum())
    ctx = pd.read_parquet(ROOT / "data" / ARTIFACTS["context"])
    hol = pd.read_parquet(ROOT / "data" / ARTIFACTS["holdout"])
    ctx_top = int((ctx["extinction_F146"].to_numpy() == np.float32(TOP_SENTINEL)).sum())
    hol_top = int((hol["extinction_F146"].to_numpy() == np.float32(TOP_SENTINEL)).sum())
    OUT["sentinel"] = {
        "value": TOP_SENTINEL,
        "rows_total": rows_top, "rows_pct": rows_top / len(m),
        "rows_finite": rows_finite,
        "per_class": per_cls, "share_per_class_pct": {k: round(100 * v, 3)
                                                       for k, v in share_cls.items()},
        "groups_total": int(len(per_grp_n)), "groups_with_any": groups_top,
        "group_share_quantiles": [round(float(x), 4) for x in q],
        "group_share_max": round(float(share_grp.max()), 4),
        "eventid_with_any": ev_top,
        "context_rows": ctx_top, "holdout_rows": hol_top,
    }

    # --- I2c: event_id sorting + whole-pool dedupe + cross-mode pools -----
    ctx_sorted = bool(ctx["event_id"].is_monotonic_increasing)
    hol_sorted = bool(hol["event_id"].is_monotonic_increasing)
    pool = m[[tuple((float(a), float(b)) in set(zip(m["Field"], m["SubRun"]))
                    for a, b in [(float(x["Field"]), float(x["SubRun"]))
                                  for _, x in ctx.iterrows()])]] if False else None
    # context pool = rows in the chosen seed's context groups (22)
    gid_map = {}
    for f, s in zip(m["Field"], m["SubRun"]):
        gid_map[(float(f), float(s))] = f"F{float(f):g}_S{float(s):g}"
    ctx_gid = set(gid_map[(float(a), float(b))] for a, b in zip(ctx["Field"], ctx["SubRun"]))
    row_gid = [gid_map[(float(f), float(s))] for f, s in zip(m["Field"], m["SubRun"])]
    ctx_pool = m[[g in ctx_gid for g in row_gid]]
    hol_pool = m[[g not in ctx_gid for g in row_gid]]
    ctx_ids = set(ctx["event_id"].tolist())
    hol_ids = set(hol["event_id"].tolist())
    _, ctx_cols = triple_f32(ctx)
    _, hol_cols = triple_f32(hol)
    _, cpool_cols = triple_f32(ctx_pool)
    _, hpool_cols = triple_f32(hol_pool)
    ckeys = set(f32_key([a for a in cpool_cols]))
    sctx = set(f32_key([a for a in ctx_cols]))
    shol = set(f32_key([a for a in hol_cols]))
    shpool = set(f32_key([a for a in hpool_cols]))
    scross = set(f32_key([a for a in hol_cols]) ) | set()
    cross_mode: dict = {}
    for f in FEATURES:
        cp = ctx[f].to_numpy(dtype="float32")
        hp = hol[f].to_numpy(dtype="float32")
        both = set(cp.tolist()) & set(hp.tolist())
        cross_mode[f] = {"context_distinct": len(set(cp.tolist())),
                         "holdout_distinct": len(set(hp.tolist())),
                         "shared_values": len(both)}
    OUT["sort_dedupe"] = {
        "ctx_pool_rows": len(ctx_pool), "hol_pool_rows": len(hol_pool),
        "ctx_sorted": ctx_sorted, "hol_sorted": hol_sorted,
        "ctx_pool_sorted": bool(ctx_pool["event_id"].is_monotonic_increasing),
        "ctx_ids_in_pool": len(ctx_ids & set(ctx_pool["event_id"])),
        "ctx_triple_in_pool_triple": len(sctx & ckeys),
        "whole_pool_vs_holdout_triple": len(sctx & shpool),
        "ctx_vs_hol_triple": len(sctx & shol),
        "cross_mode_values": cross_mode,
    }

    (ROOT / "reports" / "probe_i2.json").write_text(json.dumps(OUT, indent=2, default=str))
    print(json.dumps(OUT, indent=2, default=str))


if __name__ == "__main__":
    main()
