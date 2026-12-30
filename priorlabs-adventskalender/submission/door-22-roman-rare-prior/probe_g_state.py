"""Read-only probe: Package-G artifact state (eval_manifest, scoreboard, predictions, audit)."""
import json
import pandas as pd

man = json.load(open("reports/eval_manifest.json"))
print("top:", [k for k in man])
print("systems:", man.get("systems"), "step:", man.get("step"), "ablation:", man.get("step_ablation"))
res = man["results"]
print("result keys:", list(res))
for k, v in res.items():
    if isinstance(v, dict) and "status" in v:
        extra = {kk: v.get(kk) for kk in ("source", "step", "steps", "status", "reason") if kk in v}
        print(" ", k, extra)
rs = man["rest_status"]
print("rest:", {kk: rs.get(kk) for kk in ("status", "wall_s", "rows", "model_path") if kk in rs})
print("rest provenance:", {kk: rs.get(kk) for kk in ("classes_raw", "settings_hash", "calls") if kk in rs})

sh = res.get("_season_holdout")
print("_season_holdout:", type(sh).__name__,
      json.dumps(sh, default=str)[:900] if sh is not None else None)

sb = json.load(open("reports/scoreboard.json"))
rows = sb["rows"]
print("sb rows:", len(rows))
lv, sy = {}, {}
for r in rows:
    lv[r["level"]] = lv.get(r["level"], 0) + 1
    sy[r["system"]] = sy.get(r["system"], 0) + 1
print("levels:", lv)
print("systems:", sy)

p = pd.read_parquet("reports/predictions.parquet")
print(p.groupby(["mode", "seed", "step"], dropna=False, observed=True).size().to_string())
print("p2 NA:", int(p["p2"].isna().sum()))

audit = json.load(open("reports/data_audit.json"))
print("audit keys:", list(audit))