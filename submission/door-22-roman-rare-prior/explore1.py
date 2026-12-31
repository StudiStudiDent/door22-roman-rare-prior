"""Explore label values, nulls, groups, features, sentinels."""
import duckdb, json

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW m AS SELECT * FROM read_parquet('{P}')")

def q(sql):
    return con.execute(sql).fetchall()

print("== sim_label counts ==")
for r in q("SELECT sim_label, COUNT(*) c FROM m GROUP BY 1 ORDER BY 2 DESC"):
    print(r)
print("== name counts (top 20) ==")
for r in q("SELECT name, COUNT(*) c FROM m GROUP BY 1 ORDER BY 2 DESC LIMIT 20"):
    print(r)
print("== name nulls ==", q("SELECT COUNT(*) FROM m WHERE name IS NULL")[0])
print("== sim_label nulls ==", q("SELECT COUNT(*) FROM m WHERE sim_label IS NULL")[0])
print("== event_id stats ==", q("SELECT COUNT(*), COUNT(DISTINCT event_id), SUM(CASE WHEN event_id IS NULL THEN 1 ELSE 0 END) FROM m")[0])
print("== SubRun nulls ==", q("SELECT SUM(CASE WHEN SubRun IS NULL THEN 1 ELSE 0 END), SUM(CASE WHEN SubRun IS NOT NULL AND NOT isfinite(SubRun) THEN 1 ELSE 0 END), COUNT(DISTINCT SubRun) FROM m")[0])
print("== Field nulls ==", q("SELECT SUM(CASE WHEN Field IS NULL THEN 1 ELSE 0 END), SUM(CASE WHEN Field IS NOT NULL AND NOT isfinite(Field) THEN 1 ELSE 0 END), COUNT(DISTINCT Field) FROM m")[0])
print("== EventID nulls ==", q("SELECT SUM(CASE WHEN EventID IS NULL THEN 1 ELSE 0 END) FROM m")[0])
print("== groups (Field,SubRun) distinct ==", q("SELECT COUNT(*) FROM (SELECT DISTINCT Field, SubRun FROM m)")[0])
print("== group sizes min/max ==", q("SELECT MIN(c), MAX(c), AVG(c) FROM (SELECT COUNT(*) c FROM m GROUP BY Field, SubRun)")[0])
print("== final_weight stats ==", q("SELECT MIN(final_weight), MAX(final_weight), SUM(final_weight), SUM(CASE WHEN final_weight IS NULL THEN 1 ELSE 0 END), SUM(CASE WHEN final_weight < 0 THEN 1 ELSE 0 END), SUM(CASE WHEN final_weight = 0 THEN 1 ELSE 0 END) FROM m")[0])
print("== features null/nonfinite ==")
for f in ["tE_helio", "piE", "extinction_F146"]:
    print(f, q(f"SELECT COUNT(*), SUM(CASE WHEN {f} IS NULL THEN 1 ELSE 0 END), SUM(CASE WHEN {f} IS NOT NULL AND NOT isfinite({f}) THEN 1 ELSE 0 END), MIN({f}), MAX({f}) FROM m")[0])
print("== feature sentinel-ish values (exact dup counts among small values) ==")
for f in ["tE_helio", "piE", "extinction_F146"]:
    print(f, q(f"SELECT {f}, COUNT(*) c FROM m GROUP BY 1 ORDER BY c DESC LIMIT 5")[0])
print("== is_out_of_season ==", q("SELECT is_out_of_season, COUNT(*) FROM m GROUP BY 1 ORDER BY 2 DESC")[0])
print("== ObsGroup_0_chi2 by sim_label ==")
for r in q("SELECT sim_label, COUNT(*), SUM(CASE WHEN ObsGroup_0_chi2 IS NULL THEN 1 ELSE 0 END), MIN(ObsGroup_0_chi2), MAX(ObsGroup_0_chi2) FROM m GROUP BY 1"):
    print(r)
print("== final_weight by sim_label ==")
for r in q("SELECT sim_label, COUNT(*), SUM(final_weight), MIN(final_weight), MAX(final_weight), SUM(CASE WHEN final_weight IS NULL THEN 1 ELSE 0 END) FROM m GROUP BY 1"):
    print(r)
