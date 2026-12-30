"""Deeper probe: season flag, sentinels, cross-group identity, dup tuples."""
import duckdb

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW m AS SELECT * FROM read_parquet('{P}')")
def q(sql): return con.execute(sql).fetchall()

print("== is_out_of_season full ==", q("SELECT is_out_of_season, COUNT(*) FROM m GROUP BY 1 ORDER BY 2 DESC"))
print("== out_of_season by sim_label ==")
for r in q("SELECT sim_label, is_out_of_season, COUNT(*) FROM m GROUP BY 1,2 ORDER BY 1,2"): print(r)

print("== extinction_F146 duplicate value counts (top 10 exact values) ==")
for r in q("SELECT extinction_F146, COUNT(*) c FROM m GROUP BY 1 ORDER BY c DESC LIMIT 10"): print(r)

print("== exact feature-triple duplicates ==")
print("distinct triples:", q("SELECT COUNT(*) FROM (SELECT DISTINCT tE_helio, piE, extinction_F146 FROM m)")[0])
print("rows:", q("SELECT COUNT(*) FROM m")[0])
for r in q("SELECT tE_helio, piE, extinction_F146, COUNT(*) c, COUNT(DISTINCT sim_label) nlab FROM m GROUP BY 1,2,3 HAVING c>1 ORDER BY c DESC LIMIT 10"): print(r)

print("== triple dup per class ==")
for r in q("""WITH d AS (SELECT sim_label, COUNT(*) OVER (PARTITION BY tE_helio,piE,extinction_F146) c FROM m)
             SELECT sim_label, COUNT(*), SUM(CASE WHEN c>1 THEN 1 ELSE 0 END) FROM d GROUP BY 1"""): print(r)

print("== EventID / name across groups ==")
print("EventID dup count:", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(*) c FROM m GROUP BY 1 HAVING c>1)")[0])
print("EventID spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(DISTINCT Field, SubRun) g FROM m GROUP BY 1 HAVING g>1)")[0])
print("name dup:", q("SELECT COUNT(*) FROM (SELECT name, COUNT(*) c FROM m GROUP BY 1 HAVING c>1)")[0])
print("name spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT name, COUNT(DISTINCT Field, SubRun) g FROM m GROUP BY 1 HAVING g>1)")[0])
print("event_id spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT event_id, COUNT(DISTINCT Field, SubRun) g FROM m GROUP BY 1 HAVING g>1)")[0])
print("EventID distinct:", q("SELECT COUNT(DISTINCT EventID) FROM m")[0])
print("EventID range:", q("SELECT MIN(EventID), MAX(EventID) FROM m")[0])

print("== SubRun values ==", q("SELECT SubRun, COUNT(*) FROM m GROUP BY 1 ORDER BY 1"))
print("== Field distinct count / sample ==", q("SELECT COUNT(DISTINCT Field) FROM m")[0], [r[0] for r in q("SELECT DISTINCT Field FROM m ORDER BY 1 LIMIT 12")])

print("== feature quantiles per class ==")
for r in q("""SELECT sim_label,
  quantile_cont(tE_helio, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(piE, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(extinction_F146, [0.01,0.25,0.5,0.75,0.99])
FROM m GROUP BY 1 ORDER BY 1"""): print(r)

print("== zero/extremes per feature ==", q("SELECT SUM(CASE WHEN tE_helio<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN piE<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN extinction_F146<=0 THEN 1 ELSE 0 END) FROM m")[0])

print("== extinction == 0.3116577763446894 per class ==", q("SELECT sim_label, COUNT(*) FROM m WHERE extinction_F146=0.3116577763446894 GROUP BY 1")[0] or q("SELECT sim_label, COUNT(*) FROM m WHERE extinction_F146=0.3116577763446894 GROUP BY 1"))
for r in q("SELECT sim_label, COUNT(*) FROM m WHERE extinction_F146=0.3116577763446894 GROUP BY 1"): print(r)
