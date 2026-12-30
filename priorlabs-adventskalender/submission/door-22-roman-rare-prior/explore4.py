"""EventID semantics probe + remaining checks."""
import duckdb

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW g AS SELECT *, (Field::VARCHAR || '|' || SubRun::VARCHAR) AS grp, (extinction_F146 = 0.3116577763446894) AS ext_sentinel FROM read_parquet('{P}')")
def q(sql): return con.execute(sql).fetchall()

print("== rows per EventID distribution ==", q("SELECT MIN(c), MAX(c), AVG(c) FROM (SELECT EventID, COUNT(*) c FROM g GROUP BY 1)")[0])
print("== groups per EventID distribution ==", q("SELECT MIN(gg), MAX(gg), AVG(gg) FROM (SELECT EventID, COUNT(DISTINCT grp) gg FROM g GROUP BY 1)")[0])
print("== labels per EventID distribution ==", q("SELECT MIN(gl), MAX(gl), AVG(gl) FROM (SELECT EventID, COUNT(DISTINCT sim_label) gl FROM g GROUP BY 1)")[0])
print("== sample: one EventID across groups ==")
eid = q("SELECT EventID FROM g GROUP BY 1 HAVING COUNT(DISTINCT grp) >= 3 LIMIT 1")[0][0]
for r in q(f"SELECT event_id, EventID, name, sim_label, Field, SubRun, tE_helio, piE, extinction_F146 FROM g WHERE EventID = {eid} ORDER BY Field, SubRun LIMIT 12"): print(r)
print("== is EventID unique within (Field)? ==", q("SELECT COUNT(*) FROM (SELECT Field, EventID, COUNT(*) c FROM g GROUP BY 1,2 HAVING c>1)")[0])
print("== is (Field,EventID) unique within group? ==", q("SELECT COUNT(*) FROM (SELECT grp, EventID, COUNT(*) c FROM g GROUP BY 1,2 HAVING c>1)")[0])
print("== event_id vs EventID relation: correlation check sample ==")
for r in q("SELECT MIN(event_id), MAX(event_id), AVG(event_id - EventID*1000) FROM g"): print(r)

print("== repeated extinction values per class (value>1000x) ==")
for r in q("""WITH v AS (SELECT sim_label, extinction_F146, COUNT(*) OVER (PARTITION BY extinction_F146) c FROM g)
              SELECT sim_label, COUNT(*), SUM(CASE WHEN c>1000 THEN 1 ELSE 0 END)::DOUBLE/COUNT(*) FROM v GROUP BY 1"""): print(r)
print("== exact sentinel value rows per class ==", q("SELECT sim_label, COUNT(*) FROM g WHERE ext_sentinel GROUP BY 1")[0] if False else "")
for r in q("SELECT sim_label, COUNT(*) FROM g WHERE ext_sentinel GROUP BY 1"): print(r)

print("== quantiles per class ==")
for r in q("""SELECT sim_label,
  quantile_cont(tE_helio, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(piE, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(extinction_F146, [0.01,0.25,0.5,0.75,0.99])
FROM g GROUP BY 1 ORDER BY 1"""): print(r)
print("== nonpositive counts ==", q("SELECT SUM(CASE WHEN tE_helio<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN piE<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN extinction_F146<=0 THEN 1 ELSE 0 END) FROM g")[0])
print("== groups missing a class ==", q("SELECT COUNT(*) FROM (SELECT grp, COUNT(DISTINCT sim_label) nl FROM g GROUP BY 1 HAVING nl<3)")[0])
print("== per-group label counts min/max ==", q("SELECT sim_label, MIN(c), MAX(c) FROM (SELECT grp, sim_label, COUNT(*) c FROM g GROUP BY 1,2) GROUP BY 1")[0] if False else "")
for r in q("SELECT sim_label, MIN(c), MAX(c) FROM (SELECT grp, sim_label, COUNT(*) c FROM g GROUP BY 1,2) GROUP BY 1"): print(r)

print("== raw weighted shares overall ==")
for r in q("SELECT sim_label, COUNT(*)::DOUBLE/(SELECT COUNT(*) FROM g), SUM(final_weight)/(SELECT SUM(final_weight) FROM g), SUM(final_weight), COUNT(*) FROM g GROUP BY 1 ORDER BY 1"): print(r)
print("== weighted shares after feature filter (all finite -> same) ==")
for r in q("SELECT sim_label, COUNT(*), SUM(final_weight) FROM g WHERE isfinite(tE_helio) AND isfinite(piE) AND isfinite(extinction_F146) GROUP BY 1 ORDER BY 1"): print(r)
print("== SubRun distinct values ==", q("SELECT DISTINCT SubRun FROM g ORDER BY 1")[0])
print("== Field range ==", q("SELECT MIN(Field), MAX(Field), COUNT(DISTINCT Field) FROM g")[0])
print("== group sizes by label share (per-group majority) ==", q("SELECT nl3, COUNT(*) FROM (SELECT grp, (COUNT(*) FILTER (sim_label='RMDC26_1S1L_ML')::DOUBLE/COUNT(*)) s, CASE WHEN COUNT(DISTINCT sim_label)=3 THEN 'all3' ELSE 'lt3' END nl3 FROM g GROUP BY 1) GROUP BY 1")[0])
