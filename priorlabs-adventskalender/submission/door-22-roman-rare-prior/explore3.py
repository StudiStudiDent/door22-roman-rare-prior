"""Deeper probe part 2: cross-group identity, sentinel per class, quantiles."""
import duckdb

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW m AS SELECT * FROM read_parquet('{P}')")
con.execute("CREATE VIEW g AS SELECT *, (Field::VARCHAR || '|' || SubRun::VARCHAR) AS grp FROM m")
def q(sql): return con.execute(sql).fetchall()

print("== EventID spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(DISTINCT grp) gg FROM g GROUP BY 1 HAVING gg>1)")[0])
print("== EventID spanning >1 label:", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(DISTINCT sim_label) gl FROM g GROUP BY 1 HAVING gl>1)")[0])
print("== name spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT name, COUNT(DISTINCT grp) gg FROM g GROUP BY 1 HAVING gg>1)")[0])
print("== name dup:", q("SELECT COUNT(*) FROM (SELECT name, COUNT(*) c FROM g GROUP BY 1 HAVING c>1)")[0])
print("== event_id spanning >1 group:", q("SELECT COUNT(*) FROM (SELECT event_id, COUNT(DISTINCT grp) gg FROM g GROUP BY 1 HAVING gg>1)")[0])
print("== EventID distinct:", q("SELECT COUNT(DISTINCT EventID), MIN(EventID), MAX(EventID) FROM g")[0])

print("== extinction sentinel value per class (0.3116577763446894) ==")
for r in q("SELECT sim_label, COUNT(*) FROM g WHERE extinction_F146=0.3116577763446894 GROUP BY 1"): print(r)
print("== repeated-value share per class: fraction of rows whose extinction value occurs >1000x ==")
for r in q("""WITH v AS (SELECT extinction_F146, COUNT(*) OVER (PARTITION BY extinction_F146) c FROM g)
              SELECT sim_label, COUNT(*), SUM(CASE WHEN c>1000 THEN 1 ELSE 0 END), SUM(CASE WHEN c>1000 THEN 1 ELSE 0 END)::DOUBLE/COUNT(*) FROM v GROUP BY 1"""): print(r)

print("== quantiles per class ==")
for r in q("""SELECT sim_label,
  quantile_cont(tE_helio, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(piE, [0.01,0.25,0.5,0.75,0.99]),
  quantile_cont(extinction_F146, [0.01,0.25,0.5,0.75,0.99])
FROM g GROUP BY 1 ORDER BY 1"""): print(r)
print("== nonpositive counts ==", q("SELECT SUM(CASE WHEN tE_helio<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN piE<=0 THEN 1 ELSE 0 END), SUM(CASE WHEN extinction_F146<=0 THEN 1 ELSE 0 END) FROM g")[0])
print("== subgroup count ==", q("SELECT COUNT(DISTINCT grp) FROM g")[0])
print("== group x label coverage: groups missing a class ==", q("SELECT COUNT(*) FROM (SELECT grp, COUNT(DISTINCT sim_label) nl FROM g GROUP BY 1 HAVING nl<3)")[0])
print("== label counts within groups: min per label across groups ==", q("SELECT sim_label, MIN(c) FROM (SELECT grp, sim_label, COUNT(*) c FROM g GROUP BY 1,2) GROUP BY 1")[0] if True else "")
for r in q("SELECT sim_label, MIN(c), MAX(c) FROM (SELECT grp, sim_label, COUNT(*) c FROM g GROUP BY 1,2) GROUP BY 1"): print(r)

print("== raw weighted shares overall ==")
for r in q("""SELECT sim_label, COUNT(*)::DOUBLE/ (SELECT COUNT(*) FROM g), SUM(final_weight)/(SELECT SUM(final_weight) FROM g), SUM(final_weight), COUNT(*) FROM g GROUP BY 1 ORDER BY 1"""): print(r)
