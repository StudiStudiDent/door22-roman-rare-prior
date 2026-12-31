"""Field integrality + extinction quantization probe."""
import duckdb

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW g AS SELECT * FROM read_parquet('{P}')")
def q(sql): return con.execute(sql).fetchall()

print("== Field integer-valued? ==", q("SELECT COUNT(*) FROM g WHERE Field != floor(Field)")[0])
print("== SubRun integer-valued? ==", q("SELECT COUNT(*) FROM g WHERE SubRun != floor(SubRun)")[0])
print("== Field distinct sorted ==", [r[0] for r in q("SELECT DISTINCT Field FROM g ORDER BY 1")])
print("== SubRun distinct sorted ==", [r[0] for r in q("SELECT DISTINCT SubRun FROM g ORDER BY 1")])

print("== extinction distinct values per class ==")
for r in q("SELECT sim_label, COUNT(DISTINCT extinction_F146) FROM g GROUP BY 1 ORDER BY 1"): print(r)
print("== extinction distinct overall ==", q("SELECT COUNT(DISTINCT extinction_F146) FROM g")[0])
print("== tE_helio / piE distinct per class ==")
for r in q("SELECT sim_label, COUNT(DISTINCT tE_helio), COUNT(DISTINCT piE) FROM g GROUP BY 1 ORDER BY 1"): print(r)
print("== extinction: shared grid across classes? overlap counts ==")
for r in q("""WITH a AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_1S1L_ML'),
              b AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_1S2L_ML'),
              c AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_2S2L_ML')
              SELECT (SELECT COUNT(*) FROM a), (SELECT COUNT(*) FROM b), (SELECT COUNT(*) FROM c),
                     (SELECT COUNT(*) FROM a JOIN b USING v), (SELECT COUNT(*) FROM a JOIN c USING v), (SELECT COUNT(*) FROM b JOIN c USING v)"""): print(r)
print("== top extinction values overall ==")
for r in q("SELECT extinction_F146, COUNT(*) c FROM g GROUP BY 1 ORDER BY c DESC LIMIT 15"): print(r)
print("== extinction histogram coarse (0.25 steps) per class ==")
for r in q("SELECT sim_label, floor(extinction_F146*4)/4.0 b, COUNT(*) FROM g GROUP BY 1,2 ORDER BY 1,2"): print(r)
print("== is_out_of_season nulls ==", q("SELECT COUNT(*) FROM g WHERE is_out_of_season IS NULL")[0])
print("== event_id min/max ==", q("SELECT MIN(event_id), MAX(event_id) FROM g")[0])
print("== final_weight integer? ==", q("SELECT COUNT(*) FROM g WHERE final_weight = floor(final_weight)")[0])
