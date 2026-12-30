"""Extinction grid structure + EventID semantics probes."""
import duckdb

P = "cache/hf/datasets--RGES-PIT--MachineLearning/snapshots/a338d5bab441b5caf551d2fea9469aadfdc81ec1/RMDC26_ML_Data_meta.parquet"
con = duckdb.connect()
con.execute(f"CREATE VIEW g AS SELECT * FROM read_parquet('{P}')")
def q(sql): return con.execute(sql).fetchall()

print("== value-set overlaps between classes ==")
for r in q("""WITH a AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_1S1L_ML'),
              b AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_1S2L_ML'),
              c AS (SELECT DISTINCT extinction_F146 v FROM g WHERE sim_label='RMDC26_2S2L_ML')
              SELECT (SELECT COUNT(*) FROM a) na, (SELECT COUNT(*) FROM b) nb, (SELECT COUNT(*) FROM c) nc,
                     (SELECT COUNT(*) FROM a JOIN b ON a.v=b.v) ab,
                     (SELECT COUNT(*) FROM a JOIN c ON a.v=c.v) ac,
                     (SELECT COUNT(*) FROM b JOIN c ON b.v=c.v) bc"""): print(r)

print("== extinction per Field: distinct count summary ==")
for r in q("SELECT sim_label, MIN(d), MAX(d), AVG(d) FROM (SELECT Field, sim_label, COUNT(DISTINCT extinction_F146) d FROM g GROUP BY 1,2) GROUP BY 1 ORDER BY 1"): print(r)
print("== is extinction constant per (Field)? per class ==")
for r in q("SELECT sim_label, COUNT(*) FROM (SELECT Field, sim_label, COUNT(DISTINCT extinction_F146) d FROM g GROUP BY 1,2 HAVING d>1) GROUP BY 1"): print(r)
print("== same extinction value across fields? (value -> n fields) top ==")
for r in q("SELECT extinction_F146, COUNT(DISTINCT Field) FROM g GROUP BY 1 ORDER BY 2 DESC LIMIT 5"): print(r)
print("== sorted distinct extinction values, 1S1L (first 30) ==")
for r in q("SELECT DISTINCT extinction_F146 FROM g WHERE sim_label='RMDC26_1S1L_ML' ORDER BY 1 LIMIT 30"): print(r[0])
print("== sorted distinct extinction values, 2S2L (first 30) ==")
for r in q("SELECT DISTINCT extinction_F146 FROM g WHERE sim_label='RMDC26_2S2L_ML' ORDER BY 1 LIMIT 30"): print(r[0])

print("== EventID semantics: per EventID distinct ra_deg/dec_deg, Planet_period ==")
for r in q("SELECT MIN(ra), MAX(ra), AVG(ra), MIN(pp), MAX(pp) FROM (SELECT EventID, COUNT(DISTINCT ra_deg) ra, COUNT(DISTINCT dec_deg) dec_deg, COUNT(DISTINCT Planet_period) pp FROM g GROUP BY 1) ").__class__ and q("SELECT MIN(ra), MAX(ra), AVG(ra), MIN(pp), MAX(pp), MIN(EventID) FROM (SELECT EventID, COUNT(DISTINCT ra_deg) ra, COUNT(DISTINCT Planet_period) pp FROM g GROUP BY 1)"): print(r)
print("== EventID -> same Planet_period within EventID? ==", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(DISTINCT Planet_period) p FROM g GROUP BY 1 HAVING p>1)")[0])
print("== EventID -> same ra_deg? ==", q("SELECT COUNT(*) FROM (SELECT EventID, COUNT(DISTINCT ra_deg) p FROM g GROUP BY 1 HAVING p>1)")[0])
print("== event_id vs EventID: same event_id same EventID always? ==", q("SELECT COUNT(*) FROM (SELECT event_id, COUNT(DISTINCT EventID) c FROM g GROUP BY 1 HAVING c>1)")[0])
print("== EventID == event_id % 10000? ==", q("SELECT COUNT(*) FROM g WHERE EventID != (event_id % 10000)")[0])
print("== EventID == floor(event_id/10000)? ==", q("SELECT COUNT(*) FROM g WHERE EventID != floor(event_id/10000.0)")[0])
print("== sample mapping event_id -> EventID ==", q("SELECT event_id, EventID FROM g ORDER BY event_id LIMIT 15")[0])
print("== distinct (ra_deg,dec_deg) per EventID distribution ==", q("SELECT MIN(c), MAX(c), AVG(c) FROM (SELECT EventID, COUNT(*) c FROM (SELECT DISTINCT EventID, ra_deg, dec_deg FROM g) GROUP BY 1)")[0])
