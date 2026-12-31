
import sys, numpy as np, hashlib
from sklearn.metrics import average_precision_score
spec = importlib.util.spec_from_file_location("ev", "src/evaluate.py") if False else None
import importlib.util
spec = importlib.util.spec_from_file_location("ev", "src/evaluate.py")
ev = importlib.util.module_from_spec(spec); sys.modules["ev"] = ev
spec.loader.exec_module(ev)
rng = np.random.default_rng(7)
worst = 0.0
for trial in range(8):
    n = int(rng.integers(20, 120))
    y = rng.integers(0, 3, n)
    p = rng.random((n, 3)); p /= p.sum(1, keepdims=True)
    tie = rng.random(n) < 0.3
    p[tie] = np.round(p[tie] * 4) / 4
    w = rng.uniform(0.3, 3.0, n)
    for c in range(3):
        ref = average_precision_score((y == c).astype(int), p[:, c], sample_weight=w)
        got = ev._weighted_ap((y == c).astype(float), p[:, c], w)
        worst = max(worst, abs(ref - got))
print("worst diff vs sklearn sample_weight:", worst)
# zero-weight gate
y = np.array([0,1,2]); w = np.array([0.0, 2.0, 0.0]); p = np.array([[.9,.05,.05],[.1,.8,.1],[.1,.1,.8]], float)
print("zero-mass class:", ev._weighted_ap((y==0).astype(float), p[:,0], w), "class1:", round(ev._weighted_ap((y==1).astype(float), p[:,1], w), 9))
print("lock sha:", hashlib.sha256(open('requirements.lock','rb').read()).hexdigest())
print("env keys:", [l.split('=')[0] for l in open('.env').read().splitlines() if '=' in l and not l.startswith('#')])
import pandas as pd, pyarrow
print("pandas", pd.__version__, "pyarrow", pyarrow.__version__)
