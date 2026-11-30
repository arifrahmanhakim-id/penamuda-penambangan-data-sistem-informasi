"""Bab 7: K-Nearest Neighbors biasa dan berbobot."""
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/tetangga.csv")
X, y = df[["kunjungan", "keranjang"]], df["churn"]
q = pd.DataFrame({"kunjungan": [4], "keranjang": [3]})

selisih = X - q.iloc[0]
df["jarak"] = np.sqrt((selisih**2).sum(axis=1))
print(df.sort_values("jarak").round(4).to_string(
    index=False))

for k, w in [(3, "uniform"), (5, "uniform"),
             (5, "distance")]:
    m = KNeighborsClassifier(n_neighbors=k, weights=w)
    p = m.fit(X, y).predict_proba(q)[0]
    print(f"k={k} {w:8s}: {m.predict(q)[0]:5s} "
          f"P(tidak)={p[0]:.4f} P(ya)={p[1]:.4f}")
