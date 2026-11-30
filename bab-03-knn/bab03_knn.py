"""Bab 3: KNN klasifikasi, regresi, dan LOO."""
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    LeaveOneOut, cross_val_score)
from sklearn.neighbors import (
    KNeighborsClassifier, KNeighborsRegressor)

df = pd.read_csv("data/tetangga.csv")
X = df[["kunjungan", "keranjang"]]
y, b = df["churn"], df["belanja"]
q = pd.DataFrame({"kunjungan": [4], "keranjang": [3]})

selisih = X - q.iloc[0]
df["jarak"] = np.sqrt((selisih**2).sum(axis=1))
print(df.sort_values("jarak", kind="stable")
      .round(4).to_string(index=False))

print()
for k, w in [(3, "uniform"), (5, "uniform"),
             (5, "distance")]:
    m = KNeighborsClassifier(n_neighbors=k, weights=w)
    p = m.fit(X, y).predict_proba(q)[0]
    print(f"k={k} {w:8s}: {m.predict(q)[0]:5s} "
          f"P(ya)={p[1]:.4f}")

for k, w in [(3, "uniform"), (3, "distance")]:
    r = KNeighborsRegressor(n_neighbors=k, weights=w)
    print(f"regresi k={k} {w:8s}: "
          f"{r.fit(X, b).predict(q)[0]:.4f}")

print()
for k in [1, 3, 5, 7]:
    m = KNeighborsClassifier(n_neighbors=k)
    s = cross_val_score(m, X, y, cv=LeaveOneOut())
    print(f"LOO k={k}: salah {int(len(s) - s.sum())}"
          f" dari {len(s)}")
