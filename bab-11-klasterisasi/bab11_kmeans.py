"""Bab 11: K-Means manual, sklearn, silhouette."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_samples,
                             silhouette_score)

df = pd.read_csv("data/segmen.csv")
X = df[["frekuensi", "nilai"]].to_numpy(float)

c = X[[0, 2]].copy()          # centroid awal: S1, S3
for it in range(1, 10):
    d2 = ((X[:, None, :] - c) ** 2).sum(axis=2)
    label = d2.argmin(axis=1)
    sse = d2.min(axis=1).sum()
    baru = np.array([X[label == k].mean(axis=0)
                     for k in range(2)])
    print(f"iter {it}: label={label} SSE={sse:.4f}")
    print(f"  centroid baru={baru.round(4).tolist()}")
    if np.allclose(baru, c):
        break
    c = baru

km = KMeans(n_clusters=2, init=X[[0, 2]], n_init=1)
km.fit(X)
pusat = km.cluster_centers_.round(4)
print("\nsklearn centroid:", pusat)
print("sklearn SSE     :", round(km.inertia_, 4))
s = silhouette_samples(X, km.labels_)
print("silhouette tiap titik:", s.round(4))
print("silhouette rata-rata :",
      round(silhouette_score(X, km.labels_), 4))

print("\nMetode siku (SSE per k):")
for k in range(1, 6):
    m = KMeans(n_clusters=k, n_init=10,
               random_state=0)
    print(f"  k={k}: {m.fit(X).inertia_:.4f}")
