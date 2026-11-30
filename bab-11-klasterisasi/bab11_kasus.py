"""Bab 11: studi kasus mini gugus produk."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_samples,
                             silhouette_score)

df = pd.read_csv("data/produk.csv", index_col="id")
X = df.to_numpy(float)
awal = np.array([[2, 1], [4, 4]], float)  # B dan G

km = KMeans(n_clusters=2, init=awal, n_init=1)
km.fit(X)
df["gugus"] = km.labels_ + 1
df["s"] = silhouette_samples(X, km.labels_)
print(df.round(4).to_string())
print("Pusat akhir:\n", km.cluster_centers_.round(4))
print(f"SSE = {km.inertia_:.4f}, "
      f"iterasi = {km.n_iter_}")
print(f"Rata-rata silhouette = {df['s'].mean():.4f}")

lab = km.labels_.copy()
lab[df.index.get_loc("G")] = 0      # G ke gugus 1
sse = sum(((X[lab == k] - X[lab == k].mean(0))**2)
          .sum() for k in (0, 1))
print(f"SSE bila G di gugus 1 = {sse:.4f}")
print(f"Silhouette bila G di gugus 1 = "
      f"{silhouette_score(X, lab):.4f}")
