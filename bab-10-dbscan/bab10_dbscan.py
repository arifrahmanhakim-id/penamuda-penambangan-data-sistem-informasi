"""Bab 10: DBSCAN pada 12 lokasi pelanggan."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances

df = pd.read_csv("data/lokasi.csv")
X = df[["x", "y"]].to_numpy(float)
eps, min_pts = 1.5, 4

D = pairwise_distances(X)             # Euclidean
tetangga = (D <= eps).sum(axis=1)     # termasuk diri
m = DBSCAN(eps=eps, min_samples=min_pts).fit(X)
inti = np.zeros(len(X), bool)
inti[m.core_sample_indices_] = True
df["tetangga"] = tetangga
df["inti"] = inti
df["klaster"] = m.labels_             # -1 = derau
df["jenis"] = np.where(inti, "inti", np.where(
    m.labels_ >= 0, "tepi", "derau"))
print(df.to_string(index=False))

for e in [1.0, 1.5, 3.0]:
    lab = DBSCAN(eps=e, min_samples=min_pts).fit(X)
    print(f"eps={e}: {lab.labels_.tolist()}")
