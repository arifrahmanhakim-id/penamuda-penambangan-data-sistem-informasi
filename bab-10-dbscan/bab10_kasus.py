"""Bab 10: studi kasus titik antar-jemput paket."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

df = pd.read_csv("data/pesanan.csv")
X = df[["x_km", "y_km"]].to_numpy()
min_pts = 5

nn = NearestNeighbors(n_neighbors=min_pts).fit(X)
jarak_k = np.sort(nn.kneighbors(X)[0][:, -1])
print("jarak ke-5:", jarak_k[-8:].round(2))

for eps in [0.6, 1.0, 1.4]:
    lab = DBSCAN(eps=eps, min_samples=min_pts) \
        .fit(X).labels_
    n_k = lab.max() + 1
    print(f"eps={eps}: {n_k} klaster, derau "
          f"{(lab == -1).sum()} dari {len(X)}")

df["klaster"] = DBSCAN(eps=1.0, min_samples=min_pts) \
    .fit(X).labels_
pusat = (df[df["klaster"] >= 0]
         .groupby("klaster")[["x_km", "y_km"]]
         .mean().round(2))
pusat["pesanan"] = df["klaster"].value_counts()
print("\nusulan titik antar-jemput (eps=1.0):")
print(pusat.to_string())
