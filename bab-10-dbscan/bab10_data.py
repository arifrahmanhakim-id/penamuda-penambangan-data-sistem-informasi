"""Bab 10: membangkitkan data sintetis pesanan.csv."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

B, _ = make_blobs(n_samples=[25, 20, 15],
                  centers=[[3, 3], [8, 7], [2, 9]],
                  cluster_std=[0.6, 0.7, 0.5],
                  random_state=4)
rng = np.random.default_rng(2)
acak = rng.uniform(0, 11, size=(8, 2))   # terpencil
P = np.vstack([B, acak]).round(2)
df = pd.DataFrame({
    "id": [f"P{i + 1}" for i in range(len(P))],
    "x_km": P[:, 0], "y_km": P[:, 1]})
df.to_csv("data/pesanan.csv", index=False)
print(f"tersimpan: {len(df)} pesanan")
