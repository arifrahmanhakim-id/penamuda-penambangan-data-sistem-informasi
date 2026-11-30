"""Bab 7: paradoks akurasi, bobot kelas, SMOTE."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import (
    compute_class_weight)

df = pd.read_csv("data/transaksi.csv")
X = df[["nominal", "frekuensi"]].to_numpy(float)
y = df["kelas"].to_numpy()
print(df["kelas"].value_counts().to_string())

semua_normal = np.full(len(y), "normal")
akurasi = (semua_normal == y).mean()
print(f"akurasi tebak 'normal' semua: {akurasi:.4f}")

kelas = np.array(["curang", "normal"])
w = compute_class_weight("balanced", classes=kelas,
                         y=y)
print("bobot kelas (curang, normal):", w)


def smote(M, n, k, rng):
    """n sampel sintetis dari minoritas M."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(M)
    _, idx = nn.kneighbors(M)   # kolom 0 = diri
    baru = []
    for _ in range(n):
        i = rng.integers(len(M))
        j = idx[i, 1 + rng.integers(k)]
        lam = rng.random()
        b = M[i] + lam * (M[j] - M[i])
        baru.append(b)
        print(f"  F{i + 1} + {lam:.4f} x "
              f"(F{j + 1} - F{i + 1}) = {b.round(4)}")
    return np.array(baru)


M = X[y == "curang"]
print("\nSMOTE k=2, 6 sampel baru:")
S = smote(M, 6, 2, np.random.default_rng(7))
print("curang setelah SMOTE:", len(M) + len(S))
