"""Bab 11: membangkitkan data sintetis ulasan.csv."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
produk = ["botol", "tas", "dompet", "jam",
          "payung", "jaket", "sepatu", "topi"]
kelompok = np.array([0, 0, 0, 0, 1, 1, 1, 1])
n = 40
suka = rng.uniform(0, 1, size=(n, 2))   # selera
skor = 1 + 4 * suka[:, kelompok]
skor += rng.normal(0, 0.6, size=skor.shape)
R = np.clip(np.rint(skor), 1, 5).astype(int)
R[rng.uniform(size=R.shape) < 0.45] = 0  # belum
df = pd.DataFrame(R, columns=produk)
df.insert(0, "pelanggan",
          [f"C{i + 1:02d}" for i in range(n)])
df.to_csv("data/ulasan.csv", index=False)
print(f"tersimpan: {n} pelanggan, "
      f"{(R > 0).sum()} rating")
